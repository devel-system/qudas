"""安全なブラックボックス評価関数レジストリと宣言的評価仕様リゾルバ。

設計原則（Model Exchange & Security）:

1. 宣言的評価仕様 (``evaluator_spec``) — JSON 互換パラメータのみで記述でき、保存・復元可能。
2. 登録済み評価関数 (``evaluator_id`` + JSON ``evaluator_params``) — ``BLACKBOX_EVALUATOR_REGISTRY``
   へ明示登録された関数のみ解決可能。未登録 ID や安全でないパラメータは拒否する。
3. 実行時任意 Callable (``evaluator``) — インメモリ実行のみ許可。JSON / ``QdPipelineModel`` への
   保存は明示的に拒否する（pickle / eval / exec による任意コード復元を一切行わない）。
4. 非シリアライズ宣言 (``serializable=False``) — ``evaluator_provenance`` に保存可否を明記する。
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

EvaluatorFn = Callable[[Sequence[int]], float]

BLACKBOX_EVALUATOR_REGISTRY: Dict[str, Callable[[Dict[str, Any], int], EvaluatorFn]] = (
    {}
)

_FORBIDDEN_EVAL_KEYS = frozenset(
    {
        "__code__",
        "__globals__",
        "__reduce__",
        "__reduce_ex__",
        "__class__",
        "pickle",
        "dill",
        "cloudpickle",
        "marshal",
        "eval",
        "exec",
        "code",
        "python_code",
        "lambda",
    }
)


def assert_json_safe_value(value: Any, *, path: str = "root") -> None:
    """値が純粋な JSON 互換プリミティブ／配列／辞書であり危険な要素を含まないことを検証する。"""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, np.integer):
        return
    if isinstance(value, np.floating):
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            assert_json_safe_value(item, path=f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(
                    f"JSON object keys must be strings at {path}, got {type(k).__name__}"
                )
            if k.lower() in _FORBIDDEN_EVAL_KEYS:
                raise ValueError(f"Forbidden unsafe key {k!r} at {path}")
            assert_json_safe_value(v, path=f"{path}.{k}")
        return
    if callable(value):
        raise ValueError(
            f"Callable object at {path} cannot be serialized safely as JSON; "
            "use a registered evaluator_id or declarative evaluator_spec instead."
        )
    raise ValueError(
        f"Unsupported non-JSON-serializable value of type {type(value).__name__} at {path}"
    )


def register_blackbox_evaluator(
    evaluator_id: str,
    factory: Callable[[Dict[str, Any], int], EvaluatorFn],
    *,
    overwrite: bool = False,
) -> Callable[[Dict[str, Any], int], EvaluatorFn]:
    """登録済みブラックボックス評価関数ファクトリを登録する。"""
    eid = str(evaluator_id).strip()
    if not eid:
        raise ValueError("evaluator_id must be non-empty")
    if eid in BLACKBOX_EVALUATOR_REGISTRY and not overwrite:
        return BLACKBOX_EVALUATOR_REGISTRY[eid]
    BLACKBOX_EVALUATOR_REGISTRY[eid] = factory
    return factory


def has_blackbox_evaluator(evaluator_id: str) -> bool:
    return str(evaluator_id) in BLACKBOX_EVALUATOR_REGISTRY


def get_blackbox_evaluator(
    evaluator_id: str,
) -> Callable[[Dict[str, Any], int], EvaluatorFn]:
    eid = str(evaluator_id)
    if eid not in BLACKBOX_EVALUATOR_REGISTRY:
        raise ValueError(
            f"Unregistered black-box evaluator_id {eid!r}. "
            f"Registered evaluators: {sorted(BLACKBOX_EVALUATOR_REGISTRY)}"
        )
    return BLACKBOX_EVALUATOR_REGISTRY[eid]


def list_blackbox_evaluators() -> List[str]:
    return sorted(BLACKBOX_EVALUATOR_REGISTRY)


# ---------------------------------------------------------------------------
# 宣言的評価仕様ファクトリ（純粋 JSON パラメータのみ）
# ---------------------------------------------------------------------------
def _build_ridge_cv_mse_evaluator(params: Dict[str, Any], num_vars: int) -> EvaluatorFn:
    X_mat = np.asarray(params["features"], dtype=float)
    y_vec = np.asarray(params["targets"], dtype=float)
    if X_mat.ndim != 2 or X_mat.shape[0] < 4 or X_mat.shape[1] != num_vars:
        raise ValueError(
            f"features must have shape (n_samples>=4, {num_vars}), got {X_mat.shape}"
        )
    if y_vec.ndim != 1 or y_vec.shape[0] != X_mat.shape[0]:
        raise ValueError("targets length must match features rows")
    sparsity_penalty = float(params.get("sparsity_penalty", 0.05))
    train_ratio = float(params.get("train_ratio", 0.7))
    l2_alpha = float(params.get("l2_alpha", 1e-3))
    empty_penalty = float(params.get("empty_penalty", 10.0))

    n_samples = X_mat.shape[0]
    split = max(2, min(n_samples - 1, int(round(train_ratio * n_samples))))
    X_tr, X_va = X_mat[:split], X_mat[split:]
    y_tr, y_va = y_vec[:split], y_vec[split:]
    y_var = float(np.var(y_va)) + 1e-8

    def _eval(bits: Sequence[int]) -> float:
        idx = [i for i, b in enumerate(bits) if int(b) == 1]
        if not idx:
            return empty_penalty
        A = X_tr[:, idx]
        gram = A.T @ A + l2_alpha * np.eye(len(idx))
        coef = np.linalg.solve(gram, A.T @ y_tr)
        pred = X_va[:, idx] @ coef
        mse = float(np.mean((y_va - pred) ** 2)) / y_var
        return mse + sparsity_penalty * (len(idx) / float(num_vars))

    return _eval


def _build_correlation_redundancy_evaluator(
    params: Dict[str, Any], num_vars: int
) -> EvaluatorFn:
    """特徴量-ターゲット相関最大化（最小化符号へ変換）+ 特徴量間冗長性・スパース性ペナルティ。"""
    if "relevance" in params and "redundancy" in params:
        rel = np.asarray(params["relevance"], dtype=float)
        red = np.asarray(params["redundancy"], dtype=float)
    else:
        X_mat = np.asarray(params["features"], dtype=float)
        y_vec = np.asarray(params["targets"], dtype=float)
        if X_mat.ndim != 2 or X_mat.shape[1] != num_vars or X_mat.shape[0] < 3:
            raise ValueError(f"features must have shape (n_samples>=3, {num_vars})")
        y_c = y_vec - np.mean(y_vec)
        y_norm = float(np.linalg.norm(y_c)) + 1e-12
        X_c = X_mat - np.mean(X_mat, axis=0, keepdims=True)
        X_norms = np.linalg.norm(X_c, axis=0) + 1e-12
        rel = np.abs((X_c.T @ y_c) / (X_norms * y_norm))
        corr_mat = np.abs((X_c.T @ X_c) / np.outer(X_norms, X_norms))
        np.fill_diagonal(corr_mat, 0.0)
        red = corr_mat

    if rel.shape != (num_vars,) or red.shape != (num_vars, num_vars):
        raise ValueError("relevance/redundancy shapes do not match num_variables")

    redundancy_weight = float(params.get("redundancy_weight", 0.25))
    sparsity_penalty = float(params.get("sparsity_penalty", 0.05))
    empty_penalty = float(params.get("empty_penalty", 5.0))

    def _eval(bits: Sequence[int]) -> float:
        x = np.asarray([int(b) for b in bits], dtype=float)
        k_sel = float(np.sum(x))
        if k_sel <= 0:
            return empty_penalty
        score = float(np.dot(rel, x))
        pair_red = 0.5 * float(x @ red @ x)
        return (
            -score
            + redundancy_weight * pair_red
            + sparsity_penalty * (k_sel / float(num_vars))
        )

    return _eval


def _build_quadratic_binary_evaluator(
    params: Dict[str, Any], num_vars: int
) -> EvaluatorFn:
    linear = np.asarray(params.get("linear", [0.0] * num_vars), dtype=float)
    if linear.shape != (num_vars,):
        raise ValueError(f"linear must have length {num_vars}, got {linear.shape}")
    constant = float(params.get("constant", 0.0))

    raw_quad = params.get("quadratic")
    if raw_quad is None:
        Q_mat = np.zeros((num_vars, num_vars), dtype=float)
    elif isinstance(raw_quad, dict):
        Q_mat = np.zeros((num_vars, num_vars), dtype=float)
        for key, coeff in raw_quad.items():
            parts = [int(p.strip()) for p in str(key).split(",")]
            if len(parts) != 2:
                raise ValueError(f"Invalid quadratic key {key!r}; expected 'i,j'")
            i, j = parts
            Q_mat[i, j] += float(coeff)
    else:
        Q_mat = np.asarray(raw_quad, dtype=float)
        if Q_mat.shape != (num_vars, num_vars):
            raise ValueError(
                f"quadratic matrix must have shape ({num_vars}, {num_vars})"
            )

    def _eval(bits: Sequence[int]) -> float:
        x = np.asarray([int(b) for b in bits], dtype=float)
        return constant + float(linear @ x) + float(x @ Q_mat @ x)

    return _eval


def _build_polynomial_binary_evaluator(
    params: Dict[str, Any], num_vars: int
) -> EvaluatorFn:
    constant = float(params.get("constant", 0.0))
    raw_terms = params.get("terms", [])
    if not isinstance(raw_terms, list):
        raise ValueError(
            "polynomial_binary 'terms' must be a list of {'indices': [...], 'coeff': float}"
        )
    parsed_terms: List[Tuple[Tuple[int, ...], float]] = []
    for t in raw_terms:
        if not isinstance(t, dict) or "indices" not in t or "coeff" not in t:
            raise ValueError("Each term must be {'indices': [...], 'coeff': float}")
        idxs = tuple(int(i) for i in t["indices"])
        for i in idxs:
            if i < 0 or i >= num_vars:
                raise ValueError(f"Variable index {i} out of range [0, {num_vars})")
        parsed_terms.append((idxs, float(t["coeff"])))

    def _eval(bits: Sequence[int]) -> float:
        total = constant
        for idxs, coeff in parsed_terms:
            prod = 1
            for i in idxs:
                prod *= int(bits[i])
            total += coeff * float(prod)
        return float(total)

    return _eval


def _build_target_coupling_evaluator(
    params: Dict[str, Any], num_vars: int
) -> EvaluatorFn:
    target = np.asarray(
        params.get("target", [1 if i % 2 == 0 else 0 for i in range(num_vars)]),
        dtype=float,
    )
    if target.shape != (num_vars,):
        raise ValueError(f"target must have length {num_vars}")
    weights = np.asarray(params.get("weights", [1.0] * num_vars), dtype=float)
    if weights.shape != (num_vars,):
        raise ValueError(f"weights must have length {num_vars}")
    couplings = params.get("couplings", [])
    threshold_penalty = float(params.get("threshold_penalty", 0.0))
    min_active = int(params.get("min_active", 0))

    def _eval(bits: Sequence[int]) -> float:
        x = np.asarray([int(b) for b in bits], dtype=float)
        val = float(np.sum(weights * ((x - target) ** 2)))
        for item in couplings:
            i, j, w = int(item[0]), int(item[1]), float(item[2])
            val += w * float(x[i] * x[j])
        if threshold_penalty > 0.0 and int(np.sum(x)) < min_active:
            diff = float(min_active - int(np.sum(x)))
            val += threshold_penalty * (diff * diff)
        return val

    return _eval


def _build_constrained_engineering_design_evaluator(
    params: Dict[str, Any], num_vars: int
) -> EvaluatorFn:
    """設計変数のコスト最小化＋非線形性能ボーナス／過負荷ペナルティ評価関数。"""
    costs = np.asarray(params.get("costs", [1.0] * num_vars), dtype=float)
    if costs.shape != (num_vars,):
        raise ValueError(f"costs must have length {num_vars}")
    gains = np.asarray(params.get("gains", [2.0] * num_vars), dtype=float)
    if gains.shape != (num_vars,):
        raise ValueError(f"gains must have length {num_vars}")
    synergies = params.get("synergies", [])  # [[i, j, bonus], ...]
    target_gain = float(params.get("target_gain", 3.0))
    shortfall_penalty = float(params.get("shortfall_penalty", 15.0))

    def _eval(bits: Sequence[int]) -> float:
        x = np.asarray([int(b) for b in bits], dtype=float)
        cost = float(costs @ x)
        total_gain = float(gains @ x)
        for syn in synergies:
            i, j, bonus = int(syn[0]), int(syn[1]), float(syn[2])
            total_gain += float(bonus) * float(x[i] * x[j])
        shortfall = max(0.0, target_gain - total_gain)
        return cost + shortfall_penalty * (shortfall**2) - 0.1 * total_gain

    return _eval


DECLARATIVE_SPEC_FACTORIES: Dict[str, Callable[[Dict[str, Any], int], EvaluatorFn]] = {
    "ridge_cv_mse": _build_ridge_cv_mse_evaluator,
    "correlation_redundancy": _build_correlation_redundancy_evaluator,
    "quadratic_binary": _build_quadratic_binary_evaluator,
    "polynomial_binary": _build_polynomial_binary_evaluator,
    "target_coupling": _build_target_coupling_evaluator,
    "engineering_design": _build_constrained_engineering_design_evaluator,
}

# 組み込み登録済み ID（Model Exchange で安全に ID 解決可能）
register_blackbox_evaluator("qudas.fs.ridge_mse", _build_ridge_cv_mse_evaluator)
register_blackbox_evaluator(
    "qudas.fs.correlation_redundancy", _build_correlation_redundancy_evaluator
)
register_blackbox_evaluator("qudas.design.quadratic", _build_quadratic_binary_evaluator)
register_blackbox_evaluator(
    "qudas.design.polynomial", _build_polynomial_binary_evaluator
)
register_blackbox_evaluator(
    "qudas.design.target_coupling", _build_target_coupling_evaluator
)
register_blackbox_evaluator(
    "qudas.design.engineering", _build_constrained_engineering_design_evaluator
)


def resolve_blackbox_evaluator(
    app_input: Dict[str, Any],
    num_vars: int,
    *,
    default_mode: Optional[str] = None,
) -> Tuple[EvaluatorFn, Dict[str, Any]]:
    """``app_input`` から安全なブラックボックス評価関数と来歴メタデータを解決する。

    4 つの区分を厳密に扱う:
    - ``declarative_spec`` (``evaluator_spec``): JSON 保存可
    - ``registered_id`` (``evaluator_id`` + JSON ``evaluator_params``): JSON 保存可
    - ``runtime_callable`` (``evaluator`` callable): インメモリ専用、JSON 保存不可
    - ``non_serializable``: 保存不可を明示
    """
    has_callable = "evaluator" in app_input and app_input["evaluator"] is not None
    has_id = "evaluator_id" in app_input and app_input["evaluator_id"] is not None
    has_spec = "evaluator_spec" in app_input and app_input["evaluator_spec"] is not None

    specified = sum(bool(flag) for flag in (has_callable, has_id, has_spec))
    if specified > 1:
        raise ValueError(
            "Specify at most one of 'evaluator', 'evaluator_id', or 'evaluator_spec'"
        )

    if has_callable:
        fn = app_input["evaluator"]
        if not callable(fn):
            raise TypeError(
                "'evaluator' must be a Python callable; string code / pickle payloads are forbidden."
            )
        prov = {
            "mode": "runtime_callable",
            "serializable": False,
            "evaluator_id": None,
            "spec_kind": None,
            "persistence_policy": "runtime_only_not_serializable",
            "warning": (
                "Runtime Python callable is executed in-memory only and refused during "
                "JSON pipeline serialization (no pickle/eval/exec)."
            ),
        }
        return fn, prov

    if has_id:
        eid = str(app_input["evaluator_id"]).strip()
        factory = get_blackbox_evaluator(eid)
        params = dict(app_input.get("evaluator_params") or {})
        assert_json_safe_value(params, path="evaluator_params")
        # features/targets を外側の app_input から補完できるようマージ（安全値チェック済み）
        merged_params = dict(params)
        if "features" in app_input and "features" not in merged_params:
            assert_json_safe_value(app_input["features"], path="features")
            merged_params["features"] = app_input["features"]
        if "targets" in app_input and "targets" not in merged_params:
            assert_json_safe_value(app_input["targets"], path="targets")
            merged_params["targets"] = app_input["targets"]
        if "sparsity_penalty" in app_input and "sparsity_penalty" not in merged_params:
            merged_params["sparsity_penalty"] = float(app_input["sparsity_penalty"])
        fn = factory(merged_params, num_vars)
        prov = {
            "mode": "registered_id",
            "serializable": True,
            "evaluator_id": eid,
            "spec_kind": None,
            "persistence_policy": "registered_id_with_json_params",
        }
        return fn, prov

    if has_spec:
        spec = dict(app_input["evaluator_spec"])
        assert_json_safe_value(spec, path="evaluator_spec")
        kind = str(spec.get("kind", "")).strip()
        if kind not in DECLARATIVE_SPEC_FACTORIES:
            raise ValueError(
                f"Unsupported declarative evaluator_spec kind {kind!r}. "
                f"Supported: {sorted(DECLARATIVE_SPEC_FACTORIES)}"
            )
        spec_params = dict(spec.get("params") or spec)
        if "features" in app_input and "features" not in spec_params:
            assert_json_safe_value(app_input["features"], path="features")
            spec_params["features"] = app_input["features"]
        if "targets" in app_input and "targets" not in spec_params:
            assert_json_safe_value(app_input["targets"], path="targets")
            spec_params["targets"] = app_input["targets"]
        if "sparsity_penalty" in app_input and "sparsity_penalty" not in spec_params:
            spec_params["sparsity_penalty"] = float(app_input["sparsity_penalty"])
        fn = DECLARATIVE_SPEC_FACTORIES[kind](spec_params, num_vars)
        prov = {
            "mode": "declarative_spec",
            "serializable": True,
            "evaluator_id": None,
            "spec_kind": kind,
            "persistence_policy": "declarative_json_spec",
        }
        return fn, prov

    if (
        default_mode == "feature_selection"
        and "features" in app_input
        and "targets" in app_input
    ):
        assert_json_safe_value(app_input["features"], path="features")
        assert_json_safe_value(app_input["targets"], path="targets")
        params = {
            "features": app_input["features"],
            "targets": app_input["targets"],
            "sparsity_penalty": float(app_input.get("sparsity_penalty", 0.05)),
        }
        fn = _build_ridge_cv_mse_evaluator(params, num_vars)
        prov = {
            "mode": "declarative_spec",
            "serializable": True,
            "evaluator_id": None,
            "spec_kind": "ridge_cv_mse",
            "persistence_policy": "declarative_json_spec",
        }
        return fn, prov

    raise ValueError(
        "Missing evaluator definition: provide one of 'evaluator_spec' (declarative JSON), "
        "'evaluator_id' (registered evaluator), or runtime 'evaluator' (callable)."
    )


def assert_pipeline_serializable_input(app_input: Dict[str, Any]) -> None:
    """Pipeline JSON 保存前に安全でない評価関数（任意 callable・未登録 ID 等）を拒否する。"""
    if app_input.get("evaluator") is not None:
        raise ValueError(
            "Cannot serialize an arbitrary Python callable ('evaluator') into a JSON Pipeline. "
            "Use a declarative 'evaluator_spec' or registered 'evaluator_id' instead."
        )
    if app_input.get("evaluator_id") is not None:
        eid = str(app_input["evaluator_id"]).strip()
        if not has_blackbox_evaluator(eid):
            raise ValueError(
                f"Cannot serialize unregistered evaluator_id {eid!r} into a Pipeline."
            )
    if app_input.get("evaluator_params") is not None:
        assert_json_safe_value(app_input["evaluator_params"], path="evaluator_params")
    if app_input.get("evaluator_spec") is not None:
        spec = app_input["evaluator_spec"]
        assert_json_safe_value(spec, path="evaluator_spec")
        kind = str((spec or {}).get("kind", "")).strip()
        if kind not in DECLARATIVE_SPEC_FACTORIES:
            raise ValueError(
                f"Cannot serialize unsupported evaluator_spec kind {kind!r}."
            )
    # JSON dump sanity check
    sanitized = {k: v for k, v in app_input.items() if k != "evaluator"}
    assert_json_safe_value(sanitized, path="app_input")
    json.dumps(sanitized, allow_nan=False)


__all__ = [
    "BLACKBOX_EVALUATOR_REGISTRY",
    "DECLARATIVE_SPEC_FACTORIES",
    "assert_json_safe_value",
    "assert_pipeline_serializable_input",
    "get_blackbox_evaluator",
    "has_blackbox_evaluator",
    "list_blackbox_evaluators",
    "register_blackbox_evaluator",
    "resolve_blackbox_evaluator",
]
