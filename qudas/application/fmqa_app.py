"""FMQA を再利用する Application Adapter 群および高レベルクラス群:

- ``FeatureSelectionAdapter`` / ``FeatureSelection`` (``fmqa.feature_selection``)
- ``BinaryDesignOptimizationAdapter`` / ``BinaryDesignOptimization`` (``fmqa.design_optimization``)

設計原則:
- 共通の ``BlackBoxBinaryProblem`` / ``FMQA`` / ``ApplicationAdapter`` / ``QdPipelineModel`` を再利用し、
  独立したランタイムや FMQA の重複実装を作らない。
- 評価関数の 4 区分（宣言的仕様・登録済み ID・実行時任意 Callable・非シリアライズ）を厳格に管理し、
  任意 Python コードの危険な JSON 保存・復元（pickle / eval / exec）を行わない。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from qudas.algorithms.base import QdAlgorithm
from qudas.algorithms.fmqa import FMQA
from qudas.problem.blackbox import BlackBoxBinaryProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    COMMON_EVALUATION_REQUIRED,
    ApplicationAdapter,
    ApplicationValidationError,
    build_common_evaluation,
    register_application_adapter,
)
from .fmqa_evaluators import (
    EvaluatorFn,
    assert_json_safe_value,
    assert_pipeline_serializable_input,
    has_blackbox_evaluator,
    resolve_blackbox_evaluator,
)


# ---------------------------------------------------------------------------
# 共通制約バリデーション／ペナルティ計算／古典ベースライン比較
# ---------------------------------------------------------------------------
def _resolve_var_index(ref: Any, var_names: Sequence[str]) -> int:
    if isinstance(ref, int) and not isinstance(ref, bool):
        if 0 <= ref < len(var_names):
            return int(ref)
        raise ValueError(f"Variable index {ref} out of range [0, {len(var_names)})")
    sref = str(ref)
    if sref in var_names:
        return list(var_names).index(sref)
    raise ValueError(f"Unknown variable reference {ref!r} (valid={list(var_names)})")


def _validate_constraints_spec(
    constraints: Optional[Dict[str, Any]],
    var_names: Sequence[str],
    *,
    is_feature_selection: bool = False,
) -> List[str]:
    if constraints is None:
        return []
    if not isinstance(constraints, dict):
        return ["constraints must be a dictionary or None"]

    errors: List[str] = []
    d = len(var_names)

    def _get_int(key: str) -> Optional[int]:
        if key not in constraints or constraints[key] is None:
            return None
        val = constraints[key]
        if isinstance(val, bool) or not isinstance(val, int):
            errors.append(f"constraints.{key} must be an integer")
            return None
        if val < 0 or val > d:
            errors.append(f"constraints.{key}={val} out of range [0, {d}]")
            return None
        return int(val)

    min_k = _get_int("min_features" if is_feature_selection else "min_active")
    if min_k is None and "min_active" in constraints:
        min_k = _get_int("min_active")
    max_k = _get_int("max_features" if is_feature_selection else "max_active")
    if max_k is None and "max_active" in constraints:
        max_k = _get_int("max_active")
    exact_k = _get_int("exact_features" if is_feature_selection else "exact_active")
    if exact_k is None and "exact_active" in constraints:
        exact_k = _get_int("exact_active")

    if min_k is not None and max_k is not None and min_k > max_k:
        errors.append(f"min_active ({min_k}) > max_active ({max_k})")
    if exact_k is not None and (
        min_k is not None and exact_k < min_k or max_k is not None and exact_k > max_k
    ):
        errors.append("exact_active conflicts with min_active/max_active")

    for key in (
        "required_features",
        "required_variables",
        "excluded_features",
        "excluded_variables",
    ):
        if key in constraints and constraints[key] is not None:
            items = constraints[key]
            if not isinstance(items, (list, tuple)):
                errors.append(f"constraints.{key} must be a list")
                continue
            for item in items:
                try:
                    _resolve_var_index(item, var_names)
                except ValueError as exc:
                    errors.append(f"constraints.{key}: {exc}")

    if "fixed_variables" in constraints and constraints["fixed_variables"] is not None:
        fv = constraints["fixed_variables"]
        if not isinstance(fv, dict):
            errors.append(
                "constraints.fixed_variables must be a dict mapping variable -> 0/1"
            )
        else:
            for k, v in fv.items():
                try:
                    _resolve_var_index(k, var_names)
                except ValueError as exc:
                    errors.append(f"constraints.fixed_variables: {exc}")
                if isinstance(v, bool) or v not in (0, 1):
                    errors.append(
                        f"constraints.fixed_variables[{k!r}] must be 0 or 1, got {v!r}"
                    )

    for pair_key in ("mutually_exclusive_pairs", "implication_pairs"):
        if pair_key in constraints and constraints[pair_key] is not None:
            pairs = constraints[pair_key]
            if not isinstance(pairs, (list, tuple)):
                errors.append(
                    f"constraints.{pair_key} must be a list of 2-element pairs"
                )
            else:
                for p in pairs:
                    if not isinstance(p, (list, tuple)) or len(p) != 2:
                        errors.append(
                            f"constraints.{pair_key} entry {p!r} must have length 2"
                        )
                        continue
                    for ref in p:
                        try:
                            _resolve_var_index(ref, var_names)
                        except ValueError as exc:
                            errors.append(f"constraints.{pair_key}: {exc}")

    if (
        "linear_constraints" in constraints
        and constraints["linear_constraints"] is not None
    ):
        lcs = constraints["linear_constraints"]
        if not isinstance(lcs, (list, tuple)):
            errors.append("constraints.linear_constraints must be a list")
        else:
            for idx, lc in enumerate(lcs):
                if not isinstance(lc, dict):
                    errors.append(
                        f"constraints.linear_constraints[{idx}] must be a dict"
                    )
                    continue
                sense = lc.get("sense", "<=")
                if sense not in ("<=", ">=", "=="):
                    errors.append(
                        f"linear_constraints[{idx}].sense must be '<=', '>=', or '=='"
                    )
                rhs = lc.get("rhs")
                if (
                    isinstance(rhs, bool)
                    or not isinstance(rhs, (int, float))
                    or not math.isfinite(float(rhs))
                ):
                    errors.append(
                        f"linear_constraints[{idx}].rhs must be finite number"
                    )
                weights = lc.get("weights", {})
                if not isinstance(weights, dict):
                    errors.append(f"linear_constraints[{idx}].weights must be dict")
                else:
                    for k, w in weights.items():
                        try:
                            _resolve_var_index(k, var_names)
                        except ValueError as exc:
                            errors.append(f"linear_constraints[{idx}].weights: {exc}")
                        if (
                            isinstance(w, bool)
                            or not isinstance(w, (int, float))
                            or not math.isfinite(float(w))
                        ):
                            errors.append(
                                f"linear_constraints[{idx}].weights[{k!r}] must be finite number"
                            )

    return errors


def evaluate_constraints(
    bits: Sequence[int],
    constraints: Optional[Dict[str, Any]],
    var_names: Sequence[str],
    *,
    penalty_weight: float = 50.0,
) -> Dict[str, Any]:
    """制約充足を詳細評価し、違反量およびペナルティを返す。"""
    if not constraints:
        return {
            "satisfied": True,
            "violation_magnitude": 0.0,
            "penalty": 0.0,
            "checks": [],
        }

    x = [int(b) for b in bits]
    active_count = sum(x)
    checks: List[Dict[str, Any]] = []
    violation = 0.0

    min_k = constraints.get("min_features", constraints.get("min_active"))
    max_k = constraints.get("max_features", constraints.get("max_active"))
    exact_k = constraints.get("exact_features", constraints.get("exact_active"))

    if exact_k is not None:
        diff = abs(active_count - int(exact_k))
        ok = diff == 0
        violation += float(diff)
        checks.append(
            {
                "type": "exact_active",
                "target": int(exact_k),
                "actual": active_count,
                "satisfied": ok,
            }
        )
    if min_k is not None:
        short = max(0, int(min_k) - active_count)
        ok = short == 0
        violation += float(short)
        checks.append(
            {
                "type": "min_active",
                "bound": int(min_k),
                "actual": active_count,
                "satisfied": ok,
            }
        )
    if max_k is not None:
        over = max(0, active_count - int(max_k))
        ok = over == 0
        violation += float(over)
        checks.append(
            {
                "type": "max_active",
                "bound": int(max_k),
                "actual": active_count,
                "satisfied": ok,
            }
        )

    for key in ("required_features", "required_variables"):
        for ref in constraints.get(key) or []:
            idx = _resolve_var_index(ref, var_names)
            ok = x[idx] == 1
            if not ok:
                violation += 1.0
            checks.append(
                {
                    "type": "required",
                    "variable": var_names[idx],
                    "actual": x[idx],
                    "satisfied": ok,
                }
            )

    for key in ("excluded_features", "excluded_variables"):
        for ref in constraints.get(key) or []:
            idx = _resolve_var_index(ref, var_names)
            ok = x[idx] == 0
            if not ok:
                violation += 1.0
            checks.append(
                {
                    "type": "excluded",
                    "variable": var_names[idx],
                    "actual": x[idx],
                    "satisfied": ok,
                }
            )

    for ref, target_val in (constraints.get("fixed_variables") or {}).items():
        idx = _resolve_var_index(ref, var_names)
        ok = x[idx] == int(target_val)
        if not ok:
            violation += 1.0
        checks.append(
            {
                "type": "fixed",
                "variable": var_names[idx],
                "expected": int(target_val),
                "actual": x[idx],
                "satisfied": ok,
            }
        )

    for a_ref, b_ref in constraints.get("mutually_exclusive_pairs") or []:
        ia = _resolve_var_index(a_ref, var_names)
        ib = _resolve_var_index(b_ref, var_names)
        ok = not (x[ia] == 1 and x[ib] == 1)
        if not ok:
            violation += 1.0
        checks.append(
            {
                "type": "mutually_exclusive",
                "pair": [var_names[ia], var_names[ib]],
                "satisfied": ok,
            }
        )

    for a_ref, b_ref in constraints.get("implication_pairs") or []:
        ia = _resolve_var_index(a_ref, var_names)
        ib = _resolve_var_index(b_ref, var_names)
        ok = not (x[ia] == 1 and x[ib] == 0)
        if not ok:
            violation += 1.0
        checks.append(
            {
                "type": "implication",
                "pair": [var_names[ia], var_names[ib]],
                "satisfied": ok,
            }
        )

    for idx_lc, lc in enumerate(constraints.get("linear_constraints") or []):
        lhs = 0.0
        for ref, w in (lc.get("weights") or {}).items():
            lhs += float(w) * float(x[_resolve_var_index(ref, var_names)])
        rhs = float(lc["rhs"])
        sense = str(lc.get("sense", "<="))
        if sense == "<=":
            viol = max(0.0, lhs - rhs)
        elif sense == ">=":
            viol = max(0.0, rhs - lhs)
        else:
            viol = abs(lhs - rhs)
        ok = viol <= 1e-9
        violation += viol
        checks.append(
            {
                "type": "linear",
                "index": idx_lc,
                "lhs": lhs,
                "sense": sense,
                "rhs": rhs,
                "satisfied": ok,
            }
        )

    satisfied = all(c["satisfied"] for c in checks)
    penalty = float(penalty_weight) * violation if not satisfied else 0.0
    return {
        "satisfied": satisfied,
        "violation_magnitude": float(violation),
        "penalty": float(penalty),
        "checks": checks,
    }


def _run_classical_blackbox_baseline(
    raw_eval: EvaluatorFn,
    constraints: Optional[Dict[str, Any]],
    var_names: Sequence[str],
    *,
    sense: str,
    penalty_weight: float,
    budget: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    """古典参照手法（小規模時は全列挙厳密探索、中規模以上は決定的ランダム探索）を実行する。"""
    d = len(var_names)
    best_x: Optional[List[int]] = None
    best_obj: Optional[float] = None
    best_raw: Optional[float] = None
    best_feasible = False

    def _is_better(cand_obj: float, cand_feas: bool) -> bool:
        if best_obj is None:
            return True
        if cand_feas != best_feasible:
            return cand_feas  # 実行可能解を優先
        return (cand_obj < best_obj) if sense == "minimize" else (cand_obj > best_obj)

    if d <= 12:
        method = "exact_brute_force"
        evals = 1 << d
        for mask in range(evals):
            bits = [(mask >> i) & 1 for i in range(d)]
            c_rep = evaluate_constraints(
                bits, constraints, var_names, penalty_weight=penalty_weight
            )
            raw_v = float(raw_eval(bits))
            if _is_better(raw_v, bool(c_rep["satisfied"])):
                best_obj = raw_v
                best_raw = raw_v
                best_x = bits
                best_feasible = bool(c_rep["satisfied"])
    else:
        method = "classical_random_search"
        rng = np.random.default_rng(seed)
        evals = max(int(budget), 32)
        for _ in range(evals):
            bits = [int(v) for v in rng.integers(0, 2, size=d)]
            c_rep = evaluate_constraints(
                bits, constraints, var_names, penalty_weight=penalty_weight
            )
            raw_v = float(raw_eval(bits))
            pen_v = (
                raw_v + c_rep["penalty"]
                if sense == "minimize"
                else raw_v - c_rep["penalty"]
            )
            if _is_better(pen_v, bool(c_rep["satisfied"])):
                best_obj = raw_v if c_rep["satisfied"] else pen_v
                best_raw = raw_v
                best_x = bits
                best_feasible = bool(c_rep["satisfied"])

    return {
        "method": method,
        "num_evaluations": evals,
        "best_binary": best_x,
        "best_objective": best_obj,
        "raw_objective": best_raw,
        "feasible": best_feasible,
        "global_optimality_guaranteed_by_classical": method == "exact_brute_force",
        "global_optimality_guaranteed_by_fmqa": False,
    }


def _build_fmqa_resource_summary(result: QdExperimentResult) -> Dict[str, Any]:
    extra = dict(result.resources.extra or {})
    return {
        "num_variables": result.resources.num_variables,
        "num_blackbox_evaluations": extra.get("num_blackbox_evaluations"),
        "num_iterations": extra.get("num_iterations"),
        "num_reads": result.resources.num_reads,
        "sampler": extra.get("sampler"),
        "latent_dim": extra.get("latent_dim"),
        "total_s": result.timing.total_s,
    }


# ---------------------------------------------------------------------------
# Application 1: Feature Selection (fmqa.feature_selection)
# ---------------------------------------------------------------------------
@register_application_adapter("fmqa.feature_selection")
class FeatureSelectionAdapter(ApplicationAdapter):
    """FMQA を再利用する特徴量選択 Application Adapter (``fmqa.feature_selection``)。"""

    adapter_id: str = "fmqa.feature_selection"
    problem_id: str = "blackbox_binary"
    schema_version: str = "1.0.0"
    category: str = "feature_selection"
    problem_data_kind: str = "blackbox_binary_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "validate",
        "evaluate_binary",
        "num_variables",
    )
    default_algorithm: str = "fmqa.hybrid"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "minProperties": 1,
            "anyOf": [
                {"required": ["features"]},
                {"required": ["num_features"]},
                {"required": ["feature_names"]},
            ],
            "properties": {
                "features": {"type": "array"},
                "targets": {"type": "array"},
                "num_features": {"type": "integer", "minimum": 2},
                "feature_names": {"type": "array", "items": {"type": "string"}},
                "sparsity_penalty": {"type": "number"},
                "sense": {"type": "string", "enum": ["minimize", "maximize"]},
                "constraints": {"type": "object"},
                "constraint_penalty": {"type": "number"},
                "evaluator_spec": {"type": "object"},
                "evaluator_id": {"type": "string"},
                "evaluator_params": {"type": "object"},
                "run_classical_baseline": {"type": "boolean"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "adapter_id",
                "selected_features",
                "selected_indices",
                "best_assignment",
                "best_binary",
                "objective_value",
                "raw_objective",
                "constraints_satisfied",
                "constraint_report",
                "evaluation_history",
                "surrogate_diagnostics",
                "evaluator_provenance",
                "resource_summary",
                "evaluation",
            ],
            "properties": {
                "adapter_id": {"type": "string"},
                "selected_features": {"type": "array", "items": {"type": "string"}},
                "selected_indices": {"type": "array", "items": {"type": "integer"}},
                "best_assignment": {"type": "object"},
                "best_binary": {"type": "array", "items": {"type": "integer"}},
                "objective_value": {"type": "number"},
                "raw_objective": {"type": "number"},
                "constraint_penalty": {"type": "number"},
                "constraints_satisfied": {"type": "boolean"},
                "constraint_report": {"type": "object"},
                "evaluation_history": {"type": "array"},
                "num_evaluations": {"type": "integer"},
                "stop_reason": {"type": "string"},
                "surrogate_diagnostics": {"type": "object"},
                "classical_baseline_comparison": {"type": ["object", "null"]},
                "evaluator_provenance": {"type": "object"},
                "resource_summary": {"type": "object"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    def _infer_num_and_names(self, app_input: Dict[str, Any]) -> Tuple[int, List[str]]:
        if "features" in app_input and app_input["features"] is not None:
            X = np.asarray(app_input["features"], dtype=float)
            if X.ndim != 2 or X.shape[1] < 2:
                raise ValueError(
                    f"features must be 2D with >= 2 columns, got shape {X.shape}"
                )
            d = int(X.shape[1])
        elif "num_features" in app_input and app_input["num_features"] is not None:
            d = int(app_input["num_features"])
        elif "feature_names" in app_input and app_input["feature_names"] is not None:
            d = len(app_input["feature_names"])
        else:
            raise ValueError(
                "Provide 'features' (2D matrix) or 'num_features'/'feature_names'"
            )

        raw_names = app_input.get("feature_names")
        names = (
            [str(n) for n in raw_names]
            if raw_names is not None
            else [f"feat_{i}" for i in range(d)]
        )
        return d, names

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        try:
            d, names = self._infer_num_and_names(app_input)
        except Exception as exc:  # noqa: BLE001
            return [str(exc)]

        if d < 2:
            errors.append(f"num_features must be >= 2, got {d}")
        if len(names) != d:
            errors.append(f"feature_names length ({len(names)}) != num_features ({d})")
        if len(set(names)) != len(names):
            errors.append("feature_names must be unique")

        sense = str(app_input.get("sense", "minimize")).lower()
        if sense not in ("minimize", "maximize"):
            errors.append(f"sense must be 'minimize' or 'maximize', got {sense!r}")

        pen = app_input.get("constraint_penalty", 20.0)
        if (
            isinstance(pen, bool)
            or not isinstance(pen, (int, float))
            or float(pen) < 0.0
        ):
            errors.append("constraint_penalty must be a number >= 0")

        errors.extend(
            _validate_constraints_spec(
                app_input.get("constraints"),
                names,
                is_feature_selection=True,
            )
        )

        # 評価関数（4区分の安全な解決チェック）
        try:
            resolve_blackbox_evaluator(app_input, d, default_mode="feature_selection")
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> BlackBoxBinaryProblem:  # type: ignore[override]
        d, names = self._infer_num_and_names(app_input)
        sense = str(app_input.get("sense", "minimize")).lower()
        constraints = app_input.get("constraints")
        penalty_weight = float(app_input.get("constraint_penalty", 20.0))
        raw_eval, eval_prov = resolve_blackbox_evaluator(
            app_input, d, default_mode="feature_selection"
        )

        def _constrained_eval(bits: Sequence[int]) -> float:
            base = float(raw_eval(bits))
            rep = evaluate_constraints(
                bits, constraints, names, penalty_weight=penalty_weight
            )
            if rep["satisfied"] or rep["penalty"] == 0.0:
                return base
            return (
                base + rep["penalty"] if sense == "minimize" else base - rep["penalty"]
            )

        meta: Dict[str, Any] = {
            "application_id": self.adapter_id,
            "constraints": dict(constraints) if constraints else None,
            "constraint_penalty": penalty_weight,
            "evaluator_provenance": dict(eval_prov),
            "run_classical_baseline": bool(
                app_input.get("run_classical_baseline", True)
            ),
        }
        if eval_prov.get("serializable"):
            assert_json_safe_value(meta, path="problem.metadata")

        prob = BlackBoxBinaryProblem(
            num_variables=d,
            evaluator=_constrained_eval,
            sense=sense,
            variable_names=names,
            name=str(app_input.get("name", "feature_selection")),
            domain="feature_selection",
            metadata=meta,
        )
        # Keep raw evaluator on private attribute (not in JSON metadata)
        prob._raw_evaluator = raw_eval  # type: ignore[attr-defined]
        return prob

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: BlackBoxBinaryProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        raw = result.raw or {}
        best_binary = [int(b) for b in sol["best_binary"]]
        names = list(problem.variable_names)
        constraints = problem.metadata.get("constraints")
        penalty_weight = float(problem.metadata.get("constraint_penalty", 20.0))
        eval_prov = dict(problem.metadata.get("evaluator_provenance") or {})
        raw_eval: EvaluatorFn = getattr(problem, "_raw_evaluator", problem.evaluator)

        c_report = evaluate_constraints(
            best_binary, constraints, names, penalty_weight=penalty_weight
        )
        raw_obj = float(raw_eval(best_binary))
        pen_obj = float(sol["best_objective"])

        baseline: Optional[Dict[str, Any]] = None
        if bool(problem.metadata.get("run_classical_baseline", True)):
            baseline = _run_classical_blackbox_baseline(
                raw_eval,
                constraints,
                names,
                sense=problem.sense,
                penalty_weight=penalty_weight,
                budget=int(sol.get("num_evaluations", 32)),
                seed=result.random_seed,
            )

        selected_indices = [idx for idx, b in enumerate(best_binary) if b == 1]
        selected_features = [names[idx] for idx in selected_indices]
        surrogate = dict(raw.get("surrogate_summary") or {})
        surrogate["qubo_offset_preserved"] = bool(
            (result.provenance or {})
            .get("verification_results", {})
            .get("qubo_offset_preserved", True)
        )

        return {
            "adapter_id": self.adapter_id,
            "selected_features": selected_features,
            "selected_indices": selected_indices,
            "best_assignment": {name: b for name, b in zip(names, best_binary)},
            "best_binary": best_binary,
            "objective_value": pen_obj,
            "raw_objective": raw_obj,
            "constraint_penalty": float(c_report["penalty"]),
            "constraints_satisfied": bool(c_report["satisfied"]),
            "constraint_report": c_report,
            "evaluation_history": list(raw.get("convergence_history") or []),
            "num_evaluations": int(
                sol.get("num_evaluations", len(raw.get("convergence_history") or []))
            ),
            "stop_reason": str(sol.get("stop_reason", "")),
            "surrogate_diagnostics": surrogate,
            "classical_baseline_comparison": baseline,
            "evaluator_provenance": eval_prov,
            "resource_summary": _build_fmqa_resource_summary(result),
            "evaluation": build_common_evaluation(result),
        }


class FeatureSelection:
    """実問題の特徴量選択から開始し、内部で ``FMQA`` と共通 3 階層 Pipeline を再利用するクラス。

    Examples
    --------
    >>> import numpy as np
    >>> from qudas.applications import FeatureSelection
    >>> X = np.random.RandomState(0).randn(20, 4)
    >>> y = X[:, 0] - 0.5 * X[:, 1]
    >>> out = FeatureSelection(
    ...     features=X,
    ...     targets=y,
    ...     constraints={"max_features": 2},
    ...     run_classical_baseline=False,
    ... ).solve(sampler="random_search", max_iterations=3, seed=0)
    >>> out["selected_features"], out["selected_indices"]
    (['feat_0', 'feat_1'], [0, 1])
    """

    def __init__(
        self,
        features: Optional[Sequence[Sequence[float]]] = None,
        targets: Optional[Sequence[float]] = None,
        *,
        num_features: Optional[int] = None,
        feature_names: Optional[Sequence[str]] = None,
        sparsity_penalty: float = 0.05,
        constraints: Optional[Dict[str, Any]] = None,
        constraint_penalty: float = 20.0,
        sense: str = "minimize",
        evaluator: Optional[EvaluatorFn] = None,
        evaluator_id: Optional[str] = None,
        evaluator_params: Optional[Dict[str, Any]] = None,
        evaluator_spec: Optional[Dict[str, Any]] = None,
        run_classical_baseline: bool = True,
        name: str = "feature_selection",
    ) -> None:
        self.adapter = FeatureSelectionAdapter()
        payload: Dict[str, Any] = {
            "name": str(name),
            "sense": str(sense),
            "sparsity_penalty": float(sparsity_penalty),
            "constraint_penalty": float(constraint_penalty),
            "run_classical_baseline": bool(run_classical_baseline),
        }
        if features is not None:
            payload["features"] = np.asarray(features, dtype=float).tolist()
        if targets is not None:
            payload["targets"] = np.asarray(targets, dtype=float).tolist()
        if num_features is not None:
            payload["num_features"] = int(num_features)
        if feature_names is not None:
            payload["feature_names"] = [str(f) for f in feature_names]
        if constraints is not None:
            payload["constraints"] = dict(constraints)
        if evaluator is not None:
            payload["evaluator"] = evaluator
        if evaluator_id is not None:
            payload["evaluator_id"] = str(evaluator_id)
        if evaluator_params is not None:
            payload["evaluator_params"] = dict(evaluator_params)
        if evaluator_spec is not None:
            payload["evaluator_spec"] = dict(evaluator_spec)

        self.app_input = payload
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> BlackBoxBinaryProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        try:
            assert_pipeline_serializable_input(self.app_input)
        except Exception as exc:  # noqa: BLE001
            raise ApplicationValidationError(str(exc), violations=[str(exc)]) from exc

        eff_alg = (
            algorithm
            if algorithm is not None
            else FMQA(**algorithm_params) if algorithm_params else "fmqa.hybrid"
        )
        pm = self.adapter.build_pipeline_model(eff_alg)
        req_eids: List[str] = []
        if self.app_input.get("evaluator_id") is not None:
            req_eids.append(str(self.app_input["evaluator_id"]))
        pm.execution_requirements["required_evaluator_ids"] = req_eids
        pm.execution_requirements["evaluator_serializable"] = True
        return pm

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """FMQA で特徴量選択を実行する。

        ``algorithm is None`` のとき ``**params`` は ``FMQA(**params)`` に渡る
        （例: ``sampler`` / ``max_iterations`` / ``seed``）。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``selected_features`` / ``selected_indices``
            - ``best_assignment`` / ``best_binary``
            - ``objective_value`` / ``constraints_satisfied``
            - ``evaluation_history`` / ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> import numpy as np
        >>> from qudas.applications import FeatureSelection
        >>> X = np.random.RandomState(1).randn(12, 3)
        >>> y = X[:, 0] + 0.1 * X[:, 1]
        >>> out = FeatureSelection(
        ...     features=X, targets=y, run_classical_baseline=False
        ... ).solve(sampler="random_search", max_iterations=2, seed=1)
        >>> out["selected_features"], out["selected_indices"]
        (['feat_0'], [0])
        """
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = FMQA(**params) if params else FMQA()
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)


# ---------------------------------------------------------------------------
# Application 2: Binary Design Optimization (fmqa.design_optimization)
# ---------------------------------------------------------------------------
@register_application_adapter("fmqa.design_optimization")
class BinaryDesignOptimizationAdapter(ApplicationAdapter):
    """FMQA を再利用するバイナリ設計最適化 Application Adapter (``fmqa.design_optimization``)。"""

    adapter_id: str = "fmqa.design_optimization"
    problem_id: str = "blackbox_binary"
    schema_version: str = "1.0.0"
    category: str = "design_optimization"
    problem_data_kind: str = "blackbox_binary_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "validate",
        "evaluate_binary",
        "num_variables",
    )
    default_algorithm: str = "fmqa.hybrid"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "minProperties": 2,
            "anyOf": [
                {"required": ["variables"]},
                {"required": ["num_variables"]},
            ],
            "properties": {
                "variables": {"type": "array", "items": {"type": "string"}},
                "num_variables": {"type": "integer", "minimum": 2},
                "sense": {"type": "string", "enum": ["minimize", "maximize"]},
                "constraints": {"type": "object"},
                "constraint_penalty": {"type": "number"},
                "evaluator_spec": {"type": "object"},
                "evaluator_id": {"type": "string"},
                "evaluator_params": {"type": "object"},
                "run_classical_baseline": {"type": "boolean"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "adapter_id",
                "best_design",
                "active_variables",
                "best_binary",
                "objective_value",
                "raw_objective",
                "constraints_satisfied",
                "constraint_report",
                "evaluation_history",
                "surrogate_diagnostics",
                "evaluator_provenance",
                "resource_summary",
                "evaluation",
            ],
            "properties": {
                "adapter_id": {"type": "string"},
                "best_design": {"type": "object"},
                "active_variables": {"type": "array", "items": {"type": "string"}},
                "best_binary": {"type": "array", "items": {"type": "integer"}},
                "objective_value": {"type": "number"},
                "raw_objective": {"type": "number"},
                "constraint_penalty": {"type": "number"},
                "constraints_satisfied": {"type": "boolean"},
                "constraint_report": {"type": "object"},
                "evaluation_history": {"type": "array"},
                "num_evaluations": {"type": "integer"},
                "stop_reason": {"type": "string"},
                "surrogate_diagnostics": {"type": "object"},
                "classical_baseline_comparison": {"type": ["object", "null"]},
                "evaluator_provenance": {"type": "object"},
                "resource_summary": {"type": "object"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    def _infer_vars(self, app_input: Dict[str, Any]) -> Tuple[int, List[str]]:
        if "variables" in app_input and app_input["variables"] is not None:
            names = [str(v) for v in app_input["variables"]]
            return len(names), names
        if "num_variables" in app_input and app_input["num_variables"] is not None:
            d = int(app_input["num_variables"])
            return d, [f"x_{i}" for i in range(d)]
        raise ValueError(
            "Provide 'variables' (list of variable names) or 'num_variables' (>= 2)"
        )

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        try:
            d, names = self._infer_vars(app_input)
        except Exception as exc:  # noqa: BLE001
            return [str(exc)]

        if d < 2:
            errors.append(f"num_variables must be >= 2, got {d}")
        if len(set(names)) != len(names):
            errors.append("variables must be unique")

        sense = str(app_input.get("sense", "minimize")).lower()
        if sense not in ("minimize", "maximize"):
            errors.append(f"sense must be 'minimize' or 'maximize', got {sense!r}")

        pen = app_input.get("constraint_penalty", 50.0)
        if (
            isinstance(pen, bool)
            or not isinstance(pen, (int, float))
            or float(pen) < 0.0
        ):
            errors.append("constraint_penalty must be a number >= 0")

        errors.extend(
            _validate_constraints_spec(
                app_input.get("constraints"),
                names,
                is_feature_selection=False,
            )
        )

        try:
            resolve_blackbox_evaluator(app_input, d, default_mode=None)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> BlackBoxBinaryProblem:  # type: ignore[override]
        d, names = self._infer_vars(app_input)
        sense = str(app_input.get("sense", "minimize")).lower()
        constraints = app_input.get("constraints")
        penalty_weight = float(app_input.get("constraint_penalty", 50.0))
        raw_eval, eval_prov = resolve_blackbox_evaluator(
            app_input, d, default_mode=None
        )

        def _constrained_eval(bits: Sequence[int]) -> float:
            base = float(raw_eval(bits))
            rep = evaluate_constraints(
                bits, constraints, names, penalty_weight=penalty_weight
            )
            if rep["satisfied"] or rep["penalty"] == 0.0:
                return base
            return (
                base + rep["penalty"] if sense == "minimize" else base - rep["penalty"]
            )

        meta: Dict[str, Any] = {
            "application_id": self.adapter_id,
            "constraints": dict(constraints) if constraints else None,
            "constraint_penalty": penalty_weight,
            "evaluator_provenance": dict(eval_prov),
            "run_classical_baseline": bool(
                app_input.get("run_classical_baseline", True)
            ),
        }
        if eval_prov.get("serializable"):
            assert_json_safe_value(meta, path="problem.metadata")

        prob = BlackBoxBinaryProblem(
            num_variables=d,
            evaluator=_constrained_eval,
            sense=sense,
            variable_names=names,
            name=str(app_input.get("name", "design_optimization")),
            domain="design_optimization",
            metadata=meta,
        )
        prob._raw_evaluator = raw_eval  # type: ignore[attr-defined]
        return prob

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: BlackBoxBinaryProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        raw = result.raw or {}
        best_binary = [int(b) for b in sol["best_binary"]]
        names = list(problem.variable_names)
        constraints = problem.metadata.get("constraints")
        penalty_weight = float(problem.metadata.get("constraint_penalty", 50.0))
        eval_prov = dict(problem.metadata.get("evaluator_provenance") or {})
        raw_eval: EvaluatorFn = getattr(problem, "_raw_evaluator", problem.evaluator)

        c_report = evaluate_constraints(
            best_binary, constraints, names, penalty_weight=penalty_weight
        )
        raw_obj = float(raw_eval(best_binary))
        pen_obj = float(sol["best_objective"])

        baseline: Optional[Dict[str, Any]] = None
        if bool(problem.metadata.get("run_classical_baseline", True)):
            baseline = _run_classical_blackbox_baseline(
                raw_eval,
                constraints,
                names,
                sense=problem.sense,
                penalty_weight=penalty_weight,
                budget=int(sol.get("num_evaluations", 32)),
                seed=result.random_seed,
            )

        best_design = {name: b for name, b in zip(names, best_binary)}
        active_vars = [name for name, b in zip(names, best_binary) if b == 1]
        surrogate = dict(raw.get("surrogate_summary") or {})
        surrogate["qubo_offset_preserved"] = bool(
            (result.provenance or {})
            .get("verification_results", {})
            .get("qubo_offset_preserved", True)
        )

        return {
            "adapter_id": self.adapter_id,
            "best_design": best_design,
            "active_variables": active_vars,
            "best_binary": best_binary,
            "objective_value": pen_obj,
            "raw_objective": raw_obj,
            "constraint_penalty": float(c_report["penalty"]),
            "constraints_satisfied": bool(c_report["satisfied"]),
            "constraint_report": c_report,
            "evaluation_history": list(raw.get("convergence_history") or []),
            "num_evaluations": int(
                sol.get("num_evaluations", len(raw.get("convergence_history") or []))
            ),
            "stop_reason": str(sol.get("stop_reason", "")),
            "surrogate_diagnostics": surrogate,
            "classical_baseline_comparison": baseline,
            "evaluator_provenance": eval_prov,
            "resource_summary": _build_fmqa_resource_summary(result),
            "evaluation": build_common_evaluation(result),
        }


class BinaryDesignOptimization:
    """二値設計変数最適化を ``FMQA`` と共通 3 階層 Pipeline 上で実行する高レベルクラス。

    Examples
    --------
    >>> from qudas.applications import BinaryDesignOptimization
    >>> out = BinaryDesignOptimization(
    ...     variables=["m0", "m1", "m2"],
    ...     evaluator_spec={
    ...         "kind": "quadratic_binary",
    ...         "params": {"linear": [-2.0, 1.0, -1.5]},
    ...     },
    ...     run_classical_baseline=False,
    ... ).solve(sampler="random_search", max_iterations=3, seed=0)
    >>> out["best_design"], out["objective_value"]
    ({'m0': 1, 'm1': 0, 'm2': 1}, -3.5)
    """

    def __init__(
        self,
        variables: Optional[Sequence[str]] = None,
        *,
        num_variables: Optional[int] = None,
        sense: str = "minimize",
        constraints: Optional[Dict[str, Any]] = None,
        constraint_penalty: float = 50.0,
        evaluator: Optional[EvaluatorFn] = None,
        evaluator_id: Optional[str] = None,
        evaluator_params: Optional[Dict[str, Any]] = None,
        evaluator_spec: Optional[Dict[str, Any]] = None,
        run_classical_baseline: bool = True,
        name: str = "design_optimization",
    ) -> None:
        self.adapter = BinaryDesignOptimizationAdapter()
        payload: Dict[str, Any] = {
            "name": str(name),
            "sense": str(sense),
            "constraint_penalty": float(constraint_penalty),
            "run_classical_baseline": bool(run_classical_baseline),
        }
        if variables is not None:
            payload["variables"] = [str(v) for v in variables]
        if num_variables is not None:
            payload["num_variables"] = int(num_variables)
        if constraints is not None:
            payload["constraints"] = dict(constraints)
        if evaluator is not None:
            payload["evaluator"] = evaluator
        if evaluator_id is not None:
            payload["evaluator_id"] = str(evaluator_id)
        if evaluator_params is not None:
            payload["evaluator_params"] = dict(evaluator_params)
        if evaluator_spec is not None:
            payload["evaluator_spec"] = dict(evaluator_spec)

        self.app_input = payload
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> BlackBoxBinaryProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        try:
            assert_pipeline_serializable_input(self.app_input)
        except Exception as exc:  # noqa: BLE001
            raise ApplicationValidationError(str(exc), violations=[str(exc)]) from exc

        eff_alg = (
            algorithm
            if algorithm is not None
            else FMQA(**algorithm_params) if algorithm_params else "fmqa.hybrid"
        )
        pm = self.adapter.build_pipeline_model(eff_alg)
        req_eids: List[str] = []
        if self.app_input.get("evaluator_id") is not None:
            req_eids.append(str(self.app_input["evaluator_id"]))
        pm.execution_requirements["required_evaluator_ids"] = req_eids
        pm.execution_requirements["evaluator_serializable"] = True
        return pm

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """FMQA で二値設計最適化を実行する。

        ``algorithm is None`` のとき ``**params`` は ``FMQA(**params)`` に渡る。
        出力の割当は ``best_design`` （``assignment`` ではない）。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``best_design`` / ``active_variables`` / ``best_binary``
            - ``objective_value`` / ``constraints_satisfied``
            - ``evaluation_history`` / ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> from qudas.applications import BinaryDesignOptimization
        >>> out = BinaryDesignOptimization(
        ...     variables=["a", "b", "c"],
        ...     evaluator_spec={
        ...         "kind": "quadratic_binary",
        ...         "params": {"linear": [-1.0, 2.0, -1.0]},
        ...     },
        ...     run_classical_baseline=False,
        ... ).solve(sampler="random_search", max_iterations=2, seed=0)
        >>> out["best_design"], out["objective_value"]
        ({'a': 1, 'b': 0, 'c': 1}, -2.0)
        """
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = FMQA(**params) if params else FMQA()
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)


__all__ = [
    "FeatureSelectionAdapter",
    "FeatureSelection",
    "BinaryDesignOptimizationAdapter",
    "BinaryDesignOptimization",
    "evaluate_constraints",
]
