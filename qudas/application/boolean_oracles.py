"""宣言的 Boolean oracle 仕様リゾルバ（Grover 探索 Application 用）。

設計原則（``fmqa_evaluators`` と同一の Model Exchange & Security 方針）:

1. 宣言的 oracle 仕様 (``oracle_spec``) — JSON 互換パラメータのみで記述でき、保存・復元可能。
2. 登録済み oracle (``oracle_id`` + JSON ``oracle_params``) — ``BOOLEAN_ORACLE_REGISTRY`` へ
   明示登録されたファクトリのみ解決可能。未登録 ID や安全でないパラメータは拒否する。
3. 実行時任意 Callable (``oracle``) — インメモリ実行のみ許可。JSON / ``QdPipelineModel`` への
   保存は明示的に拒否する（pickle / eval / exec による任意コード復元を一切行わない）。

ビット規約:
    述語は ``bits = [x_0, ..., x_{n-1}]`` を受け取り ``bool`` を返す。
    状態インデックス ``i`` と ``x_j = (i >> j) & 1`` が対応する (Qiskit little-endian)。

注意:
    ``enumerate_marked_states`` は 2^n 通りを古典的に全探索して解集合を得る。
    この古典コストを払って oracle を構築する以上、量子優位性は主張できない。
"""

from __future__ import annotations

import json
import numbers
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fmqa_evaluators import assert_json_safe_value

PredicateFn = Callable[[Sequence[int]], bool]
OracleFactory = Callable[[Dict[str, Any], int], PredicateFn]

BOOLEAN_ORACLE_REGISTRY: Dict[str, OracleFactory] = {}

_MAX_EXPR_DEPTH = 64
_RELATIONS = ("==", "!=", "<=", ">=", "<", ">")

# 合成経路が古典全列挙に依存していないことをテストで検証するための計数器
_ENUMERATION_CALL_COUNT = 0
_ENUMERATION_GUARD_DEPTH = 0
_ENUMERATION_BLOCKED_ATTEMPTS = 0


def get_enumeration_call_count() -> int:
    return int(_ENUMERATION_CALL_COUNT)


def get_enumeration_blocked_attempts() -> int:
    return int(_ENUMERATION_BLOCKED_ATTEMPTS)


def reset_enumeration_counters() -> None:
    global _ENUMERATION_CALL_COUNT, _ENUMERATION_BLOCKED_ATTEMPTS
    _ENUMERATION_CALL_COUNT = 0
    _ENUMERATION_BLOCKED_ATTEMPTS = 0


class EnumerationGuard:
    """``with EnumerationGuard():`` 中の ``enumerate_marked_states`` 呼び出しを禁止する。"""

    def __init__(self, label: str = "oracle_synthesis") -> None:
        self.label = str(label)
        self._entered = False

    def __enter__(self) -> "EnumerationGuard":
        global _ENUMERATION_GUARD_DEPTH
        _ENUMERATION_GUARD_DEPTH += 1
        self._entered = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        global _ENUMERATION_GUARD_DEPTH
        if self._entered:
            _ENUMERATION_GUARD_DEPTH = max(0, _ENUMERATION_GUARD_DEPTH - 1)
            self._entered = False
        return None


def register_boolean_oracle(
    oracle_id: str,
    factory: OracleFactory,
    *,
    overwrite: bool = False,
) -> OracleFactory:
    """登録済み Boolean oracle ファクトリを登録する。"""
    oid = str(oracle_id).strip()
    if not oid:
        raise ValueError("oracle_id must be non-empty")
    if oid in BOOLEAN_ORACLE_REGISTRY and not overwrite:
        return BOOLEAN_ORACLE_REGISTRY[oid]
    BOOLEAN_ORACLE_REGISTRY[oid] = factory
    return factory


def has_boolean_oracle(oracle_id: str) -> bool:
    return str(oracle_id) in BOOLEAN_ORACLE_REGISTRY


def get_boolean_oracle(oracle_id: str) -> OracleFactory:
    oid = str(oracle_id)
    if oid not in BOOLEAN_ORACLE_REGISTRY:
        raise ValueError(
            f"Unregistered boolean oracle_id {oid!r}. "
            f"Registered oracles: {sorted(BOOLEAN_ORACLE_REGISTRY)}"
        )
    return BOOLEAN_ORACLE_REGISTRY[oid]


def list_boolean_oracles() -> List[str]:
    return sorted(BOOLEAN_ORACLE_REGISTRY)


def _is_int(v: Any) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _compare(lhs: float, relation: str, rhs: float) -> bool:
    if relation == "==":
        return lhs == rhs
    if relation == "!=":
        return lhs != rhs
    if relation == "<=":
        return lhs <= rhs
    if relation == ">=":
        return lhs >= rhs
    if relation == "<":
        return lhs < rhs
    return lhs > rhs


# ---------------------------------------------------------------------------
# 宣言的ファクトリ（純粋 JSON パラメータのみ）
# ---------------------------------------------------------------------------
def _build_cnf_oracle(params: Dict[str, Any], num_vars: int) -> PredicateFn:
    """DIMACS 風 CNF。リテラルは 1 始まり変数番号、負号で否定 (例: ``[[1, -2], [2, 3]]``)。"""
    clauses = params.get("clauses")
    if not isinstance(clauses, list) or not clauses:
        raise ValueError(
            "cnf oracle requires non-empty 'clauses' (list of literal lists)"
        )
    parsed: List[List[Tuple[int, bool]]] = []
    for ci, clause in enumerate(clauses):
        if not isinstance(clause, list) or not clause:
            raise ValueError(f"clauses[{ci}] must be a non-empty list of literals")
        lits: List[Tuple[int, bool]] = []
        for lit in clause:
            if not _is_int(lit) or int(lit) == 0 or abs(int(lit)) > num_vars:
                raise ValueError(
                    f"clauses[{ci}] literal {lit!r} invalid: expected non-zero int with |lit| <= {num_vars}"
                )
            lits.append((abs(int(lit)) - 1, int(lit) > 0))
        parsed.append(lits)

    def _eval(bits: Sequence[int]) -> bool:
        return all(
            any((int(bits[v]) == 1) == positive for v, positive in lits)
            for lits in parsed
        )

    return _eval


def _build_truth_table_oracle(params: Dict[str, Any], num_vars: int) -> PredicateFn:
    """解を明示列挙する真理値表。``marked_states`` (状態インデックス) または ``assignments`` (ビット列リスト)。"""
    marked: set = set()
    if params.get("marked_states") is not None:
        raw = params["marked_states"]
        if not isinstance(raw, list):
            raise ValueError("'marked_states' must be a list of int state indices")
        for s in raw:
            if not _is_int(s) or int(s) < 0 or int(s) >= (1 << num_vars):
                raise ValueError(
                    f"marked_states entry {s!r} out of range [0, {(1 << num_vars) - 1}]"
                )
            marked.add(int(s))
    if params.get("assignments") is not None:
        raw_a = params["assignments"]
        if not isinstance(raw_a, list):
            raise ValueError(
                "'assignments' must be a list of bit lists [x_0, ..., x_{n-1}]"
            )
        for a in raw_a:
            if (
                not isinstance(a, list)
                or len(a) != num_vars
                or any((not _is_int(b)) or int(b) not in (0, 1) for b in a)
            ):
                raise ValueError(
                    f"assignment {a!r} must be a list of {num_vars} bits (0/1)"
                )
            marked.add(sum(int(b) << j for j, b in enumerate(a)))
    if params.get("marked_states") is None and params.get("assignments") is None:
        raise ValueError("truth_table oracle requires 'marked_states' or 'assignments'")

    def _eval(bits: Sequence[int]) -> bool:
        return sum(int(b) << j for j, b in enumerate(bits)) in marked

    return _eval


def _build_linear_threshold_oracle(
    params: Dict[str, Any], num_vars: int
) -> PredicateFn:
    """``sum_j w_j x_j  <relation>  rhs`` (``weights`` 省略時は全て 1 = cardinality)。"""
    weights = params.get("weights", [1] * num_vars)
    if (
        not isinstance(weights, list)
        or len(weights) != num_vars
        or any(not _is_num(w) for w in weights)
    ):
        raise ValueError(f"'weights' must be a list of {num_vars} numbers")
    relation = str(params.get("relation", "==")).strip()
    if relation not in _RELATIONS:
        raise ValueError(
            f"relation must be one of {list(_RELATIONS)}, got {relation!r}"
        )
    rhs = params.get("rhs", params.get("k"))
    if rhs is None or not _is_num(rhs):
        raise ValueError("linear_threshold oracle requires numeric 'rhs' (or 'k')")
    w = [float(x) for x in weights]
    rhs_f = float(rhs)

    def _eval(bits: Sequence[int]) -> bool:
        return _compare(sum(wi * int(b) for wi, b in zip(w, bits)), relation, rhs_f)

    return _eval


def _build_parity_oracle(params: Dict[str, Any], num_vars: int) -> PredicateFn:
    """指定変数集合 (``variables``、0 始まり、省略時は全変数) のビット和の偶奇が ``parity`` に等しい。"""
    parity = params.get("parity", 1)
    if not _is_int(parity) or int(parity) not in (0, 1):
        raise ValueError(f"parity must be 0 or 1, got {parity!r}")
    idxs = params.get("variables", list(range(num_vars)))
    if not isinstance(idxs, list) or not idxs:
        raise ValueError("'variables' must be a non-empty list of variable indices")
    for i in idxs:
        if not _is_int(i) or int(i) < 0 or int(i) >= num_vars:
            raise ValueError(f"variable index {i!r} out of range [0, {num_vars})")
    idx_t = [int(i) for i in idxs]

    def _eval(bits: Sequence[int]) -> bool:
        return (sum(int(bits[i]) for i in idx_t) % 2) == int(parity)

    return _eval


def _compile_expr(node: Any, num_vars: int, depth: int = 0) -> PredicateFn:
    if depth > _MAX_EXPR_DEPTH:
        raise ValueError(f"expression nesting exceeds {_MAX_EXPR_DEPTH}")
    if not isinstance(node, dict):
        raise ValueError(
            f"expression node must be an object, got {type(node).__name__}"
        )
    if "var" in node:
        v = node["var"]
        if not _is_int(v) or int(v) < 0 or int(v) >= num_vars:
            raise ValueError(f"expression var {v!r} out of range [0, {num_vars})")
        vi = int(v)
        return lambda bits: int(bits[vi]) == 1
    if "const" in node:
        c = node["const"]
        if not isinstance(c, bool):
            raise ValueError(f"expression const must be bool, got {c!r}")
        return lambda bits: c
    op = str(node.get("op", "")).lower()
    raw_args = node.get("args")
    if op not in ("not", "and", "or", "xor", "implies", "iff"):
        raise ValueError(
            f"Unsupported expression op {op!r}; supported: not/and/or/xor/implies/iff"
        )
    if not isinstance(raw_args, list) or not raw_args:
        raise ValueError(f"expression op {op!r} requires non-empty 'args'")
    args = [_compile_expr(a, num_vars, depth + 1) for a in raw_args]
    if op == "not":
        if len(args) != 1:
            raise ValueError("'not' takes exactly 1 argument")
        a0 = args[0]
        return lambda bits: not a0(bits)
    if op in ("implies", "iff"):
        if len(args) != 2:
            raise ValueError(f"{op!r} takes exactly 2 arguments")
        a0, a1 = args
        if op == "implies":
            return lambda bits: (not a0(bits)) or a1(bits)
        return lambda bits: bool(a0(bits)) == bool(a1(bits))
    if op == "and":
        return lambda bits: all(a(bits) for a in args)
    if op == "or":
        return lambda bits: any(a(bits) for a in args)
    return lambda bits: (sum(1 for a in args if a(bits)) % 2) == 1


def _build_expression_oracle(params: Dict[str, Any], num_vars: int) -> PredicateFn:
    """Boolean 式 AST (``{"op": "and", "args": [{"var": 0}, ...]}``)。eval / exec は使用しない。"""
    expr = params.get("expression", params.get("expr"))
    if expr is None:
        raise ValueError("expression oracle requires 'expression' (AST object)")
    return _compile_expr(expr, num_vars)


DECLARATIVE_ORACLE_FACTORIES: Dict[str, OracleFactory] = {
    "cnf": _build_cnf_oracle,
    "truth_table": _build_truth_table_oracle,
    "linear_threshold": _build_linear_threshold_oracle,
    "cardinality": _build_linear_threshold_oracle,
    "parity": _build_parity_oracle,
    "expression": _build_expression_oracle,
}

register_boolean_oracle("qudas.bool.cnf", _build_cnf_oracle)
register_boolean_oracle("qudas.bool.truth_table", _build_truth_table_oracle)
register_boolean_oracle("qudas.bool.linear_threshold", _build_linear_threshold_oracle)
register_boolean_oracle("qudas.bool.parity", _build_parity_oracle)
register_boolean_oracle("qudas.bool.expression", _build_expression_oracle)


def resolve_boolean_oracle(
    app_input: Dict[str, Any],
    num_vars: int,
) -> Tuple[PredicateFn, Dict[str, Any]]:
    """``app_input`` から安全な Boolean 述語と来歴メタデータを解決する。

    3 区分を厳密に扱う:
    - ``declarative_spec`` (``oracle_spec``): JSON 保存可
    - ``registered_id`` (``oracle_id`` + JSON ``oracle_params``): JSON 保存可
    - ``runtime_callable`` (``oracle`` callable): インメモリ専用、JSON 保存不可
    """
    has_callable = app_input.get("oracle") is not None
    has_id = app_input.get("oracle_id") is not None
    has_spec = app_input.get("oracle_spec") is not None
    if sum(bool(f) for f in (has_callable, has_id, has_spec)) > 1:
        raise ValueError(
            "Specify at most one of 'oracle', 'oracle_id', or 'oracle_spec'"
        )

    if has_callable:
        fn = app_input["oracle"]
        if not callable(fn):
            raise TypeError(
                "'oracle' must be a Python callable; string code / pickle payloads are forbidden."
            )
        return fn, {
            "mode": "runtime_callable",
            "serializable": False,
            "oracle_id": None,
            "spec_kind": None,
            "persistence_policy": "runtime_only_not_serializable",
            "warning": (
                "Runtime Python callable is executed in-memory only and refused during "
                "JSON pipeline serialization (no pickle/eval/exec)."
            ),
        }

    if has_id:
        oid = str(app_input["oracle_id"]).strip()
        factory = get_boolean_oracle(oid)
        params = dict(app_input.get("oracle_params") or {})
        assert_json_safe_value(params, path="oracle_params")
        return factory(params, num_vars), {
            "mode": "registered_id",
            "serializable": True,
            "oracle_id": oid,
            "spec_kind": None,
            "persistence_policy": "registered_id_with_json_params",
        }

    if has_spec:
        spec = app_input["oracle_spec"]
        if not isinstance(spec, dict):
            raise ValueError("'oracle_spec' must be an object with a 'kind' field")
        assert_json_safe_value(spec, path="oracle_spec")
        kind = str(spec.get("kind", "")).strip()
        if kind not in DECLARATIVE_ORACLE_FACTORIES:
            raise ValueError(
                f"Unsupported declarative oracle_spec kind {kind!r}. "
                f"Supported: {sorted(DECLARATIVE_ORACLE_FACTORIES)}"
            )
        spec_params = dict(
            spec.get("params") or {k: v for k, v in spec.items() if k != "kind"}
        )
        return DECLARATIVE_ORACLE_FACTORIES[kind](spec_params, num_vars), {
            "mode": "declarative_spec",
            "serializable": True,
            "oracle_id": None,
            "spec_kind": kind,
            "persistence_policy": "declarative_json_spec",
        }

    raise ValueError(
        "Missing oracle definition: provide one of 'oracle_spec' (declarative JSON), "
        "'oracle_id' (registered oracle), or runtime 'oracle' (callable)."
    )


def enumerate_marked_states(predicate: PredicateFn, num_vars: int) -> List[int]:
    """全 2^n 割当を古典的に評価し、述語が真となる状態インデックスを昇順で返す。

    構造化 Oracle 合成中 (``EnumerationGuard``) に呼ばれた場合は例外を送出する。
    """
    global _ENUMERATION_CALL_COUNT, _ENUMERATION_BLOCKED_ATTEMPTS
    if _ENUMERATION_GUARD_DEPTH > 0:
        _ENUMERATION_BLOCKED_ATTEMPTS += 1
        raise RuntimeError(
            "enumerate_marked_states is forbidden during structural oracle synthesis "
            f"(EnumerationGuard depth={_ENUMERATION_GUARD_DEPTH}). "
            "Oracle synthesis must not classically enumerate all 2^n assignments."
        )
    _ENUMERATION_CALL_COUNT += 1
    if not _is_int(num_vars) or num_vars < 1:
        raise ValueError(f"num_vars must be int >= 1, got {num_vars!r}")
    marked: List[int] = []
    for idx in range(1 << int(num_vars)):
        bits = [(idx >> j) & 1 for j in range(int(num_vars))]
        try:
            res = predicate(bits)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"oracle raised {type(exc).__name__} on assignment {bits}: {exc}"
            ) from exc
        if isinstance(res, (bool, np.bool_)) or (_is_int(res) and int(res) in (0, 1)):
            if bool(res):
                marked.append(idx)
        else:
            raise ValueError(
                f"oracle must return bool (or 0/1), got {type(res).__name__} on assignment {bits}"
            )
    return marked


def assert_boolean_oracle_serializable_input(app_input: Dict[str, Any]) -> None:
    """Pipeline JSON 保存前に安全でない oracle（任意 callable・未登録 ID 等）を拒否する。"""
    if app_input.get("oracle") is not None:
        raise ValueError(
            "Cannot serialize an arbitrary Python callable ('oracle') into a JSON Pipeline. "
            "Use a declarative 'oracle_spec' or registered 'oracle_id' instead."
        )
    if app_input.get("oracle_id") is not None:
        oid = str(app_input["oracle_id"]).strip()
        if not has_boolean_oracle(oid):
            raise ValueError(
                f"Cannot serialize unregistered oracle_id {oid!r} into a Pipeline."
            )
    if app_input.get("oracle_params") is not None:
        assert_json_safe_value(app_input["oracle_params"], path="oracle_params")
    if app_input.get("oracle_spec") is not None:
        spec = app_input["oracle_spec"]
        assert_json_safe_value(spec, path="oracle_spec")
        kind = str((spec or {}).get("kind", "")).strip()
        if kind not in DECLARATIVE_ORACLE_FACTORIES:
            raise ValueError(f"Cannot serialize unsupported oracle_spec kind {kind!r}.")
    if app_input.get("boolean_oracle_spec") is not None:
        bos = app_input["boolean_oracle_spec"]
        assert_json_safe_value(bos, path="boolean_oracle_spec")
    if app_input.get("constraints") is not None:
        assert_json_safe_value(app_input["constraints"], path="constraints")
    sanitized = {k: v for k, v in app_input.items() if k != "oracle"}
    assert_json_safe_value(sanitized, path="app_input")
    json.dumps(sanitized, allow_nan=False)


__all__ = [
    "BOOLEAN_ORACLE_REGISTRY",
    "DECLARATIVE_ORACLE_FACTORIES",
    "EnumerationGuard",
    "assert_boolean_oracle_serializable_input",
    "enumerate_marked_states",
    "get_boolean_oracle",
    "get_enumeration_blocked_attempts",
    "get_enumeration_call_count",
    "has_boolean_oracle",
    "list_boolean_oracles",
    "register_boolean_oracle",
    "reset_enumeration_counters",
    "resolve_boolean_oracle",
]
