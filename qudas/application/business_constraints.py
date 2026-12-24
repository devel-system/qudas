"""業務制約 DSL → BooleanOracleSpec / CNF へのコンパイル。

探索変数と SAT 補助変数を区別する。
Cardinality は既定では **探索変数のみの二項係数エンコーディング** で CNF 化する。
``cardinality_synthesis="reversible_counter"`` のときは組合せ展開せず、
構造化制約として保持し可逆 Binary Counter で合成する。
いずれの方式でも Grover の探索空間次元は業務変数数 n のまま（補助探索量子ビットなし）。
節数が二項係数上限を超える場合は明示拒否する（暗黙フォールバックなし）。
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .boolean_oracle_spec import BooleanOracleSpec
from .fmqa_evaluators import assert_json_safe_value
from .reversible_cardinality import (
    CARDINALITY_SYNTHESIS_BINOMIAL,
    CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
    StructuredCardinalityConstraint,
    dedupe_preserve_order,
    normalize_cardinality_synthesis,
    normalize_comparator_strategy,
)

# 業務向けエイリアス → 内部 kind
CONSTRAINT_TYPE_ALIASES: Dict[str, str] = {
    "required": "fix",
    "must": "fix",
    "fix": "fix",
    "forbid": "forbid",
    "forbidden": "forbid",
    "prohibited": "forbid",
    "implies": "implies",
    "implication": "implies",
    "dependency": "implies",
    "mutually_exclusive": "at_most_one",
    "mutex": "at_most_one",
    "exclusive": "at_most_one",
    "at_most_one": "at_most_one",
    "amo": "at_most_one",
    "exactly_one": "exactly_one",
    "eo": "exactly_one",
    "at_most_k": "at_most_k",
    "at_least_k": "at_least_k",
    "exactly_k": "exactly_k",
    "cardinality_at_most": "at_most_k",
    "cardinality_at_least": "at_least_k",
    "cardinality_exactly": "exactly_k",
}

SUPPORTED_BUSINESS_CONSTRAINT_KINDS = (
    "fix",
    "forbid",
    "implies",
    "at_most_one",
    "exactly_one",
    "at_most_k",
    "at_least_k",
    "exactly_k",
)

# 二項係数エンコーディングの節数上限（探索変数のみ、aux なし）
MAX_BINOMIAL_CLAUSES = 4096


def _ncr(n: int, r: int) -> int:
    if r < 0 or r > n:
        return 0
    return math.comb(n, r)


def normalize_constraint(raw: Dict[str, Any]) -> Dict[str, Any]:
    """利用者向け type/item 表記を内部 kind/variable 表記へ正規化する。"""
    if not isinstance(raw, dict):
        raise TypeError("constraint must be a dict")
    assert_json_safe_value(raw, path="business_constraint")
    cons = dict(raw)
    type_key = cons.get("type", cons.get("kind", cons.get("constraint")))
    if type_key is None:
        raise ValueError("constraint requires 'type' or 'kind'")
    alias = str(type_key).strip().lower()
    kind = CONSTRAINT_TYPE_ALIASES.get(alias)
    if kind is None:
        raise ValueError(
            f"Unknown constraint type {type_key!r}. "
            f"Supported: {sorted(set(CONSTRAINT_TYPE_ALIASES))}"
        )
    out: Dict[str, Any] = {"kind": kind}

    if kind in ("fix", "forbid"):
        item = cons.get("item", cons.get("variable", cons.get("var")))
        if item is None:
            raise ValueError(f"{kind} constraint requires 'item' or 'variable'")
        out["variable"] = str(item)
        if "value" in cons and kind == "fix":
            # 固定 Boolean 値: value=False は forbid と同等
            if cons["value"] in (False, 0, "false", "False"):
                out["kind"] = "forbid"
            elif cons["value"] not in (True, 1, "true", "True"):
                raise ValueError(f"fix.value must be boolean, got {cons['value']!r}")
    elif kind == "implies":
        a = cons.get("if", cons.get("antecedent", cons.get("from")))
        b = cons.get("then", cons.get("consequent", cons.get("to")))
        if a is None or b is None:
            raise ValueError("implies requires 'if'/'then' (or antecedent/consequent)")
        out["if"] = str(a)
        out["then"] = str(b)
    elif kind in ("at_most_one", "exactly_one", "at_most_k", "at_least_k", "exactly_k"):
        items = cons.get("items", cons.get("variables", cons.get("vars")))
        if not isinstance(items, (list, tuple)) or not items:
            raise ValueError(f"{kind} requires non-empty 'items' or 'variables'")
        # 同一制約内の重複変数は 1 回だけ計数（意図しない二重計数を防止）
        out["variables"] = [str(v) for v in dedupe_preserve_order(items)]
        if len(out["variables"]) != len(items):
            out["deduplicated"] = True
        if kind in ("at_most_k", "at_least_k", "exactly_k"):
            if "k" not in cons:
                raise ValueError(f"{kind} requires integer 'k'")
            k = cons["k"]
            if isinstance(k, bool) or not isinstance(k, int) or k < 0:
                raise ValueError(f"k must be a non-negative int, got {k!r}")
            out["k"] = int(k)
    else:  # pragma: no cover
        raise ValueError(f"Unhandled kind {kind!r}")

    # 任意メタ
    if "name" in cons:
        out["name"] = str(cons["name"])
    return out


def _name_to_dimacs(name: str, name_to_idx: Dict[str, int]) -> int:
    if name not in name_to_idx:
        raise ValueError(f"Unknown variable/item {name!r}")
    return name_to_idx[name] + 1


def encode_at_most_k_binomial(lits: Sequence[int], k: int) -> List[List[int]]:
    """AtMost-k: すべての (k+1)-部分集合を禁止（補助変数なし）。"""
    lits = list(lits)
    n = len(lits)
    if k < 0:
        raise ValueError("k must be >= 0")
    if k >= n:
        return []
    if k == 0:
        return [[-lit] for lit in lits]
    n_clauses = _ncr(n, k + 1)
    if n_clauses > MAX_BINOMIAL_CLAUSES:
        raise ValueError(
            f"at_most_k binomial encoding would create {n_clauses} clauses "
            f"(limit {MAX_BINOMIAL_CLAUSES}). Reduce items or k, or split constraints."
        )
    return [[-lit for lit in combo] for combo in combinations(lits, k + 1)]


def encode_at_least_k_binomial(lits: Sequence[int], k: int) -> List[List[int]]:
    """AtLeast-k ≡ AtMost-(n-k) on negated literals."""
    lits = list(lits)
    n = len(lits)
    if k <= 0:
        return []
    if k > n:
        # 充足不可能: 空節
        return [[]]
    return encode_at_most_k_binomial([-lit for lit in lits], n - k)


def encode_exactly_k_binomial(lits: Sequence[int], k: int) -> List[List[int]]:
    return encode_at_most_k_binomial(lits, k) + encode_at_least_k_binomial(lits, k)


_CARDINALITY_KINDS = (
    "at_most_one",
    "exactly_one",
    "at_most_k",
    "at_least_k",
    "exactly_k",
)


def expand_business_constraints_to_cnf(
    constraints: Sequence[Dict[str, Any]],
    *,
    variable_names: Sequence[str],
    cardinality_synthesis: str = CARDINALITY_SYNTHESIS_BINOMIAL,
) -> Tuple[List[List[int]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """業務制約を DIMACS CNF（探索変数のみ）へ展開する。

    ``cardinality_synthesis="reversible_counter"`` のとき Cardinality 系は CNF 化せず、
    構造化制約リストとして返す。

    Returns
    -------
    clauses, normalized_constraints, structured_cardinality
    """
    card_mode = normalize_cardinality_synthesis(cardinality_synthesis)
    name_to_idx = {str(n): i for i, n in enumerate(variable_names)}
    extra: List[List[int]] = []
    normalized: List[Dict[str, Any]] = []
    structured: List[Dict[str, Any]] = []
    for ci, raw in enumerate(constraints or []):
        try:
            cons = normalize_constraint(raw)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"constraints[{ci}]: {exc}") from exc
        normalized.append(cons)
        kind = cons["kind"]
        if kind == "fix":
            extra.append([_name_to_dimacs(cons["variable"], name_to_idx)])
        elif kind == "forbid":
            extra.append([-_name_to_dimacs(cons["variable"], name_to_idx)])
        elif kind == "implies":
            la = _name_to_dimacs(cons["if"], name_to_idx)
            lb = _name_to_dimacs(cons["then"], name_to_idx)
            extra.append([-la, lb])
        elif kind in _CARDINALITY_KINDS:
            vars_names = list(cons["variables"])
            if card_mode == CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER:
                if kind == "at_most_one":
                    skind, sk = "at_most_k", 1
                elif kind == "exactly_one":
                    skind, sk = "exactly_k", 1
                else:
                    skind, sk = kind, int(cons["k"])
                qubit_indices = [name_to_idx[v] for v in vars_names]
                structured.append(
                    StructuredCardinalityConstraint(
                        kind=skind,
                        qubit_indices=tuple(qubit_indices),
                        k=sk,
                        variable_names=tuple(vars_names),
                    ).to_dict()
                )
            else:
                lits = [_name_to_dimacs(v, name_to_idx) for v in vars_names]
                if kind in ("at_most_one", "exactly_one"):
                    extra.extend(encode_at_most_k_binomial(lits, 1))
                    if kind == "exactly_one":
                        extra.extend(encode_at_least_k_binomial(lits, 1))
                elif kind == "at_most_k":
                    extra.extend(encode_at_most_k_binomial(lits, int(cons["k"])))
                elif kind == "at_least_k":
                    extra.extend(encode_at_least_k_binomial(lits, int(cons["k"])))
                elif kind == "exactly_k":
                    extra.extend(encode_exactly_k_binomial(lits, int(cons["k"])))
        else:  # pragma: no cover
            raise ValueError(f"Unhandled kind {kind!r}")

    # 空節は矛盾
    for cl in extra:
        if not cl:
            # 明示的 UNSAT マーカーとして [1, -1] 相当を使わず空節を1つ残すと
            # 既存 parser が拒否するため、矛盾単位節ペアにする
            if variable_names:
                lit = 1
                return [[lit], [-lit]], normalized, structured
    cleaned = [cl for cl in extra if cl]
    return cleaned, normalized, structured


def compile_business_problem(
    *,
    items: Optional[Sequence[str]] = None,
    variable_names: Optional[Sequence[str]] = None,
    constraints: Sequence[Dict[str, Any]],
    clauses: Optional[Sequence[Sequence[int]]] = None,
    name: str = "business_constraint_problem",
    metadata: Optional[Dict[str, Any]] = None,
    cardinality_synthesis: str = CARDINALITY_SYNTHESIS_BINOMIAL,
    comparator_strategy: Optional[str] = None,
) -> BooleanOracleSpec:
    """業務制約（+ 任意の追加 CNF）から ``BooleanOracleSpec`` を構築する。"""
    names = [str(x) for x in (items if items is not None else variable_names or [])]
    if not names:
        raise ValueError("Provide non-empty 'items' or 'variable_names'")
    if len(set(names)) != len(names):
        raise ValueError("items/variable_names must be unique")

    card_mode = normalize_cardinality_synthesis(cardinality_synthesis)
    cmp_strategy = normalize_comparator_strategy(comparator_strategy)
    cnf_extra, normalized, structured = expand_business_constraints_to_cnf(
        constraints,
        variable_names=names,
        cardinality_synthesis=card_mode,
    )
    base_clauses = [list(c) for c in (clauses or [])]
    merged = base_clauses + cnf_extra
    if not merged:
        # 制約なし = 恒真（空 CNF）。from_cnf は非空 clauses を要求するため tautology を渡す
        merged = [[1, -1]]

    encoding: Dict[str, Any] = {
        "cardinality": (
            "reversible_binary_counter"
            if card_mode == CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER
            else "binomial_search_vars_only"
        ),
        "cardinality_synthesis": card_mode,
        "comparator_strategy": cmp_strategy,
        "auxiliary_search_qubits": 0,
        "max_binomial_clauses": MAX_BINOMIAL_CLAUSES,
        "structured_cardinality_count": len(structured),
        "note": (
            "Cardinality work ancilla (if any) are clean and uncomputed; "
            "Grover search dimension equals the number of business items."
        ),
    }
    compilation_options: Dict[str, Any] = {
        "cardinality_synthesis": card_mode,
        "comparator_strategy": cmp_strategy,
    }
    if structured:
        compilation_options["structured_cardinality"] = structured

    spec = BooleanOracleSpec.from_cnf(
        variable_names=names,
        clauses=merged,
        constraints=None,
        compilation_options=compilation_options,
        metadata={
            **dict(metadata or {}),
            "source": "business_constraints",
            "name": name,
            "normalized_constraints": normalized,
            "structured_cardinality": structured,
            "encoding": encoding,
            "comparator_strategy": cmp_strategy,
        },
    )
    return spec


def business_input_to_app_input(data: Dict[str, Any]) -> Dict[str, Any]:
    """Application 向け dict（items/constraints）を BooleanFeasibilitySearch 入力へ変換。"""
    if not isinstance(data, dict):
        raise TypeError("business input must be a dict")
    items = data.get("items", data.get("variable_names"))
    constraints = data.get("constraints", data.get("business_constraints") or [])
    if items is None:
        raise ValueError("business input requires 'items' or 'variable_names'")
    card_synth = data.get("cardinality_synthesis")
    if card_synth is None:
        card_synth = CARDINALITY_SYNTHESIS_BINOMIAL
    cmp_strategy = data.get("comparator_strategy")
    spec = compile_business_problem(
        items=items,
        constraints=constraints,
        clauses=data.get("clauses"),
        name=str(data.get("name", "business_constraint_problem")),
        metadata=data.get("metadata"),
        cardinality_synthesis=card_synth,
        comparator_strategy=cmp_strategy,
    )
    payload = {
        "num_variables": spec.num_variables,
        "variable_names": list(spec.variable_names),
        "boolean_oracle_spec": spec.to_dict(),
        "oracle_synthesis": str(data.get("oracle_synthesis", "reversible_cnf")),
        "cardinality_synthesis": normalize_cardinality_synthesis(card_synth),
        "comparator_strategy": normalize_comparator_strategy(cmp_strategy),
        "name": str(data.get("name", "business_constraint_search")),
    }
    if data.get("synthesis_strategy") is not None:
        payload["synthesis_strategy"] = data["synthesis_strategy"]
    if data.get("resource_budget") is not None:
        payload["resource_budget"] = dict(data["resource_budget"])
    if data.get("marked_count") is not None:
        payload["marked_count"] = int(data["marked_count"])
    if data.get("classical_baseline"):
        payload["classical_baseline"] = data["classical_baseline"]
    return payload


def evaluate_cardinality_on_bits(
    bits: Sequence[int],
    variables: Sequence[str],
    variable_names: Sequence[str],
    *,
    at_most: Optional[int] = None,
    at_least: Optional[int] = None,
) -> bool:
    """探索ビット上で cardinality を直接評価（補助変数なし）。"""
    name_to_idx = {str(n): i for i, n in enumerate(variable_names)}
    selected = 0
    for v in variables:
        selected += int(bits[name_to_idx[str(v)]])
    if at_most is not None and selected > int(at_most):
        return False
    if at_least is not None and selected < int(at_least):
        return False
    return True


__all__ = [
    "CONSTRAINT_TYPE_ALIASES",
    "SUPPORTED_BUSINESS_CONSTRAINT_KINDS",
    "MAX_BINOMIAL_CLAUSES",
    "normalize_constraint",
    "encode_at_most_k_binomial",
    "encode_at_least_k_binomial",
    "encode_exactly_k_binomial",
    "expand_business_constraints_to_cnf",
    "compile_business_problem",
    "business_input_to_app_input",
    "evaluate_cardinality_on_bits",
    "CARDINALITY_SYNTHESIS_BINOMIAL",
    "CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER",
]
