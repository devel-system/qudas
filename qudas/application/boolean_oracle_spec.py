"""構造化 Boolean Oracle 仕様 (`BooleanOracleSpec`)。

既存の宣言的 ``oracle_spec`` (kind=cnf/truth_table/…) とは役割を分離する:

- 既存 ``oracle_spec``: Predicate を組み立て、従来は真理値表列挙で marked states を得る
- ``BooleanOracleSpec``: CNF 等の論理構造を保持し、可逆回路合成の入力になる（JSON 安全）

任意 Callable は含めない。schema_version 付きで Model Exchange 可能。
"""

from __future__ import annotations

import numbers
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .fmqa_evaluators import assert_json_safe_value

BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION = "1.0.0"
SUPPORTED_ORACLE_TYPES = ("cnf",)
SUPPORTED_SYNTHESIS_METHODS = ("reversible_cnf", "truth_table")
SUPPORTED_EXTRA_CONSTRAINTS = (
    "fix",
    "forbid",
    "at_most_one",
    "exactly_one",
    "implies",  # (a -> b) ≡ (¬a ∨ b)
    "at_most_k",
    "at_least_k",
    "exactly_k",
)


def _is_int(v: Any) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _normalize_variable_names(
    num_variables: int,
    variable_names: Optional[Sequence[str]],
) -> List[str]:
    if variable_names is None:
        return [f"x{i}" for i in range(int(num_variables))]
    names = [str(v) for v in variable_names]
    if len(names) != int(num_variables):
        raise ValueError(
            f"variable_names length ({len(names)}) must equal num_variables ({num_variables})"
        )
    if len(set(names)) != len(names):
        raise ValueError("variable_names must be unique")
    return names


def _parse_dimacs_clauses(
    clauses: Sequence[Sequence[int]],
    num_variables: int,
) -> List[List[int]]:
    """DIMACS 風リテラル (1-based, 負号で否定) を正規化し、重複リテラルを除去する。"""
    if not isinstance(clauses, (list, tuple)) or not clauses:
        raise ValueError("clauses must be a non-empty list of literal lists")
    out: List[List[int]] = []
    for ci, clause in enumerate(clauses):
        if not isinstance(clause, (list, tuple)) or not clause:
            raise ValueError(f"clauses[{ci}] must be a non-empty list of literals")
        seen: set = set()
        cleaned: List[int] = []
        tautology = False
        for lit in clause:
            if not _is_int(lit) or int(lit) == 0 or abs(int(lit)) > num_variables:
                raise ValueError(
                    f"clauses[{ci}] literal {lit!r} invalid: "
                    f"expected non-zero int with |lit| <= {num_variables}"
                )
            lit_i = int(lit)
            if -lit_i in seen:
                # (x ∨ ¬x ∨ …) は恒真 clause → 充足に影響しないので破棄
                tautology = True
                break
            if lit_i not in seen:
                seen.add(lit_i)
                cleaned.append(lit_i)
        if tautology:
            continue
        if not cleaned:
            raise ValueError(f"clauses[{ci}] became empty after tautology filtering")
        out.append(cleaned)
    return out


def _name_to_dimacs(name: str, name_to_idx: Dict[str, int]) -> int:
    if name not in name_to_idx:
        raise ValueError(f"Unknown variable name {name!r}")
    return name_to_idx[name] + 1


def expand_extra_constraints_to_cnf(
    constraints: Sequence[Dict[str, Any]],
    *,
    variable_names: Sequence[str],
) -> List[List[int]]:
    """構造的に CNF へ展開できる追加制約のみ受理する（真理値表全列挙は使わない）。

    業務向け type/item 表記および at_most_k / at_least_k / exactly_k は
    ``business_constraints`` へ委譲する（探索変数のみ・補助探索量子ビットなし）。
    """
    if not constraints:
        return []
    # 新旧表記が混在しうるため business DSL 正規化を経由
    # ここでの追加制約は後方互換のため二項係数 CNF 展開（構造化 Cardinality は
    # compile_business_problem / compilation_options 経由で扱う）。
    from .business_constraints import expand_business_constraints_to_cnf

    clauses, _normalized, _structured = expand_business_constraints_to_cnf(
        constraints, variable_names=variable_names
    )
    return clauses


class BooleanOracleSpec:
    """構造化 Boolean Oracle の宣言的仕様（JSON 安全）。"""

    def __init__(
        self,
        *,
        variable_names: Sequence[str],
        clauses: Sequence[Sequence[int]],
        variable_order: Optional[Sequence[str]] = None,
        constraints: Optional[Sequence[Dict[str, Any]]] = None,
        oracle_type: str = "cnf",
        supported_synthesis_methods: Optional[Sequence[str]] = None,
        compilation_options: Optional[Dict[str, Any]] = None,
        resource_requirements: Optional[Dict[str, Any]] = None,
        schema_version: str = BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION,
        metadata: Optional[Dict[str, Any]] = None,
        normalize_clauses: bool = True,
    ) -> None:
        self.schema_version = str(schema_version)
        self.oracle_type = str(oracle_type).strip().lower()
        if self.oracle_type not in SUPPORTED_ORACLE_TYPES:
            raise ValueError(
                f"oracle_type must be one of {SUPPORTED_ORACLE_TYPES}, got {self.oracle_type!r}"
            )
        names = [str(n) for n in variable_names]
        if not names:
            raise ValueError("variable_names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError("variable_names must be unique")
        self.variable_names: List[str] = names
        order = (
            [str(n) for n in variable_order]
            if variable_order is not None
            else list(names)
        )
        if sorted(order) != sorted(names) or len(order) != len(names):
            raise ValueError("variable_order must be a permutation of variable_names")
        self.variable_order: List[str] = order
        self.constraints: List[Dict[str, Any]] = [dict(c) for c in (constraints or [])]
        assert_json_safe_value(self.constraints, path="constraints")

        if normalize_clauses:
            if clauses:
                base_clauses = _parse_dimacs_clauses(clauses, len(names))
            else:
                base_clauses = []
            # DIMACS 番号は variable_names の 1-based。qubit 順は variable_order。
            order_pos = {n: i for i, n in enumerate(order)}

            def remap_lit(lit: int) -> int:
                var_name = names[abs(lit) - 1]
                new_idx = order_pos[var_name] + 1
                return new_idx if lit > 0 else -new_idx

            remapped = [[remap_lit(lit) for lit in cl] for cl in base_clauses]
            extra = expand_extra_constraints_to_cnf(
                self.constraints, variable_names=order
            )
            self.clauses: List[List[int]] = remapped + extra
        else:
            # from_dict: 既に variable_order 基準へ正規化済みの clauses を保持
            self.clauses = [list(cl) for cl in (clauses or [])]
        if not self.clauses:
            # 全 clause が恒真で消えた場合は恒真式として空 CNF (= always true) を許す
            self.clauses = []

        methods = (
            [str(m) for m in supported_synthesis_methods]
            if supported_synthesis_methods is not None
            else list(SUPPORTED_SYNTHESIS_METHODS)
        )
        for m in methods:
            if m not in SUPPORTED_SYNTHESIS_METHODS:
                raise ValueError(
                    f"Unsupported synthesis method {m!r}; "
                    f"allowed={list(SUPPORTED_SYNTHESIS_METHODS)}"
                )
        self.supported_synthesis_methods: List[str] = methods
        self.compilation_options: Dict[str, Any] = dict(compilation_options or {})
        assert_json_safe_value(self.compilation_options, path="compilation_options")
        self.resource_requirements: Dict[str, Any] = dict(resource_requirements or {})
        assert_json_safe_value(self.resource_requirements, path="resource_requirements")
        self.metadata: Dict[str, Any] = dict(metadata or {})
        assert_json_safe_value(self.metadata, path="metadata")

    # ---- 基本量 -----------------------------------------------------------
    @property
    def num_variables(self) -> int:
        return len(self.variable_order)

    @property
    def num_clauses(self) -> int:
        return len(self.clauses)

    @property
    def num_literals(self) -> int:
        return sum(len(c) for c in self.clauses)

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.schema_version != BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION:
            errors.append(
                f"Unsupported schema_version {self.schema_version!r}; "
                f"expected {BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION!r}"
            )
        n = self.num_variables
        for ci, clause in enumerate(self.clauses):
            if not clause:
                errors.append(f"clauses[{ci}] is empty")
            for lit in clause:
                if not _is_int(lit) or lit == 0 or abs(int(lit)) > n:
                    errors.append(f"clauses[{ci}] has invalid literal {lit!r}")
        return errors

    def assert_valid(self) -> None:
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))

    def evaluate(self, bits: Sequence[int]) -> bool:
        """単一割当てを古典評価する（合成時の全列挙には使わない）。"""
        n = self.num_variables
        if len(bits) != n:
            raise ValueError(f"bits length ({len(bits)}) != num_variables ({n})")
        if any(int(b) not in (0, 1) for b in bits):
            raise ValueError(f"bits must be 0/1, got {list(bits)}")
        for clause in self.clauses:
            if not any(
                (
                    (int(bits[abs(lit) - 1]) == 1)
                    if lit > 0
                    else (int(bits[abs(lit) - 1]) == 0)
                )
                for lit in clause
            ):
                return False
        # 構造化 Cardinality（reversible_counter）がある場合は CNF 外で評価
        from .reversible_cardinality import (
            evaluate_structured_cardinality,
            get_structured_cardinality_from_spec,
        )

        structured = get_structured_cardinality_from_spec(self)
        if structured and not evaluate_structured_cardinality(bits, structured):
            return False
        return True

    def estimate_resources(self) -> Dict[str, Any]:
        """合成前の構造的資源見積もり（列挙なし）。"""
        from .reversible_cardinality import (
            estimate_reversible_counter_resources,
            get_structured_cardinality_from_spec,
            plan_cardinality_layout,
            spec_uses_reversible_cardinality,
        )

        n = self.num_variables
        m = self.num_clauses
        if spec_uses_reversible_cardinality(self):
            structured = get_structured_cardinality_from_spec(self)
            real_m = 0
            for cl in self.clauses:
                s = set(int(x) for x in cl)
                if cl and not any(lit in s and -lit in s for lit in list(s)):
                    real_m += 1
            layout = plan_cardinality_layout(n, structured, num_cnf_clauses=real_m)
            n_card = max((len(c.qubit_indices) for c in structured), default=0)
            est = estimate_reversible_counter_resources(
                n_card, num_constraints=len(structured), num_cnf_clauses=real_m
            )
            req = {
                "num_variables": n,
                "num_clauses": real_m,
                "num_literals": self.num_literals,
                "ancilla_qubits": layout.num_ancilla,
                "logical_qubits_state": n,
                "total_qubits": layout.total_qubits,
                "objective_qubit_index": layout.objective_qubit,
                "cardinality_synthesis": "reversible_counter",
                "ancilla_kind": "clean",
                "estimated_logical_gate_count": est["estimated_logical_gate_count"],
                "counter_width": est["counter_width"],
                "auxiliary_search_qubits": 0,
                "note": (
                    "Structural estimate for reversible binary counter + CNF; "
                    "search space remains 2^n."
                ),
            }
            self.resource_requirements = dict(req)
            return dict(req)

        # clause ancilla 1 つずつ + objective 1
        ancilla = m
        total_qubits = n + ancilla + 1
        # 粗い論理ゲート数: 各 clause の極性 X・MCX・復元 X + AND 段 + uncompute
        logical_mcx = m + (1 if m > 0 else 0)  # clause 評価 + 充足 AND
        polarity_x = 2 * self.num_literals  # 適用と復元
        req = {
            "num_variables": n,
            "num_clauses": m,
            "num_literals": self.num_literals,
            "ancilla_qubits": ancilla,
            "logical_qubits_state": n,
            "total_qubits": total_qubits,
            "estimated_multi_controlled_gates": logical_mcx * 2,  # compute + uncompute
            "estimated_polarity_x_gates": polarity_x * 2,
            "objective_qubit_index": n + ancilla,
            "note": (
                "Structural estimate from CNF size only; actual gate counts after SDK "
                "decomposition are recorded at synthesis time."
            ),
        }
        self.resource_requirements = dict(req)
        return dict(req)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "oracle_type": self.oracle_type,
            "variable_names": list(self.variable_names),
            "variable_order": list(self.variable_order),
            "clauses": [list(c) for c in self.clauses],
            "constraints": [dict(c) for c in self.constraints],
            "supported_synthesis_methods": list(self.supported_synthesis_methods),
            "compilation_options": dict(self.compilation_options),
            "resource_requirements": dict(self.resource_requirements),
            "metadata": dict(self.metadata),
        }
        assert_json_safe_value(payload, path="BooleanOracleSpec")
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BooleanOracleSpec":
        if not isinstance(data, dict):
            raise TypeError("BooleanOracleSpec.from_dict expects a dict")
        assert_json_safe_value(data, path="BooleanOracleSpec")
        return cls(
            schema_version=str(
                data.get("schema_version", BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION)
            ),
            variable_names=data["variable_names"],
            variable_order=data.get("variable_order"),
            clauses=data.get("clauses") or [],
            # constraints は to_dict 時に既に clauses へ展開済みのため再展開しない
            constraints=data.get("constraints") or [],
            oracle_type=str(data.get("oracle_type", "cnf")),
            supported_synthesis_methods=data.get("supported_synthesis_methods"),
            compilation_options=data.get("compilation_options"),
            resource_requirements=data.get("resource_requirements"),
            metadata=data.get("metadata"),
            normalize_clauses=False,
        )

    @classmethod
    def from_cnf(
        cls,
        *,
        num_variables: Optional[int] = None,
        clauses: Sequence[Sequence[int]],
        variable_names: Optional[Sequence[str]] = None,
        variable_order: Optional[Sequence[str]] = None,
        constraints: Optional[Sequence[Dict[str, Any]]] = None,
        compilation_options: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "BooleanOracleSpec":
        if num_variables is None:
            if variable_names is None:
                raise ValueError("Provide num_variables or variable_names")
            num_variables = len(variable_names)
        names = _normalize_variable_names(int(num_variables), variable_names)
        spec = cls(
            variable_names=names,
            variable_order=variable_order,
            clauses=clauses,
            constraints=constraints,
            oracle_type="cnf",
            compilation_options=compilation_options,
            metadata=metadata,
        )
        spec.estimate_resources()
        return spec


def build_boolean_oracle_spec_from_app_input(
    app_input: Dict[str, Any],
) -> BooleanOracleSpec:
    """Application 入力から ``BooleanOracleSpec`` を構築する。

    優先順位:
    1. ``boolean_oracle_spec`` (既に BooleanOracleSpec dict)
    2. ``oracle_spec`` with ``kind == "cnf"`` (+ 任意の business constraints)
    """
    if app_input.get("boolean_oracle_spec") is not None:
        raw = app_input["boolean_oracle_spec"]
        if isinstance(raw, BooleanOracleSpec):
            return raw
        if not isinstance(raw, dict):
            raise ValueError(
                "'boolean_oracle_spec' must be a dict or BooleanOracleSpec"
            )
        return BooleanOracleSpec.from_dict(raw)

    n = int(app_input["num_variables"])
    names = _normalize_variable_names(n, app_input.get("variable_names"))
    order = app_input.get("variable_order")
    constraints = app_input.get("constraints") or app_input.get("business_constraints")

    spec_in = app_input.get("oracle_spec")
    if isinstance(spec_in, dict) and str(spec_in.get("kind", "")).strip() == "cnf":
        params = dict(
            spec_in.get("params") or {k: v for k, v in spec_in.items() if k != "kind"}
        )
        clauses = params.get("clauses")
        if clauses is None:
            raise ValueError("CNF oracle_spec requires 'clauses'")
        return BooleanOracleSpec.from_cnf(
            num_variables=n,
            variable_names=names,
            variable_order=order,
            clauses=clauses,
            constraints=constraints,
            metadata={"source": "oracle_spec.kind=cnf"},
        )

    # clauses をトップレベルで渡す経路
    if app_input.get("clauses") is not None:
        return BooleanOracleSpec.from_cnf(
            num_variables=n,
            variable_names=names,
            variable_order=order,
            clauses=app_input["clauses"],
            constraints=constraints,
            metadata={"source": "top_level_clauses"},
        )

    raise ValueError(
        "Cannot build BooleanOracleSpec: provide 'boolean_oracle_spec', "
        "CNF 'oracle_spec', or top-level 'clauses'."
    )


__all__ = [
    "BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION",
    "SUPPORTED_ORACLE_TYPES",
    "SUPPORTED_SYNTHESIS_METHODS",
    "SUPPORTED_EXTRA_CONSTRAINTS",
    "BooleanOracleSpec",
    "build_boolean_oracle_spec_from_app_input",
    "expand_extra_constraints_to_cnf",
]
