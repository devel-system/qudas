"""Resource-Aware Oracle Compilation: 予算・戦略選択・資源監査。

既存の ``BooleanOracleSpec`` / ``reversible_oracle`` / ``ResourceInfo`` を再利用し、
独立した Oracle Runtime は作らない。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .boolean_oracle_spec import BooleanOracleSpec

# 合成方式（数学的意味は同一、資源トレードオフのみが異なる）
SYNTHESIS_STRATEGY_STANDARD = "standard"
SYNTHESIS_STRATEGY_MIN_ANCILLA = "min_ancilla"
SYNTHESIS_STRATEGY_MIN_DEPTH = "min_depth"
SYNTHESIS_STRATEGY_SDK_HLS = "sdk_hls"

SUPPORTED_SYNTHESIS_STRATEGIES = (
    SYNTHESIS_STRATEGY_STANDARD,
    SYNTHESIS_STRATEGY_MIN_ANCILLA,
    SYNTHESIS_STRATEGY_MIN_DEPTH,
    SYNTHESIS_STRATEGY_SDK_HLS,
)

OPTIMIZE_FOR_ANCILLA = "ancilla"
OPTIMIZE_FOR_DEPTH = "depth"
OPTIMIZE_FOR_GATE_COUNT = "gate_count"
OPTIMIZE_FOR_BALANCED = "balanced"

SUPPORTED_OPTIMIZE_FOR = (
    OPTIMIZE_FOR_ANCILLA,
    OPTIMIZE_FOR_DEPTH,
    OPTIMIZE_FOR_GATE_COUNT,
    OPTIMIZE_FOR_BALANCED,
)


class ResourceBudgetExceeded(ValueError):
    """合成結果が指定資源予算を超えた場合。"""

    def __init__(self, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.details: Dict[str, Any] = dict(details or {})


class InvalidOracleSynthesis(ValueError):
    """Oracle 仕様または合成方式が無効。"""


@dataclass
class ResourceBudget:
    """コンパイル時資源予算（未指定項目は制限なし）。

    ``resource_stage`` は予算判定に用いる段階:
    - ``logical``: 論理ゲート数・論理 depth
    - ``decomposed`` (既定): 分解後ゲート数・depth
    - ``compiled``: transpile 後の compiled 指標（要実測）
    """

    max_qubits: Optional[int] = None
    max_ancilla: Optional[int] = None
    max_depth: Optional[int] = None
    max_gate_count: Optional[int] = None
    optimize_for: str = OPTIMIZE_FOR_BALANCED
    preferred_backend: Optional[str] = None
    resource_stage: str = "decomposed"
    target_basis: Optional[Tuple[str, ...]] = None
    target_backend: Optional[str] = None
    max_total_qubits: Optional[int] = None
    max_decomposed_gates: Optional[int] = None
    max_compiled_depth: Optional[int] = None
    max_compilation_time: Optional[float] = None
    measure_compiled: bool = False
    # v0.3.25: 検証・境界付き分解
    require_verified_resources: bool = False
    reject_unknown_resources: bool = False
    allow_partial_decompose: bool = True
    decompose_max_logical_gates: Optional[int] = None
    decompose_max_qubits: Optional[int] = None
    decompose_max_time_s: Optional[float] = None
    decompose_max_memory_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        from .resource_contract import normalize_resource_stage

        opt = str(self.optimize_for or OPTIMIZE_FOR_BALANCED).strip().lower()
        if opt not in SUPPORTED_OPTIMIZE_FOR:
            raise ValueError(
                f"optimize_for must be one of {SUPPORTED_OPTIMIZE_FOR}, got {opt!r}"
            )
        self.optimize_for = opt
        self.resource_stage = normalize_resource_stage(self.resource_stage)
        for name in (
            "max_qubits",
            "max_ancilla",
            "max_depth",
            "max_gate_count",
            "max_total_qubits",
            "max_decomposed_gates",
            "max_compiled_depth",
            "decompose_max_logical_gates",
            "decompose_max_qubits",
            "decompose_max_memory_bytes",
        ):
            val = getattr(self, name)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int) or int(val) < 0:
                    raise ValueError(f"{name} must be a non-negative int or None, got {val!r}")
                setattr(self, name, int(val))
        if self.max_compilation_time is not None:
            try:
                self.max_compilation_time = float(self.max_compilation_time)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"max_compilation_time must be a float or None, got {self.max_compilation_time!r}"
                ) from exc
            if self.max_compilation_time < 0:
                raise ValueError("max_compilation_time must be >= 0")
        if self.decompose_max_time_s is not None:
            try:
                self.decompose_max_time_s = float(self.decompose_max_time_s)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"decompose_max_time_s must be a float or None, got {self.decompose_max_time_s!r}"
                ) from exc
            if self.decompose_max_time_s < 0:
                raise ValueError("decompose_max_time_s must be >= 0")
        if self.preferred_backend is not None:
            self.preferred_backend = str(self.preferred_backend).strip().lower()
        if self.target_backend is not None:
            self.target_backend = str(self.target_backend).strip().lower()
        if self.target_basis is not None:
            self.target_basis = tuple(str(x) for x in self.target_basis)
        self.measure_compiled = bool(self.measure_compiled)
        self.require_verified_resources = bool(self.require_verified_resources)
        self.reject_unknown_resources = bool(self.reject_unknown_resources)
        self.allow_partial_decompose = bool(self.allow_partial_decompose)
        # 互換エイリアス: max_total_qubits 未指定時は max_qubits を総量子ビット上限とみなす
        if self.max_total_qubits is None and self.max_qubits is not None:
            self.max_total_qubits = self.max_qubits

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_qubits": self.max_qubits,
            "max_ancilla": self.max_ancilla,
            "max_depth": self.max_depth,
            "max_gate_count": self.max_gate_count,
            "optimize_for": self.optimize_for,
            "preferred_backend": self.preferred_backend,
            "resource_stage": self.resource_stage,
            "target_basis": list(self.target_basis) if self.target_basis else None,
            "target_backend": self.target_backend,
            "max_total_qubits": self.max_total_qubits,
            "max_decomposed_gates": self.max_decomposed_gates,
            "max_compiled_depth": self.max_compiled_depth,
            "max_compilation_time": self.max_compilation_time,
            "measure_compiled": self.measure_compiled,
            "require_verified_resources": self.require_verified_resources,
            "reject_unknown_resources": self.reject_unknown_resources,
            "allow_partial_decompose": self.allow_partial_decompose,
            "decompose_max_logical_gates": self.decompose_max_logical_gates,
            "decompose_max_qubits": self.decompose_max_qubits,
            "decompose_max_time_s": self.decompose_max_time_s,
            "decompose_max_memory_bytes": self.decompose_max_memory_bytes,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ResourceBudget":
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TypeError("ResourceBudget.from_dict expects a dict or None")
        basis = data.get("target_basis")
        return cls(
            max_qubits=data.get("max_qubits"),
            max_ancilla=data.get("max_ancilla"),
            max_depth=data.get("max_depth"),
            max_gate_count=data.get("max_gate_count"),
            optimize_for=str(data.get("optimize_for", OPTIMIZE_FOR_BALANCED)),
            preferred_backend=data.get("preferred_backend"),
            resource_stage=str(data.get("resource_stage", "decomposed")),
            target_basis=tuple(basis) if basis is not None else None,
            target_backend=data.get("target_backend"),
            max_total_qubits=data.get("max_total_qubits"),
            max_decomposed_gates=data.get("max_decomposed_gates"),
            max_compiled_depth=data.get("max_compiled_depth"),
            max_compilation_time=data.get("max_compilation_time"),
            measure_compiled=bool(data.get("measure_compiled", False)),
            require_verified_resources=bool(data.get("require_verified_resources", False)),
            reject_unknown_resources=bool(data.get("reject_unknown_resources", False)),
            allow_partial_decompose=bool(data.get("allow_partial_decompose", True)),
            decompose_max_logical_gates=data.get("decompose_max_logical_gates"),
            decompose_max_qubits=data.get("decompose_max_qubits"),
            decompose_max_time_s=data.get("decompose_max_time_s"),
            decompose_max_memory_bytes=data.get("decompose_max_memory_bytes"),
        )


@dataclass
class OracleResourceReport:
    """単一合成の資源報告（測定値 / 見積 / 未計測を区別）。"""

    synthesis_strategy: str
    backend: str
    num_variables: int
    num_clauses: int
    num_literals: int
    ancilla_qubits: int
    logical_qubits_state: int
    total_qubits: int
    objective_qubit: int
    oracle_logical_gate_count: Optional[int]
    oracle_logical_depth: Optional[int]
    oracle_decomposed_gate_count: Optional[int]
    oracle_decomposed_depth: Optional[int]
    decomposed_1q_gate_count: Optional[int] = None
    decomposed_2q_gate_count: Optional[int] = None
    multi_controlled_gate_count: Optional[int] = None
    build_time_s: Optional[float] = None
    peak_memory_bytes: Optional[int] = None
    classical_enumerations_during_synthesis: int = 0
    measurement_kind: Dict[str, str] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return payload


def normalize_synthesis_strategy(strategy: Optional[str]) -> str:
    if strategy is None or str(strategy).strip() == "":
        return SYNTHESIS_STRATEGY_STANDARD
    s = str(strategy).strip().lower()
    if s not in SUPPORTED_SYNTHESIS_STRATEGIES:
        raise InvalidOracleSynthesis(
            f"Unknown synthesis_strategy {strategy!r}; "
            f"supported={list(SUPPORTED_SYNTHESIS_STRATEGIES)}"
        )
    return s


def estimate_layout_for_strategy(
    spec: BooleanOracleSpec,
    strategy: str,
) -> Dict[str, int]:
    """合成前のレジスタ配置見積（列挙なし）。"""
    from .reversible_cardinality import (
        get_structured_cardinality_from_spec,
        plan_cardinality_layout,
        spec_uses_reversible_cardinality,
    )

    n = spec.num_variables
    m = spec.num_clauses
    strat = normalize_synthesis_strategy(strategy)
    if spec_uses_reversible_cardinality(spec):
        # 構造化 Cardinality: BitFlip 経路は使わずカウンタ配置
        structured = get_structured_cardinality_from_spec(spec)
        # 恒真節を除く見積（合成側と一致）
        real_m = 0
        for cl in spec.clauses:
            s = set(int(x) for x in cl)
            if cl and not any(lit in s and -lit in s for lit in list(s)):
                real_m += 1
        layout = plan_cardinality_layout(n, structured, num_cnf_clauses=real_m)
        return {
            "num_ancilla": layout.num_ancilla,
            "objective_qubit": layout.objective_qubit,
            "total_qubits": layout.total_qubits,
            "logical_qubits_state": n,
            "cardinality_synthesis": "reversible_counter",
            "ancilla_kind": "clean",
        }
    if strat in (SYNTHESIS_STRATEGY_MIN_ANCILLA, SYNTHESIS_STRATEGY_SDK_HLS):
        # BitFlip / ESOP 系: state + objective（作業 ancilla なし）
        return {
            "num_ancilla": 0,
            "objective_qubit": n,
            "total_qubits": n + 1,
            "logical_qubits_state": n,
        }
    # standard / min_depth: clause-per-ancilla + objective
    return {
        "num_ancilla": m,
        "objective_qubit": n + m,
        "total_qubits": n + m + 1,
        "logical_qubits_state": n,
    }


def check_resources_against_budget(
    resources: Dict[str, Any],
    budget: Optional[ResourceBudget],
    *,
    strategy: str,
) -> None:
    """予算超過なら ResourceBudgetExceeded。budget が None なら何もしない。

    判定に使う depth / gate_count は ``budget.resource_stage`` に従う。
    未測定値は 0 とみなさず、その項目の予算チェックをスキップする
    （compiled 必須項目が未測定で上限がある場合は拒否）。
    """
    if budget is None:
        return
    from .resource_contract import (
        RESOURCE_STAGE_COMPILED,
        RESOURCE_STAGE_DECOMPOSED,
        RESOURCE_STAGE_LOGICAL,
    )

    violations: List[str] = []
    stage = budget.resource_stage
    total_q = resources.get("total_qubits")
    anc = resources.get("ancilla_qubits")

    if stage == RESOURCE_STAGE_LOGICAL:
        depth = resources.get("oracle_logical_depth")
        gates = resources.get("oracle_logical_gate_count")
    elif stage == RESOURCE_STAGE_COMPILED:
        compiled = resources.get("compiled") or {}
        depth = compiled.get("compiled_circuit_depth")
        gates = compiled.get("compiled_gate_count")
        if budget.max_compiled_depth is not None:
            if depth is None:
                violations.append(
                    "compiled depth required by budget but not measured "
                    "(set measure_compiled=True)"
                )
            elif int(depth) > budget.max_compiled_depth:
                violations.append(
                    f"compiled_depth={depth} > max_compiled_depth={budget.max_compiled_depth}"
                )
        if budget.max_compilation_time is not None:
            ct = compiled.get("compilation_time_s")
            if ct is None:
                violations.append(
                    "compilation_time required by budget but not measured "
                    "(set measure_compiled=True)"
                )
            elif float(ct) > float(budget.max_compilation_time):
                violations.append(
                    f"compilation_time_s={ct} > max_compilation_time={budget.max_compilation_time}"
                )
    else:
        # decomposed (default)
        depth = resources.get("oracle_decomposed_depth")
        gates = resources.get("oracle_decomposed_gate_count")
        used_logical_fallback = False
        if depth is None:
            depth = resources.get("oracle_logical_depth")
            used_logical_fallback = True
        if gates is None:
            gates = resources.get("oracle_logical_gate_count")
            used_logical_fallback = True
        # 上界が確定的に超過なら、未展開でも拒否
        ub = resources.get("oracle_decomposed_gate_count_upper_bound")
        if (
            budget.max_decomposed_gates is not None
            and ub is not None
            and int(ub) > int(budget.max_decomposed_gates)
        ):
            violations.append(
                f"decomposed_gate_count_upper_bound={ub} > "
                f"max_decomposed_gates={budget.max_decomposed_gates} "
                "(rejected before/without treating estimate as measured)"
            )
        if budget.require_verified_resources and resources.get("oracle_decomposed_gate_count") is None:
            violations.append(
                "require_verified_resources=True but decomposed gate count was not measured"
            )
        if budget.reject_unknown_resources and resources.get("oracle_decomposed_gate_count") is None:
            if budget.max_decomposed_gates is not None or budget.max_gate_count is not None:
                violations.append(
                    "reject_unknown_resources=True: decomposed resources are unknown "
                    "while a gate limit is set"
                )
        if used_logical_fallback and (
            budget.max_decomposed_gates is not None or budget.require_verified_resources
        ):
            resources.setdefault("budget_check_notes", [])
            if isinstance(resources["budget_check_notes"], list):
                resources["budget_check_notes"].append(
                    "decomposed metrics missing; logical fallback used for legacy budget check"
                )

    max_q = budget.max_total_qubits if budget.max_total_qubits is not None else budget.max_qubits
    if max_q is not None and total_q is not None and int(total_q) > max_q:
        violations.append(f"total_qubits={total_q} > max_total_qubits/max_qubits={max_q}")
    if budget.max_ancilla is not None and anc is not None and int(anc) > budget.max_ancilla:
        violations.append(f"ancilla_qubits={anc} > max_ancilla={budget.max_ancilla}")
    if budget.max_depth is not None and depth is not None and int(depth) > budget.max_depth:
        violations.append(
            f"depth={depth} > max_depth={budget.max_depth} (stage={stage})"
        )
    gate_limit = budget.max_decomposed_gates if stage == RESOURCE_STAGE_DECOMPOSED else None
    if gate_limit is None:
        gate_limit = budget.max_gate_count
    if gate_limit is not None and gates is not None and int(gates) > gate_limit:
        violations.append(
            f"gate_count={gates} > limit={gate_limit} (stage={stage})"
        )
    # compiled stage で gate/depth 上限があるのに未測定なら拒否
    if stage == RESOURCE_STAGE_COMPILED:
        if budget.max_gate_count is not None and gates is None:
            violations.append(
                "compiled gate_count required by budget but not measured "
                "(set measure_compiled=True)"
            )
        if budget.max_depth is not None and depth is None:
            violations.append(
                "compiled depth required by budget but not measured "
                "(set measure_compiled=True)"
            )

    if violations:
        raise ResourceBudgetExceeded(
            "Oracle synthesis exceeded resource budget: " + "; ".join(violations),
            details={
                "strategy": strategy,
                "resource_stage": stage,
                "violations": violations,
                "resources": dict(resources),
                "budget": budget.to_dict(),
            },
        )


def _score_resources(resources: Dict[str, Any], optimize_for: str) -> Tuple[float, ...]:
    """小さいほど良いスコア（タプル辞書式）。"""
    anc = float(resources.get("ancilla_qubits") or 0)
    depth = resources.get("oracle_decomposed_depth")
    if depth is None:
        depth = resources.get("oracle_logical_depth") or 0
    gates = resources.get("oracle_decomposed_gate_count")
    if gates is None:
        gates = resources.get("oracle_logical_gate_count") or 0
    total_q = float(resources.get("total_qubits") or 0)
    depth_f = float(depth or 0)
    gates_f = float(gates or 0)
    if optimize_for == OPTIMIZE_FOR_ANCILLA:
        return (anc, total_q, depth_f, gates_f)
    if optimize_for == OPTIMIZE_FOR_DEPTH:
        return (depth_f, anc, gates_f, total_q)
    if optimize_for == OPTIMIZE_FOR_GATE_COUNT:
        return (gates_f, depth_f, anc, total_q)
    # balanced: 正規化風の加重（ancilla を強めに、次に depth）
    return (anc * 10.0 + depth_f * 0.01 + gates_f * 0.001, total_q)


def compare_synthesis_strategies(
    spec: BooleanOracleSpec,
    *,
    backend: str = "qiskit",
    strategies: Optional[Sequence[str]] = None,
    include_state_prep: bool = False,
    resource_budget: Optional[ResourceBudget] = None,
    verify_semantics: bool = False,
) -> Dict[str, Any]:
    """複数合成方式を実行・比較する（合成時全列挙は行わない）。

    ``verify_semantics=True`` のときのみ、小規模問題で独立検証を追加実行する。
    """
    from .reversible_oracle import (
        synthesize_reversible_cnf,
        verify_bit_oracle_on_basis_qiskit,
    )

    strat_list = [
        normalize_synthesis_strategy(s)
        for s in (strategies or SUPPORTED_SYNTHESIS_STRATEGIES)
    ]
    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for strat in strat_list:
        try:
            syn = synthesize_reversible_cnf(
                spec,
                backend=backend,
                include_state_prep=include_state_prep,
                synthesis_strategy=strat,
                resource_budget=None,  # 比較時は全方式を測定し、後で予算フィルタ
            )
            entry = {
                "synthesis_strategy": strat,
                "resources": dict(syn.resources),
                "num_ancilla": syn.num_ancilla,
                "total_qubits": syn.total_qubits,
                "build_time_s": syn.build_time_s,
                "ok": True,
            }
            if verify_semantics and backend == "qiskit" and spec.num_variables <= 6:
                ver = verify_bit_oracle_on_basis_qiskit(
                    spec, synthesis_strategy=strat
                )
                entry["semantic_verification"] = {
                    "ok": ver.get("ok"),
                    "num_tested": ver.get("num_tested"),
                    "num_mismatches": ver.get("num_mismatches"),
                }
                if not ver.get("ok"):
                    entry["ok"] = False
                    entry["reject_reason"] = "semantic_verification_failed"
            if entry["ok"] and resource_budget is not None:
                try:
                    check_resources_against_budget(
                        syn.resources, resource_budget, strategy=strat
                    )
                    entry["within_budget"] = True
                except ResourceBudgetExceeded as exc:
                    entry["within_budget"] = False
                    entry["budget_details"] = exc.details
            else:
                entry["within_budget"] = resource_budget is None
            results.append(entry)
        except Exception as exc:  # noqa: BLE001
            failures.append(
                {
                    "synthesis_strategy": strat,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    eligible = [
        r
        for r in results
        if r.get("ok") and r.get("within_budget", True) and "resources" in r
    ]
    optimize_for = (
        resource_budget.optimize_for if resource_budget is not None else OPTIMIZE_FOR_BALANCED
    )
    selected = None
    if eligible:
        selected = min(
            eligible,
            key=lambda r: _score_resources(r["resources"], optimize_for),
        )

    return {
        "backend": backend,
        "optimize_for": optimize_for,
        "budget": resource_budget.to_dict() if resource_budget else None,
        "results": results,
        "failures": failures,
        "selected_strategy": selected["synthesis_strategy"] if selected else None,
        "selected": selected,
        "spec_summary": {
            "num_variables": spec.num_variables,
            "num_clauses": spec.num_clauses,
            "num_literals": spec.num_literals,
        },
    }


def select_synthesis_strategy(
    spec: BooleanOracleSpec,
    *,
    backend: str = "qiskit",
    resource_budget: Optional[ResourceBudget] = None,
    strategies: Optional[Sequence[str]] = None,
) -> str:
    """予算内で最適の合成方式を返す。候補が無ければ ResourceBudgetExceeded。"""
    report = compare_synthesis_strategies(
        spec,
        backend=backend,
        strategies=strategies,
        resource_budget=resource_budget,
        verify_semantics=False,
    )
    if report["selected_strategy"] is None:
        raise ResourceBudgetExceeded(
            "No synthesis strategy satisfies the resource budget "
            f"(tried={[r.get('synthesis_strategy') for r in report['results']] + [f.get('synthesis_strategy') for f in report['failures']]})",
            details=report,
        )
    return str(report["selected_strategy"])


def audit_oracle_baseline(
    specs: Sequence[BooleanOracleSpec],
    *,
    backend: str = "qiskit",
    strategies: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """複数 CNF について方式別資源を測定するベースライン監査。"""
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, spec in enumerate(specs):
        cmp = compare_synthesis_strategies(
            spec,
            backend=backend,
            strategies=strategies,
            include_state_prep=False,
            verify_semantics=spec.num_variables <= 5,
        )
        rows.append({"index": i, "comparison": cmp})
    return {
        "backend": backend,
        "num_problems": len(specs),
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
    }


def resources_from_synthesis_result(syn: Any) -> OracleResourceReport:
    """``OracleSynthesisResult`` から型付き報告を構築。"""
    res = dict(getattr(syn, "resources", {}) or {})

    def _kind(key: str, value: Any) -> str:
        if value is None:
            return "unmeasured"
        if key.startswith("estimated_"):
            return "estimate"
        return "measured"

    keys = [
        "oracle_logical_gate_count",
        "oracle_logical_depth",
        "oracle_decomposed_gate_count",
        "oracle_decomposed_depth",
        "decomposed_1q_gate_count",
        "decomposed_2q_gate_count",
        "build_time_s",
        "peak_memory_bytes",
    ]
    kinds = {k: _kind(k, res.get(k)) for k in keys}
    return OracleResourceReport(
        synthesis_strategy=str(
            res.get("synthesis_strategy")
            or getattr(syn, "synthesis_strategy", SYNTHESIS_STRATEGY_STANDARD)
        ),
        backend=str(getattr(syn, "sdk", res.get("decomposition_sdk", "unknown"))),
        num_variables=int(res.get("num_variables", getattr(syn, "num_state_qubits", 0))),
        num_clauses=int(res.get("num_clauses", 0)),
        num_literals=int(res.get("num_literals", 0)),
        ancilla_qubits=int(getattr(syn, "num_ancilla", res.get("ancilla_qubits", 0))),
        logical_qubits_state=int(res.get("logical_qubits_state", getattr(syn, "num_state_qubits", 0))),
        total_qubits=int(getattr(syn, "total_qubits", res.get("total_qubits", 0))),
        objective_qubit=int(getattr(syn, "objective_qubit", res.get("objective_qubit", 0))),
        oracle_logical_gate_count=res.get("oracle_logical_gate_count"),
        oracle_logical_depth=res.get("oracle_logical_depth"),
        oracle_decomposed_gate_count=res.get("oracle_decomposed_gate_count"),
        oracle_decomposed_depth=res.get("oracle_decomposed_depth"),
        decomposed_1q_gate_count=res.get("decomposed_1q_gate_count"),
        decomposed_2q_gate_count=res.get("decomposed_2q_gate_count"),
        multi_controlled_gate_count=res.get("multi_controlled_gate_count"),
        build_time_s=float(getattr(syn, "build_time_s", res.get("build_time_s") or 0.0)),
        peak_memory_bytes=res.get("peak_memory_bytes"),
        classical_enumerations_during_synthesis=int(
            res.get("classical_enumerations_during_synthesis", 0)
        ),
        measurement_kind=kinds,
        extras={
            k: v
            for k, v in res.items()
            if k
            not in {
                "num_variables",
                "num_clauses",
                "num_literals",
                "ancilla_qubits",
                "logical_qubits_state",
                "total_qubits",
                "objective_qubit",
                "oracle_logical_gate_count",
                "oracle_logical_depth",
                "oracle_decomposed_gate_count",
                "oracle_decomposed_depth",
                "decomposed_1q_gate_count",
                "decomposed_2q_gate_count",
                "multi_controlled_gate_count",
                "build_time_s",
                "peak_memory_bytes",
                "classical_enumerations_during_synthesis",
                "synthesis_strategy",
            }
        },
    )


__all__ = [
    "SYNTHESIS_STRATEGY_STANDARD",
    "SYNTHESIS_STRATEGY_MIN_ANCILLA",
    "SYNTHESIS_STRATEGY_MIN_DEPTH",
    "SYNTHESIS_STRATEGY_SDK_HLS",
    "SUPPORTED_SYNTHESIS_STRATEGIES",
    "OPTIMIZE_FOR_ANCILLA",
    "OPTIMIZE_FOR_DEPTH",
    "OPTIMIZE_FOR_GATE_COUNT",
    "OPTIMIZE_FOR_BALANCED",
    "SUPPORTED_OPTIMIZE_FOR",
    "ResourceBudget",
    "ResourceBudgetExceeded",
    "InvalidOracleSynthesis",
    "OracleResourceReport",
    "normalize_synthesis_strategy",
    "estimate_layout_for_strategy",
    "check_resources_against_budget",
    "compare_synthesis_strategies",
    "select_synthesis_strategy",
    "audit_oracle_baseline",
    "resources_from_synthesis_result",
]
