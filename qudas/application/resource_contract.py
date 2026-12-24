"""Cross-SDK Resource Contract（v0.3.23）。

Logical / Decomposed / Compiled の資源段階を区別し、SDK 固有の生値を
共通形式へ正規化する。未測定値を 0 で埋めない。異なる Basis / Target /
Optimization 条件の数値は ``comparable=False`` とする。

既存の ``ResourceInfo`` / ``OracleResourceReport`` / ``ResourceBudget`` を再利用し、
独立した Resource Runtime は作らない。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

RESOURCE_STAGE_LOGICAL = "logical"
RESOURCE_STAGE_DECOMPOSED = "decomposed"
RESOURCE_STAGE_COMPILED = "compiled"
SUPPORTED_RESOURCE_STAGES = (
    RESOURCE_STAGE_LOGICAL,
    RESOURCE_STAGE_DECOMPOSED,
    RESOURCE_STAGE_COMPILED,
)

STATUS_MEASURED = "measured"
STATUS_ESTIMATED = "estimated"
STATUS_DERIVED = "derived"  # legacy alias; prefer derived_exact
STATUS_DERIVED_EXACT = "derived_exact"
STATUS_UPPER_BOUND = "upper_bound"  # heuristic / unproven upper bound (compat)
STATUS_PROVEN_UPPER_BOUND = "proven_upper_bound"
STATUS_PROVEN_LOWER_BOUND = "proven_lower_bound"
STATUS_NOT_AVAILABLE = "not_available"
STATUS_UNSUPPORTED = "unsupported"
SUPPORTED_MEASUREMENT_STATUS = (
    STATUS_MEASURED,
    STATUS_ESTIMATED,
    STATUS_DERIVED,
    STATUS_DERIVED_EXACT,
    STATUS_UPPER_BOUND,
    STATUS_PROVEN_UPPER_BOUND,
    STATUS_PROVEN_LOWER_BOUND,
    STATUS_NOT_AVAILABLE,
    STATUS_UNSUPPORTED,
)

# Statuses that carry a numeric value (None is invalid).
_VALUE_REQUIRED_STATUSES = (
    STATUS_MEASURED,
    STATUS_ESTIMATED,
    STATUS_DERIVED,
    STATUS_DERIVED_EXACT,
    STATUS_UPPER_BOUND,
    STATUS_PROVEN_UPPER_BOUND,
    STATUS_PROVEN_LOWER_BOUND,
)

# Strength ordering for budget decisions (higher = stronger guarantee).
STATUS_STRENGTH = {
    STATUS_UNSUPPORTED: 0,
    STATUS_NOT_AVAILABLE: 0,
    STATUS_ESTIMATED: 1,
    STATUS_UPPER_BOUND: 2,  # heuristic upper (not proven)
    STATUS_DERIVED: 3,
    STATUS_DERIVED_EXACT: 4,
    STATUS_PROVEN_LOWER_BOUND: 5,
    STATUS_PROVEN_UPPER_BOUND: 5,
    STATUS_MEASURED: 6,
}

BUDGET_VERDICT_ACCEPTED_MEASURED = "accepted_measured"
BUDGET_VERDICT_ACCEPTED_PROVEN_UPPER = "accepted_proven_upper"
BUDGET_VERDICT_REJECTED_MEASURED = "rejected_measured"
BUDGET_VERDICT_REJECTED_PROVEN_LOWER = "rejected_proven_lower"
BUDGET_VERDICT_UNVERIFIED = "resource_unverified"
BUDGET_VERDICT_BUDGET_EXCEEDED = "budget_exceeded"
BUDGET_VERDICT_SKIPPED = "skipped_no_limit"


class ResourceContractError(ValueError):
    """Resource Contract 違反。"""


@dataclass
class ResourceMetricEntry:
    """単一資源メトリクス（段階・測定状態付き）。"""

    resource_stage: str
    metric_name: str
    value: Optional[Union[int, float, str]]
    unit: Optional[str] = None
    measurement_status: str = STATUS_NOT_AVAILABLE
    estimation_method: Optional[str] = None
    sdk_name: Optional[str] = None
    sdk_version: Optional[str] = None
    target_basis: Optional[Sequence[str]] = None
    decomposition_strategy: Optional[str] = None
    optimization_level: Optional[int] = None
    qubit_layout: Optional[Dict[str, Any]] = None
    compilation_options: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        stage = str(self.resource_stage).strip().lower()
        if stage not in SUPPORTED_RESOURCE_STAGES:
            raise ResourceContractError(
                f"resource_stage must be one of {SUPPORTED_RESOURCE_STAGES}, got {stage!r}"
            )
        self.resource_stage = stage
        status = str(self.measurement_status).strip().lower()
        if status not in SUPPORTED_MEASUREMENT_STATUS:
            raise ResourceContractError(
                f"measurement_status must be one of {SUPPORTED_MEASUREMENT_STATUS}, got {status!r}"
            )
        self.measurement_status = status
        if self.value is None and self.measurement_status in _VALUE_REQUIRED_STATUSES:
            raise ResourceContractError(
                f"metric {self.metric_name!r}: status={self.measurement_status!r} "
                "requires a non-None value"
            )
        # 未測定を 0 扱いしない: value=None のまま not_available / unsupported
        if self.target_basis is not None:
            self.target_basis = [str(x) for x in self.target_basis]

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if self.target_basis is not None:
            payload["target_basis"] = list(self.target_basis)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResourceMetricEntry":
        return cls(
            resource_stage=str(data["resource_stage"]),
            metric_name=str(data["metric_name"]),
            value=data.get("value"),
            unit=data.get("unit"),
            measurement_status=str(
                data.get("measurement_status", STATUS_NOT_AVAILABLE)
            ),
            estimation_method=data.get("estimation_method"),
            sdk_name=data.get("sdk_name"),
            sdk_version=data.get("sdk_version"),
            target_basis=data.get("target_basis"),
            decomposition_strategy=data.get("decomposition_strategy"),
            optimization_level=data.get("optimization_level"),
            qubit_layout=data.get("qubit_layout"),
            compilation_options=data.get("compilation_options"),
            provenance=dict(data.get("provenance") or {}),
        )


@dataclass
class ResourceSnapshot:
    """ある合成結果に対する段階別資源スナップショット。"""

    sdk_name: str
    sdk_version: Optional[str] = None
    synthesis_strategy: Optional[str] = None
    cardinality_synthesis: Optional[str] = None
    metrics: List[ResourceMetricEntry] = field(default_factory=list)
    comparable_key: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sdk_name": self.sdk_name,
            "sdk_version": self.sdk_version,
            "synthesis_strategy": self.synthesis_strategy,
            "cardinality_synthesis": self.cardinality_synthesis,
            "metrics": [m.to_dict() for m in self.metrics],
            "comparable_key": dict(self.comparable_key),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResourceSnapshot":
        return cls(
            sdk_name=str(data.get("sdk_name", "unknown")),
            sdk_version=data.get("sdk_version"),
            synthesis_strategy=data.get("synthesis_strategy"),
            cardinality_synthesis=data.get("cardinality_synthesis"),
            metrics=[
                ResourceMetricEntry.from_dict(m) for m in (data.get("metrics") or [])
            ],
            comparable_key=dict(data.get("comparable_key") or {}),
            provenance=dict(data.get("provenance") or {}),
        )

    def get(
        self,
        metric_name: str,
        *,
        resource_stage: Optional[str] = None,
    ) -> Optional[ResourceMetricEntry]:
        for m in self.metrics:
            if m.metric_name != metric_name:
                continue
            if resource_stage is not None and m.resource_stage != resource_stage:
                continue
            return m
        return None

    def value(
        self,
        metric_name: str,
        *,
        resource_stage: Optional[str] = None,
    ) -> Optional[Union[int, float, str]]:
        entry = self.get(metric_name, resource_stage=resource_stage)
        if entry is None:
            return None
        if entry.measurement_status in (STATUS_NOT_AVAILABLE, STATUS_UNSUPPORTED):
            return None
        return entry.value


def normalize_resource_stage(stage: Optional[str]) -> str:
    if stage is None or str(stage).strip() == "":
        return RESOURCE_STAGE_DECOMPOSED
    s = str(stage).strip().lower()
    aliases = {
        "logical": RESOURCE_STAGE_LOGICAL,
        "logic": RESOURCE_STAGE_LOGICAL,
        "ir": RESOURCE_STAGE_LOGICAL,
        "decomposed": RESOURCE_STAGE_DECOMPOSED,
        "decompose": RESOURCE_STAGE_DECOMPOSED,
        "basis": RESOURCE_STAGE_DECOMPOSED,
        "compiled": RESOURCE_STAGE_COMPILED,
        "compile": RESOURCE_STAGE_COMPILED,
        "transpiled": RESOURCE_STAGE_COMPILED,
    }
    if s not in aliases:
        raise ResourceContractError(
            f"Unknown resource_stage {stage!r}; supported={list(SUPPORTED_RESOURCE_STAGES)}"
        )
    return aliases[s]


def _sdk_version(sdk: str) -> Optional[str]:
    try:
        if sdk == "qiskit":
            import qiskit

            return getattr(qiskit, "__version__", None)
        if sdk == "pennylane":
            import pennylane as qml  # type: ignore

            return getattr(qml, "__version__", None)
    except Exception:  # noqa: BLE001
        return None
    return None


def _entry(
    stage: str,
    name: str,
    value: Any,
    *,
    unit: Optional[str],
    sdk: str,
    sdk_version: Optional[str],
    status: Optional[str] = None,
    estimation_method: Optional[str] = None,
    target_basis: Optional[Sequence[str]] = None,
    decomposition_strategy: Optional[str] = None,
    optimization_level: Optional[int] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> ResourceMetricEntry:
    if value is None:
        st = status or STATUS_NOT_AVAILABLE
    else:
        st = status or STATUS_MEASURED
    return ResourceMetricEntry(
        resource_stage=stage,
        metric_name=name,
        value=value,
        unit=unit,
        measurement_status=st,
        estimation_method=estimation_method,
        sdk_name=sdk,
        sdk_version=sdk_version,
        target_basis=target_basis,
        decomposition_strategy=decomposition_strategy,
        optimization_level=optimization_level,
        provenance=dict(provenance or {}),
    )


def snapshot_from_synthesis_result(
    syn: Any,
    *,
    include_compiled: bool = False,
    optimization_level: Optional[int] = None,
    target_basis: Optional[Sequence[str]] = None,
) -> ResourceSnapshot:
    """``OracleSynthesisResult`` / 資源 dict から共通 ResourceSnapshot を構築。"""
    res = dict(getattr(syn, "resources", {}) or {})
    sdk = str(getattr(syn, "sdk", res.get("decomposition_sdk", "unknown"))).lower()
    sdk_ver = _sdk_version(sdk) if sdk in ("qiskit", "pennylane") else None
    strategy = str(
        getattr(syn, "synthesis_strategy", None)
        or res.get("synthesis_strategy")
        or "standard"
    )
    gate_basis = res.get("gate_basis")
    if gate_basis is None and target_basis is None:
        basis: Optional[List[str]] = None
    else:
        basis = [str(x) for x in (target_basis or gate_basis or [])]

    decomp_strategy = str(
        res.get("oracle_construction") or res.get("decomposition_strategy") or strategy
    )
    metrics: List[ResourceMetricEntry] = []

    # Logical
    metrics.append(
        _entry(
            RESOURCE_STAGE_LOGICAL,
            "logical_qubits",
            res.get("logical_qubits_state") or getattr(syn, "num_state_qubits", None),
            unit="qubits",
            sdk=sdk,
            sdk_version=sdk_ver,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_LOGICAL,
            "logical_ancilla",
            (
                res.get("ancilla_qubits")
                if res.get("ancilla_qubits") is not None
                else getattr(syn, "num_ancilla", None)
            ),
            unit="qubits",
            sdk=sdk,
            sdk_version=sdk_ver,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_LOGICAL,
            "logical_gate_count",
            res.get("oracle_logical_gate_count"),
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            decomposition_strategy=decomp_strategy,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_LOGICAL,
            "logical_circuit_depth",
            res.get("oracle_logical_depth"),
            unit="depth",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=(
                STATUS_MEASURED
                if res.get("oracle_logical_depth") is not None
                else STATUS_NOT_AVAILABLE
            ),
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_LOGICAL,
            "oracle_queries",
            res.get("oracle_queries"),
            unit="queries",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=(
                STATUS_MEASURED
                if res.get("oracle_queries") is not None
                else STATUS_NOT_AVAILABLE
            ),
        )
    )

    # Decomposed
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_gate_count",
            res.get("oracle_decomposed_gate_count"),
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            target_basis=basis,
            decomposition_strategy=decomp_strategy,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_depth",
            res.get("oracle_decomposed_depth"),
            unit="depth",
            sdk=sdk,
            sdk_version=sdk_ver,
            target_basis=basis,
            decomposition_strategy=decomp_strategy,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_gate_count_estimated",
            res.get("oracle_decomposed_gate_count_estimated"),
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=(
                STATUS_ESTIMATED
                if res.get("oracle_decomposed_gate_count_estimated") is not None
                else STATUS_NOT_AVAILABLE
            ),
            decomposition_strategy=decomp_strategy,
            provenance={
                "estimation_method": (res.get("decomposition_report") or {})
                .get("pre_estimate", {})
                .get("estimation_method"),
                "rule_version": (res.get("decomposition_report") or {}).get(
                    "rule_version"
                ),
            },
        )
    )
    # Upper-bound status: proven only when estimation marked it as such.
    ub_val = res.get("oracle_decomposed_gate_count_upper_bound")
    ub_kind = str(
        res.get("oracle_decomposed_gate_count_upper_bound_kind")
        or (res.get("decomposition_report") or {})
        .get("pre_estimate", {})
        .get("upper_bound_kind")
        or "heuristic"
    ).lower()
    if ub_val is None:
        ub_status = STATUS_NOT_AVAILABLE
    elif ub_kind in ("proven", "proven_upper_bound", STATUS_PROVEN_UPPER_BOUND):
        ub_status = STATUS_PROVEN_UPPER_BOUND
    else:
        ub_status = STATUS_UPPER_BOUND  # heuristic / unproven (compat key)
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_gate_count_upper_bound",
            ub_val,
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=ub_status,
            decomposition_strategy=decomp_strategy,
            provenance={
                "note": (
                    "proven upper bound under atomic-gate decomposition rules"
                    if ub_status == STATUS_PROVEN_UPPER_BOUND
                    else "heuristic upper bound; not a proven mathematical bound"
                ),
                "upper_bound_kind": ub_kind,
                "rule_version": (res.get("decomposition_report") or {}).get(
                    "rule_version"
                ),
            },
        )
    )
    # Proven lower bound (partial expand measured gates, or complete measured).
    lb_val = res.get("oracle_decomposed_gate_count_lower_bound")
    lb_kind = str(
        res.get("oracle_decomposed_gate_count_lower_bound_kind")
        or (res.get("decomposition_report") or {})
        .get("gate_count", {})
        .get("lower_bound_kind")
        or ("proven" if lb_val is not None else "none")
    ).lower()
    if lb_val is None:
        lb_status = STATUS_NOT_AVAILABLE
    elif lb_kind in ("proven", "proven_lower_bound", STATUS_PROVEN_LOWER_BOUND):
        lb_status = STATUS_PROVEN_LOWER_BOUND
    else:
        lb_status = STATUS_ESTIMATED
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_gate_count_lower_bound",
            lb_val,
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=lb_status,
            decomposition_strategy=decomp_strategy,
            provenance={
                "note": (
                    "proven lower bound from expanded atomic gates / complete measure"
                    if lb_status == STATUS_PROVEN_LOWER_BOUND
                    else "lower bound without formal proof"
                ),
                "lower_bound_kind": lb_kind,
                "decomposition_status": (res.get("decomposition_report") or {}).get(
                    "status"
                ),
            },
        )
    )
    depth_lb = res.get("oracle_decomposed_depth_lower_bound")
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_depth_lower_bound",
            depth_lb,
            unit="depth",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=(
                STATUS_PROVEN_LOWER_BOUND
                if depth_lb is not None
                else STATUS_NOT_AVAILABLE
            ),
            decomposition_strategy=decomp_strategy,
            provenance={
                "note": "depth of partially/fully expanded circuit is a proven lower bound",
            },
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_1q_gate_count",
            res.get("decomposed_1q_gate_count"),
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            target_basis=basis,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposed_2q_gate_count",
            res.get("decomposed_2q_gate_count"),
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            target_basis=basis,
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "multi_controlled_gate_count",
            res.get("multi_controlled_gate_count"),
            unit="gates",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=(
                STATUS_MEASURED
                if res.get("multi_controlled_gate_count") is not None
                else STATUS_NOT_AVAILABLE
            ),
        )
    )
    metrics.append(
        _entry(
            RESOURCE_STAGE_DECOMPOSED,
            "decomposition_ancilla",
            res.get("workspace_qubits"),
            unit="qubits",
            sdk=sdk,
            sdk_version=sdk_ver,
            status=(
                STATUS_MEASURED
                if res.get("workspace_qubits") is not None
                else STATUS_NOT_AVAILABLE
            ),
        )
    )

    # Compiled（要求時のみ実測。未要求なら not_available）
    compiled_vals = res.get("compiled") or {}
    if (
        include_compiled
        and sdk == "qiskit"
        and getattr(syn, "circuit", None) is not None
    ):
        compiled_vals = dict(compiled_vals)
        compiled_vals.update(
            measure_compiled_resources_qiskit(
                syn.circuit,
                optimization_level=(
                    optimization_level if optimization_level is not None else 0
                ),
                basis_gates=list(target_basis) if target_basis else None,
            )
        )
    elif include_compiled and sdk == "pennylane":
        compiled_vals = dict(compiled_vals)
        compiled_vals.update(
            {
                "compiled_gate_count": None,
                "compiled_circuit_depth": None,
                "measurement_status": STATUS_UNSUPPORTED,
                "note": (
                    "PennyLane compiled-resource measurement is limited; "
                    "use decomposed IR metrics for cross-checks."
                ),
            }
        )

    opt_level = compiled_vals.get("optimization_level", optimization_level)
    compiled_basis = compiled_vals.get("target_basis") or target_basis
    compiled_status = str(
        compiled_vals.get("measurement_status") or STATUS_NOT_AVAILABLE
    )
    for name, unit in (
        ("compiled_gate_count", "gates"),
        ("compiled_circuit_depth", "depth"),
        ("total_qubits", "qubits"),
        ("ancilla_qubits", "qubits"),
        ("compilation_time_s", "s"),
    ):
        raw_key = name
        if name == "total_qubits":
            val = compiled_vals.get(
                "total_qubits",
                getattr(syn, "total_qubits", None) if include_compiled else None,
            )
        elif name == "ancilla_qubits":
            val = compiled_vals.get("ancilla_qubits")
        else:
            val = compiled_vals.get(raw_key)
        st = compiled_status
        if val is None and not include_compiled:
            st = STATUS_NOT_AVAILABLE
        elif val is None and compiled_status == STATUS_UNSUPPORTED:
            st = STATUS_UNSUPPORTED
        elif val is None:
            st = STATUS_NOT_AVAILABLE
        else:
            st = STATUS_MEASURED
        metrics.append(
            _entry(
                RESOURCE_STAGE_COMPILED,
                name,
                val,
                unit=unit,
                sdk=sdk,
                sdk_version=sdk_ver,
                status=st,
                target_basis=compiled_basis,
                optimization_level=int(opt_level) if opt_level is not None else None,
                decomposition_strategy=decomp_strategy,
                provenance={
                    "source": (
                        "compiled_measurement" if include_compiled else "not_requested"
                    )
                },
            )
        )

    comparable_key = {
        "resource_stage": None,  # 比較時に埋める
        "sdk_name": sdk,
        "target_basis": sorted(basis) if basis else None,
        "decomposition_strategy": decomp_strategy,
        "optimization_level": opt_level,
        "cardinality_synthesis": res.get("cardinality_synthesis"),
    }
    return ResourceSnapshot(
        sdk_name=sdk,
        sdk_version=sdk_ver,
        synthesis_strategy=strategy,
        cardinality_synthesis=res.get("cardinality_synthesis"),
        metrics=metrics,
        comparable_key=comparable_key,
        provenance={
            "oracle_construction": res.get("oracle_construction"),
            "build_time_s": res.get("build_time_s")
            or getattr(syn, "build_time_s", None),
            "classical_enumerations_during_synthesis": res.get(
                "classical_enumerations_during_synthesis", 0
            ),
            "ancilla_kind": res.get("ancilla_kind"),
            "search_space_qubits": res.get("search_space_qubits"),
            "decomposition_status": (res.get("decomposition_report") or {}).get(
                "status"
            ),
            "decomposition_limit_hit": (res.get("decomposition_report") or {}).get(
                "limit_hit"
            ),
            "budget_decision": res.get("budget_decision"),
        },
    )


def classify_bound_kind(kind: Optional[str]) -> str:
    """Normalize bound kind labels to proven / heuristic / unknown."""
    if kind is None:
        return "unknown"
    k = str(kind).strip().lower()
    if k in (
        "proven",
        "proven_upper_bound",
        "proven_lower_bound",
        "exact",
        "derived_exact",
    ):
        return "proven"
    if k in ("heuristic", "estimated", "upper_bound", "partial_estimated"):
        return "heuristic"
    return k or "unknown"


def evaluate_limit_against_resources(
    *,
    limit: Optional[int],
    measured: Optional[int],
    proven_upper: Optional[int],
    proven_lower: Optional[int],
    estimated: Optional[int] = None,
    heuristic_upper: Optional[int] = None,
) -> Dict[str, Any]:
    """数学的に妥当な予算判定（単一資源）。

    安全受理: measured≤B または proven_upper≤B
    安全拒否: measured>B または proven_lower>B
    それ以外: resource_unverified（推定のみ等）
    """
    if limit is None:
        return {
            "verdict": BUDGET_VERDICT_SKIPPED,
            "within_budget": None,
            "verified": False,
            "reason": "no_limit",
        }
    B = int(limit)
    if measured is not None:
        if int(measured) <= B:
            return {
                "verdict": BUDGET_VERDICT_ACCEPTED_MEASURED,
                "within_budget": True,
                "verified": True,
                "reason": f"measured={measured} <= limit={B}",
            }
        return {
            "verdict": BUDGET_VERDICT_REJECTED_MEASURED,
            "within_budget": False,
            "verified": True,
            "reason": f"measured={measured} > limit={B}",
        }
    if proven_lower is not None and int(proven_lower) > B:
        return {
            "verdict": BUDGET_VERDICT_REJECTED_PROVEN_LOWER,
            "within_budget": False,
            "verified": True,
            "reason": f"proven_lower_bound={proven_lower} > limit={B}",
        }
    if proven_upper is not None and int(proven_upper) <= B:
        return {
            "verdict": BUDGET_VERDICT_ACCEPTED_PROVEN_UPPER,
            "within_budget": True,
            "verified": True,
            "reason": f"proven_upper_bound={proven_upper} <= limit={B}",
        }
    # Heuristic upper / estimate alone cannot prove within or beyond budget.
    detail_parts = []
    if proven_upper is not None:
        detail_parts.append(f"proven_upper={proven_upper}")
    if proven_lower is not None:
        detail_parts.append(f"proven_lower={proven_lower}")
    if heuristic_upper is not None:
        detail_parts.append(f"heuristic_upper={heuristic_upper}")
    if estimated is not None:
        detail_parts.append(f"estimated={estimated}")
    return {
        "verdict": BUDGET_VERDICT_UNVERIFIED,
        "within_budget": None,
        "verified": False,
        "reason": (
            "insufficient verified evidence for limit={}; available: {}".format(
                B, ", ".join(detail_parts) if detail_parts else "none"
            )
        ),
    }


def measure_compiled_resources_qiskit(
    circuit: Any,
    *,
    optimization_level: int = 0,
    basis_gates: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Qiskit transpile による Compiled Resource（物理 QPU 固有値は含めない）。"""
    try:
        from qiskit import transpile
    except Exception as exc:  # noqa: BLE001
        raise ResourceContractError(
            f"Qiskit is required for compiled resource measurement: {exc}"
        ) from exc

    basis = list(basis_gates) if basis_gates else ["u3", "cx"]
    t0 = time.perf_counter()
    try:
        tc = transpile(
            circuit,
            basis_gates=basis,
            optimization_level=int(optimization_level),
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "measurement_status": STATUS_UNSUPPORTED,
            "error": f"{type(exc).__name__}: {exc}",
            "optimization_level": int(optimization_level),
            "target_basis": basis,
            "compilation_time_s": time.perf_counter() - t0,
        }
    elapsed = time.perf_counter() - t0
    return {
        "measurement_status": STATUS_MEASURED,
        "compiled_gate_count": int(tc.size()),
        "compiled_circuit_depth": int(tc.depth()),
        "total_qubits": int(tc.num_qubits),
        "ancilla_qubits": None,  # transpile 単体では論理 ancilla 境界を復元しない
        "optimization_level": int(optimization_level),
        "target_basis": basis,
        "compilation_time_s": elapsed,
        "backend": None,
        "connectivity": None,
        "note": (
            "Compiled via qiskit.transpile without a physical backend; "
            "not a Physical QPU resource measurement."
        ),
    }


def are_resources_comparable(
    a: ResourceSnapshot,
    b: ResourceSnapshot,
    *,
    resource_stage: str,
    require_same_sdk: bool = False,
) -> Dict[str, Any]:
    """段階・Basis・最適化条件に基づく機械的比較可能性判定。"""
    stage = normalize_resource_stage(resource_stage)
    reasons: List[str] = []
    if require_same_sdk and a.sdk_name != b.sdk_name:
        reasons.append(f"sdk mismatch: {a.sdk_name} vs {b.sdk_name}")

    if stage == RESOURCE_STAGE_LOGICAL:
        # Logical IR 段階: SDK が異なっても同一 Boolean 関数の論理資源として比較可
        # （ただし logical_gate_count の定義が SDK 依存の場合は注意）
        if a.comparable_key.get("cardinality_synthesis") != b.comparable_key.get(
            "cardinality_synthesis"
        ):
            # 比較は可能だが条件が異なることを記録
            reasons.append("cardinality_synthesis differs (still logical-comparable)")
        comparable = True
        caution = list(reasons)
        reasons = []
        return {
            "comparable": comparable,
            "resource_stage": stage,
            "reasons": reasons,
            "cautions": caution,
            "comparison_kind": "same_logical_ir",
        }

    if stage == RESOURCE_STAGE_DECOMPOSED:
        ba = a.comparable_key.get("target_basis")
        bb = b.comparable_key.get("target_basis")
        if ba is None or bb is None:
            reasons.append("missing target_basis/gate_basis on one or both snapshots")
        elif sorted(ba) != sorted(bb):
            reasons.append(f"basis mismatch: {ba} vs {bb}")
        if a.sdk_name != b.sdk_name:
            reasons.append(
                f"SDK-specific decomposition ({a.sdk_name} vs {b.sdk_name}); "
                "treat as different-basis SDK comparison unless bases match"
            )
        return {
            "comparable": len(reasons) == 0,
            "resource_stage": stage,
            "reasons": reasons,
            "cautions": [],
            "comparison_kind": (
                "same_decomposition_basis" if not reasons else "different_basis_or_sdk"
            ),
        }

    # compiled
    if a.sdk_name != b.sdk_name:
        reasons.append(f"sdk mismatch: {a.sdk_name} vs {b.sdk_name}")
    oa = a.comparable_key.get("optimization_level")
    ob = b.comparable_key.get("optimization_level")
    # look into metrics if needed
    if oa is None:
        m = a.get("compiled_gate_count", resource_stage=RESOURCE_STAGE_COMPILED)
        oa = m.optimization_level if m else None
    if ob is None:
        m = b.get("compiled_gate_count", resource_stage=RESOURCE_STAGE_COMPILED)
        ob = m.optimization_level if m else None
    if oa != ob:
        reasons.append(f"optimization_level mismatch: {oa} vs {ob}")
    ba = a.comparable_key.get("target_basis")
    bb = b.comparable_key.get("target_basis")
    ma = a.get("compiled_gate_count", resource_stage=RESOURCE_STAGE_COMPILED)
    mb = b.get("compiled_gate_count", resource_stage=RESOURCE_STAGE_COMPILED)
    if ba is None and ma is not None:
        ba = ma.target_basis
    if bb is None and mb is not None:
        bb = mb.target_basis
    if ba is None or bb is None:
        reasons.append("missing compiled target_basis")
    elif sorted(list(ba)) != sorted(list(bb)):
        reasons.append(f"compiled basis mismatch: {ba} vs {bb}")
    if ma is None or mb is None or ma.value is None or mb.value is None:
        reasons.append("compiled metrics not available on one or both snapshots")
    return {
        "comparable": len(reasons) == 0,
        "resource_stage": stage,
        "reasons": reasons,
        "cautions": [],
        "comparison_kind": (
            "same_backend_conditions"
            if not reasons
            else "incompatible_compiled_conditions"
        ),
    }


def compare_resource_snapshots(
    snapshots: Sequence[ResourceSnapshot],
    *,
    resource_stage: str,
    metric_name: str,
) -> Dict[str, Any]:
    """複数スナップショットの数値比較（不可比なら comparable=False で数値は保持）。"""
    stage = normalize_resource_stage(resource_stage)
    rows: List[Dict[str, Any]] = []
    for snap in snapshots:
        entry = snap.get(metric_name, resource_stage=stage)
        rows.append(
            {
                "sdk_name": snap.sdk_name,
                "sdk_version": snap.sdk_version,
                "synthesis_strategy": snap.synthesis_strategy,
                "metric_name": metric_name,
                "resource_stage": stage,
                "value": None if entry is None else entry.value,
                "measurement_status": (
                    None if entry is None else entry.measurement_status
                ),
                "target_basis": None if entry is None else entry.target_basis,
                "optimization_level": (
                    None if entry is None else entry.optimization_level
                ),
            }
        )
    pairwise: List[Dict[str, Any]] = []
    snaps = list(snapshots)
    for i in range(len(snaps)):
        for j in range(i + 1, len(snaps)):
            verdict = are_resources_comparable(snaps[i], snaps[j], resource_stage=stage)
            pairwise.append(
                {
                    "i": i,
                    "j": j,
                    "comparable": verdict["comparable"],
                    "comparison_kind": verdict["comparison_kind"],
                    "reasons": verdict["reasons"],
                    "left_value": rows[i]["value"],
                    "right_value": rows[j]["value"],
                }
            )
    return {
        "resource_stage": stage,
        "metric_name": metric_name,
        "rows": rows,
        "pairwise": pairwise,
        "all_comparable": all(p["comparable"] for p in pairwise) if pairwise else True,
    }


def attach_resource_contract_to_resources(
    resources: Dict[str, Any], snapshot: ResourceSnapshot
) -> Dict[str, Any]:
    """既存 resources dict に contract スナップショットを付与（破壊的でないコピー）。"""
    out = dict(resources)
    out["resource_contract"] = snapshot.to_dict()
    return out


__all__ = [
    "RESOURCE_STAGE_LOGICAL",
    "RESOURCE_STAGE_DECOMPOSED",
    "RESOURCE_STAGE_COMPILED",
    "SUPPORTED_RESOURCE_STAGES",
    "STATUS_MEASURED",
    "STATUS_ESTIMATED",
    "STATUS_DERIVED",
    "STATUS_DERIVED_EXACT",
    "STATUS_UPPER_BOUND",
    "STATUS_PROVEN_UPPER_BOUND",
    "STATUS_PROVEN_LOWER_BOUND",
    "STATUS_NOT_AVAILABLE",
    "STATUS_UNSUPPORTED",
    "SUPPORTED_MEASUREMENT_STATUS",
    "STATUS_STRENGTH",
    "BUDGET_VERDICT_ACCEPTED_MEASURED",
    "BUDGET_VERDICT_ACCEPTED_PROVEN_UPPER",
    "BUDGET_VERDICT_REJECTED_MEASURED",
    "BUDGET_VERDICT_REJECTED_PROVEN_LOWER",
    "BUDGET_VERDICT_UNVERIFIED",
    "BUDGET_VERDICT_BUDGET_EXCEEDED",
    "BUDGET_VERDICT_SKIPPED",
    "ResourceContractError",
    "ResourceMetricEntry",
    "ResourceSnapshot",
    "normalize_resource_stage",
    "snapshot_from_synthesis_result",
    "measure_compiled_resources_qiskit",
    "are_resources_comparable",
    "compare_resource_snapshots",
    "attach_resource_contract_to_resources",
    "classify_bound_kind",
    "evaluate_limit_against_resources",
]
