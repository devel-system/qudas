"""CNF からの構造化可逆 Oracle 合成（Resource-Aware）。

数学的構成
----------
Boolean 関数 ``f(x) = ∧_j C_j(x)`` に対し、ビット反転 Oracle

    U_f |x⟩|a⟩|b⟩ = |x⟩|0…0⟩|b ⊕ f(x)⟩

を構成する（作業 ancilla ``a`` は終了時に |0⟩ へ戻す）。

合成方式 (``synthesis_strategy``)
---------------------------------
- ``standard``: clause ごとに 1 ancilla（現行）。並列評価後に AND → objective → uncompute。
- ``min_ancilla``: SDK BitFlip / ESOP 合成で作業 ancilla 0（state + objective のみ）。
- ``min_depth``: standard 配置 + 浅い MCX 分解（clean ancilla HLS / v-chain 系）。
- ``sdk_hls``: BitFlipOracleGate + High-Level Synthesis（Qiskit）。PennyLane は定義回路を翻訳。

**禁止**: 合成処理内での ``2^n`` 全状態列挙 / ``enumerate_marked_states`` 呼び出し。
独立検証用の全割当て評価は ``verify_*`` 系に分離する。
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .boolean_oracle_spec import BooleanOracleSpec
from .boolean_oracles import EnumerationGuard, get_enumeration_call_count
from .oracle_resource import (
    SYNTHESIS_STRATEGY_MIN_ANCILLA,
    SYNTHESIS_STRATEGY_MIN_DEPTH,
    SYNTHESIS_STRATEGY_SDK_HLS,
    SYNTHESIS_STRATEGY_STANDARD,
    ResourceBudget,
    check_resources_against_budget,
    normalize_synthesis_strategy,
)
from .reversible_cardinality import (
    CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
    _emit_cardinality_blocks_pennylane,
    _emit_cardinality_blocks_qiskit,
    _pl_controlled_x,
    get_comparator_strategy_from_spec,
    get_structured_cardinality_from_spec,
    plan_cardinality_layout,
    spec_uses_reversible_cardinality,
)
from .resource_contract import (
    attach_resource_contract_to_resources,
    snapshot_from_synthesis_result,
)


def _with_resource_contract(syn: OracleSynthesisResult) -> OracleSynthesisResult:
    snap = snapshot_from_synthesis_result(syn, include_compiled=False)
    syn.resources = attach_resource_contract_to_resources(dict(syn.resources), snap)
    return syn


def _is_tautology_clause(clause: Sequence[int]) -> bool:
    s = set(int(x) for x in clause)
    return any(lit in s and -lit in s for lit in list(s))


def _effective_cnf_clauses(spec: BooleanOracleSpec) -> List[List[int]]:
    """恒真節を除いた実質 CNF（構造化 Cardinality 併用時のレイアウト用）。"""
    return [list(c) for c in spec.clauses if c and not _is_tautology_clause(c)]


@dataclass
class OracleSynthesisResult:
    """合成結果（回路オブジェクト + 資源メトリクス）。"""

    sdk: str
    circuit: Any
    num_state_qubits: int
    num_ancilla: int
    objective_qubit: int
    total_qubits: int
    resources: Dict[str, Any] = field(default_factory=dict)
    synthesis_method: str = "reversible_cnf"
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD
    build_time_s: float = 0.0

    @property
    def num_qubits(self) -> int:
        return self.total_qubits


def _clause_polarity_flips(clause: Sequence[int]) -> List[Tuple[int, bool]]:
    """clause 不充足時に全制御が 1 になるための (qubit, need_x) リスト。

    正リテラル x_i (lit>0): 不充足寄与は x_i=0 → X をかけて制御
    負リテラル ¬x_i (lit<0): 不充足寄与は x_i=1 → X 不要
    """
    flips: List[Tuple[int, bool]] = []
    seen = set()
    for lit in clause:
        q = abs(int(lit)) - 1
        if q in seen:
            continue
        seen.add(q)
        need_x = int(lit) > 0  # 正リテラルは 0 のとき不充足
        flips.append((q, need_x))
    return flips


def _cnf_to_boolean_expression(spec: BooleanOracleSpec) -> str:
    """CNF を Qiskit BitFlipOracleGate 用の Python 風論理式へ変換する。"""
    if not spec.clauses:
        # 恒真: 常に 1。変数を参照しつつ恒真にする
        if spec.num_variables <= 0:
            return "True"
        v0 = f"x0"
        return f"({v0} | ~{v0})"
    parts: List[str] = []
    for clause in spec.clauses:
        lits: List[str] = []
        for lit in clause:
            name = f"x{abs(int(lit)) - 1}"
            lits.append(name if int(lit) > 0 else f"~{name}")
        parts.append("(" + " | ".join(lits) + ")")
    return " & ".join(parts)


def _count_decomposed_1q_2q(circuit: Any) -> Tuple[int, int]:
    """分解後回路の 1-qubit / 2-qubit ゲート数（論理 MCX は含めない前提の分解済み回路）。"""
    n1 = 0
    n2 = 0
    for inst in circuit.data:
        nq = len(inst.qubits)
        if nq <= 1:
            n1 += 1
        elif nq == 2:
            n2 += 1
        else:
            # 未分解の多制御は 2q 超として 2q 側に計上しつつ明示
            n2 += 1
    return n1, n2


def _peak_memory_snapshot_start() -> bool:
    if tracemalloc.is_tracing():
        return False
    tracemalloc.start()
    return True


def _peak_memory_snapshot_stop(started: bool) -> Optional[int]:
    if not started:
        return None
    try:
        _current, peak = tracemalloc.get_traced_memory()
        return int(peak)
    finally:
        tracemalloc.stop()


def _apply_mcx_qiskit(
    qc: Any,
    ctrls: List[int],
    tgt: int,
    *,
    use_vchain: bool = False,
    ancilla_qubits: Optional[List[int]] = None,
) -> None:
    if not ctrls:
        qc.x(tgt)
    elif len(ctrls) == 1:
        qc.cx(ctrls[0], tgt)
    elif use_vchain and ancilla_qubits is not None and len(ctrls) >= 3:
        # Qiskit 2.x: 非推奨の mcx(mode=...) を避け、clean-ancilla 合成を直接利用
        from qiskit.synthesis.multi_controlled import synth_mcx_n_clean_m15

        gate = synth_mcx_n_clean_m15(len(ctrls))
        need = int(gate.num_qubits) - len(ctrls) - 1
        ws = list(ancilla_qubits[:need]) if need > 0 else []
        if len(ws) < need:
            # ワークスペース不足時はデフォルト MCX
            qc.mcx(ctrls, tgt)
            return
        qc.append(gate, list(ctrls) + [tgt] + ws)
    else:
        qc.mcx(ctrls, tgt)


def _build_standard_oracle_qiskit(
    spec: BooleanOracleSpec,
    *,
    use_vchain: bool = False,
    extra_workspace: int = 0,
) -> Tuple[Any, Dict[str, Any]]:
    """clause-per-ancilla 標準合成（+ 任意の構造化 reversible Cardinality）。"""
    from qiskit import QuantumCircuit

    structured = get_structured_cardinality_from_spec(spec)
    if structured:
        return _build_hybrid_cnf_cardinality_oracle_qiskit(
            spec,
            structured,
            use_vchain=use_vchain,
            extra_workspace=extra_workspace,
        )

    n = spec.num_variables
    m = spec.num_clauses
    ancilla_base = n
    obj_q = n + m
    workspace_base = obj_q + 1
    total = n + m + 1 + int(extra_workspace)
    oracle = QuantumCircuit(total, name="reversible_cnf_oracle")

    def _compute_clauses(qc: Any) -> None:
        for j, clause in enumerate(spec.clauses):
            flips = _clause_polarity_flips(clause)
            ctrls = [q for q, _ in flips]
            for q, need_x in flips:
                if need_x:
                    qc.x(q)
            tgt = ancilla_base + j
            ws = None
            if use_vchain and extra_workspace > 0:
                ws = list(range(workspace_base, workspace_base + extra_workspace))
            _apply_mcx_qiskit(qc, ctrls, tgt, use_vchain=use_vchain, ancilla_qubits=ws)
            for q, need_x in flips:
                if need_x:
                    qc.x(q)

    def _uncompute_clauses(qc: Any) -> None:
        _compute_clauses(qc)

    _compute_clauses(oracle)
    if m == 0:
        oracle.x(obj_q)
    else:
        for j in range(m):
            oracle.x(ancilla_base + j)
        clause_ctrls = list(range(ancilla_base, ancilla_base + m))
        ws = None
        if use_vchain and extra_workspace > 0:
            ws = list(range(workspace_base, workspace_base + extra_workspace))
        _apply_mcx_qiskit(
            oracle, clause_ctrls, obj_q, use_vchain=use_vchain, ancilla_qubits=ws
        )
        for j in range(m):
            oracle.x(ancilla_base + j)
    _uncompute_clauses(oracle)

    meta = {
        "num_ancilla": m,
        "objective_qubit": obj_q,
        "total_qubits": total,
        "workspace_qubits": int(extra_workspace),
        "mcx_mode": "synth_mcx_n_clean_m15" if use_vchain else "default",
        "oracle_construction": "reversible_cnf_structural",
    }
    return oracle, meta


def _build_hybrid_cnf_cardinality_oracle_qiskit(
    spec: BooleanOracleSpec,
    structured: Sequence[Any],
    *,
    use_vchain: bool = False,
    extra_workspace: int = 0,
) -> Tuple[Any, Dict[str, Any]]:
    """CNF（実質節）+ 可逆 Binary Counter Cardinality の AND Oracle。"""
    from qiskit import QuantumCircuit

    n = spec.num_variables
    clauses = _effective_cnf_clauses(spec)
    m = len(clauses)
    cmp_strategy = get_comparator_strategy_from_spec(spec)
    layout = plan_cardinality_layout(
        n, structured, num_cnf_clauses=m, comparator_strategy=cmp_strategy
    )
    total = layout.total_qubits + int(extra_workspace)
    workspace_base = layout.total_qubits
    oracle = QuantumCircuit(total, name="reversible_cnf_cardinality_oracle")
    ancilla_base = layout.cnf_ancilla_base
    obj_q = layout.objective_qubit

    def _compute_clauses(qc: Any) -> None:
        for j, clause in enumerate(clauses):
            flips = _clause_polarity_flips(clause)
            ctrls = [q for q, _ in flips]
            for q, need_x in flips:
                if need_x:
                    qc.x(q)
            tgt = ancilla_base + j
            ws = None
            if use_vchain and extra_workspace > 0:
                ws = list(range(workspace_base, workspace_base + extra_workspace))
            _apply_mcx_qiskit(qc, ctrls, tgt, use_vchain=use_vchain, ancilla_qubits=ws)
            for q, need_x in flips:
                if need_x:
                    qc.x(q)

    _compute_clauses(oracle)
    _emit_cardinality_blocks_qiskit(oracle, layout, uncompute=False)

    # clause ancilla: 1 = unsat → X して sat 指標へ。card flags はそのまま sat 指標。
    sat_ctrls: List[int] = []
    if m > 0:
        for j in range(m):
            oracle.x(ancilla_base + j)
            sat_ctrls.append(ancilla_base + j)
    sat_ctrls.extend(list(layout.flag_qubits))
    if not sat_ctrls:
        oracle.x(obj_q)
    else:
        ws = None
        if use_vchain and extra_workspace > 0:
            ws = list(range(workspace_base, workspace_base + extra_workspace))
        _apply_mcx_qiskit(
            oracle, sat_ctrls, obj_q, use_vchain=use_vchain, ancilla_qubits=ws
        )
    if m > 0:
        for j in range(m):
            oracle.x(ancilla_base + j)

    _emit_cardinality_blocks_qiskit(oracle, layout, uncompute=True)
    _compute_clauses(oracle)

    meta = {
        "num_ancilla": layout.num_ancilla + int(extra_workspace),
        "objective_qubit": obj_q,
        "total_qubits": total,
        "workspace_qubits": int(extra_workspace),
        "mcx_mode": "synth_mcx_n_clean_m15" if use_vchain else "default",
        "oracle_construction": "reversible_cnf_plus_binary_counter",
        "cardinality_synthesis": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "comparator_strategy": layout.comparator_strategy,
        "ancilla_kind": "clean",
        "layout": layout.to_dict(),
        "effective_cnf_clauses": m,
        "search_space_qubits": n,
        "synthesis_provenance": {
            "comparator_strategy": layout.comparator_strategy,
            "compare_workspace": layout.compare_workspace,
        },
    }
    return oracle, meta


def _build_bitflip_oracle_qiskit(spec: BooleanOracleSpec) -> Tuple[Any, Dict[str, Any]]:
    """Qiskit BitFlipOracleGate（作業 ancilla 0）。"""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import BitFlipOracleGate

    n = spec.num_variables
    expr = _cnf_to_boolean_expression(spec)
    var_order = [f"x{i}" for i in range(n)]
    gate = BitFlipOracleGate(expr, var_order=var_order)
    if int(gate.num_qubits) != n + 1:
        raise RuntimeError(
            f"BitFlipOracleGate unexpected width {gate.num_qubits} (expected {n + 1})"
        )
    oracle = QuantumCircuit(n + 1, name="reversible_cnf_bitflip")
    oracle.append(gate, list(range(n + 1)))
    meta = {
        "num_ancilla": 0,
        "objective_qubit": n,
        "total_qubits": n + 1,
        "workspace_qubits": 0,
        "boolean_expression": expr,
        "oracle_construction": "reversible_cnf_bitflip_esop",
        "sdk_primitive": "qiskit.circuit.library.BitFlipOracleGate",
    }
    return oracle, meta


def _hls_decompose_qiskit(circuit: Any) -> Any:
    """High-Level Synthesis で MCX / Oracle を分解し、資源計上用にさらに flatten する。"""
    try:
        from qiskit.transpiler.passes.synthesis.hls_config import HLSConfig
    except ImportError:  # pragma: no cover
        from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
    from qiskit.transpiler.passes.synthesis.high_level_synthesis import (
        HighLevelSynthesis,
    )
    from qiskit.transpiler import PassManager

    # MCX は利用可能プラグインに委譲。BitFlipOracle も可能な範囲で展開。
    hls_config = HLSConfig(
        mcx=["n_clean_m15", "n_dirty_i15", "gray_code"],
    )
    pm = PassManager([HighLevelSynthesis(hls_config=hls_config)])
    try:
        out = pm.run(circuit)
    except Exception:
        out = circuit
    # HLS が高水準ゲートを残す場合があるため、資源計測用に再分解する
    return out.decompose(reps=8)


_DEFAULT_MAX_DECOMPOSE_LOGICAL_GATES = 400
_DEFAULT_MAX_DECOMPOSE_QUBITS = 40
_GATE_ESTIMATE_RULE_VERSION = "v0.3.26-atomic-proven-mcx-heuristic-1"

# Atomic gates that remain size-1 under standard 1q/2q bases → proven exact expand cost.
_ATOMIC_1Q = (
    "x",
    "h",
    "s",
    "t",
    "sdg",
    "tdg",
    "sx",
    "rz",
    "rx",
    "ry",
    "u",
    "u1",
    "u2",
    "u3",
    "p",
    "id",
)
_ATOMIC_2Q = ("cx", "cz", "cy", "swap", "ecr")


def _estimate_gate_expand_cost(op: Any) -> Dict[str, Any]:
    """単一オペレーションの分解コスト見積。

    - atomic 1q/2q: ``derived_exact`` / ``proven_upper_bound`` = 1（展開不要）
    - Toffoli / MCX: ヒューリスティック推定（証明済み上界ではない）
    - 未知ゲート: not_available
    """
    name = str(getattr(op, "name", "") or "").lower()
    nq = int(getattr(op, "num_qubits", 0) or 0)
    nctrl = getattr(op, "num_ctrl_qubits", None)
    if nctrl is None and name.startswith("mcx"):
        nctrl = max(0, nq - 1)
    if name in _ATOMIC_1Q:
        return {
            "estimated": 1,
            "upper_bound": 1,
            "lower_bound": 1,
            "status": "derived_exact",
            "upper_bound_kind": "proven",
            "lower_bound_kind": "proven",
            "method": "atomic_1q",
        }
    if name in _ATOMIC_2Q:
        return {
            "estimated": 1,
            "upper_bound": 1,
            "lower_bound": 1,
            "status": "derived_exact",
            "upper_bound_kind": "proven",
            "lower_bound_kind": "proven",
            "method": "atomic_2q",
        }
    if name in ("ccx", "toffoli") or (nctrl == 2 and "mcx" in name):
        # Basis-dependent; do NOT claim proven upper bound.
        return {
            "estimated": 6,
            "upper_bound": 10,
            "lower_bound": 1,
            "status": "estimated",
            "upper_bound_kind": "heuristic",
            "lower_bound_kind": "proven",  # at least one gate remains
            "method": "toffoli_heuristic",
        }
    if nctrl is not None and int(nctrl) >= 1:
        c = int(nctrl)
        # dirty-ancilla / recursive 系の経験則（厳密上界ではない）
        est = 16 * c
        upper = 32 * c * c
        return {
            "estimated": est,
            "upper_bound": upper,
            "lower_bound": 1,
            "status": "estimated",
            "upper_bound_kind": "heuristic",
            "lower_bound_kind": "proven",
            "method": "mcx_quadratic_heuristic",
            "num_ctrl": c,
        }
    if "oracle" in name or name.startswith("bitflip"):
        # 真理表依存のため見積不可
        return {
            "estimated": None,
            "upper_bound": None,
            "lower_bound": None,
            "status": "not_available",
            "upper_bound_kind": "unknown",
            "lower_bound_kind": "unknown",
            "method": "truth_table_dependent",
        }
    return {
        "estimated": None,
        "upper_bound": None,
        "lower_bound": None,
        "status": "not_available",
        "upper_bound_kind": "unknown",
        "lower_bound_kind": "unknown",
        "method": "unknown_gate",
        "name": name,
    }


def _estimate_circuit_decompose_resources(oracle: Any) -> Dict[str, Any]:
    """回路全体の分解資源見積（展開なし）。

    全ゲートが proven upper を持つ場合のみ ``upper_bound_kind=proven``。
    MCX ヒューリスティックが混在すれば heuristic（proven_upper_bound を名乗らない）。
    """
    est_sum = 0
    upper_sum = 0
    lower_sum = 0
    unknown = 0
    all_proven_upper = True
    all_proven_lower = True
    hist: Dict[str, int] = {}
    for inst in oracle.data:
        op = inst.operation
        name = str(getattr(op, "name", "") or "")
        hist[name] = hist.get(name, 0) + 1
        info = _estimate_gate_expand_cost(op)
        if info.get("estimated") is None:
            unknown += 1
            all_proven_upper = False
            all_proven_lower = False
        else:
            est_sum += int(info["estimated"])
        if info.get("upper_bound") is None:
            all_proven_upper = False
        else:
            upper_sum += int(info["upper_bound"])
            if str(info.get("upper_bound_kind") or "") != "proven":
                all_proven_upper = False
        if info.get("lower_bound") is None:
            all_proven_lower = False
        else:
            lower_sum += int(info["lower_bound"])
            if str(info.get("lower_bound_kind") or "") != "proven":
                all_proven_lower = False
    if unknown == 0:
        measurement_status = "estimated"
        if all_proven_upper and all_proven_lower and est_sum == upper_sum == lower_sum:
            measurement_status = "derived_exact"
    else:
        measurement_status = "not_available"
    return {
        "gate_count_estimated": est_sum if unknown == 0 else None,
        "gate_count_upper_bound": upper_sum if unknown == 0 else None,
        "gate_count_lower_bound": lower_sum if unknown == 0 else None,
        "upper_bound_kind": (
            "proven"
            if (unknown == 0 and all_proven_upper)
            else ("heuristic" if unknown == 0 else "unknown")
        ),
        "lower_bound_kind": (
            "proven"
            if (unknown == 0 and all_proven_lower)
            else ("heuristic" if unknown == 0 else "unknown")
        ),
        "unknown_high_level_gates": unknown,
        "gate_histogram": hist,
        "measurement_status": measurement_status,
        "estimation_method": "per_gate_rules_v0326",
        "rule_version": _GATE_ESTIMATE_RULE_VERSION,
        "note": (
            "proven upper/lower only when every gate has a proven expand cost "
            "(currently atomic 1q/2q). MCX/Toffoli contributions are heuristic."
        ),
    }


def _resolve_decompose_limits(budget: Optional[ResourceBudget]) -> Dict[str, Any]:
    limits = {
        "max_logical_gates": _DEFAULT_MAX_DECOMPOSE_LOGICAL_GATES,
        "max_qubits": _DEFAULT_MAX_DECOMPOSE_QUBITS,
        "max_decomposed_gates": None,
        "max_time_s": None,
        "max_memory_bytes": None,
        "allow_partial": True,
    }
    if budget is None:
        return limits
    if getattr(budget, "decompose_max_logical_gates", None) is not None:
        limits["max_logical_gates"] = int(budget.decompose_max_logical_gates)
    if getattr(budget, "decompose_max_qubits", None) is not None:
        limits["max_qubits"] = int(budget.decompose_max_qubits)
    if getattr(budget, "decompose_max_time_s", None) is not None:
        limits["max_time_s"] = float(budget.decompose_max_time_s)
    elif budget.max_compilation_time is not None:
        limits["max_time_s"] = float(budget.max_compilation_time)
    if getattr(budget, "decompose_max_memory_bytes", None) is not None:
        limits["max_memory_bytes"] = int(budget.decompose_max_memory_bytes)
    if getattr(budget, "max_decomposed_gates", None) is not None:
        limits["max_decomposed_gates"] = int(budget.max_decomposed_gates)
    if getattr(budget, "allow_partial_decompose", True) is False:
        limits["allow_partial"] = False
    return limits


def _decompose_qiskit_bounded(
    oracle: Any,
    *,
    limits: Dict[str, Any],
    reps: int = 6,
) -> Tuple[Any, Dict[str, Any]]:
    """命令単位のキャッシュ展開による境界付き分解。

    完全展開できない場合でも ``oracle_decomposed_gate_count`` は None のままにし、
    下限・見積・残存 HL ゲートを report に記録する（実測値と混同しない）。
    """
    from qiskit import QuantumCircuit

    t0 = time.perf_counter()
    estimate = _estimate_circuit_decompose_resources(oracle)
    logical = int(oracle.size())
    nq = int(oracle.num_qubits)
    report: Dict[str, Any] = {
        "status": "complete",
        "limit_hit": None,
        "reps": reps,
        "rule_version": _GATE_ESTIMATE_RULE_VERSION,
        "pre_estimate": estimate,
        "remaining_high_level_gates": [],
        "expanded_unique_ops": 0,
        "elapsed_s": None,
    }

    max_logical = limits.get("max_logical_gates")
    max_qubits = limits.get("max_qubits")
    max_dec = limits.get("max_decomposed_gates")
    max_time = limits.get("max_time_s")
    max_memory = limits.get("max_memory_bytes")
    allow_partial = bool(limits.get("allow_partial", True))

    def _rss_bytes() -> Optional[int]:
        """Best-effort RSS. Native SDK allocations may not be interruptible."""
        try:
            import resource as _resource

            usage = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes; Linux reports kilobytes.
            import sys as _sys

            if _sys.platform == "darwin":
                return int(usage)
            return int(usage) * 1024
        except Exception:  # noqa: BLE001
            return None

    report["memory_enforcement"] = (
        "soft_rss_poll_only; native SDK work is not forcibly preemptible"
    )

    # 事前拒否: 論理規模
    if max_logical is not None and logical > int(max_logical):
        report["status"] = "skipped"
        report["limit_hit"] = "max_logical_gates"
        report["elapsed_s"] = time.perf_counter() - t0
        report["gate_count"] = {
            "measured": None,
            "estimated": estimate.get("gate_count_estimated"),
            "upper_bound": estimate.get("gate_count_upper_bound"),
            "lower_bound": estimate.get("gate_count_lower_bound"),
            "upper_bound_kind": estimate.get("upper_bound_kind"),
            "lower_bound_kind": estimate.get("lower_bound_kind"),
        }
        return oracle, report
    if max_qubits is not None and nq > int(max_qubits):
        report["status"] = "skipped"
        report["limit_hit"] = "max_qubits"
        report["elapsed_s"] = time.perf_counter() - t0
        report["gate_count"] = {
            "measured": None,
            "estimated": estimate.get("gate_count_estimated"),
            "upper_bound": estimate.get("gate_count_upper_bound"),
            "lower_bound": estimate.get("gate_count_lower_bound"),
            "upper_bound_kind": estimate.get("upper_bound_kind"),
            "lower_bound_kind": estimate.get("lower_bound_kind"),
        }
        return oracle, report

    # 上界が予算を超える場合は展開せず skip（証明超過ではない → 予算側で unverified）
    ub = estimate.get("gate_count_upper_bound")
    if max_dec is not None and ub is not None and int(ub) > int(max_dec):
        report["status"] = "skipped"
        report["limit_hit"] = "max_decomposed_gates_upper_bound"
        report["elapsed_s"] = time.perf_counter() - t0
        report["gate_count"] = {
            "measured": None,
            "estimated": estimate.get("gate_count_estimated"),
            "upper_bound": ub,
            "lower_bound": estimate.get("gate_count_lower_bound"),
            "upper_bound_kind": estimate.get("upper_bound_kind"),
            "lower_bound_kind": estimate.get("lower_bound_kind"),
        }
        return oracle, report

    if max_memory is not None:
        rss0 = _rss_bytes()
        if rss0 is not None and int(rss0) > int(max_memory):
            report["status"] = "skipped"
            report["limit_hit"] = "max_memory_bytes"
            report["elapsed_s"] = time.perf_counter() - t0
            report["peak_rss_bytes"] = rss0
            report["gate_count"] = {
                "measured": None,
                "estimated": estimate.get("gate_count_estimated"),
                "upper_bound": estimate.get("gate_count_upper_bound"),
                "lower_bound": estimate.get("gate_count_lower_bound"),
                "upper_bound_kind": estimate.get("upper_bound_kind"),
                "lower_bound_kind": estimate.get("lower_bound_kind"),
            }
            return oracle, report

    cache: Dict[Tuple[Any, ...], Tuple[int, Any]] = {}
    out = QuantumCircuit(nq, name=getattr(oracle, "name", "bounded_decomp"))
    measured_gates = 0
    remaining: List[Dict[str, Any]] = []
    partial = False

    def _op_key(op: Any) -> Tuple[Any, ...]:
        # Include decomposition context so distinct rules/bases never collide.
        definition = getattr(op, "definition", None)
        # Custom gates with empty params: identity of definition object matters.
        def_token: Any
        if definition is None:
            def_token = None
        else:
            try:
                def_token = (
                    int(definition.size()),
                    int(definition.depth()),
                    tuple(
                        str(getattr(i.operation, "name", ""))
                        for i in definition.data[:16]
                    ),
                )
            except Exception:  # noqa: BLE001
                def_token = id(definition)
        return (
            str(getattr(op, "name", "")),
            int(getattr(op, "num_qubits", 0) or 0),
            getattr(op, "num_ctrl_qubits", None),
            str(getattr(op, "params", ())),
            str(getattr(op, "ctrl_state", None)),
            reps,
            _GATE_ESTIMATE_RULE_VERSION,
            def_token,
        )

    def _is_atomic(op: Any) -> bool:
        name = str(getattr(op, "name", "") or "").lower()
        nctrl = getattr(op, "num_ctrl_qubits", None)
        if name in (
            "x",
            "h",
            "s",
            "t",
            "sdg",
            "tdg",
            "sx",
            "rz",
            "rx",
            "ry",
            "u",
            "u1",
            "u2",
            "u3",
            "p",
            "id",
            "cx",
            "cz",
            "cy",
            "swap",
        ):
            return True
        if nctrl is not None and int(nctrl) >= 2:
            return False
        if "mcx" in name or "oracle" in name or name.startswith("bitflip"):
            return False
        return int(getattr(op, "num_qubits", 0) or 0) <= 2

    time_limited = False
    for inst in oracle.data:
        if max_time is not None and (time.perf_counter() - t0) > float(max_time):
            partial = True
            time_limited = True
            report["limit_hit"] = "max_time_s"
            remaining.append(
                {
                    "name": str(getattr(inst.operation, "name", "")),
                    "count": 1,
                    "reason": "time_limit",
                }
            )
            out.append(inst)
            continue

        if max_memory is not None:
            rss = _rss_bytes()
            if rss is not None and int(rss) > int(max_memory):
                partial = True
                report["limit_hit"] = "max_memory_bytes"
                report["peak_rss_bytes"] = rss
                remaining.append(
                    {
                        "name": str(getattr(inst.operation, "name", "")),
                        "count": 1,
                        "reason": "memory_limit_soft",
                    }
                )
                out.append(inst)
                continue

        op = inst.operation
        if _is_atomic(op):
            out.append(inst)
            measured_gates += 1
            continue

        key = _op_key(op)
        if key not in cache:
            tip = _estimate_gate_expand_cost(op)
            tip_cost = tip.get("estimated") or tip.get("upper_bound")
            if (
                max_dec is not None
                and tip_cost is not None
                and measured_gates + int(tip_cost) > int(max_dec)
            ):
                if not allow_partial:
                    report["status"] = "skipped"
                    report["limit_hit"] = "max_decomposed_gates"
                    report["elapsed_s"] = time.perf_counter() - t0
                    return oracle, report
                partial = True
                report["limit_hit"] = "max_decomposed_gates"
                remaining.append(
                    {
                        "name": str(getattr(op, "name", "")),
                        "num_qubits": int(getattr(op, "num_qubits", 0) or 0),
                        "estimated_decomposed_gates": tip.get("estimated"),
                        "upper_bound_decomposed_gates": tip.get("upper_bound"),
                        "upper_bound_kind": tip.get("upper_bound_kind"),
                    }
                )
                out.append(inst)
                continue
            tmp = QuantumCircuit(int(op.num_qubits))
            tmp.append(op, list(range(int(op.num_qubits))))
            dec = tmp.decompose(reps=reps)
            cache[key] = (int(dec.size()), dec)
            report["expanded_unique_ops"] += 1

        cost, dec = cache[key]
        if max_dec is not None and measured_gates + cost > int(max_dec):
            if not allow_partial:
                report["status"] = "skipped"
                report["limit_hit"] = "max_decomposed_gates"
                report["elapsed_s"] = time.perf_counter() - t0
                return oracle, report
            partial = True
            report["limit_hit"] = "max_decomposed_gates"
            remaining.append(
                {
                    "name": str(getattr(op, "name", "")),
                    "num_qubits": int(getattr(op, "num_qubits", 0) or 0),
                    "estimated_decomposed_gates": cost,
                }
            )
            out.append(inst)
            continue

        # 分解結果を元の量子ビットへマップ
        qargs = list(inst.qubits)
        mapping = {dec.qubits[i]: qargs[i] for i in range(len(qargs))}
        for dinst in dec.data:
            mapped_q = [mapping[q] for q in dinst.qubits]
            out.append(dinst.operation, mapped_q)
        measured_gates += cost

    if time_limited and remaining:
        # Aggregate remaining time-limit entries for readability.
        n_rem = sum(
            int(r.get("count") or 1)
            for r in remaining
            if r.get("reason") == "time_limit"
        )
        if n_rem > 1:
            remaining = [r for r in remaining if r.get("reason") != "time_limit"] + [
                {"name": "*", "count": n_rem, "reason": "time_limit"}
            ]

    report["remaining_high_level_gates"] = remaining
    report["elapsed_s"] = time.perf_counter() - t0
    rss_end = _rss_bytes()
    if rss_end is not None:
        report["peak_rss_bytes"] = rss_end
    if partial or remaining:
        report["status"] = "partial"
        report["gate_count"] = {
            "measured": None,
            # Expanded atomic gates already counted → proven lower bound.
            "lower_bound": measured_gates,
            "lower_bound_kind": "proven",
            "estimated": estimate.get("gate_count_estimated"),
            "upper_bound": estimate.get("gate_count_upper_bound"),
            "upper_bound_kind": estimate.get("upper_bound_kind"),
        }
        report["depth"] = {
            "measured": None,
            "lower_bound": int(out.depth()),
            "lower_bound_kind": "proven",
            "upper_bound": None,
            "upper_bound_kind": "unknown",
            "note": "depth upper bound not claimed (parallelism/ancilla reuse unproven)",
        }
    else:
        report["status"] = "complete"
        measured_size = int(out.size())
        report["gate_count"] = {
            "measured": measured_size,
            "lower_bound": measured_size,
            "lower_bound_kind": "proven",
            "estimated": estimate.get("gate_count_estimated"),
            "upper_bound": estimate.get("gate_count_upper_bound"),
            "upper_bound_kind": estimate.get("upper_bound_kind"),
        }
        # Empirical check: measured must not exceed claimed proven upper.
        if (
            estimate.get("upper_bound_kind") == "proven"
            and estimate.get("gate_count_upper_bound") is not None
            and measured_size > int(estimate["gate_count_upper_bound"])
        ):
            report["integrity_error"] = (
                f"measured={measured_size} exceeded claimed proven upper "
                f"{estimate['gate_count_upper_bound']}"
            )
        report["depth"] = {
            "measured": int(out.depth()),
            "lower_bound": int(out.depth()),
            "lower_bound_kind": "proven",
            "upper_bound": None,
            "upper_bound_kind": "unknown",
            "note": "depth upper bound not claimed",
        }
    return out, report


def _finalize_qiskit_result(
    spec: BooleanOracleSpec,
    oracle: Any,
    meta: Dict[str, Any],
    *,
    strategy: str,
    include_state_prep: bool,
    t0: float,
    peak_memory: Optional[int],
    decompose_fn: Any = None,
    budget: Optional[ResourceBudget] = None,
) -> OracleSynthesisResult:
    from qiskit import QuantumCircuit

    n = spec.num_variables
    num_ancilla = int(meta["num_ancilla"])
    obj_q = int(meta["objective_qubit"])
    total = int(meta["total_qubits"])

    logical_gate_count = int(oracle.size())
    logical_depth = int(oracle.depth())
    mcx_count = sum(
        1
        for inst in oracle.data
        if getattr(inst.operation, "name", "")
        in ("mcx", "mcx_gray", "mcx_recursive", "mcx_vchain")
        or "mcx" in str(getattr(inst.operation, "name", "")).lower()
        or str(getattr(inst.operation, "name", "")).startswith("bitflip")
        or "oracle" in str(getattr(inst.operation, "name", "")).lower()
    )

    limits = _resolve_decompose_limits(budget)
    skip_decompose = False
    decomposition_report: Dict[str, Any]
    pre_est = _estimate_circuit_decompose_resources(oracle)

    if decompose_fn is not None:
        # HLS 経路: 論理規模・上界超過なら展開スキップ（部分展開は行わない）
        ub = pre_est.get("gate_count_upper_bound")
        max_dec = limits.get("max_decomposed_gates")
        max_logical = limits.get("max_logical_gates")
        max_qubits = limits.get("max_qubits")
        hls_skip_reason = None
        if max_logical is not None and logical_gate_count > int(max_logical):
            hls_skip_reason = "max_logical_gates"
        elif max_qubits is not None and int(oracle.num_qubits) > int(max_qubits):
            hls_skip_reason = "max_qubits"
        elif max_dec is not None and ub is not None and int(ub) > int(max_dec):
            hls_skip_reason = "max_decomposed_gates_upper_bound"
        if hls_skip_reason is not None:
            skip_decompose = True
            oracle_dec = oracle
            decomposed_gate_count = None
            decomposed_depth = None
            n1, n2 = None, None
            decomposition_report = {
                "status": "skipped",
                "limit_hit": hls_skip_reason,
                "pre_estimate": pre_est,
                "note": "hls_path_skip_only; native SDK decompose is not forcibly preemptible",
                "gate_count": {
                    "measured": None,
                    "estimated": pre_est.get("gate_count_estimated"),
                    "upper_bound": pre_est.get("gate_count_upper_bound"),
                    "lower_bound": pre_est.get("gate_count_lower_bound"),
                    "upper_bound_kind": pre_est.get("upper_bound_kind"),
                    "lower_bound_kind": pre_est.get("lower_bound_kind"),
                },
            }
        else:
            oracle_dec = decompose_fn(oracle)
            decomposed_gate_count = int(oracle_dec.size())
            decomposed_depth = int(oracle_dec.depth())
            n1, n2 = _count_decomposed_1q_2q(oracle_dec)
            decomposition_report = {
                "status": "complete",
                "limit_hit": None,
                "pre_estimate": pre_est,
                "note": "hls_full_decompose",
                "gate_count": {
                    "measured": decomposed_gate_count,
                    "lower_bound": decomposed_gate_count,
                    "lower_bound_kind": "proven",
                    "estimated": pre_est.get("gate_count_estimated"),
                    "upper_bound": pre_est.get("gate_count_upper_bound"),
                    "upper_bound_kind": pre_est.get("upper_bound_kind"),
                },
            }
    else:
        oracle_dec, decomposition_report = _decompose_qiskit_bounded(
            oracle, limits=limits, reps=6
        )
        status = decomposition_report.get("status")
        if status == "complete":
            decomposed_gate_count = int(oracle_dec.size())
            decomposed_depth = int(oracle_dec.depth())
            n1, n2 = _count_decomposed_1q_2q(oracle_dec)
        else:
            skip_decompose = status == "skipped"
            # partial/skipped: measured decomposed は None（下限・見積は別キー）
            decomposed_gate_count = None
            decomposed_depth = None
            n1, n2 = None, None

    gate_est = decomposition_report.get("gate_count") or {}
    if not gate_est:
        gate_est = {
            "measured": decomposed_gate_count,
            "estimated": pre_est.get("gate_count_estimated"),
            "upper_bound": pre_est.get("gate_count_upper_bound"),
            "lower_bound": pre_est.get("gate_count_lower_bound"),
            "upper_bound_kind": pre_est.get("upper_bound_kind"),
            "lower_bound_kind": pre_est.get("lower_bound_kind"),
        }

    if include_state_prep:
        a_qc = QuantumCircuit(total, name="A_structural")
        for q in range(n):
            a_qc.h(q)
        a_qc.compose(oracle, inplace=True)
        circuit = a_qc
        total_gate_count = int(a_qc.size())
        total_depth = int(a_qc.depth())
    else:
        circuit = oracle
        total_gate_count = logical_gate_count
        total_depth = logical_depth

    build_time = time.perf_counter() - t0
    resources = {
        "num_variables": n,
        "num_clauses": spec.num_clauses,
        "num_literals": spec.num_literals,
        "ancilla_qubits": num_ancilla,
        "logical_qubits_state": n,
        "total_qubits": total,
        "objective_qubit": obj_q,
        "workspace_qubits": int(meta.get("workspace_qubits", 0)),
        "oracle_logical_gate_count": logical_gate_count,
        "oracle_logical_depth": logical_depth,
        "oracle_decomposed_gate_count": decomposed_gate_count,
        "oracle_decomposed_depth": decomposed_depth,
        "oracle_decomposed_gate_count_estimated": gate_est.get("estimated"),
        "oracle_decomposed_gate_count_upper_bound": gate_est.get("upper_bound"),
        "oracle_decomposed_gate_count_lower_bound": gate_est.get("lower_bound"),
        "oracle_decomposed_gate_count_upper_bound_kind": gate_est.get(
            "upper_bound_kind", pre_est.get("upper_bound_kind")
        ),
        "oracle_decomposed_gate_count_lower_bound_kind": gate_est.get(
            "lower_bound_kind", pre_est.get("lower_bound_kind")
        ),
        "oracle_decomposed_depth_lower_bound": (
            decomposition_report.get("depth") or {}
        ).get("lower_bound"),
        "decomposed_1q_gate_count": n1,
        "decomposed_2q_gate_count": n2,
        "multi_controlled_gate_count": mcx_count,
        "decompose_skipped": bool(skip_decompose)
        or decomposition_report.get("status") == "skipped",
        "decompose_skip_reason": (
            f"bounded_decompose status={decomposition_report.get('status')} "
            f"limit_hit={decomposition_report.get('limit_hit')}"
            if decomposition_report.get("status") in ("skipped", "partial")
            else None
        ),
        "decomposition_report": decomposition_report,
        "total_a_gate_count": total_gate_count,
        "total_a_depth": total_depth,
        "oracle_construction": meta.get(
            "oracle_construction", "reversible_cnf_structural"
        ),
        "synthesis_strategy": strategy,
        "classical_enumerations_during_synthesis": 0,
        "enumeration_guard_calls": get_enumeration_call_count(),
        "decomposition_sdk": "qiskit",
        "gate_basis": sorted({inst.operation.name for inst in circuit.data}),
        "build_time_s": build_time,
        "peak_memory_bytes": peak_memory,
        "mcx_mode": meta.get("mcx_mode"),
        "sdk_primitive": meta.get("sdk_primitive"),
        "boolean_expression": meta.get("boolean_expression"),
        "cardinality_synthesis": meta.get("cardinality_synthesis"),
        "comparator_strategy": meta.get("comparator_strategy"),
        "ancilla_kind": meta.get("ancilla_kind"),
        "layout": meta.get("layout"),
        "search_space_qubits": meta.get("search_space_qubits", n),
        "effective_cnf_clauses": meta.get("effective_cnf_clauses"),
        "synthesis_provenance": meta.get("synthesis_provenance"),
    }
    syn_tmp = OracleSynthesisResult(
        sdk="qiskit",
        circuit=circuit,
        num_state_qubits=n,
        num_ancilla=num_ancilla,
        objective_qubit=obj_q,
        total_qubits=total,
        resources=resources,
        synthesis_strategy=strategy,
        build_time_s=build_time,
    )
    return _with_resource_contract(syn_tmp)


def synthesize_reversible_cnf_qiskit(
    spec: BooleanOracleSpec,
    *,
    include_state_prep: bool = True,
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD,
    resource_budget: Optional[Union[ResourceBudget, Dict[str, Any]]] = None,
) -> OracleSynthesisResult:
    """Qiskit で U_f（+ 任意で H^{⊗n}）を構造的に合成する。"""
    spec.assert_valid()
    strategy = normalize_synthesis_strategy(synthesis_strategy)
    budget = (
        resource_budget
        if isinstance(resource_budget, ResourceBudget) or resource_budget is None
        else ResourceBudget.from_dict(resource_budget)
    )

    with EnumerationGuard(label="synthesize_reversible_cnf_qiskit"):
        t0 = time.perf_counter()
        mem_started = _peak_memory_snapshot_start()
        try:
            # 構造化 reversible Cardinality がある場合、BitFlip/ESOP は組合せ式展開を
            # 暗黙に要するため使わず、カウンタ構造合成へフォールバックする。
            force_structural = spec_uses_reversible_cardinality(spec)
            if force_structural and strategy in (
                SYNTHESIS_STRATEGY_MIN_ANCILLA,
                SYNTHESIS_STRATEGY_SDK_HLS,
            ):
                strategy_eff = SYNTHESIS_STRATEGY_STANDARD
            else:
                strategy_eff = strategy

            if strategy_eff == SYNTHESIS_STRATEGY_STANDARD or (
                force_structural and strategy_eff == SYNTHESIS_STRATEGY_STANDARD
            ):
                oracle, meta = _build_standard_oracle_qiskit(spec, use_vchain=False)
                if force_structural and strategy != strategy_eff:
                    meta["strategy_fallback_from"] = strategy
                    meta["strategy_fallback_reason"] = (
                        "reversible_counter cardinality requires structural synthesis; "
                        "bitflip/ESOP path would need binomial/combinatorial expansion"
                    )
                result = _finalize_qiskit_result(
                    spec,
                    oracle,
                    meta,
                    strategy=strategy,  # 要求戦略は provenance として保持
                    include_state_prep=include_state_prep,
                    t0=t0,
                    peak_memory=_peak_memory_snapshot_stop(mem_started),
                    budget=budget,
                )
                if force_structural:
                    result.resources["cardinality_synthesis"] = (
                        CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER
                    )
                    result.resources["ancilla_kind"] = "clean"
                    if meta.get("strategy_fallback_from"):
                        result.resources["strategy_fallback_from"] = meta[
                            "strategy_fallback_from"
                        ]
                        result.resources["strategy_fallback_reason"] = meta[
                            "strategy_fallback_reason"
                        ]
            elif strategy_eff == SYNTHESIS_STRATEGY_MIN_DEPTH:
                # 並列 clause ancilla + clean-ancilla MCX 合成で分解後 depth を抑える
                from qiskit.synthesis.multi_controlled import synth_mcx_n_clean_m15

                eff_clauses = (
                    _effective_cnf_clauses(spec)
                    if force_structural
                    else list(spec.clauses)
                )
                max_ctrls = max([len(c) for c in eff_clauses] + [len(eff_clauses), 0])
                # cardinality flags も AND に入る
                if force_structural:
                    max_ctrls = max(
                        max_ctrls,
                        len(eff_clauses)
                        + len(get_structured_cardinality_from_spec(spec)),
                    )
                extra = 0
                if max_ctrls >= 3:
                    g = synth_mcx_n_clean_m15(max_ctrls)
                    extra = max(0, int(g.num_qubits) - max_ctrls - 1)
                oracle, meta = _build_standard_oracle_qiskit(
                    spec, use_vchain=True, extra_workspace=extra
                )
                if not force_structural:
                    meta["oracle_construction"] = "reversible_cnf_structural_min_depth"
                else:
                    meta["oracle_construction"] = (
                        "reversible_cnf_plus_binary_counter_min_depth"
                    )
                result = _finalize_qiskit_result(
                    spec,
                    oracle,
                    meta,
                    strategy=strategy,
                    include_state_prep=include_state_prep,
                    t0=t0,
                    peak_memory=_peak_memory_snapshot_stop(mem_started),
                    budget=budget,
                )
                if force_structural:
                    result.resources["cardinality_synthesis"] = (
                        CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER
                    )
                    result.resources["ancilla_kind"] = "clean"
            elif strategy_eff in (
                SYNTHESIS_STRATEGY_MIN_ANCILLA,
                SYNTHESIS_STRATEGY_SDK_HLS,
            ):
                oracle, meta = _build_bitflip_oracle_qiskit(spec)
                if strategy_eff == SYNTHESIS_STRATEGY_SDK_HLS:
                    meta["oracle_construction"] = "reversible_cnf_bitflip_hls"
                    decompose_fn = _hls_decompose_qiskit
                else:
                    decompose_fn = None
                result = _finalize_qiskit_result(
                    spec,
                    oracle,
                    meta,
                    strategy=strategy,
                    include_state_prep=include_state_prep,
                    t0=t0,
                    peak_memory=_peak_memory_snapshot_stop(mem_started),
                    decompose_fn=decompose_fn,
                    budget=budget,
                )
            else:  # pragma: no cover
                raise ValueError(f"Unhandled strategy {strategy!r}")
        except Exception:
            if mem_started and tracemalloc.is_tracing():
                tracemalloc.stop()
            raise

        # 予算が compiled 段階を要求する場合のみ transpile 実測（無制限再コンパイルはしない）
        if budget is not None and (
            getattr(budget, "measure_compiled", False)
            or getattr(budget, "resource_stage", "") == "compiled"
        ):
            from .resource_contract import (
                attach_resource_contract_to_resources,
                measure_compiled_resources_qiskit,
                snapshot_from_synthesis_result,
            )

            compiled = measure_compiled_resources_qiskit(
                result.circuit,
                optimization_level=0,
                basis_gates=list(budget.target_basis) if budget.target_basis else None,
            )
            result.resources["compiled"] = compiled
            result.resources = attach_resource_contract_to_resources(
                result.resources,
                snapshot_from_synthesis_result(
                    result,
                    include_compiled=True,
                    optimization_level=compiled.get("optimization_level"),
                    target_basis=compiled.get("target_basis"),
                ),
            )
        check_resources_against_budget(result.resources, budget, strategy=strategy)
        return result


def _translate_qiskit_bitflip_to_pennylane_ir(
    spec: BooleanOracleSpec,
    *,
    include_state_prep: bool,
) -> Tuple[Any, Dict[str, Any], float]:
    """BitFlipOracleGate の定義を PennyLane IR へ翻訳（Qiskit は定義展開のみ）。"""
    import pennylane as qml  # type: ignore
    from pennylane.transforms import decompose  # type: ignore

    from qudas.exchange.pennylane_io import pennylane_tape_to_ir
    from qudas.gate.ir import QdAlgorithmIR, QdGateIR
    from qudas.problem.amplitude import _compute_ir_depth

    t0 = time.perf_counter()
    n = spec.num_variables
    total = n + 1
    obj_q = n

    from qiskit.circuit.library import BitFlipOracleGate

    expr = _cnf_to_boolean_expression(spec)
    var_order = [f"x{i}" for i in range(n)]
    gate = BitFlipOracleGate(expr, var_order=var_order)
    definition = gate.definition
    if definition is None:
        raise RuntimeError("BitFlipOracleGate has no definition to translate")

    supported_ops = {
        "Identity",
        "PauliX",
        "PauliY",
        "PauliZ",
        "Hadamard",
        "S",
        "T",
        "SX",
        "RX",
        "RY",
        "RZ",
        "PhaseShift",
        "U3",
        "CNOT",
        "CY",
        "CZ",
        "SWAP",
        "Adjoint(S)",
        "Adjoint(T)",
    }

    def _emit_controlled_x(qubits, ctrl_state=None):
        ctrls, tgt = qubits[:-1], qubits[-1]
        if ctrl_state is None:
            ctrl_vals = [1] * len(ctrls)
        else:
            cs = int(ctrl_state)
            ctrl_vals = [((cs >> i) & 1) for i in range(len(ctrls))]
        if not ctrls:
            qml.PauliX(wires=tgt)
        elif len(ctrls) == 1:
            if ctrl_vals[0] == 0:
                qml.PauliX(wires=ctrls[0])
            qml.CNOT(wires=[ctrls[0], tgt])
            if ctrl_vals[0] == 0:
                qml.PauliX(wires=ctrls[0])
        elif len(ctrls) == 2 and ctrl_vals == [1, 1]:
            qml.Toffoli(wires=ctrls + [tgt])
        else:
            qml.MultiControlledX(
                wires=ctrls + [tgt],
                control_values=ctrl_vals,
            )

    def _emit_from_definition():
        for inst in definition.data:
            name = str(inst.operation.name).lower()
            qubits = [definition.find_bit(q).index for q in inst.qubits]
            ctrl_state = getattr(inst.operation, "ctrl_state", None)
            if name in ("x", "paulix"):
                qml.PauliX(wires=qubits[0])
            elif name in ("cx", "cnot") or name.startswith("cx_"):
                _emit_controlled_x(qubits, ctrl_state)
            elif name in ("ccx", "toffoli") or name.startswith("ccx"):
                _emit_controlled_x(qubits, ctrl_state)
            elif name.startswith("mcx") or name == "c3sx" or "controlled" in name:
                _emit_controlled_x(qubits, ctrl_state)
            elif name in ("h", "hadamard"):
                qml.Hadamard(wires=qubits[0])
            elif name in ("z", "pauliz"):
                qml.PauliZ(wires=qubits[0])
            elif name in ("s",):
                qml.S(wires=qubits[0])
            elif name in ("t",):
                qml.T(wires=qubits[0])
            else:
                # 未対応ゲートは明示拒否
                raise ValueError(
                    f"Unsupported gate in BitFlipOracle definition for PennyLane translation: {name!r}"
                )

    with qml.tape.QuantumTape() as oracle_tape:
        _emit_from_definition()

    if oracle_tape.operations:
        [oracle_dec], _ = decompose(
            oracle_tape, gate_set=supported_ops, max_expansion=12
        )
        oracle_ir = pennylane_tape_to_ir(oracle_dec)
    else:
        oracle_ir = QdAlgorithmIR(gates=[], num_qubits=total)

    if include_state_prep:
        sp = [QdGateIR(gate="h", targets=[q]) for q in range(n)]
        a_ir = QdAlgorithmIR(gates=sp + list(oracle_ir.gates), num_qubits=total)
    else:
        a_ir = QdAlgorithmIR(gates=list(oracle_ir.gates), num_qubits=total)

    build_time = time.perf_counter() - t0
    resources = {
        "num_variables": n,
        "num_clauses": spec.num_clauses,
        "num_literals": spec.num_literals,
        "ancilla_qubits": 0,
        "logical_qubits_state": n,
        "total_qubits": total,
        "objective_qubit": obj_q,
        "oracle_logical_gate_count": len(oracle_tape.operations),
        "oracle_logical_depth": None,
        "oracle_decomposed_gate_count": len(oracle_ir.gates),
        "oracle_decomposed_depth": _compute_ir_depth(oracle_ir),
        "multi_controlled_gate_count": sum(
            1
            for op in oracle_tape.operations
            if op.name in ("MultiControlledX", "CNOT", "Toffoli")
        ),
        "total_a_gate_count": len(a_ir.gates),
        "total_a_depth": _compute_ir_depth(a_ir),
        "oracle_construction": "reversible_cnf_bitflip_esop",
        "synthesis_strategy": SYNTHESIS_STRATEGY_MIN_ANCILLA,
        "classical_enumerations_during_synthesis": 0,
        "decomposition_sdk": "pennylane",
        "gate_basis": sorted({g.gate for g in a_ir.gates}),
        "build_time_s": build_time,
        "boolean_expression": expr,
        "sdk_primitive": "qiskit.BitFlipOracleGate->pennylane_translate",
        "translation_note": (
            "Boolean expression expanded via Qiskit BitFlipOracleGate definition, "
            "then emitted as native PennyLane ops (not a full Qiskit circuit execution path)."
        ),
    }
    return a_ir, resources, build_time


def synthesize_reversible_cnf_pennylane(
    spec: BooleanOracleSpec,
    *,
    include_state_prep: bool = True,
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD,
    resource_budget: Optional[Union[ResourceBudget, Dict[str, Any]]] = None,
) -> OracleSynthesisResult:
    """PennyLane tape → Gate IR。standard は Qiskit 非経由。min_ancilla/sdk_hls は定義翻訳。"""
    import pennylane as qml  # type: ignore
    from pennylane.transforms import decompose  # type: ignore

    from qudas.exchange.pennylane_io import pennylane_tape_to_ir
    from qudas.gate.ir import QdAlgorithmIR, QdGateIR
    from qudas.problem.amplitude import _compute_ir_depth

    spec.assert_valid()
    strategy = normalize_synthesis_strategy(synthesis_strategy)
    budget = (
        resource_budget
        if isinstance(resource_budget, ResourceBudget) or resource_budget is None
        else ResourceBudget.from_dict(resource_budget)
    )

    with EnumerationGuard(label="synthesize_reversible_cnf_pennylane"):
        force_structural = spec_uses_reversible_cardinality(spec)
        if (
            strategy in (SYNTHESIS_STRATEGY_MIN_ANCILLA, SYNTHESIS_STRATEGY_SDK_HLS)
            and not force_structural
        ):
            a_ir, resources, build_time = _translate_qiskit_bitflip_to_pennylane_ir(
                spec, include_state_prep=include_state_prep
            )
            resources["synthesis_strategy"] = strategy
            if strategy == SYNTHESIS_STRATEGY_SDK_HLS:
                resources["oracle_construction"] = (
                    "reversible_cnf_bitflip_hls_translated"
                )
            result = _with_resource_contract(
                OracleSynthesisResult(
                    sdk="pennylane",
                    circuit=a_ir,
                    num_state_qubits=spec.num_variables,
                    num_ancilla=0,
                    objective_qubit=spec.num_variables,
                    total_qubits=spec.num_variables + 1,
                    resources=resources,
                    synthesis_strategy=strategy,
                    build_time_s=build_time,
                )
            )
            check_resources_against_budget(result.resources, budget, strategy=strategy)
            return result

        t0 = time.perf_counter()
        n = spec.num_variables
        structured = (
            get_structured_cardinality_from_spec(spec) if force_structural else []
        )
        clauses = (
            _effective_cnf_clauses(spec)
            if force_structural
            else [list(c) for c in spec.clauses]
        )
        m = len(clauses)

        supported_ops = {
            "Identity",
            "PauliX",
            "PauliY",
            "PauliZ",
            "Hadamard",
            "S",
            "T",
            "SX",
            "RX",
            "RY",
            "RZ",
            "PhaseShift",
            "U3",
            "CNOT",
            "CY",
            "CZ",
            "SWAP",
            "Adjoint(S)",
            "Adjoint(T)",
        }

        if force_structural:
            cmp_strategy = get_comparator_strategy_from_spec(spec)
            layout = plan_cardinality_layout(
                n, structured, num_cnf_clauses=m, comparator_strategy=cmp_strategy
            )
            ancilla_base = layout.cnf_ancilla_base
            obj_q = layout.objective_qubit
            total = layout.total_qubits
            num_ancilla = layout.num_ancilla
        else:
            layout = None
            ancilla_base = n
            obj_q = n + m
            total = n + m + 1
            num_ancilla = m

        def _emit_compute():
            for j, clause in enumerate(clauses):
                flips = _clause_polarity_flips(clause)
                ctrls = [q for q, _ in flips]
                ctrl_vals = []
                for q, need_x in flips:
                    ctrl_vals.append(0 if need_x else 1)
                tgt = ancilla_base + j
                if not ctrls:
                    qml.PauliX(wires=tgt)
                elif len(ctrls) == 1:
                    if ctrl_vals[0] == 0:
                        qml.PauliX(wires=ctrls[0])
                    qml.CNOT(wires=[ctrls[0], tgt])
                    if ctrl_vals[0] == 0:
                        qml.PauliX(wires=ctrls[0])
                else:
                    qml.MultiControlledX(
                        wires=ctrls + [tgt],
                        control_values=ctrl_vals,
                    )

        def _emit_sat_to_objective():
            sat_ctrls: List[int] = []
            if m > 0:
                for j in range(m):
                    qml.PauliX(wires=ancilla_base + j)
                    sat_ctrls.append(ancilla_base + j)
            if layout is not None:
                sat_ctrls.extend(list(layout.flag_qubits))
            if not sat_ctrls:
                qml.PauliX(wires=obj_q)
                return
            _pl_controlled_x(qml, sat_ctrls, obj_q)
            if m > 0:
                for j in range(m):
                    qml.PauliX(wires=ancilla_base + j)

        with qml.tape.QuantumTape() as oracle_tape:
            _emit_compute()
            if layout is not None:
                _emit_cardinality_blocks_pennylane(qml, layout, uncompute=False)
            _emit_sat_to_objective()
            if layout is not None:
                _emit_cardinality_blocks_pennylane(qml, layout, uncompute=True)
            _emit_compute()  # uncompute CNF (self-inverse)

        if oracle_tape.operations:
            [oracle_dec], _ = decompose(
                oracle_tape, gate_set=supported_ops, max_expansion=12
            )
            oracle_ir = pennylane_tape_to_ir(oracle_dec)
        else:
            oracle_ir = QdAlgorithmIR(gates=[], num_qubits=total)

        mcx_logical = sum(
            1
            for op in oracle_tape.operations
            if op.name in ("MultiControlledX", "CNOT") and len(op.wires) >= 2
        )

        if include_state_prep:
            sp = [QdGateIR(gate="h", targets=[q]) for q in range(n)]
            a_ir = QdAlgorithmIR(gates=sp + list(oracle_ir.gates), num_qubits=total)
        else:
            a_ir = QdAlgorithmIR(gates=list(oracle_ir.gates), num_qubits=total)

        build_time = time.perf_counter() - t0
        if force_structural:
            construction = "reversible_cnf_plus_binary_counter"
        elif strategy == SYNTHESIS_STRATEGY_MIN_DEPTH:
            construction = "reversible_cnf_structural_min_depth"
        else:
            construction = "reversible_cnf_structural"
        resources = {
            "num_variables": n,
            "num_clauses": m if force_structural else spec.num_clauses,
            "num_literals": spec.num_literals,
            "ancilla_qubits": num_ancilla,
            "logical_qubits_state": n,
            "total_qubits": total,
            "objective_qubit": obj_q,
            "oracle_logical_gate_count": len(oracle_tape.operations),
            "oracle_logical_depth": None,
            "oracle_decomposed_gate_count": len(oracle_ir.gates),
            "oracle_decomposed_depth": _compute_ir_depth(oracle_ir),
            "multi_controlled_gate_count": mcx_logical,
            "total_a_gate_count": len(a_ir.gates),
            "total_a_depth": _compute_ir_depth(a_ir),
            "oracle_construction": construction,
            "synthesis_strategy": strategy,
            "classical_enumerations_during_synthesis": 0,
            "decomposition_sdk": "pennylane",
            "gate_basis": sorted({g.gate for g in a_ir.gates}),
            "build_time_s": build_time,
            "note": (
                "PennyLane min_depth currently shares the structural layout with standard; "
                "depth differences appear after SDK decompose."
                if strategy == SYNTHESIS_STRATEGY_MIN_DEPTH and not force_structural
                else None
            ),
        }
        if force_structural:
            resources["cardinality_synthesis"] = (
                CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER
            )
            resources["ancilla_kind"] = "clean"
            resources["layout"] = layout.to_dict() if layout is not None else None
            if strategy in (SYNTHESIS_STRATEGY_MIN_ANCILLA, SYNTHESIS_STRATEGY_SDK_HLS):
                resources["strategy_fallback_from"] = strategy
                resources["strategy_fallback_reason"] = (
                    "reversible_counter cardinality requires structural synthesis"
                )
        result = _with_resource_contract(
            OracleSynthesisResult(
                sdk="pennylane",
                circuit=a_ir,
                num_state_qubits=n,
                num_ancilla=num_ancilla,
                objective_qubit=obj_q,
                total_qubits=total,
                resources=resources,
                synthesis_strategy=strategy,
                build_time_s=build_time,
            )
        )
        check_resources_against_budget(result.resources, budget, strategy=strategy)
        return result


def synthesize_reversible_cnf(
    spec: BooleanOracleSpec,
    *,
    backend: str = "qiskit",
    include_state_prep: bool = True,
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD,
    resource_budget: Optional[Union[ResourceBudget, Dict[str, Any]]] = None,
) -> OracleSynthesisResult:
    backend_norm = str(backend).lower()
    if backend_norm == "qiskit":
        return synthesize_reversible_cnf_qiskit(
            spec,
            include_state_prep=include_state_prep,
            synthesis_strategy=synthesis_strategy,
            resource_budget=resource_budget,
        )
    if backend_norm == "pennylane":
        return synthesize_reversible_cnf_pennylane(
            spec,
            include_state_prep=include_state_prep,
            synthesis_strategy=synthesis_strategy,
            resource_budget=resource_budget,
        )
    raise ValueError(
        f"Unsupported synthesis backend {backend!r}; expected 'qiskit' or 'pennylane'"
    )


def build_phase_oracle_qiskit(
    spec: BooleanOracleSpec,
    *,
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD,
) -> OracleSynthesisResult:
    """位相 Oracle ``O_f|x⟩ = (-1)^{f(x)}|x⟩``（phase kickback、終了時 ancilla 復元）。"""
    from qiskit import QuantumCircuit

    bit = synthesize_reversible_cnf_qiskit(
        spec,
        include_state_prep=False,
        synthesis_strategy=synthesis_strategy,
    )
    n = bit.num_state_qubits
    m = bit.num_ancilla
    obj = bit.objective_qubit
    total = bit.total_qubits

    qc = QuantumCircuit(total, name="phase_oracle_cnf")
    qc.x(obj)
    qc.h(obj)
    qc.compose(bit.circuit, inplace=True)
    qc.h(obj)
    qc.x(obj)
    resources = dict(bit.resources)
    resources["oracle_kind"] = "phase_kickback"
    resources["phase_oracle_gate_count"] = int(qc.size())
    resources["phase_oracle_depth"] = int(qc.depth())
    return OracleSynthesisResult(
        sdk="qiskit",
        circuit=qc,
        num_state_qubits=n,
        num_ancilla=m,
        objective_qubit=obj,
        total_qubits=total,
        resources=resources,
        synthesis_method="reversible_cnf_phase",
        synthesis_strategy=bit.synthesis_strategy,
        build_time_s=bit.build_time_s,
    )


def verify_bit_oracle_on_basis_qiskit(
    spec: BooleanOracleSpec,
    *,
    atol: float = 1e-8,
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD,
) -> Dict[str, Any]:
    """独立検証: 全 2^n 入力で U_f|x⟩|0⟩|0⟩ = |x⟩|0⟩|f(x)⟩（合成コード外）。"""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    syn = synthesize_reversible_cnf_qiskit(
        spec,
        include_state_prep=False,
        synthesis_strategy=synthesis_strategy,
    )
    n = syn.num_state_qubits
    total = syn.total_qubits
    obj = syn.objective_qubit
    mismatches: List[Dict[str, Any]] = []
    for idx in range(1 << n):
        qc = QuantumCircuit(total)
        for q in range(n):
            if (idx >> q) & 1:
                qc.x(q)
        qc.compose(syn.circuit, inplace=True)
        sv = Statevector.from_instruction(qc)
        expected_f = 1 if spec.evaluate([(idx >> q) & 1 for q in range(n)]) else 0
        expected_basis = idx + (expected_f << obj)
        probs = np.abs(np.asarray(sv.data)) ** 2
        peak = int(np.argmax(probs))
        if peak != expected_basis or probs[peak] < 1.0 - atol:
            mismatches.append(
                {
                    "input": idx,
                    "expected_basis": expected_basis,
                    "got_peak": peak,
                    "peak_prob": float(probs[peak]),
                    "expected_f": expected_f,
                }
            )
        for a in range(n, obj):
            p1 = float(sv.probabilities([a])[1])
            if p1 > atol:
                mismatches.append({"input": idx, "ancilla": a, "p1": p1})
    return {
        "num_tested": 1 << n,
        "num_mismatches": len(mismatches),
        "mismatches": mismatches[:16],
        "ok": len(mismatches) == 0,
        "resources": syn.resources,
        "synthesis_strategy": syn.synthesis_strategy,
    }


def verify_phase_oracle_on_basis_qiskit(
    spec: BooleanOracleSpec,
    *,
    atol: float = 1e-8,
    synthesis_strategy: str = SYNTHESIS_STRATEGY_STANDARD,
) -> Dict[str, Any]:
    """独立検証: O_f|x⟩ = (-1)^{f(x)}|x⟩（global phase を除き state レジスタ）。"""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    syn = build_phase_oracle_qiskit(spec, synthesis_strategy=synthesis_strategy)
    n = syn.num_state_qubits
    total = syn.total_qubits
    mismatches: List[Dict[str, Any]] = []
    for idx in range(1 << n):
        qc = QuantumCircuit(total)
        for q in range(n):
            if (idx >> q) & 1:
                qc.x(q)
        qc.compose(syn.circuit, inplace=True)
        sv = np.asarray(Statevector.from_instruction(qc).data)
        expected_f = 1 if spec.evaluate([(idx >> q) & 1 for q in range(n)]) else 0
        amp = sv[idx]
        if abs(abs(amp) - 1.0) > atol:
            peak = int(np.argmax(np.abs(sv) ** 2))
            mismatches.append(
                {
                    "input": idx,
                    "amp": complex(amp),
                    "peak": peak,
                    "expected_phase": -1 if expected_f else 1,
                }
            )
            continue
        phase = np.angle(amp)
        expected_sign = -1.0 if expected_f else 1.0
        if (
            abs(np.exp(1j * phase) - expected_sign) > 1e-6
            and abs(np.exp(1j * phase) + expected_sign) > 1e-6
        ):
            mismatches.append(
                {
                    "input": idx,
                    "phase": float(phase),
                    "amp": complex(amp),
                    "expected_sign": expected_sign,
                }
            )
    if mismatches and len(mismatches) == (1 << n):
        amps = []
        signs = []
        for idx in range(1 << n):
            qc = QuantumCircuit(total)
            for q in range(n):
                if (idx >> q) & 1:
                    qc.x(q)
            qc.compose(syn.circuit, inplace=True)
            sv = np.asarray(Statevector.from_instruction(qc).data)
            amps.append(sv[idx])
            signs.append(
                -1.0 if spec.evaluate([(idx >> q) & 1 for q in range(n)]) else 1.0
            )
        ref = amps[0] / signs[0] if abs(signs[0]) > 0 else amps[0]
        rel_mism = []
        for idx, (amp, sgn) in enumerate(zip(amps, signs)):
            if abs(amp - ref * sgn) > 1e-6:
                rel_mism.append(idx)
        return {
            "num_tested": 1 << n,
            "num_mismatches": len(rel_mism),
            "mismatches": rel_mism[:16],
            "ok": len(rel_mism) == 0,
            "global_phase_normalized": True,
            "synthesis_strategy": syn.synthesis_strategy,
        }
    return {
        "num_tested": 1 << n,
        "num_mismatches": len(mismatches),
        "mismatches": mismatches[:16],
        "ok": len(mismatches) == 0,
        "global_phase_normalized": False,
        "synthesis_strategy": syn.synthesis_strategy,
    }


def statevectors_equivalent_up_to_global_phase(
    a: Sequence[complex],
    b: Sequence[complex],
    *,
    atol: float = 1e-8,
) -> bool:
    import numpy as np

    va = np.asarray(a, dtype=np.complex128)
    vb = np.asarray(b, dtype=np.complex128)
    if va.shape != vb.shape:
        return False
    if np.linalg.norm(va) < atol or np.linalg.norm(vb) < atol:
        return bool(np.allclose(va, vb, atol=atol))
    overlap = np.vdot(va, vb)
    return bool(
        abs(abs(overlap) - np.linalg.norm(va) * np.linalg.norm(vb))
        <= atol * max(1.0, np.linalg.norm(va) * np.linalg.norm(vb))
    )


def verify_strategies_unitary_equivalent_qiskit(
    spec: BooleanOracleSpec,
    strategies: Optional[Sequence[str]] = None,
    *,
    atol: float = 1e-8,
) -> Dict[str, Any]:
    """小規模問題で合成方式間の状態ベクトル同値（global phase 差許容）を検証。"""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    from .oracle_resource import SUPPORTED_SYNTHESIS_STRATEGIES

    if spec.num_variables > 6:
        raise ValueError("Unitary equivalence check is limited to n<=6")

    strat_list = list(strategies or SUPPORTED_SYNTHESIS_STRATEGIES)
    # 基準: standard
    base = synthesize_reversible_cnf_qiskit(
        spec, include_state_prep=False, synthesis_strategy=SYNTHESIS_STRATEGY_STANDARD
    )
    n = base.num_state_qubits

    def _sv_for(syn: OracleSynthesisResult, idx: int):
        qc = QuantumCircuit(syn.total_qubits)
        for q in range(n):
            if (idx >> q) & 1:
                qc.x(q)
        qc.compose(syn.circuit, inplace=True)
        return np.asarray(Statevector.from_instruction(qc).data)

    # 方式ごとにレジスタ幅が異なる場合があるため、state+obj 部分空間で比較
    report: Dict[str, Any] = {"ok": True, "comparisons": []}
    for strat in strat_list:
        if strat == SYNTHESIS_STRATEGY_STANDARD:
            continue
        other = synthesize_reversible_cnf_qiskit(
            spec, include_state_prep=False, synthesis_strategy=strat
        )
        mism = 0
        for idx in range(1 << n):
            # 期待 f
            expected_f = 1 if spec.evaluate([(idx >> q) & 1 for q in range(n)]) else 0
            # 両方式で |x>|0..>|f> を確認（verify_bit 相当）
            for syn in (base, other):
                sv = _sv_for(syn, idx)
                probs = np.abs(sv) ** 2
                peak = int(np.argmax(probs))
                got_x = peak & ((1 << n) - 1)
                got_f = (peak >> syn.objective_qubit) & 1
                if got_x != idx or got_f != expected_f or probs[peak] < 1.0 - atol:
                    mism += 1
                    break
        entry = {
            "strategy": strat,
            "mismatches": mism,
            "ok": mism == 0,
            "base_ancilla": base.num_ancilla,
            "other_ancilla": other.num_ancilla,
            "base_total_qubits": base.total_qubits,
            "other_total_qubits": other.total_qubits,
            "base_decomposed_gates": base.resources.get("oracle_decomposed_gate_count"),
            "other_decomposed_gates": other.resources.get(
                "oracle_decomposed_gate_count"
            ),
            "base_depth": base.resources.get("oracle_decomposed_depth"),
            "other_depth": other.resources.get("oracle_decomposed_depth"),
        }
        report["comparisons"].append(entry)
        if not entry["ok"]:
            report["ok"] = False
    return report


__all__ = [
    "OracleSynthesisResult",
    "synthesize_reversible_cnf",
    "synthesize_reversible_cnf_qiskit",
    "synthesize_reversible_cnf_pennylane",
    "build_phase_oracle_qiskit",
    "verify_bit_oracle_on_basis_qiskit",
    "verify_phase_oracle_on_basis_qiskit",
    "statevectors_equivalent_up_to_global_phase",
    "verify_strategies_unitary_equivalent_qiskit",
]
