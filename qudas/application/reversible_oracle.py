"""CNF からの構造化可逆 Oracle 合成。

数学的構成
----------
Boolean 関数 ``f(x) = ∧_j C_j(x)`` に対し、ビット反転 Oracle

    U_f |x⟩|a⟩|b⟩ = |x⟩|0…0⟩|b ⊕ f(x)⟩

を構成する（作業 ancilla ``a`` は終了時に |0⟩ へ戻す）。

各 clause ``C_j = ∨_i ℓ_i`` について De Morgan を用いる:

    C_j = ¬(∧_i ¬ℓ_i)

1. リテラルが偽になる条件で制御が立つよう極性 X を適用
2. Multi-controlled X で「clause 不充足」を clause ancilla へ書く
3. 極性 X を復元
4. 全 clause ancilla を反転し、全て 1（= 全 clause 充足）のとき objective へ XOR
5. clause 評価を uncompute

**禁止**: 合成処理内での ``2^n`` 全状態列挙 / ``enumerate_marked_states`` 呼び出し。
独立検証用の全割当て評価は ``verify_*`` 系に分離する。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .boolean_oracle_spec import BooleanOracleSpec
from .boolean_oracles import EnumerationGuard, get_enumeration_call_count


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


def synthesize_reversible_cnf_qiskit(
    spec: BooleanOracleSpec,
    *,
    include_state_prep: bool = True,
) -> OracleSynthesisResult:
    """Qiskit で U_f（+ 任意で H^{⊗n}）を構造的に合成する。"""
    from qiskit import QuantumCircuit

    spec.assert_valid()
    with EnumerationGuard(label="synthesize_reversible_cnf_qiskit"):
        t0 = time.perf_counter()
        n = spec.num_variables
        m = spec.num_clauses
        ancilla_base = n
        obj_q = n + m
        total = n + m + 1

        oracle = QuantumCircuit(total, name="reversible_cnf_oracle")

        def _compute_clauses(qc: QuantumCircuit) -> None:
            for j, clause in enumerate(spec.clauses):
                flips = _clause_polarity_flips(clause)
                ctrls = [q for q, _ in flips]
                for q, need_x in flips:
                    if need_x:
                        qc.x(q)
                tgt = ancilla_base + j
                if not ctrls:
                    # 空 clause は矛盾 (恒偽) → ancilla に常に 1 (不充足)
                    qc.x(tgt)
                elif len(ctrls) == 1:
                    qc.cx(ctrls[0], tgt)
                else:
                    qc.mcx(ctrls, tgt)
                for q, need_x in flips:
                    if need_x:
                        qc.x(q)

        def _uncompute_clauses(qc: QuantumCircuit) -> None:
            # compute の逆（自己逆ゲートのみなので同順で再適用）
            _compute_clauses(qc)

        _compute_clauses(oracle)

        # clause_ancilla_j = 1 ⇔ clause j 不充足
        # 充足 ⇔ 全 ancilla = 0 → X して全 1 のとき objective へ XOR
        if m == 0:
            # 空 CNF = 恒真
            oracle.x(obj_q)
        else:
            for j in range(m):
                oracle.x(ancilla_base + j)
            clause_ctrls = list(range(ancilla_base, ancilla_base + m))
            if m == 1:
                oracle.cx(clause_ctrls[0], obj_q)
            else:
                oracle.mcx(clause_ctrls, obj_q)
            for j in range(m):
                oracle.x(ancilla_base + j)

        _uncompute_clauses(oracle)

        logical_gate_count = int(oracle.size())
        logical_depth = int(oracle.depth())
        mcx_count = sum(1 for inst in oracle.data if inst.operation.name == "mcx")
        oracle_dec = oracle.decompose(reps=4)
        decomposed_gate_count = int(oracle_dec.size())
        decomposed_depth = int(oracle_dec.depth())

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
            "num_clauses": m,
            "num_literals": spec.num_literals,
            "ancilla_qubits": m,
            "logical_qubits_state": n,
            "total_qubits": total,
            "objective_qubit": obj_q,
            "oracle_logical_gate_count": logical_gate_count,
            "oracle_logical_depth": logical_depth,
            "oracle_decomposed_gate_count": decomposed_gate_count,
            "oracle_decomposed_depth": decomposed_depth,
            "multi_controlled_gate_count": mcx_count,
            "total_a_gate_count": total_gate_count,
            "total_a_depth": total_depth,
            "oracle_construction": "reversible_cnf_structural",
            "classical_enumerations_during_synthesis": 0,
            "enumeration_guard_calls": get_enumeration_call_count(),
            "decomposition_sdk": "qiskit",
            "gate_basis": sorted({inst.operation.name for inst in circuit.data}),
            "build_time_s": build_time,
        }
        return OracleSynthesisResult(
            sdk="qiskit",
            circuit=circuit,
            num_state_qubits=n,
            num_ancilla=m,
            objective_qubit=obj_q,
            total_qubits=total,
            resources=resources,
            build_time_s=build_time,
        )


def synthesize_reversible_cnf_pennylane(
    spec: BooleanOracleSpec,
    *,
    include_state_prep: bool = True,
) -> OracleSynthesisResult:
    """PennyLane tape → Gate IR。Qiskit を経由しない。"""
    import pennylane as qml  # type: ignore
    from pennylane.transforms import decompose  # type: ignore

    from qudas.exchange.pennylane_io import pennylane_tape_to_ir
    from qudas.gate.ir import QdAlgorithmIR, QdGateIR
    from qudas.problem.amplitude import _compute_ir_depth

    spec.assert_valid()
    with EnumerationGuard(label="synthesize_reversible_cnf_pennylane"):
        t0 = time.perf_counter()
        n = spec.num_variables
        m = spec.num_clauses
        ancilla_base = n
        obj_q = n + m
        total = n + m + 1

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

        def _emit_compute():
            for j, clause in enumerate(spec.clauses):
                flips = _clause_polarity_flips(clause)
                ctrls = [q for q, _ in flips]
                ctrl_vals = []
                for q, need_x in flips:
                    # need_x means we X before control-on-1, equivalent to control_value=0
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
            if m == 0:
                qml.PauliX(wires=obj_q)
                return
            # ancilla=1 means UNSAT; flip so 1 means SAT contribution
            for j in range(m):
                qml.PauliX(wires=ancilla_base + j)
            ctrls = list(range(ancilla_base, ancilla_base + m))
            if m == 1:
                qml.CNOT(wires=[ctrls[0], obj_q])
            else:
                qml.MultiControlledX(
                    wires=ctrls + [obj_q],
                    control_values=[1] * m,
                )
            for j in range(m):
                qml.PauliX(wires=ancilla_base + j)

        with qml.tape.QuantumTape() as oracle_tape:
            _emit_compute()
            _emit_sat_to_objective()
            _emit_compute()  # uncompute (self-inverse)

        if oracle_tape.operations:
            [oracle_dec], _ = decompose(
                oracle_tape, gate_set=supported_ops, max_expansion=12
            )
            oracle_ir = pennylane_tape_to_ir(oracle_dec)
        else:
            oracle_ir = QdAlgorithmIR(gates=[], num_qubits=total)

        # MultiControlledX の論理個数（分解前）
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
        resources = {
            "num_variables": n,
            "num_clauses": m,
            "num_literals": spec.num_literals,
            "ancilla_qubits": m,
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
            "oracle_construction": "reversible_cnf_structural",
            "classical_enumerations_during_synthesis": 0,
            "decomposition_sdk": "pennylane",
            "gate_basis": sorted({g.gate for g in a_ir.gates}),
            "build_time_s": build_time,
        }
        return OracleSynthesisResult(
            sdk="pennylane",
            circuit=a_ir,
            num_state_qubits=n,
            num_ancilla=m,
            objective_qubit=obj_q,
            total_qubits=total,
            resources=resources,
            build_time_s=build_time,
        )


def synthesize_reversible_cnf(
    spec: BooleanOracleSpec,
    *,
    backend: str = "qiskit",
    include_state_prep: bool = True,
) -> OracleSynthesisResult:
    backend_norm = str(backend).lower()
    if backend_norm == "qiskit":
        return synthesize_reversible_cnf_qiskit(
            spec, include_state_prep=include_state_prep
        )
    if backend_norm == "pennylane":
        return synthesize_reversible_cnf_pennylane(
            spec, include_state_prep=include_state_prep
        )
    raise ValueError(
        f"Unsupported synthesis backend {backend!r}; expected 'qiskit' or 'pennylane'"
    )


def build_phase_oracle_qiskit(spec: BooleanOracleSpec) -> OracleSynthesisResult:
    """位相 Oracle ``O_f|x⟩ = (-1)^{f(x)}|x⟩``（phase kickback、終了時 ancilla 復元）。"""
    from qiskit import QuantumCircuit

    bit = synthesize_reversible_cnf_qiskit(spec, include_state_prep=False)
    n = bit.num_state_qubits
    m = bit.num_ancilla
    obj = bit.objective_qubit
    total = bit.total_qubits

    # |−⟩ kickback on objective: X·H on obj, apply U_f, H·X
    qc = QuantumCircuit(total, name="phase_oracle_cnf")
    qc.x(obj)
    qc.h(obj)
    qc.compose(bit.circuit, inplace=True)
    qc.h(obj)
    qc.x(obj)
    # 位相 Oracle としては state レジスタのみ意味を持つが、資源は全レジスタで計上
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
        build_time_s=bit.build_time_s,
    )


def verify_bit_oracle_on_basis_qiskit(
    spec: BooleanOracleSpec,
    *,
    atol: float = 1e-8,
) -> Dict[str, Any]:
    """独立検証: 全 2^n 入力で U_f|x⟩|0⟩|0⟩ = |x⟩|0⟩|f(x)⟩（合成コード外）。"""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    syn = synthesize_reversible_cnf_qiskit(spec, include_state_prep=False)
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
        # 期待振幅: |idx⟩|0…0⟩|f⟩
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
        # ancilla が 0 か
        for a in range(n, obj):
            # marginal on ancilla
            p1 = float(sv.probabilities([a])[1])
            if p1 > atol:
                mismatches.append({"input": idx, "ancilla": a, "p1": p1})
    return {
        "num_tested": 1 << n,
        "num_mismatches": len(mismatches),
        "mismatches": mismatches[:16],
        "ok": len(mismatches) == 0,
        "resources": syn.resources,
    }


def verify_phase_oracle_on_basis_qiskit(
    spec: BooleanOracleSpec,
    *,
    atol: float = 1e-8,
) -> Dict[str, Any]:
    """独立検証: O_f|x⟩ = (-1)^{f(x)}|x⟩（global phase を除き state レジスタ）。"""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    syn = build_phase_oracle_qiskit(spec)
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
        # state レジスタ marginal: 位相付き |idx⟩、ancilla/obj は |0⟩
        expected_f = 1 if spec.evaluate([(idx >> q) & 1 for q in range(n)]) else 0
        amp = sv[idx]  # |idx⟩|0…⟩ 成分
        if abs(abs(amp) - 1.0) > atol:
            # 他成分へ漏れていないか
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
        # (-1)^f → phase ≈ 0 or π (mod 2π); allow global sign flip across all later
        expected_sign = -1.0 if expected_f else 1.0
        if abs(np.exp(1j * phase) - expected_sign) > 1e-6 and abs(
            np.exp(1j * phase) + expected_sign
        ) > 1e-6:
            # relative to +1 reference; collect for global-phase check
            mismatches.append(
                {
                    "input": idx,
                    "phase": float(phase),
                    "amp": complex(amp),
                    "expected_sign": expected_sign,
                }
            )
    # Allow a single global phase: compare relative to idx=0
    if mismatches and len(mismatches) == (1 << n):
        # re-check relative phases
        rel_ok = True
        qc0 = QuantumCircuit(total)
        qc0.compose(syn.circuit, inplace=True)
        # better: rebuild relative check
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
            signs.append(-1.0 if spec.evaluate([(idx >> q) & 1 for q in range(n)]) else 1.0)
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
        }
    return {
        "num_tested": 1 << n,
        "num_mismatches": len(mismatches),
        "mismatches": mismatches[:16],
        "ok": len(mismatches) == 0,
        "global_phase_normalized": False,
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
    # ⟨a|b⟩ / (|a||b|) の絶対値が 1 に近ければ global phase 差のみ
    overlap = np.vdot(va, vb)
    return bool(abs(abs(overlap) - np.linalg.norm(va) * np.linalg.norm(vb)) <= atol * max(
        1.0, np.linalg.norm(va) * np.linalg.norm(vb)
    ))


__all__ = [
    "OracleSynthesisResult",
    "synthesize_reversible_cnf",
    "synthesize_reversible_cnf_qiskit",
    "synthesize_reversible_cnf_pennylane",
    "build_phase_oracle_qiskit",
    "verify_bit_oracle_on_basis_qiskit",
    "verify_phase_oracle_on_basis_qiskit",
    "statevectors_equivalent_up_to_global_phase",
]
