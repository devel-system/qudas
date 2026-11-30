"""反復量子振幅推定 Iterative Quantum Amplitude Estimation (IQAE)。

参考文献:
    Grinko, Gacon, Zoufal, Woerner, "Iterative Quantum Amplitude Estimation",
    npj Quantum Information 7, 52 (2021).

数学的モデル:
    A |0> = sqrt(1 - a) |psi_0>|0> + sqrt(a) |psi_1>|1>,   a = sin^2(theta_a)
    P(objective_qubit == 1 | Q^k A |0>) = sin^2((2k + 1) theta_a)

注意点:
- 状態準備 (State Preparation) とオラクル (Oracle) の回路構築コストを明示記録する。
- 小規模シミュレータ実行では量子優位性を主張しない。
- 同等クエリ予算での古典モンテカルロ推定との比較値を併記できる。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from qudas.algorithm.registry import register_algorithm
from qudas.algorithm.runners import _build_runner_provenance, _to_json_native, register_runner
from qudas.gate.block import QdGateBlock
from qudas.gate.executor import QdGateExecutor
from qudas.gate.input import QdGateInput
from qudas.gate.ir import QdAlgorithmIR, QdGateIR
from qudas.gate.output import QdGateOutput
from qudas.problem.amplitude import AmplitudeEstimationProblem, _compute_ir_depth
from qudas.result.common import QdExperimentResult, ResourceInfo, Timer, TimingBreakdown
from qudas.result.provider import ProviderJobMetadata, normalize_provider_metadata

from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_float,
    _check_positive_int,
    register_algorithm_class,
)


def build_grover_operator_circuit(a_circuit: Any, objective_qubit: int) -> Any:
    """状態準備回路 A と objective_qubit から Grover 演算子 Q = A S_0 A^dagger S_chi を構築する。"""
    from qiskit import QuantumCircuit

    n_qubits = a_circuit.num_qubits
    q_qc = QuantumCircuit(n_qubits, name="Q")

    # 1. S_chi: objective qubit が |1> の状態に -1 位相
    q_qc.z(objective_qubit)

    # 2. A^dagger
    q_qc.compose(a_circuit.inverse(), inplace=True)

    # 3. S_0: |0...0> に -1 位相（グローバル位相 -1 差は測定確率に不変）
    for q in range(n_qubits):
        q_qc.x(q)
    if n_qubits == 1:
        q_qc.z(0)
    else:
        q_qc.h(n_qubits - 1)
        if n_qubits == 2:
            q_qc.cx(0, 1)
        else:
            q_qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
        q_qc.h(n_qubits - 1)
    for q in range(n_qubits):
        q_qc.x(q)

    # 4. A
    q_qc.compose(a_circuit, inplace=True)
    return q_qc


def build_grover_power_circuit(
    a_circuit: Any,
    q_circuit: Any,
    k: int,
    objective_qubit: int,
    *,
    measure_objective: bool = True,
) -> Any:
    """Q^k A |0> 回路を構築する（必要に応じて objective_qubit のみ測定）。"""
    from qiskit import QuantumCircuit

    n_qubits = a_circuit.num_qubits
    qc = QuantumCircuit(n_qubits, 1 if measure_objective else 0)
    qc.compose(a_circuit, inplace=True)
    for _ in range(int(k)):
        qc.compose(q_circuit, inplace=True)
    if measure_objective:
        qc.measure(objective_qubit, 0)
    return qc


def invert_gate_ir(gate: QdGateIR) -> QdGateIR:
    """単一の ``QdGateIR`` の数学的逆ゲート（dagger）を返す。"""
    name = gate.gate.lower()
    targets = list(gate.targets or ())
    controls = list(gate.controls or ())
    clbits = list(gate.clbits) if gate.clbits is not None else None
    params = list(gate.params or ())

    if name in ("id", "x", "y", "z", "h", "cx", "cy", "cz", "swap"):
        return QdGateIR(
            gate=name,
            targets=targets,
            controls=controls,
            params=[],
            clbits=clbits,
        )
    if name == "s":
        return QdGateIR(gate="sdg", targets=targets, controls=controls)
    if name == "sdg":
        return QdGateIR(gate="s", targets=targets, controls=controls)
    if name == "t":
        return QdGateIR(gate="tdg", targets=targets, controls=controls)
    if name == "tdg":
        return QdGateIR(gate="t", targets=targets, controls=controls)
    if name == "sx":
        # SX^dagger = exp(-i*pi/4) * RX(-pi/2); グローバル位相は A S_0 A^dagger 内で相殺される
        return QdGateIR(
            gate="rx",
            targets=targets,
            controls=controls,
            params=[-math.pi / 2.0],
        )
    if name in ("rx", "ry", "rz", "p"):
        theta = float(params[0]) if params else 0.0
        return QdGateIR(
            gate=name,
            targets=targets,
            controls=controls,
            params=[-theta],
        )
    if name == "u":
        theta, phi, lam = (float(params[0]), float(params[1]), float(params[2]))
        return QdGateIR(
            gate="u",
            targets=targets,
            controls=controls,
            params=[-theta, -lam, -phi],
        )
    raise ValueError(f"Unsupported gate for analytical inversion in IQAE IR: {gate.gate!r}")


def _build_s0_ir(num_qubits: int, *, backend: str = "pennylane") -> QdAlgorithmIR:
    """反射演算子 S_0 (|0...0> -> -|0...0>, up to global phase -1) の QdAlgorithmIR を構築する。"""
    if num_qubits == 1:
        gates = [
            QdGateIR(gate="x", targets=[0]),
            QdGateIR(gate="z", targets=[0]),
            QdGateIR(gate="x", targets=[0]),
        ]
        return QdAlgorithmIR(gates=gates, num_qubits=1)
    if num_qubits == 2:
        gates = [
            QdGateIR(gate="x", targets=[0]),
            QdGateIR(gate="x", targets=[1]),
            QdGateIR(gate="h", targets=[1]),
            QdGateIR(gate="cx", targets=[1], controls=[0]),
            QdGateIR(gate="h", targets=[1]),
            QdGateIR(gate="x", targets=[0]),
            QdGateIR(gate="x", targets=[1]),
        ]
        return QdAlgorithmIR(gates=gates, num_qubits=2)

    if str(backend).lower() == "pennylane":
        import pennylane as qml  # type: ignore
        from pennylane.transforms import decompose  # type: ignore
        from qudas.exchange.pennylane_io import pennylane_tape_to_ir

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
        with qml.tape.QuantumTape() as s0_tape:
            for q in range(num_qubits):
                qml.PauliX(wires=q)
            qml.Hadamard(wires=num_qubits - 1)
            qml.MultiControlledX(
                wires=list(range(num_qubits)),
                control_values=[1] * (num_qubits - 1),
            )
            qml.Hadamard(wires=num_qubits - 1)
            for q in range(num_qubits):
                qml.PauliX(wires=q)
        [s0_dec], _ = decompose(s0_tape, gate_set=supported_ops, max_expansion=12)
        return pennylane_tape_to_ir(s0_dec)

    from qiskit import QuantumCircuit

    qc = QuantumCircuit(num_qubits)
    for q in range(num_qubits):
        qc.x(q)
    qc.h(num_qubits - 1)
    qc.mcx(list(range(num_qubits - 1)), num_qubits - 1)
    qc.h(num_qubits - 1)
    for q in range(num_qubits):
        qc.x(q)
    return QdAlgorithmIR.from_qasm(qc.decompose(reps=6))


def build_grover_operator_ir(
    a_ir: QdAlgorithmIR,
    objective_qubit: int,
    *,
    backend: str = "pennylane",
) -> QdAlgorithmIR:
    """SDK 非依存の ``QdAlgorithmIR`` 上で Grover 演算子 Q = A S_0 A^dagger S_chi を構築する。"""
    n_qubits = int(a_ir.num_qubits or (objective_qubit + 1))
    s_chi = [QdGateIR(gate="z", targets=[objective_qubit])]
    a_inv = [invert_gate_ir(g) for g in reversed(a_ir.gates)]
    s0_ir = _build_s0_ir(n_qubits, backend=backend)
    gates = s_chi + a_inv + list(s0_ir.gates) + list(a_ir.gates)
    return QdAlgorithmIR(gates=gates, num_qubits=n_qubits)


def build_grover_power_ir(
    a_ir: QdAlgorithmIR,
    q_ir: QdAlgorithmIR,
    k: int,
    objective_qubit: int,
    *,
    measure_objective: bool = True,
) -> QdAlgorithmIR:
    """``QdAlgorithmIR`` 上で Q^k A |0> 回路を構築する。"""
    n_qubits = int(a_ir.num_qubits or q_ir.num_qubits or (objective_qubit + 1))
    gates: List[QdGateIR] = list(a_ir.gates)
    for _ in range(int(k)):
        gates.extend(q_ir.gates)
    if measure_objective:
        gates.append(QdGateIR(gate="measure", targets=[objective_qubit], clbits=[0]))
    return QdAlgorithmIR(gates=gates, num_qubits=n_qubits)


def _clopper_pearson_ci(hits: int, shots: int, alpha: float) -> Tuple[float, float]:
    """二項分布の Clopper-Pearson 厳密信頼区間 [p_lo, p_hi] を返す。"""
    from scipy.stats import beta as scipy_beta

    if shots <= 0:
        return 0.0, 1.0
    p_lo = 0.0 if hits <= 0 else float(scipy_beta.ppf(alpha / 2.0, hits, shots - hits + 1))
    p_hi = 1.0 if hits >= shots else float(scipy_beta.ppf(1.0 - alpha / 2.0, hits + 1, shots - hits))
    return max(0.0, min(1.0, p_lo)), max(0.0, min(1.0, p_hi))


def _find_next_k(
    k_prev: int,
    theta_min: float,
    theta_max: float,
    upper_half_circle: bool,
    *,
    r: float = 2.0,
    max_k: int = 256,
) -> Tuple[int, bool]:
    """Grinko et al. (2021) FindNextK: 単調半円区間をまたがない最大の Grover 乗数 k を選ぶ。"""
    # 角度 phi = (4k + 2) * theta を [0, 2*pi) に写像（theta in [0, pi/2]）
    # sin^2((2k+1)*theta) = (1 - cos((4k+2)*theta)) / 2
    #   - [0, pi] (upper_half_circle=True): 単調増加
    #   - [pi, 2*pi] (upper_half_circle=False): 単調減少
    K_i = 4 * k_prev + 2
    gap = max(theta_max - theta_min, 1e-12)
    # 探索上限: (4k+2)*(theta_max - theta_min) <= pi/2 程度かつ max_k 以下
    k_bound = min(max_k, int(math.floor((math.pi / (2.0 * gap) - 2.0) / 4.0)))
    k_max_cand = max(k_prev, k_bound)

    if k_max_cand > k_prev:
        for k_cand in range(k_max_cand, k_prev, -1):
            K_next = 4 * k_cand + 2
            if K_next < r * K_i and k_prev > 0:
                continue
            lo = (K_next * theta_min) % (2.0 * math.pi)
            hi = (K_next * theta_max) % (2.0 * math.pi)
            width = K_next * (theta_max - theta_min)
            if width >= math.pi - 1e-9:
                continue
            # [0, pi] に完全に収まるか
            if lo <= hi and hi <= math.pi + 1e-9 and lo >= -1e-9:
                return k_cand, True
            # [pi, 2*pi] に完全に収まるか
            if lo >= math.pi - 1e-9 and hi >= lo and hi <= 2.0 * math.pi + 1e-9:
                return k_cand, False

    return k_prev, upper_half_circle


def _measure_grover_power(
    a_circuit: Any,
    q_circuit: Any,
    k: int,
    objective_qubit: int,
    *,
    shots: int,
    execution_mode: str,
    seed: Optional[int],
) -> Tuple[int, float, int, int, Dict[str, int]]:
    """Q^k A |0> を実行し (hits, prob_1, gate_count, depth, counts) を返す。"""
    if execution_mode == "exact":
        from qiskit.quantum_info import Statevector

        qc = build_grover_power_circuit(
            a_circuit, q_circuit, k, objective_qubit, measure_objective=False
        )
        sv = Statevector.from_instruction(qc)
        probs = sv.probabilities([objective_qubit])
        p1 = float(np.real(probs[1]))
        hits = int(round(p1 * shots))
        counts = {"0": max(0, shots - hits), "1": max(0, hits)}
        return hits, p1, int(qc.size()), int(qc.depth()), counts

    from qiskit_aer import AerSimulator

    qc = build_grover_power_circuit(
        a_circuit, q_circuit, k, objective_qubit, measure_objective=True
    )
    sim = AerSimulator()
    run_kwargs: Dict[str, Any] = {"shots": int(shots)}
    if seed is not None:
        run_kwargs["seed_simulator"] = int(seed)
    counts = dict(sim.run(qc, **run_kwargs).result().get_counts())
    hits = int(counts.get("1", 0))
    p1 = float(hits) / float(shots)
    return hits, p1, int(qc.size()), int(qc.depth()), counts


def _measure_grover_power_pennylane(
    a_ir: QdAlgorithmIR,
    q_ir: QdAlgorithmIR,
    k: int,
    objective_qubit: int,
    *,
    shots: int,
    execution_mode: str,
    seed: Optional[int],
) -> Tuple[int, float, int, int, Dict[str, int], Optional[ProviderJobMetadata]]:
    """PennyLane バックエンドで Q^k A |0> を実行し (hits, prob_1, gate_count, depth, counts, metadata) を返す。"""
    n_qubits = int(a_ir.num_qubits or q_ir.num_qubits or (objective_qubit + 1))
    if execution_mode == "exact":
        from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane

        ir_k = build_grover_power_ir(a_ir, q_ir, k, objective_qubit, measure_objective=False)
        sv = simulate_ir_statevector_pennylane(ir_k)
        # QdAlgorithmIR / Qiskit little-endian: qubit q corresponds to bit q of index
        p1 = float(
            sum(
                float(np.abs(sv[idx]) ** 2)
                for idx in range(len(sv))
                if (idx >> objective_qubit) & 1
            )
        )
        p1 = max(0.0, min(1.0, p1))
        hits = int(round(p1 * shots))
        counts = {"0": max(0, shots - hits), "1": max(0, hits)}
        meta = ProviderJobMetadata(
            provider="pennylane",
            backend_name="pennylane.default_qubit",
            execution_status="DONE",
            shots=shots,
            device_info={"mode": "statevector", "num_qubits": n_qubits},
        )
        return hits, p1, len(ir_k.gates), _compute_ir_depth(ir_k), counts, meta

    ir_k = build_grover_power_ir(a_ir, q_ir, k, objective_qubit, measure_objective=True)
    provider_cfg: Dict[str, Any] = {"shots": int(shots)}
    if seed is not None:
        provider_cfg["seed"] = int(seed)
    executor = QdGateExecutor(provider="pennylane", provider_config=provider_cfg)
    gate_out = executor.run(
        QdGateInput(blocks=[QdGateBlock(gates=ir_k.gates, num_qubits=n_qubits, label="iqae_step")])
    )
    blk = gate_out.to_dict()["iqae_step"]
    counts = {str(k_bit): int(v_cnt) for k_bit, v_cnt in dict(blk.get("counts", {})).items()}
    hits = int(counts.get("1", 0))
    p1 = float(hits) / float(shots)
    raw_meta = blk.get("metadata") if isinstance(blk.get("metadata"), dict) else {
        "provider": "pennylane",
        "backend_name": "pennylane.default_qubit",
        "execution_status": "DONE",
        "shots": shots,
    }
    meta = normalize_provider_metadata(raw_meta, provider="pennylane")
    return hits, p1, len(ir_k.gates), _compute_ir_depth(ir_k), counts, meta


@register_runner("qae.iterative")
def run_iterative_amplitude_estimation(
    problem: Any,
    params: Dict[str, Any],
    package: Any = None,
) -> QdExperimentResult:
    """Iterative Quantum Amplitude Estimation (IQAE) Runner（Qiskit / PennyLane 共通アルゴリズム本体）。"""
    if (
        not isinstance(problem, AmplitudeEstimationProblem)
        or getattr(problem, "problem_id", None) != "amplitude_estimation"
    ):
        raise ValueError(
            "qae.iterative requires AmplitudeEstimationProblem "
            f"(problem_id='amplitude_estimation'), got {type(problem).__name__}"
        )
    prob_errors = problem.validate()
    if prob_errors:
        raise ValueError("Invalid AmplitudeEstimationProblem: " + "; ".join(prob_errors))

    timer = Timer()
    backend = str(params.get("backend", "qiskit")).lower()
    if backend not in ("qiskit", "pennylane"):
        raise ValueError(f"Unsupported IQAE backend {backend!r}; expected 'qiskit' or 'pennylane'")
    epsilon = float(params.get("epsilon", 0.02))
    confidence = float(params.get("confidence", 0.95))
    shots = int(params.get("shots", 100))
    execution_mode = str(params.get("execution_mode", "shots")).lower()
    max_iterations = int(params.get("max_iterations", 30))
    seed = params.get("seed", None)
    compare_classical_mc = bool(params.get("compare_classical_mc", True))

    req_deps: Tuple[str, ...]
    if backend == "qiskit":
        req_deps = ("qiskit", "qiskit-aer", "scipy")
        err_backend_label = "qiskit_statevector" if execution_mode == "exact" else "qiskit_aer"
        try:
            import qiskit  # noqa: F401
            from scipy.stats import beta as _beta  # noqa: F401

            if execution_mode == "shots":
                import qiskit_aer  # noqa: F401
        except ImportError as exc:
            return QdExperimentResult(
                status="error",
                message=f"Required dependency unavailable for IQAE (backend='qiskit'): {exc}",
                algorithm="qae.iterative",
                backend=err_backend_label,
                parameters=dict(params),
                random_seed=seed,
                sense="estimate",
                provenance=_build_runner_provenance(
                    problem=problem,
                    package=package,
                    algorithm_id="qae.iterative",
                    params=params,
                    backend=err_backend_label,
                    backend_capabilities={"paradigm": "gate", "requires_qpu": False},
                    conversion_path=["amplitude_estimation_problem", "qae.iterative"],
                    conversion_kind="problem_level",
                    dependencies=req_deps,
                    extra={"failure_info": {"status": "error", "message": str(exc)}},
                ),
            )
    else:
        req_deps = ("pennylane", "scipy")
        err_backend_label = "pennylane_exact" if execution_mode == "exact" else "pennylane_shots"
        try:
            import pennylane  # noqa: F401
            from scipy.stats import beta as _beta  # noqa: F401
        except ImportError as exc:
            return QdExperimentResult(
                status="error",
                message=f"Required dependency unavailable for IQAE (backend='pennylane'): {exc}",
                algorithm="qae.iterative",
                backend=err_backend_label,
                parameters=dict(params),
                random_seed=seed,
                sense="estimate",
                provenance=_build_runner_provenance(
                    problem=problem,
                    package=package,
                    algorithm_id="qae.iterative",
                    params=params,
                    backend=err_backend_label,
                    backend_capabilities={"paradigm": "gate", "requires_qpu": False},
                    conversion_path=["amplitude_estimation_problem", "qae.iterative"],
                    conversion_kind="problem_level",
                    dependencies=req_deps,
                    extra={"failure_info": {"status": "error", "message": str(exc)}},
                ),
            )

    obj_q = problem.objective_qubit
    a_circuit: Any = None
    q_circuit: Any = None
    a_ir: Optional[QdAlgorithmIR] = None
    q_ir: Optional[QdAlgorithmIR] = None
    if backend == "qiskit":
        a_circuit, cost_info = problem.build_state_preparation_circuit()
        q_circuit = build_grover_operator_circuit(a_circuit, obj_q)
        q_op_gate_count = int(q_circuit.size())
        q_op_depth = int(q_circuit.depth())
    else:
        a_ir, cost_info = problem.build_state_preparation_ir(backend="pennylane")
        q_ir = build_grover_operator_ir(a_ir, obj_q, backend="pennylane")
        q_op_gate_count = len(q_ir.gates)
        q_op_depth = _compute_ir_depth(q_ir)

    alpha = 1.0 - confidence
    # 全反復を通じた信頼水準保証のための per-iteration alpha 配分
    alpha_per_iter = alpha / float(max(max_iterations, 1))

    theta_min = 0.0
    theta_max = math.pi / 2.0
    k_cur = 0
    upper_half_circle = True

    total_shots = 0
    total_oracle_queries = 0
    num_circuits_executed = 0
    max_depth = 0
    max_gate_count = 0
    max_k_used = 0
    pooled_same_k_steps = 0
    history: List[Dict[str, Any]] = []
    last_counts: Dict[str, int] = {}
    last_meta: Optional[ProviderJobMetadata] = None

    # 同一 k での累積ショット（k が増えない場合は統計量を合算して区間を確実に収縮させる）
    accum_k: Optional[int] = None
    accum_hits = 0
    accum_shots = 0

    for it in range(max_iterations):
        if it == 0:
            k_next, upper_half_circle = 0, True
        else:
            k_next, upper_half_circle = _find_next_k(
                k_cur, theta_min, theta_max, upper_half_circle
            )

        iter_seed = (int(seed) + it * 7919) if seed is not None else None
        if backend == "qiskit":
            hits, _p1, g_cnt, depth, counts = _measure_grover_power(
                a_circuit,
                q_circuit,
                k_next,
                obj_q,
                shots=shots,
                execution_mode=execution_mode,
                seed=iter_seed,
            )
            last_meta = ProviderJobMetadata(
                provider="qiskit",
                backend_name="qiskit.statevector" if execution_mode == "exact" else "qiskit.aer_simulator",
                execution_status="DONE",
                shots=shots,
                device_info={"mode": execution_mode, "num_qubits": problem.num_qubits},
            )
        else:
            assert a_ir is not None and q_ir is not None
            hits, _p1, g_cnt, depth, counts, last_meta = _measure_grover_power_pennylane(
                a_ir,
                q_ir,
                k_next,
                obj_q,
                shots=shots,
                execution_mode=execution_mode,
                seed=iter_seed,
            )
        last_counts = counts
        num_circuits_executed += 1
        total_shots += shots
        total_oracle_queries += (2 * k_next + 1) * shots
        max_depth = max(max_depth, depth)
        max_gate_count = max(max_gate_count, g_cnt)
        max_k_used = max(max_k_used, k_next)

        if accum_k == k_next:
            accum_hits += hits
            accum_shots += shots
            pooled_same_k_steps += 1
        else:
            accum_k = k_next
            accum_hits = hits
            accum_shots = shots
        k_cur = k_next

        # Clopper-Pearson 信頼区間から角度区間を更新
        if execution_mode == "exact":
            p_lo = max(0.0, _p1 - 1e-12)
            p_hi = min(1.0, _p1 + 1e-12)
        else:
            p_lo, p_hi = _clopper_pearson_ci(accum_hits, accum_shots, alpha_per_iter)

        # sin^2((2k+1)theta) = (1 - cos((4k+2)theta))/2 => cos(phi) = 1 - 2p
        K_val = 4 * k_cur + 2
        base_period = math.floor((K_val * theta_min) / (2.0 * math.pi)) * 2.0 * math.pi

        cos_from_lo = max(-1.0, min(1.0, 1.0 - 2.0 * p_lo))
        cos_from_hi = max(-1.0, min(1.0, 1.0 - 2.0 * p_hi))

        if upper_half_circle:
            # phi in [0, pi]: cos は単調減少 → p_lo に対応するのが小さい角度
            phi_lo = math.acos(cos_from_lo)
            phi_hi = math.acos(cos_from_hi)
        else:
            # phi in [pi, 2*pi]: cos は単調増加 → p_hi に対応するのが小さい角度
            phi_lo = 2.0 * math.pi - math.acos(cos_from_hi)
            phi_hi = 2.0 * math.pi - math.acos(cos_from_lo)

        cand_min = (base_period + phi_lo) / K_val
        cand_max = (base_period + phi_hi) / K_val

        # 周期境界の微小ずれを補正しつつ、現在区間と共通部分を取る
        new_min = max(theta_min, cand_min)
        new_max = min(theta_max, cand_max)
        if new_min <= new_max + 1e-12:
            theta_min = max(0.0, new_min)
            theta_max = min(math.pi / 2.0, max(theta_min, new_max))

        a_lo = math.sin(theta_min) ** 2
        a_hi = math.sin(theta_max) ** 2
        half_width = 0.5 * (a_hi - a_lo)

        history.append(
            {
                "iteration": it,
                "k": k_cur,
                "shots": shots,
                "hits": hits,
                "upper_half_circle": upper_half_circle,
                "theta_interval": [float(theta_min), float(theta_max)],
                "probability_interval": [float(a_lo), float(a_hi)],
                "half_width": float(half_width),
            }
        )

        if half_width <= epsilon:
            break

    a_lo = float(math.sin(theta_min) ** 2)
    a_hi = float(math.sin(theta_max) ** 2)
    est_a = float(0.5 * (a_lo + a_hi))
    est_err_bound = float(0.5 * (a_hi - a_lo))

    exact_a = problem.exact_probability()
    exact_val = problem.exact_expected_value()
    est_val = problem.denormalize_amplitude(est_a)
    val_ci: Optional[List[float]] = None
    if est_val is not None:
        lo_v = problem.denormalize_amplitude(a_lo)
        hi_v = problem.denormalize_amplitude(a_hi)
        assert lo_v is not None and hi_v is not None
        val_ci = [float(lo_v), float(hi_v)]

    mc_comparison: Optional[Dict[str, Any]] = None
    if compare_classical_mc:
        mc_samples = max(total_shots, 100)
        mc_comparison = problem.classical_monte_carlo(
            num_samples=mc_samples,
            seed=seed,
            confidence=confidence,
        )

    elapsed = timer.elapsed()
    if backend == "qiskit":
        backend_label = "qiskit_statevector" if execution_mode == "exact" else "qiskit_aer"
        conv_sdk_step = "qd_gate_ir" if False else backend_label
    else:
        backend_label = "pennylane_exact" if execution_mode == "exact" else "pennylane_shots"
        conv_sdk_step = f"pennylane_ir->{backend_label}"

    gate_out = QdGateOutput(
        {
            "iqae_final": {
                "counts": dict(last_counts),
                "shots": shots,
                "bit_order": "little_endian",
                "device": backend_label,
                **({"metadata": last_meta.to_dict()} if last_meta is not None else {}),
            }
        }
    )

    eff_params = {
        "backend": backend,
        "epsilon": epsilon,
        "confidence": confidence,
        "shots": shots,
        "execution_mode": execution_mode,
        "max_iterations": max_iterations,
        "seed": seed,
        "compare_classical_mc": compare_classical_mc,
    }
    primary_value = float(est_val) if est_val is not None else float(est_a)
    abs_err_a = abs(est_a - exact_a)
    in_ci = (a_lo - 1e-9) <= exact_a <= (a_hi + 1e-9)

    statistical_audit = {
        "ci_method": (
            "exact_statevector_numerical_tolerance"
            if execution_mode == "exact"
            else "clopper_pearson_exact_binomial"
        ),
        "nominal_confidence": confidence,
        "alpha": alpha,
        "alpha_allocation_policy": "bonferroni_max_iterations",
        "alpha_per_iteration": alpha_per_iter,
        "max_iterations_budget": max_iterations,
        "iterations_executed": len(history),
        "pooled_same_k_steps": pooled_same_k_steps,
        "single_round_ci_coverage_guarantee": (
            "N/A in exact mode."
            if execution_mode == "exact"
            else "Exact >= 1 - alpha_per_iteration for a single non-pooled fixed-N binomial sample."
        ),
        "overall_adaptive_ci_caveat": (
            "Exact statevector mode has no sampling noise (tolerance 1e-12)."
            if execution_mode == "exact"
            else (
                "Bonferroni union bound across <= max_iterations rounds guarantees >= 1 - alpha "
                "under strictly fixed-sample rounds; same-k cumulative pooling and data-dependent "
                "early stopping introduce sequential peeking beyond fixed-N assumptions."
            )
        ),
    }

    sdk_circuit_provenance = {
        "backend": backend,
        "decomposition_sdk": cost_info.get("decomposition_sdk", backend),
        "gate_basis": cost_info.get("gate_basis", []),
        "state_prep_gate_count": cost_info["state_prep_gate_count"],
        "state_prep_depth": cost_info["state_prep_depth"],
        "oracle_gate_count": cost_info["oracle_gate_count"],
        "oracle_depth": cost_info["oracle_depth"],
        "grover_operator_gate_count": q_op_gate_count,
        "grover_operator_depth": q_op_depth,
        "max_circuit_gate_count": max_gate_count,
        "max_circuit_depth": max_depth,
    }

    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="qae.iterative",
        params=eff_params,
        backend=backend_label,
        backend_capabilities={
            "paradigm": "gate",
            "sdk": backend,
            "simulator": True,
            "requires_qpu": False,
            "num_qubits": problem.num_qubits,
            "execution_mode": execution_mode,
        },
        conversion_path=["amplitude_estimation_problem", "state_prep+oracle", "iqae", conv_sdk_step],
        conversion_kind="problem_level",
        dependencies=req_deps,
        verification_results={
            "exact_probability": exact_a,
            "absolute_error_probability": abs_err_a,
            "exact_within_confidence_interval": in_ci,
            "target_epsilon_achieved": est_err_bound <= epsilon + 1e-12,
        },
        extra={
            "objective_meaning": (
                "expected_payoff_value"
                if getattr(problem, "payoff_weights", None) is not None
                else "amplitude_probability"
            ),
            "convergence_guarantee": (
                "exact_statevector" if execution_mode == "exact" else "probabilistic_confidence_interval"
            ),
            "cost_caveat": (
                "Reported oracle queries exclude classical/quantum state-preparation and "
                "oracle compilation overhead; small-scale simulator runs do not demonstrate quantum advantage."
            ),
            "state_prep_cost": cost_info,
            "sdk_circuit_provenance": sdk_circuit_provenance,
            "statistical_audit": statistical_audit,
            **(
                {"provider_job_metadata": last_meta.to_dict()}
                if last_meta is not None
                else {}
            ),
        },
    )

    solution_payload = {
        "estimated_probability": est_a,
        "confidence_interval": [a_lo, a_hi],
        "estimation_error_bound": est_err_bound,
        "confidence_level": confidence,
        "exact_probability": exact_a,
        "absolute_error": abs_err_a,
        "exact_within_ci": in_ci,
        "estimated_expected_value": est_val,
        "expected_value_ci": val_ci,
        "exact_expected_value": exact_val,
        "absolute_error_expected_value": (
            abs(est_val - exact_val) if (est_val is not None and exact_val is not None) else None
        ),
        "payoff_normalization": problem.payoff_normalization(),
    }

    return QdExperimentResult(
        solution=solution_payload,
        objective_value=primary_value,
        problem_objective=primary_value,
        feasibility=True,
        sampling_distribution=dict(last_counts),
        timing=TimingBreakdown(total_s=elapsed, qpu_s=None),
        backend=backend_label,
        algorithm="qae.iterative",
        parameters=eff_params,
        random_seed=seed,
        resources=ResourceInfo(
            num_qubits=problem.num_qubits,
            shots=total_shots,
            gate_count=max_gate_count,
            circuit_depth=max_depth,
            extra={
                "backend": backend,
                "num_circuits_executed": num_circuits_executed,
                "total_oracle_queries": total_oracle_queries,
                "max_grover_power": max_k_used,
                "grover_operator_gate_count": q_op_gate_count,
                "grover_operator_depth": q_op_depth,
                "state_prep_gate_count": cost_info["state_prep_gate_count"],
                "state_prep_depth": cost_info["state_prep_depth"],
                "oracle_gate_count": cost_info["oracle_gate_count"],
                "oracle_depth": cost_info["oracle_depth"],
            },
        ),
        sense="estimate",
        message=(
            f"IQAE ({backend}) estimated a={est_a:.4f} (CI=[{a_lo:.4f}, {a_hi:.4f}], "
            f"half_width={est_err_bound:.4f}, circuits={num_circuits_executed}, queries={total_oracle_queries})."
        ),
        provenance=prov,
        raw={
            "iteration_history": history,
            "cost_info": cost_info,
            "sdk_circuit_provenance": sdk_circuit_provenance,
            "statistical_audit": statistical_audit,
            "classical_monte_carlo": mc_comparison,
            "gate_output": _to_json_native(gate_out.to_dict()),
        },
    )


@register_algorithm_class
class IterativeAmplitudeEstimation(QdAlgorithm):
    """反復量子振幅推定（Iterative Quantum Amplitude Estimation, ``qae.iterative``）。

    Qiskit / PennyLane 両バックエンドに対応し、共通推定ロジックを共有する。

    Example
    -------
    >>> from qudas.algorithms import IterativeAmplitudeEstimation
    >>> estimator = IterativeAmplitudeEstimation(epsilon=0.02, confidence=0.95, backend="pennylane")
    """

    algorithm_id = "qae.iterative"
    name = "Iterative Quantum Amplitude Estimation (IQAE)"
    version = "0.1.0"
    description = (
        "Iterative Quantum Amplitude Estimation (Grinko et al., 2021) for estimating "
        "event probabilities and normalized expectations on discrete distributions."
    )
    category = "amplitude_estimation"
    compatible_problems = ("amplitude_estimation",)
    required_dependencies = ("qiskit", "qiskit-aer", "scipy")
    backend_requirements = ("gate", "qiskit")
    required_problem_attrs = ("validate", "build_state_preparation_circuit", "exact_probability")
    problem_data_kind = "amplitude_estimation_problem"
    io_semantics = {"bit_order": "little_endian", "task": "probability_estimation"}
    pipeline_step_type_id = "qudas.algorithm.runner"

    _ALLOWED_KEYS = frozenset(
        {
            "backend",
            "epsilon",
            "confidence",
            "shots",
            "execution_mode",
            "max_iterations",
            "seed",
            "compare_classical_mc",
        }
    )

    def __init__(
        self,
        epsilon: float = 0.02,
        confidence: float = 0.95,
        shots: int = 100,
        execution_mode: str = "shots",
        max_iterations: int = 30,
        seed: Optional[int] = None,
        compare_classical_mc: bool = True,
        backend: str = "qiskit",
    ) -> None:
        super().__init__(
            backend=backend,
            epsilon=epsilon,
            confidence=confidence,
            shots=shots,
            execution_mode=execution_mode,
            max_iterations=max_iterations,
            seed=seed,
            compare_classical_mc=compare_classical_mc,
        )
        if self.backend == "pennylane":
            self.required_dependencies = ("pennylane", "scipy")
            self.backend_requirements = ("gate", "pennylane")

    @property
    def backend(self) -> str:
        return str(self._parameters["backend"])

    @property
    def epsilon(self) -> float:
        return float(self._parameters["epsilon"])

    @property
    def confidence(self) -> float:
        return float(self._parameters["confidence"])

    @property
    def shots(self) -> int:
        return int(self._parameters["shots"])

    @property
    def execution_mode(self) -> str:
        return str(self._parameters["execution_mode"])

    @property
    def max_iterations(self) -> int:
        return int(self._parameters["max_iterations"])

    @property
    def seed(self) -> Optional[int]:
        return self._parameters["seed"]

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"IterativeAmplitudeEstimation received unknown parameters: {unknown} "
                f"(allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        backend = str(params.get("backend", "qiskit")).lower()
        if backend not in ("qiskit", "pennylane"):
            raise ValueError(f"backend must be 'qiskit' or 'pennylane', got {backend!r}")
        epsilon = _check_positive_float("epsilon", params.get("epsilon", 0.02))
        if epsilon >= 0.5:
            raise ValueError(f"epsilon must be in (0, 0.5), got {epsilon}")
        confidence = _check_positive_float("confidence", params.get("confidence", 0.95))
        if confidence >= 1.0:
            raise ValueError(f"confidence must be in (0, 1), got {confidence}")
        shots = _check_positive_int("shots", params.get("shots", 100))
        execution_mode = str(params.get("execution_mode", "shots")).lower()
        if execution_mode not in ("shots", "exact"):
            raise ValueError(f"execution_mode must be 'shots' or 'exact', got {execution_mode!r}")
        max_iterations = _check_positive_int("max_iterations", params.get("max_iterations", 30))
        seed = _check_optional_seed(params.get("seed", None))
        compare_mc = bool(params.get("compare_classical_mc", True))
        return {
            "backend": backend,
            "epsilon": epsilon,
            "confidence": confidence,
            "shots": shots,
            "execution_mode": execution_mode,
            "max_iterations": max_iterations,
            "seed": seed,
            "compare_classical_mc": compare_mc,
        }


IQAE_SPEC = register_algorithm(
    IterativeAmplitudeEstimation.build_spec(
        default_parameters={
            "backend": "qiskit",
            "epsilon": 0.02,
            "confidence": 0.95,
            "shots": 100,
            "execution_mode": "shots",
            "max_iterations": 30,
            "seed": None,
            "compare_classical_mc": True,
        }
    )
)

__all__ = [
    "IterativeAmplitudeEstimation",
    "IQAE_SPEC",
    "build_grover_operator_circuit",
    "build_grover_power_circuit",
    "build_grover_operator_ir",
    "build_grover_power_ir",
    "invert_gate_ir",
    "run_iterative_amplitude_estimation",
]
