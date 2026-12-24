"""Research Sample 05: Gate & Hybrid アルゴリズムの独立数学検証・資源監査。

検証項目:
1. 状態ベクトル (exact) vs 有限 shots の差 (VQE / QuantumKernel)
2. IQAE の Grover 演算子 P(obj=1) == sin^2((2k+1)theta_a) 厳密一致と信頼区間
3. Quantum Kernel 行列の対称性・対角要素・最小固有値 (PSD 性)
4. Qiskit <-> QdAlgorithmIR <-> PennyLane の状態ベクトル忠実度 (bit_order 規約含む)
5. Circuit depth / gate count / shots / 実行時間の定量計測
(注: 小規模シミュレータ実行であり、量子優位性は主張しない)
"""

from __future__ import annotations

import math

import numpy as np

from qudas.algorithms import IterativeAmplitudeEstimation, QuantumKernel, VQE
from qudas.algorithms.amplitude_estimation import (
    build_grover_operator_circuit,
    build_grover_power_circuit,
)
from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane
from qudas.gate.gate_ir import QdGateIR
from qudas.gate.ir import QdAlgorithmIR
from qudas.problem import (
    AmplitudeEstimationProblem,
    HamiltonianProblem,
    QuantumKernelProblem,
)


def main() -> None:
    print("=" * 72)
    print("Research 05: Independent Mathematical & Resource Audit (v0.3.10)")
    print("=" * 72)

    # 1. IQAE Grover 解析式検算
    from qiskit.quantum_info import Statevector

    ae_prob = AmplitudeEstimationProblem(
        probabilities=[0.15, 0.25, 0.40, 0.20], good_states=[1, 3]
    )
    a_exact = ae_prob.exact_probability()
    theta_a = math.asin(math.sqrt(a_exact))
    a_qc, cost = ae_prob.build_state_preparation_circuit()
    q_qc = build_grover_operator_circuit(a_qc, ae_prob.objective_qubit)
    max_grover_err = 0.0
    for k in range(4):
        qc_k = build_grover_power_circuit(
            a_qc, q_qc, k, ae_prob.objective_qubit, measure_objective=False
        )
        p_obs = float(
            np.real(
                Statevector.from_instruction(qc_k).probabilities(
                    [ae_prob.objective_qubit]
                )[1]
            )
        )
        p_ref = math.sin((2 * k + 1) * theta_a) ** 2
        max_grover_err = max(max_grover_err, abs(p_obs - p_ref))
    r_iqae = IterativeAmplitudeEstimation(
        epsilon=0.025, confidence=0.95, shots=100, seed=42
    ).run(ae_prob)
    print(
        f"\n[1] IQAE Grover analytical check: max |P_obs - sin^2((2k+1)theta)| = {max_grover_err:.2e}"
    )
    print(
        f"    IQAE shots: a_hat={r_iqae.solution['estimated_probability']:.4f}, "
        f"CI={r_iqae.solution['confidence_interval']}, exact={a_exact:.4f}, "
        f"in_CI={r_iqae.solution['exact_within_ci']}, queries={r_iqae.resources.extra['total_oracle_queries']}"
    )

    # 2. VQE exact vs shots
    h_prob = HamiltonianProblem(terms=[("Z", 0.5), ("X", 0.5)], name="1q_zx")
    exact_e = h_prob.exact_ground_state()["ground_energy"]
    r_vqe_ex = VQE(
        ansatz="two_local",
        reps=1,
        optimizer="powell",
        expectation_mode="exact",
        max_iter=50,
        seed=42,
    ).run(h_prob)
    r_vqe_sh = VQE(
        ansatz="ry_cnot",
        reps=1,
        optimizer="cobyla",
        expectation_mode="shots",
        shots=512,
        max_iter=20,
        seed=42,
    ).run(h_prob)
    print(f"\n[2] VQE exact vs shots (true E0={exact_e:.6f}):")
    print(
        f"    exact: E={r_vqe_ex.objective_value:.6f}, gap={r_vqe_ex.solution['gap_to_exact']:+.2e}, "
        f"depth={r_vqe_ex.resources.circuit_depth}, gates={r_vqe_ex.resources.gate_count}, t={r_vqe_ex.timing.total_s:.3f}s"
    )
    print(
        f"    shots: E={r_vqe_sh.objective_value:.6f}, gap={r_vqe_sh.solution['gap_to_exact']:+.2e}, "
        f"shots={r_vqe_sh.resources.shots}, circuits={r_vqe_sh.resources.extra['num_circuits_executed']}, t={r_vqe_sh.timing.total_s:.3f}s"
    )

    # 3. Quantum Kernel exact vs finite shots PSD diagnostic
    X = np.array([[0.1, 0.2], [0.2, 0.1], [2.1, 2.2], [2.2, 2.0]])
    k_prob = QuantumKernelProblem(X_train=X)
    r_k_ex = QuantumKernel(
        feature_map="zz_feature_map", reps=2, execution_mode="exact"
    ).run(k_prob)
    r_k_sh = QuantumKernel(
        feature_map="zz_feature_map",
        reps=2,
        execution_mode="shots",
        shots=1024,
        enforce_psd=True,
        seed=42,
    ).run(k_prob)
    diff_k = float(
        np.max(
            np.abs(
                np.asarray(r_k_ex.solution["kernel_matrix"])
                - np.asarray(r_k_sh.solution["kernel_matrix"])
            )
        )
    )
    print("\n[3] Quantum Kernel matrix properties:")
    print(
        f"    exact: sym={r_k_ex.solution['diagnostics']['is_symmetric']}, "
        f"min_eig={r_k_ex.solution['diagnostics']['min_eigenvalue']:.2e}, psd={r_k_ex.solution['diagnostics']['is_psd']}"
    )
    print(
        f"    shots: raw_min_eig={r_k_sh.solution['diagnostics']['raw_min_eigenvalue']:.2e}, "
        f"post_psd={r_k_sh.solution['diagnostics']['is_psd']}, max|K_ex - K_sh|={diff_k:.4f}"
    )

    # 4. Qiskit vs PennyLane statevector fidelity
    ir = QdAlgorithmIR(
        gates=[
            QdGateIR("h", targets=[0]),
            QdGateIR("ry", targets=[1], params=[0.9]),
            QdGateIR("cx", controls=[0], targets=[1]),
            QdGateIR("rz", targets=[1], params=[0.4]),
            QdGateIR("cz", controls=[1], targets=[2]),
            QdGateIR("rx", targets=[2], params=[1.2]),
        ],
        num_qubits=3,
    )
    sv_qk = np.asarray(Statevector.from_instruction(ir.to_qiskit()).data, dtype=complex)
    sv_pl = simulate_ir_statevector_pennylane(ir)
    fidelity = float(np.abs(np.vdot(sv_qk, sv_pl)) ** 2)
    print(f"\n[4] Qiskit vs PennyLane 3-qubit statevector fidelity = {fidelity:.12f}")
    print(
        "\nNote: All runs are small-scale local simulations; no quantum advantage is claimed."
    )


if __name__ == "__main__":
    main()
