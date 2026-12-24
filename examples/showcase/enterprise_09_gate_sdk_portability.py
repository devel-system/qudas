"""Enterprise Sample 09: 同一 Gate Application の SDK 切り替え比較 (Qiskit vs PennyLane)。

同一の VQEGroundState / QuantumKernelClustering Application 入力に対し、
`backend="qiskit"` と `backend="pennylane"` の 1 引数のみを切り替えて実行し、
結果の厳密一致と改修箇所の最小化を実証する。
"""

from __future__ import annotations

import numpy as np

from qudas.algorithms import QuantumKernel, VQE
from qudas.applications import QuantumKernelClustering, VQEGroundState


def main() -> None:
    print("=" * 72)
    print("Enterprise 09: Gate SDK Portability (Qiskit vs PennyLane, 1-arg switch)")
    print("=" * 72)

    # 1. VQEGroundState: Qiskit vs PennyLane
    vqe_app = VQEGroundState(
        pauli_terms={"IZ": 0.4, "ZI": -0.4, "ZZ": -0.1, "XX": 0.25, "YY": 0.25},
        system_name="2q_portable_hamiltonian",
    )
    vqe_qk = vqe_app.solve(
        VQE(
            ansatz="two_local",
            reps=1,
            optimizer="powell",
            expectation_mode="exact",
            max_iter=60,
            seed=42,
            backend="qiskit",
        )
    )
    vqe_pl = vqe_app.solve(
        VQE(
            ansatz="two_local",
            reps=1,
            optimizer="powell",
            expectation_mode="exact",
            max_iter=60,
            seed=42,
            backend="pennylane",
        )
    )
    print("\n[Application 1: VQEGroundState]")
    print(
        f"  Qiskit    : E={vqe_qk['estimated_ground_energy']:.8f}, "
        f"gap={vqe_qk['gap_to_exact']:.2e}, time={vqe_qk['evaluation']['timing']['total_s']:.3f}s"
    )
    print(
        f"  PennyLane : E={vqe_pl['estimated_ground_energy']:.8f}, "
        f"gap={vqe_pl['gap_to_exact']:.2e}, time={vqe_pl['evaluation']['timing']['total_s']:.3f}s"
    )
    print(
        f"  |E_qiskit - E_pennylane| = {abs(vqe_qk['estimated_ground_energy'] - vqe_pl['estimated_ground_energy']):.2e}"
    )

    # 2. QuantumKernelClustering: Qiskit vs PennyLane
    cluster_app = QuantumKernelClustering(
        features=[[0.1, 0.2], [0.2, 0.1], [5.0, 5.1], [5.1, 4.9]],
        sample_ids=["p0", "p1", "p2", "p3"],
        n_clusters=2,
        clustering_method="spectral",
        random_state=0,
    )
    ck_qk = cluster_app.solve(
        QuantumKernel(
            feature_map="zz_feature_map",
            reps=2,
            execution_mode="exact",
            backend="qiskit",
        )
    )
    ck_pl = cluster_app.solve(
        QuantumKernel(
            feature_map="zz_feature_map",
            reps=2,
            execution_mode="exact",
            backend="pennylane",
        )
    )
    max_k_diff = float(
        np.max(
            np.abs(
                np.asarray(ck_qk["kernel_matrix"]) - np.asarray(ck_pl["kernel_matrix"])
            )
        )
    )
    print("\n[Application 2: QuantumKernelClustering]")
    print(
        f"  Qiskit    : labels={ck_qk['cluster_labels']}, "
        f"silhouette={ck_qk['cluster_metrics']['silhouette_score']:.4f}, "
        f"time={ck_qk['evaluation']['timing']['total_s']:.3f}s"
    )
    print(
        f"  PennyLane : labels={ck_pl['cluster_labels']}, "
        f"silhouette={ck_pl['cluster_metrics']['silhouette_score']:.4f}, "
        f"time={ck_pl['evaluation']['timing']['total_s']:.3f}s"
    )
    print(f"  max |K_qiskit - K_pennylane| = {max_k_diff:.2e}")


if __name__ == "__main__":
    main()
