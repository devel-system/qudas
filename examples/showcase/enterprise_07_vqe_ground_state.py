"""Enterprise Sample 07: VQE による小規模 Hamiltonian の基底状態エネルギー推定。

2-qubit H2 型ハミルトニアンに対し、exact 状態ベクトルと finite-shots (Aer) を実行し、
独立した厳密固有値計算 (numpy.linalg.eigh) との差・収束履歴・資源を比較する。
"""

from __future__ import annotations

from qudas.algorithms import VQE
from qudas.applications import VQEGroundState


def main() -> None:
    print("=" * 72)
    print("Enterprise 07: VQE Ground State Estimation (2-qubit H2-like Hamiltonian)")
    print("=" * 72)

    app = VQEGroundState(
        pauli_terms=[
            ("II", -1.0523),
            ("IZ", 0.3979),
            ("ZI", -0.3979),
            ("ZZ", -0.0112),
            ("XX", 0.1809),
            ("YY", 0.1809),
        ],
        system_name="H2_minimal_2q",
    )

    for label, alg in [
        (
            "vqe_exact_powell",
            VQE(
                ansatz="two_local",
                reps=2,
                optimizer="powell",
                expectation_mode="exact",
                max_iter=80,
                seed=7,
            ),
        ),
        (
            "vqe_shots_cobyla",
            VQE(
                ansatz="ry_cnot",
                reps=1,
                optimizer="cobyla",
                expectation_mode="shots",
                shots=512,
                max_iter=20,
                seed=7,
            ),
        ),
    ]:
        out = app.solve(algorithm=alg)
        print(f"\n[{label}] backend={out['evaluation']['backend']}")
        print(
            f"  VQE energy   : {out['estimated_ground_energy']:.6f} "
            f"(exact={out['exact_ground_energy']:.6f}, gap={out['gap_to_exact']:+.6f})"
        )
        print(
            f"  Global opt?  : {out['global_optimality_guaranteed']} (variational heuristic)"
        )
        print(
            f"  Evaluations  : {len(out['convergence_history'])}, "
            f"depth={out['evaluation']['resources']['circuit_depth']}, "
            f"gates={out['evaluation']['resources']['gate_count']}, "
            f"time={out['evaluation']['timing']['total_s']:.3f}s"
        )


if __name__ == "__main__":
    main()
