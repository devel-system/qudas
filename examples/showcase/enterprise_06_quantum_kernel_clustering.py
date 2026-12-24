"""Enterprise Sample 06: Quantum Kernel Clustering Application。

業務レコードから前処理 -> Quantum Feature Map -> Quantum Kernel 行列推定
-> 古典 Spectral Clustering -> クラスタ評価 & 古典 RBF カーネル比較までを実行する。
量子処理（カーネル推定）と古典処理（前処理・クラスタリング）の役割分離を明示する。
"""

from __future__ import annotations

from qudas.algorithms import QuantumKernel
from qudas.applications import QuantumKernelClustering


def main() -> None:
    print("=" * 72)
    print("Enterprise 06: Quantum Kernel Clustering (Hybrid Quantum-Classical)")
    print("=" * 72)

    records = [
        {"id": "acct_01", "features": [1.0, 1.2]},
        {"id": "acct_02", "features": [1.3, 0.9]},
        {"id": "acct_03", "features": [0.8, 1.1]},
        {"id": "acct_04", "features": [8.9, 9.1]},
        {"id": "acct_05", "features": [9.2, 8.7]},
        {"id": "acct_06", "features": [8.7, 9.0]},
    ]

    app = QuantumKernelClustering(
        records=records,
        n_clusters=2,
        preprocess="minmax_pi",
        clustering_method="spectral",
        compare_classical_kernel="rbf",
        random_state=0,
    )

    for mode_label, alg in [
        (
            "exact_statevector",
            QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact"),
        ),
        (
            "finite_shots_aer",
            QuantumKernel(
                feature_map="angle_ry",
                reps=1,
                execution_mode="shots",
                shots=1024,
                enforce_psd=True,
                seed=42,
            ),
        ),
    ]:
        out = app.solve(algorithm=alg)
        diag = out["kernel_diagnostics"]
        cls_cmp = out["classical_baseline_comparison"]
        print(f"\n[{mode_label}]")
        print(f"  Roles       : {out['computation_roles']}")
        print(f"  Assignments : {out['assignments']}")
        print(
            f"  Diagnostics : symmetric={diag['is_symmetric']}, psd={diag['is_psd']}, "
            f"min_eig={diag['min_eigenvalue']:.4e}, psd_proj={diag['psd_projection_applied']}"
        )
        print(
            f"  Metrics     : quantum_silhouette={out['cluster_metrics']['silhouette_score']:.4f}, "
            f"classical_rbf_silhouette={cls_cmp['classical_silhouette_score']:.4f}, "
            f"ARI_vs_classical={cls_cmp['adjusted_rand_index_vs_classical']:.4f}, "
            f"kernel_alignment={cls_cmp['kernel_alignment']:.4f}"
        )
        print(
            f"  Resources   : qubits={out['evaluation']['resources']['num_qubits']}, "
            f"shots={out['evaluation']['resources'].get('shots')}, "
            f"time={out['evaluation']['timing']['total_s']:.3f}s"
        )


if __name__ == "__main__":
    main()
