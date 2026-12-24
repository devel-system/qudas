"""Enterprise Sample 11: 同一分類 Application の Qiskit / PennyLane 切替。

同一の `QuantumKernelClassification` アプリケーション入力に対し、
`QuantumKernel(backend="qiskit")` と `QuantumKernel(backend="pennylane")` の
1 引数のみを切り替えて Exact モードの数値同値性および Shots モードの統計整合を確認する。
"""

from __future__ import annotations

import numpy as np

from qudas.algorithms import QuantumKernel
from qudas.applications import QuantumKernelClassification


def main() -> None:
    print("=" * 72)
    print("Enterprise 11: QuantumKernelClassification Qiskit vs PennyLane")
    print("=" * 72)

    app = QuantumKernelClassification(
        X_train=[
            [0.1, 0.2],
            [0.25, 0.15],
            [0.15, 0.3],
            [2.1, 2.3],
            [2.4, 2.2],
            [2.2, 2.5],
        ],
        y_train=[0, 0, 0, 1, 1, 1],
        X_test=[[0.18, 0.22], [2.25, 2.35]],
        y_test=[0, 1],
        preprocess="minmax_pi",
        C=1.0,
    )

    # 1. Exact statevector comparison (numerical equivalence expected)
    out_qk_ex = app.solve(
        QuantumKernel(
            feature_map="zz_feature_map",
            reps=2,
            execution_mode="exact",
            backend="qiskit",
        )
    )
    out_pl_ex = app.solve(
        QuantumKernel(
            feature_map="zz_feature_map",
            reps=2,
            execution_mode="exact",
            backend="pennylane",
        )
    )
    k_tr_diff = float(
        np.max(
            np.abs(
                np.asarray(out_qk_ex["train_kernel_matrix"])
                - np.asarray(out_pl_ex["train_kernel_matrix"])
            )
        )
    )
    k_te_diff = float(
        np.max(
            np.abs(
                np.asarray(out_qk_ex["test_kernel_matrix"])
                - np.asarray(out_pl_ex["test_kernel_matrix"])
            )
        )
    )
    score_diff = float(
        np.max(
            np.abs(
                np.asarray(out_qk_ex["decision_scores"])
                - np.asarray(out_pl_ex["decision_scores"])
            )
        )
    )

    print("\n[Exact Mode]")
    print(
        f"  Qiskit    : labels={out_qk_ex['predicted_labels']}, acc={out_qk_ex['classification_metrics']['accuracy']:.4f}"
    )
    print(
        f"  PennyLane : labels={out_pl_ex['predicted_labels']}, acc={out_pl_ex['classification_metrics']['accuracy']:.4f}"
    )
    print(f"  Max |K_train_qk - K_train_pl| = {k_tr_diff:.2e}")
    print(f"  Max |K_test_qk  - K_test_pl|  = {k_te_diff:.2e}")
    print(f"  Max |score_qk   - score_pl|   = {score_diff:.2e}")

    # 2. Finite-shots comparison (statistical tolerance, not identical samples)
    out_qk_sh = app.solve(
        QuantumKernel(
            feature_map="angle_ry",
            reps=1,
            execution_mode="shots",
            shots=512,
            seed=42,
            backend="qiskit",
        )
    )
    out_pl_sh = app.solve(
        QuantumKernel(
            feature_map="angle_ry",
            reps=1,
            execution_mode="shots",
            shots=512,
            seed=42,
            backend="pennylane",
        )
    )
    print("\n[Shots Mode (shots=512)]")
    print(
        f"  Qiskit    : backend={out_qk_sh['evaluation']['backend']}, "
        f"labels={out_qk_sh['predicted_labels']}, acc={out_qk_sh['classification_metrics']['accuracy']:.4f}"
    )
    print(
        f"  PennyLane : backend={out_pl_sh['evaluation']['backend']}, "
        f"labels={out_pl_sh['predicted_labels']}, acc={out_pl_sh['classification_metrics']['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
