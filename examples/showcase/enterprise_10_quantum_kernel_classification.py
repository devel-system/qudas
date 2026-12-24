"""Enterprise Sample 10: Quantum Kernel SVM 教師あり分類アプリケーション。

既存の `QuantumKernel` アルゴリズムを再利用し、前処理（Train-only fit） ->
Quantum Feature Map -> Train/Test カーネル行列推定 -> 古典 precomputed SVC 学習・予測
-> 古典 RBF SVM ベースライン比較・混同行列・PSD 診断までを最短コードで実行する。
"""

from __future__ import annotations

from qudas.algorithms import QuantumKernel
from qudas.applications import QuantumKernelClassification


def main() -> None:
    print("=" * 72)
    print("Enterprise 10: Quantum Kernel SVM Classification (Reusing QuantumKernel)")
    print("=" * 72)

    X_train = [
        [0.10, 0.15],
        [0.25, 0.20],
        [0.18, 0.30],
        [0.32, 0.12],
        [2.20, 2.30],
        [2.40, 2.15],
        [2.10, 2.45],
        [2.35, 2.40],
    ]
    y_train = [0, 0, 0, 0, 1, 1, 1, 1]
    X_test = [
        [0.22, 0.18],
        [2.25, 2.35],
        [0.28, 0.24],
        [2.18, 2.28],
    ]
    y_test = [0, 1, 0, 1]

    app = QuantumKernelClassification(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        preprocess="minmax_pi",
        C=1.0,
        probability=False,
        compare_classical_kernel="rbf",
        random_state=42,
    )

    for label, alg in [
        (
            "exact_statevector",
            QuantumKernel(feature_map="zz_feature_map", reps=1, execution_mode="exact"),
        ),
        (
            "shots_aer",
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=1,
                execution_mode="shots",
                shots=512,
                enforce_psd=True,
                seed=42,
            ),
        ),
    ]:
        out = app.solve(algorithm=alg)
        cm = out["classification_metrics"]
        diag = out["kernel_diagnostics"]
        cls_base = out["classical_baseline_comparison"]
        tr_shape = [len(out["train_kernel_matrix"]), len(out["train_kernel_matrix"][0])]
        print(f"\n[{label}]")
        print(f"  Predicted labels   : {out['predicted_labels']} (true={y_test})")
        print(
            f"  Decision scores    : {[round(s, 4) for s in out['decision_scores']]} (uncalibrated margins)"
        )
        print(
            f"  Accuracy / F1      : acc={cm['accuracy']:.4f}, macro_f1={cm['f1_macro']:.4f}"
        )
        print(f"  Confusion matrix   : {out['confusion_matrix']}")
        print(
            f"  Kernel diagnostics : train_shape={tr_shape}, "
            f"test_shape={diag['test']['shape']}, "
            f"train_psd={diag['train']['is_psd']}, "
            f"test_psd_proj={diag['test']['psd_projection_applied']}"
        )
        print(
            f"  Classical RBF SVM  : acc={cls_base['classical_accuracy']:.4f}, "
            f"label_agreement={cls_base['agreement_rate_with_quantum']:.4f}, "
            f"kernel_alignment={cls_base['kernel_alignment']:.4f}"
        )
        print(f"  Model persistence  : {out['model_persistence']['restoration_mode']}")


if __name__ == "__main__":
    main()
