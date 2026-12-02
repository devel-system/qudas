"""【企業価値 7】量子カーネル SVM 分類を「データリークなし・古典ベースライン併記」で運用する（v0.3.11）。

背景（他者との比較で効く点）
----------------------------
量子機械学習の比較で信頼を損なう典型は次の 3 点です。
  1. 前処理（スケーリング）を全データで fit し、テストデータの情報が学習に漏れる
  2. 古典ベースライン（RBF SVM など）を同条件で併記しない、または併記しても分割・前処理が揃っていない
  3. 推定したカーネル行列を無条件に PSD 射影し、テスト側の誤差を隠す

Qudas の ``QuantumKernelClassification`` は、
  - 前処理を **Train のみで fit**（``preprocessing`` に記録）
  - 同じ分割で古典 RBF SVM を併記（``classical_baseline_comparison``）
  - ``K_test`` に PSD 射影を適用せず、適用有無を ``kernel_diagnostics`` に記録
します。既存の ``QuantumKernel`` アルゴリズムを再利用しており、分類専用の量子コードは追加していません。

このスクリプトが示すこと
  A. **リーク検査**: Train を固定し、Test だけを極端な外れ値入りに差し替えても、Train カーネル行列と
     前処理パラメータが一切変わらない（= Test の情報が学習側へ流れていない）ことを機械的に確認
  B. **同条件の比較**: 3 種のデータ（分離 / XOR / 同心円）× 5 分割で、量子カーネル SVM と古典 RBF SVM の
     テスト精度を同じ分割・同じ前処理で併記し、平均と分散を出す。本設定（ZZ 特徴写像 reps=2）では
     量子カーネルは 3 データとも古典 RBF を下回る。この「負の結果」を同条件で隠さず併記できることが要点
  C. K_test への PSD 射影が適用されていない記録を確認

重要な限界
  - 2 次元・小標本・厳密状態ベクトルでの比較。量子優位や一般的な優位性は主張しない
  - 精度差は標本が小さいため統計的有意性は低い（結果は分散込みで表示）

実行: python sandbox/enterprise_07_kernel_classification_leak_guard.py
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from qudas.algorithms import QuantumKernel
from qudas.applications import QuantumKernelClassification

N_TRAIN = 16
N_TEST = 16
N_SPLITS = 5


def blobs(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.arange(n) % 2
    X = rng.normal(0.0, 0.35, (n, 2)) + np.where(y[:, None] == 1, 2.0, 0.0)
    return X, y


def xor(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    X = rng.uniform(-1.0, 1.0, (n, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y


def circles(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.arange(n) % 2
    r = np.where(y == 1, 1.0, 0.4)
    th = rng.uniform(0, 2 * np.pi, n)
    X = np.c_[r * np.cos(th), r * np.sin(th)] + rng.normal(0, 0.05, (n, 2))
    return X, y


DATASETS: Dict[str, Callable[[np.random.Generator, int], Tuple[np.ndarray, np.ndarray]]] = {
    "分離(blobs)": blobs,
    "XOR": xor,
    "同心円": circles,
}


def make_app(Xtr, ytr, Xte, yte) -> QuantumKernelClassification:
    return QuantumKernelClassification(
        X_train=Xtr.tolist(), y_train=ytr.tolist(), X_test=Xte.tolist(), y_test=yte.tolist(),
        preprocess="minmax_pi", C=1.0, probability=False, compare_classical_kernel="rbf", random_state=0,
    )


def main() -> None:
    alg = QuantumKernel(feature_map="zz_feature_map", reps=2, execution_mode="exact")
    ok_all = True

    # ------------------------------------------------------------------
    print("=== A. リーク検査: Test だけを外れ値入りへ差し替える ===")
    rng = np.random.default_rng(0)
    Xtr, ytr = xor(rng, N_TRAIN)
    Xte, yte = xor(rng, N_TEST)
    Xte_outlier = Xte.copy()
    Xte_outlier[0] = [1000.0, -1000.0]  # 極端な外れ値（全データで fit するスケーラなら Train 側も変わる）
    out1 = make_app(Xtr, ytr, Xte, yte).solve(algorithm=alg)
    out2 = make_app(Xtr, ytr, Xte_outlier, yte).solve(algorithm=alg)
    K1, K2 = np.asarray(out1["train_kernel_matrix"]), np.asarray(out2["train_kernel_matrix"])
    same_train_kernel = bool(np.allclose(K1, K2, atol=1e-12))
    prep1, prep2 = out1["preprocessing"], out2["preprocessing"]
    same_prep = prep1 == prep2
    print(f"  Train カーネル行列が不変: {same_train_kernel}（最大差 {np.max(np.abs(K1 - K2)):.2e}）")
    print(f"  前処理パラメータが不変  : {same_prep}")
    print(f"  前処理の記録            : fitted_on={prep1.get('fitted_on')}, leakage_prevented={prep1.get('leakage_prevented')}")
    ok_a = same_train_kernel and same_prep and bool(prep1.get('leakage_prevented'))
    print(f"    [{'PASS' if ok_a else 'FAIL'}] Test の変更が Train 側に影響しない")
    ok_all &= ok_a

    # ------------------------------------------------------------------
    print(f"\n=== B. 同条件比較: {len(DATASETS)} データ × {N_SPLITS} 分割（Train {N_TRAIN} / Test {N_TEST}）===")
    print(f"  {'dataset':<12} {'量子カーネル平均±sd':>20} {'古典 RBF 平均±sd':>20} {'ラベル一致率':>12}")
    psd_flags = []
    for name, gen in DATASETS.items():
        q_acc, c_acc, agree = [], [], []
        for seed in range(N_SPLITS):
            rng = np.random.default_rng(100 + seed)
            Xtr, ytr = gen(rng, N_TRAIN)
            Xte, yte = gen(rng, N_TEST)
            out = make_app(Xtr, ytr, Xte, yte).solve(algorithm=alg)
            base = out["classical_baseline_comparison"]
            q_acc.append(out["classification_metrics"]["accuracy"])
            c_acc.append(base["classical_accuracy"])
            agree.append(base["agreement_rate_with_quantum"])
            psd_flags.append(out["kernel_diagnostics"]["test"]["psd_projection_applied"])
        print(f"  {name:<12} {np.mean(q_acc):>10.3f} ± {np.std(q_acc):.3f} {np.mean(c_acc):>12.3f} ± {np.std(c_acc):.3f}"
              f" {np.mean(agree):>12.3f}")

    # ------------------------------------------------------------------
    print("\n=== C. K_test への PSD 射影 ===")
    no_proj = not any(psd_flags)
    print(f"  全 {len(psd_flags)} 実行で K_test への PSD 射影は適用されていない: {no_proj}")
    print(f"    [{'PASS' if no_proj else 'FAIL'}] Test カーネルを無条件に補正していない")
    ok_all &= no_proj

    print("\n所見: 量子カーネルが古典 RBF を常に上回るわけではない。価値は、同じ分割・同じ前処理で併記され、")
    print("      リーク検査と PSD 補正の有無が結果に残る点にある（量子優位は主張しない）。")
    if not ok_all:
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
