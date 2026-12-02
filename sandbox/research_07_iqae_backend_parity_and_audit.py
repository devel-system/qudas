"""【研究価値 7】IQAE を Qiskit / PennyLane の 2 バックエンドで同条件比較し、統計監査の記録を検証する（v0.3.12+）。

背景（他者との比較で効く点）
----------------------------
振幅推定の実装比較では、次の点が曖昧なまま結果だけが並びがちです。
  - 異なる SDK の実装を比べるとき、推定ロジック（信頼区間・反復制御）まで別物になっていて、
    SDK の差なのかアルゴリズムの差なのか分離できない
  - 信頼区間（CI）の統計的な保証が「どの条件で成り立つか」が明記されない
    （適応的に反復を止める手法は、固定標本の保証をそのまま主張できない）

Qudas の IQAE は推定ロジックを共有したまま ``backend="qiskit"|"pennylane"`` を切り替えられ、
結果に ``provenance.statistical_audit``（CI 手法・有意水準の配分・エポック予算・実行反復数・注意書き）を残します。
そのため、回路実行 SDK だけが異なる比較と、統計的主張の範囲の確認を同じ実験で行えます。

このスクリプトが示すこと
  A. 4 つの確率分布 × 10 seed で、両バックエンドの推定値と回路資源を比較
     - オラクルのゲート数・深さは、同一論理回路なので全実行で完全一致するはず
     - Grover 演算子・状態準備のゲート数は SDK ごとの分解方法に依存する（差は比として報告。一致は期待しない）
     - 反復の経路（何回 Grover を回すか）は乱数標本に依存するため、オラクル呼び出し総数は実行ごとに異なり得る
       （平均で比較する。完全一致は期待しない）
     - 推定値は CI 幅以内で整合するはず
  B. 統計監査レコードの内容検証（v0.3.12 以降の既定: Beta-Binomial Martingale CS）:
       - CI 手法 = beta_binomial_martingale_cs
       - Epoch Bonferroni 配分: alpha_per_epoch × epoch_budget ≈ alpha
       - distinct_k_epochs_used ≤ epoch_budget
       - overall_coverage_guaranteed == True（理想無雑音回路モデル下）
       - 実行反復数 ≤ max_iterations_budget
       - 保証範囲の説明（overall_adaptive_ci_caveat）が存在する
  C. 真の確率を被覆した割合（経験被覆率）を両バックエンドで報告。
     既定の martingale_cs では理想シミュレータ上の同時被覆が理論保証されるが、
     ここでの被覆率は有限試行の経験値であることも明示する。

重要な限界
  - 比較対象は 2 つの回路実行バックエンドであり、速度比較や量子優位の主張ではない
  - 両者の推定値は乱数ストリームが異なるため完全一致はしない。差は CI 幅の範囲内かで評価する
  - 実ハードウェア雑音下では overall_coverage_guaranteed のモデル前提が崩れ、保証は適用されない

実行: python sandbox/research_07_iqae_backend_parity_and_audit.py
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.problem import AmplitudeEstimationProblem

DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
    "p≈0.45": {"probabilities": [0.15, 0.25, 0.40, 0.20], "good_states": [1, 3]},
    "p≈0.10": {"probabilities": [0.60, 0.30, 0.07, 0.03], "good_states": [2, 3]},
    "p≈0.80": {"probabilities": [0.05, 0.15, 0.50, 0.30], "good_states": [2, 3]},
    "p≈0.03": {"probabilities": [0.90, 0.07, 0.02, 0.01], "good_states": [2, 3]},
}
N_SEEDS = 10
EPS = 0.05
SHOTS = 100
BACKENDS = ("qiskit", "pennylane")


def audit_of(res) -> Dict[str, Any]:
    return dict((res.provenance or {}).get("statistical_audit") or {})


def main() -> None:
    resources_equal = True
    est_diff_in_ci: List[bool] = []
    audit_ok = True
    covers = {b: [] for b in BACKENDS}
    errs = {b: [] for b in BACKENDS}
    caveat_present = True
    gate_ratio: List[float] = []

    print(f"epsilon={EPS}, shots={SHOTS}, seed {N_SEEDS} 本, backends={BACKENDS}")
    print(f"\n  {'dist':<8} {'exact p':>8} | {'qiskit 平均誤差':>14} {'PL 平均誤差':>12} | {'平均クエリ数 qk/pl':>18}")
    for name, spec in DISTRIBUTIONS.items():
        problem = AmplitudeEstimationProblem(**spec)
        p = problem.exact_probability()
        per_be = {b: [] for b in BACKENDS}
        for seed in range(N_SEEDS):
            row = {}
            for be in BACKENDS:
                r = IterativeAmplitudeEstimation(
                    epsilon=EPS, confidence=0.95, shots=SHOTS, seed=seed, backend=be
                ).run(problem)
                row[be] = r
                per_be[be].append(r)
                covers[be].append(bool(r.solution["exact_within_ci"]))
                errs[be].append(abs(r.solution["estimated_probability"] - p))

                a = audit_of(r)
                alpha = a.get("alpha")
                per_epoch = a.get("alpha_per_epoch")
                epoch_budget = a.get("epoch_budget")
                epochs_used = a.get("distinct_k_epochs_used")
                budget = a.get("max_iterations_budget")
                audit_ok &= (
                    a.get("ci_method") == "beta_binomial_martingale_cs"
                    and a.get("requested_ci_method") == "martingale_cs"
                    and a.get("alpha_allocation_policy") == "ville_martingale_cs_plus_epoch_bonferroni"
                    and a.get("overall_coverage_guaranteed") is True
                    and alpha is not None
                    and per_epoch is not None
                    and epoch_budget is not None
                    and abs(float(per_epoch) * float(epoch_budget) - float(alpha)) < 1e-9
                    and epochs_used is not None
                    and int(epochs_used) <= int(epoch_budget)
                    and a.get("iterations_executed", 10**9) <= budget
                )
                caveat_present &= bool(a.get("overall_adaptive_ci_caveat"))

            qk, pl = row["qiskit"], row["pennylane"]
            keys = ("oracle_gate_count", "oracle_depth")
            gate_ratio.append(pl.resources.extra["grover_operator_gate_count"] / qk.resources.extra["grover_operator_gate_count"])
            same = all(qk.resources.extra[k] == pl.resources.extra[k] for k in keys)
            resources_equal &= same
            lo, hi = qk.solution["confidence_interval"]
            est_diff_in_ci.append(abs(qk.solution["estimated_probability"] - pl.solution["estimated_probability"]) <= (hi - lo))

        q = np.mean([r.resources.extra["total_oracle_queries"] for r in per_be["qiskit"]])
        qp = np.mean([r.resources.extra["total_oracle_queries"] for r in per_be["pennylane"]])
        print(f"  {name:<8} {p:>8.3f} | {np.mean([abs(r.solution['estimated_probability'] - p) for r in per_be['qiskit']]):>14.5f}"
              f" {np.mean([abs(r.solution['estimated_probability'] - p) for r in per_be['pennylane']]):>12.5f}"
              f" | {q:>8.0f} / {qp:<8.0f}")

    print(f"\n  Grover 演算子ゲート数の比 PennyLane/Qiskit: 平均 {np.mean(gate_ratio):.2f}"
          f"（範囲 {min(gate_ratio):.2f}〜{max(gate_ratio):.2f}）← 分解方法の違いによる SDK 依存の資源差")

    print("\n=== B. 統計監査レコード（martingale_cs）===")
    print(f"  CI=beta_binomial_martingale_cs / epoch Bonferroni / epochs≤budget / coverage_guaranteed を全実行で確認: {audit_ok}")
    print(f"  保証範囲の説明（overall_adaptive_ci_caveat）が全実行に付与: {caveat_present}")

    print("\n=== C. 経験被覆率（名目 95%、有限試行の経験値；理想シミュレータ上では理論保証あり）===")
    for be in BACKENDS:
        print(f"  {be:<10} 被覆率 {np.mean(covers[be]):.0%}（{len(covers[be])} 実行）, 平均|誤差| {np.mean(errs[be]):.5f}")

    checks = {
        "全実行でオラクルのゲート数・深さがバックエンド間で完全一致": resources_equal,
        "両バックエンドの推定値の差が CI 幅以内（全実行）": all(est_diff_in_ci),
        "統計監査レコードの内容が仕様どおり": audit_ok and caveat_present,
        "両バックエンドの経験被覆率が 90% 以上": all(np.mean(covers[b]) >= 0.90 for b in BACKENDS),
    }
    print()
    for name, ok in checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    print("\n注意: 回路実行 SDK の比較であり、速度・量子優位の主張ではない。被覆率は経験値。")
    if not all(checks.values()):
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
