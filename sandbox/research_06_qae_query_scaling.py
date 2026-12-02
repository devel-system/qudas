"""【研究価値 6】Iterative Amplitude Estimation の精度スケーリングを、同一インターフェースで実測する（v0.3.11）。

背景（他者との比較で効く点）
----------------------------
量子振幅推定は「古典モンテカルロの誤差 ε ~ N^{-1/2} に対し、オラクル呼び出し回数 N の ε ~ N^{-1}」と
説明されますが、論文の主張は漸近的で、実際のアルゴリズム定数（ショット数・反復ごとの CI 分割）を
含めた「有限 ε での交差点」はあまり示されません。さらに、
  - 推定誤差だけでなく、報告された信頼区間が真値を被覆するか（キャリブレーション）
  - オラクル呼び出し総数がどの粒度で記録されるか
は実装ごとに扱いが違い、比較しにくいものです。

Qudas の ``IterativeAmplitudeEstimation`` は ``resources.extra["total_oracle_queries"]`` と
``solution["exact_within_ci"]``（真値が既知なら被覆の有無）を標準で返すので、
ε を振った実測から次を一括で出せます。
  1. 平均オラクル呼び出し回数 vs ε の log-log 傾き（理論: 約 -1）
  2. 信頼区間の被覆率（設定 95%）
  3. 古典モンテカルロ（Wald 区間）が同じ ε に必要な標本数（解析式）との比較と、外挿した交差点
  4. 古典モンテカルロの標本数の式を、実際に乱択実行して経験的に検証

このスクリプトが示すこと（結論の先出し）
  - IQAE のオラクル回数は ε に対しほぼ ε^-1 でスケールし、古典の ε^-2 より傾きが緩い
  - ただし本設定（shots=100）では、粗い ε（0.1, 0.05 付近）では古典 MC のほうがクエリ数が少なく、
    交差点は ε≈0.02 前後。「十分小さな ε で初めてクエリ数が少なくなる」ことを数字で示す
    （実測値は seed 平均。ε=0.003 では約 1/8）

重要な限界
  - 比較しているのは「オラクル呼び出し回数（クエリ数）」のみ。シミュレータ上の実行時間ではない
  - 古典側は「状態から直接サンプリングできる」場合の標本数。量子優位の主張ではない
  - 被覆率は 20 seed の経験値で、IQAE の CI は保守的な設計のため 100% 近くになり得る

実行: python sandbox/research_06_qae_query_scaling.py
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.problem import AmplitudeEstimationProblem

EPS_LIST = [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]
N_SEEDS = 20
SHOTS = 100
CONF = 0.95
Z = 1.959964  # 両側 95%


def loglog_slope(x: List[float], y: List[float]) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main() -> None:
    problem = AmplitudeEstimationProblem(probabilities=[0.15, 0.25, 0.40, 0.20], good_states=[1, 3])
    p = problem.exact_probability()
    print(f"真の確率 p = {p}（good_states=[1, 3]）, seed {N_SEEDS} 本, shots={SHOTS}, confidence={CONF}")

    mean_q, cover, mean_err = [], [], []
    t0 = time.perf_counter()
    print(f"\n  {'eps':>9} {'平均クエリ数':>12} {'古典MC必要数':>12} {'被覆率':>8} {'平均|誤差|':>11}")
    classical_n = []
    for eps in EPS_LIST:
        qs, cov, err = [], [], []
        for s in range(N_SEEDS):
            r = IterativeAmplitudeEstimation(epsilon=eps, confidence=CONF, shots=SHOTS, seed=s).run(problem)
            qs.append(r.resources.extra["total_oracle_queries"])
            cov.append(bool(r.solution["exact_within_ci"]))
            err.append(abs(r.solution["estimated_probability"] - p))
        n_mc = (Z ** 2) * p * (1 - p) / eps ** 2  # Wald 区間の半幅 eps に必要な標本数
        classical_n.append(n_mc)
        mean_q.append(float(np.mean(qs)))
        cover.append(float(np.mean(cov)))
        mean_err.append(float(np.mean(err)))
        print(f"  {eps:>9.5f} {mean_q[-1]:>12.0f} {n_mc:>12.0f} {cover[-1]:>8.0%} {mean_err[-1]:>11.5f}")
    elapsed = time.perf_counter() - t0

    slope_q = loglog_slope(EPS_LIST, mean_q)
    slope_c = loglog_slope(EPS_LIST, classical_n)
    print(f"\nlog-log 傾き: IQAE {slope_q:.2f}（理論 約 -1）/ 古典 MC {slope_c:.2f}（理論 -2）  [{elapsed:.1f} 秒]")

    # 外挿した交差点: q = a * eps^slope_q, c = b * eps^-2
    a = float(np.exp(np.mean(np.log(mean_q) - slope_q * np.log(EPS_LIST))))
    b = (Z ** 2) * p * (1 - p)
    eps_cross = (a / b) ** (1.0 / (-2.0 - slope_q)) if (-2.0 - slope_q) != 0 else float("nan")
    print(f"外挿した交差点（IQAE のクエリ数 = 古典 MC の標本数）: eps ≈ {eps_cross:.2e}")
    print(f"  eps={EPS_LIST[-1]} では IQAE {mean_q[-1]:.0f} 対 古典 {classical_n[-1]:.0f}"
          f"（{'IQAE が少ない' if mean_q[-1] < classical_n[-1] else '古典が少ない'}）")

    # 古典 MC の標本数式の経験検証（式が実際に半幅 eps を与えるか）
    rng = np.random.default_rng(0)
    eps_chk = 0.0125
    n_chk = int(np.ceil((Z ** 2) * p * (1 - p) / eps_chk ** 2))
    cover_mc = []
    for _ in range(2000):
        k = rng.binomial(n_chk, p)
        ph = k / n_chk
        hw = Z * np.sqrt(max(ph * (1 - ph), 1e-12) / n_chk)
        cover_mc.append(abs(ph - p) <= hw)
    print(f"古典 MC 検算: eps={eps_chk} の標本数 {n_chk} で Wald 区間の被覆率 {np.mean(cover_mc):.1%}（目標 95%）")

    checks = {
        "IQAE クエリ数の傾きが -1.5 より緩い（古典 -2 より緩やか）": slope_q > -1.5,
        "IQAE クエリ数は ε を小さくすると単調増加": all(np.diff(mean_q) > 0),
        "信頼区間の被覆率が全 ε で 90% 以上": min(cover) >= 0.90,
        "平均絶対誤差が ε と同オーダー以下（≤ ε）": all(e <= eps for e, eps in zip(mean_err, EPS_LIST)),
        "古典 MC の標本数式が被覆率 93〜97% を与える": 0.93 <= np.mean(cover_mc) <= 0.97,
    }
    print()
    for name, ok in checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    print("\n注意: クエリ数の比較のみ。実行時間・量子優位の主張ではない。")
    if not all(checks.values()):
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
