"""【企業価値 5】1 回の評価が高コストな設計探索で、評価回数あたりの到達率を比較する（FMQA, v0.3.11）。

背景（他者との比較で効く点）
----------------------------
材料・構造・プロセス条件の探索では、目的関数が「実験 1 回」「数値シミュレーション 1 回（数時間）」の
ブラックボックスで、評価回数が予算になります。ここで次のような状況が起きがちです。
  - ランダム探索・山登り法: 実装は簡単。ランダム探索は小予算では最適へ届かない。山登り法は強い
    ベースラインだが、実装・再起動方針・評価回数の管理を問題ごとに自前で書くことになる
  - FMQA（Factorization Machine + アニーリング）: 少ない評価で代理モデルを作り探索できるが、
    FM を学習し QUBO へ変換し、サンプラで解き、結果を評価して戻す、という配線を自前で書く必要がある
  - 「FM → QUBO の変換は本当に正しいのか」（定数項・係数）を検証せずに使われやすい

Qudas の ``FMQA`` は ``BlackBoxBinaryProblem`` を受け取り、``solve(problem, FMQA(...))`` の 1 呼び出しで
上記の配線を実行します。評価回数・収束履歴・代理モデルの QUBO 変換誤差（監査値）が結果に残ります。

このスクリプトが示すこと（※ 12 ビットの人工的な交互作用関数での実測。実問題での優位性は主張しない）
  1. 同じ評価回数（≈38 回 / 全 4096 通りの約 0.9%）で、FMQA・ランダム探索・山登り法（ランダム再起動）を
     6 つの異なる問題 × 5 seed で比較し、最適解への到達率と平均ギャップを出す
  2. FM → QUBO 変換の最大誤差（代理モデル監査値）が数値誤差レベルであること
  3. 小規模ゆえに全探索で真の最適値が分かるため、「到達した」を客観的に判定できる

実行: python sandbox/enterprise_05_expensive_blackbox_budget.py
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np

from qudas.algorithms import FMQA
from qudas.api import solve
from qudas.problem import BlackBoxBinaryProblem

D = 12
N_PROBLEMS = 6
N_SEEDS = 5
TOL = 1e-9


def make_problem(instance: int) -> BlackBoxBinaryProblem:
    """隠れた 2 次の交互作用を持つ最小化問題（評価は 1 回ずつ呼ぶ前提のブラックボックス）。"""
    rng = np.random.default_rng(instance)
    h = rng.normal(0.0, 1.0, D)
    J = np.triu(rng.normal(0.0, 1.5, (D, D)), 1)

    def evaluator(bits) -> float:
        x = np.asarray(bits, dtype=float)
        return float(h @ x + x @ J @ x)

    return BlackBoxBinaryProblem(D, evaluator, sense="minimize", domain="synthetic_interaction")


class Counter:
    """評価回数を数えるラッパ（全手法で同じ予算を使い切る）。"""

    def __init__(self, problem: BlackBoxBinaryProblem, budget: int) -> None:
        self.p, self.budget, self.n, self.best = problem, budget, 0, float("inf")

    def __call__(self, bits) -> float:
        self.n += 1
        v = self.p.evaluate_binary(list(bits))
        self.best = min(self.best, v)
        return v

    @property
    def exhausted(self) -> bool:
        return self.n >= self.budget


def random_search(problem: BlackBoxBinaryProblem, budget: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    f = Counter(problem, budget)
    while not f.exhausted:
        f(rng.integers(0, 2, D))
    return f.best


def hill_climb_restarts(problem: BlackBoxBinaryProblem, budget: int, seed: int) -> float:
    """1 ビット反転の最急降下 + ランダム再起動（古典の標準的な強めのベースライン）。"""
    rng = np.random.default_rng(seed)
    f = Counter(problem, budget)
    while not f.exhausted:
        x = rng.integers(0, 2, D)
        fx = f(x)
        improved = True
        while improved and not f.exhausted:
            improved = False
            for i in rng.permutation(D):
                if f.exhausted:
                    break
                y = x.copy()
                y[i] ^= 1
                fy = f(y)
                if fy < fx - 1e-12:
                    x, fx, improved = y, fy, True
    return f.best


def run_fmqa(problem: BlackBoxBinaryProblem, seed: int) -> Dict[str, Any]:
    res = solve(
        problem,
        FMQA(latent_dim=4, initial_samples=8, max_iterations=30, patience=100, num_reads=50, seed=seed),
    )
    return {
        "best": res.objective_value,
        "evals": res.solution["num_evaluations"],
        "mismatch": res.raw["surrogate_summary"]["fm_to_qubo_max_mismatch"],
    }


def main() -> None:
    methods: Dict[str, List[float]] = {"FMQA": [], "ランダム探索": [], "山登り+再起動": []}
    gaps: Dict[str, List[float]] = {k: [] for k in methods}
    mismatches: List[float] = []
    budgets: List[int] = []

    print(f"{D} ビット（全 {2 ** D} 通り）× 問題 {N_PROBLEMS} 件 × seed {N_SEEDS} 本")
    for inst in range(N_PROBLEMS):
        problem = make_problem(inst)
        optimum = problem.exact_brute_force()["best_objective"]
        for seed in range(N_SEEDS):
            fm = run_fmqa(problem, seed)
            budget = int(fm["evals"])  # FMQA が使った評価回数を、他手法にも同じだけ与える
            budgets.append(budget)
            mismatches.append(float(fm["mismatch"]))
            best = {
                "FMQA": fm["best"],
                "ランダム探索": random_search(problem, budget, 1000 + seed),
                "山登り+再起動": hill_climb_restarts(problem, budget, 2000 + seed),
            }
            for name, val in best.items():
                gaps[name].append(val - optimum)

    n_runs = N_PROBLEMS * N_SEEDS
    print(f"\n評価予算: 平均 {np.mean(budgets):.1f} 回（最小 {min(budgets)} / 最大 {max(budgets)}）"
          f" = 全空間の {100 * np.mean(budgets) / 2 ** D:.2f}%")
    print(f"\n  {'method':<14} {'最適到達率':>10} {'平均ギャップ':>12} {'中央値ギャップ':>14}")
    hit_rates: Dict[str, float] = {}
    for name, g in gaps.items():
        arr = np.asarray(g)
        hit_rates[name] = float(np.mean(arr < TOL))
        print(f"  {name:<14} {hit_rates[name]:>9.0%} {arr.mean():>12.3f} {np.median(arr):>14.3f}")

    print(f"\n代理モデル監査: FM→QUBO 変換の最大誤差 max={max(mismatches):.2e} （{n_runs} 回の実行全体）")
    print("所見: ランダム探索には大差、山登り+再起動とは同程度（この規模では FMQA の優位は示されない）。")
    print("      価値は『評価回数・収束履歴・代理モデル誤差の監査値が結果に標準で残り、")
    print("      1 行の solve() で他アルゴリズムと同じ手順で比較できる』点にある。")
    print("注意: 人工関数・12 ビット・同一評価予算での比較であり、実問題での優位性や量子優位は主張しない。")

    checks = {
        "FM→QUBO 変換誤差が 1e-6 未満": max(mismatches) < 1e-6,
        "FMQA の到達率がランダム探索を上回る": hit_rates["FMQA"] > hit_rates["ランダム探索"],
    }
    for name, ok in checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
