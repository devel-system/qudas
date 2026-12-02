"""【研究価値 1】Classical / Annealing / Gate(QAOA) を「同じ土俵・統計的に誠実」に比較するベンチマーク。

背景（他者との比較で効く点）
----------------------------
量子 vs 古典の比較論文・社内評価では、次の問題が頻発します。
  - 各 SDK の結果形式が違うため、目的値の算出方法が手法ごとにバラバラ（同一基準でない）
  - 乱数を使う手法を 1 回だけ実行して「勝った」と主張する（分散・信頼区間なし）
  - 厳密解法と確率的ヒューリスティクスを同列に扱う（収束保証の違いを無視）
  - seed の重複・実行環境の混在に気づかない
  - 最適値（基準）との差（optimality gap）を出さない

Qudas の ``benchmark()`` は、同一 Problem の同一再評価（problem_objective）で
  * サイズ × Algorithm × 複数 seed の試行を実行
  * 平均・標準偏差・95% 信頼区間・最良/最悪・最適性ギャップ（厳密解基準）を算出
  * 収束保証クラス（exact_deterministic / stochastic_*）を結果に付与
  * 「過大主張になりうる」状況を ``notes`` として自動で警告
します。実行環境（Python/依存バージョン）も結果の provenance に残ります。

このスクリプトが示すこと（※ 小規模・本設定での実測。一般的な優劣は主張しない）
  1. MaxCut（重み付き G(n, 0.6)）n=8,12,16 でのスケーリング統計
  2. 厳密解の実行時間は n とともに急増し、SA は桁違いに速いが最適とは限らない（gap が見える）
  3. seed 重複や収束保証混在を、ライブラリが警告する
  4. 論文・レポート用に機械可読 JSON と図を出力

実行: python sandbox/research_01_statistical_scaling_benchmark.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

import matplotlib

matplotlib.use("Agg")

import networkx as nx

from qudas.algorithms import QAOA, ClassicalExact, SimulatedAnnealing
from qudas.api import benchmark
from qudas.problem import MaxCutProblem

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def make_problem(n: int) -> MaxCutProblem:
    """再現可能な重み付き乱数グラフ（n と固定 seed で一意）。"""
    g = nx.gnp_random_graph(n, 0.6, seed=n)
    for u, v in g.edges:
        g[u][v]["weight"] = float(1 + (u * 7 + v * 3) % 5)
    return MaxCutProblem.from_networkx(g)


def _qaoa_available() -> bool:
    try:
        import qiskit_aer  # noqa: F401

        return True
    except ImportError:
        return False


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    print("=== 1. サイズ × Algorithm × 10 seed のスケーリング統計 ===")
    sizes = [8, 12, 16]
    problems = [make_problem(n) for n in sizes]
    algorithms: List[Any] = [
        ClassicalExact(),
        # 探索量を意図的に絞り、ヒューリスティクスの品質分布が見えるようにする
        SimulatedAnnealing(num_reads=1, num_sweeps=2),
    ]
    if _qaoa_available():
        algorithms.append(QAOA(p=1, shots=256, opt_steps=6))

    bench = benchmark(
        problems,
        algorithms,
        seeds=tuple(range(10)),
        reference_algorithm="classical.exact",
        problem_sizes=sizes,
        exact_single_trial=True,  # 決定的な厳密解法は 1 試行で十分（水増しして n を偽らない）
    )
    scaling = bench.scaling_summary()

    header = (
        f"  {'n':>3} {'algorithm':<30} {'trials':>6} {'mean':>8} {'95% CI':>20} "
        f"{'rel.gap':>8} {'time[s]':>9}"
    )
    print(header)
    for entry in scaling["by_size"]:
        for name, p in entry["algorithms"].items():
            ci = p["metric_ci_95"]
            ci_txt = f"[{ci[0]:.1f}, {ci[1]:.1f}]" if ci else "-"
            gap = p["optimality_gap"]["relative_mean"] if p["optimality_gap"] else float("nan")
            print(
                f"  {entry['problem_size']:>3} {name:<30} {p['num_trials']:>6} "
                f"{p['metric_mean']:>8.2f} {ci_txt:>20} {gap:>8.3f} {p['total_time_mean']:>9.4f}"
            )

    print("\n  ライブラリが付与した解釈上の注意（notes）:")
    for note in scaling["notes"]:
        print(f"   - {note}")

    # ------------------------------------------------------------------
    print("\n=== 2. 試行の独立性ガード（seed 重複の検出） ===")
    dup = benchmark(
        [problems[0]],
        [ClassicalExact(), SimulatedAnnealing(num_reads=1, num_sweeps=2)],
        seeds=(0, 0, 0, 1, 2),  # 意図的な重複
        reference_algorithm="classical.exact",
    )
    dup_notes = dup.scaling_summary()["notes"]
    flagged = any("duplicate random_seed" in n for n in dup_notes)
    for n in dup_notes:
        print(f"   - {n}")
    print(f"  重複 seed を警告したか: {flagged}")

    # ------------------------------------------------------------------
    print("\n=== 3. 論文・レポート用の出力 ===")
    json_path = OUT_DIR / "research_01_benchmark.json"
    json_path.write_text(
        json.dumps(bench.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    fig_path = OUT_DIR / "research_01_scaling.png"
    bench.visualize_scaling(show=False, save_path=fig_path)
    env = bench.comparisons[0].results[0].provenance.get("environment", {})
    print(f"  JSON  -> {json_path.name} ({json_path.stat().st_size:,} bytes)")
    print(f"  図    -> {fig_path.name}")
    print(f"  記録された環境: qudas={env.get('qudas_version')} python={env.get('python_version')} "
          f"platform={env.get('platform')}/{env.get('machine')}")

    # 厳密解との整合（ギャップ >= 0）はライブラリ外から独立に確認
    ok = all(
        (p["optimality_gap"] or {}).get("best", 0.0) >= -1e-9
        for e in scaling["by_size"]
        for p in e["algorithms"].values()
    )
    print(f"\n全試行で 最適性ギャップ >= 0（厳密解を超える解は無い）: {ok}")
    if not ok or not flagged:
        raise SystemExit("FAILED: sanity checks")


if __name__ == "__main__":
    main()
