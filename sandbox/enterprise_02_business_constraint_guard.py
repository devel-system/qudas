"""【企業価値 2】「ソルバの最良解」が業務制約違反のまま出荷される事故を防ぐ。

背景（他者との比較で効く点）
----------------------------
最適化ソルバ（Amplify / dimod / Qiskit など）が返す「最良の目的値」は、
QUBO に入れた制約の範囲でしか最良ではありません。
「必須案件」「除外案件」「出発地点」「通行禁止区間」「総距離上限」のような
業務制約が定式化から漏れると、目的値は良いが現場では使えない解が出荷されます。
さらに、制約同士が矛盾している（解が存在しない）依頼は、ソルバ実行後に初めて分かりがちです。

Qudas の Application Adapter は
  1. 業務制約を **データとして宣言**（dict）できる
  2. ``constraint_mode="post_hoc"``: 解を後検査して違反を **明示**（feasibility=False + 違反理由）
  3. ``constraint_mode="constrained"``: 制約を問題モデルへ組み込んで探索
  4. ``analyze_problem_feasibility()``: ソルバ実行前に **構造的な実行不可能性** を検査
を同じ入力スキーマで切り替えられます。

このスクリプトが示すこと
  A. Knapsack: 制約なし最適（価値 17）は業務制約違反。制約込みの最適は価値 16（制約のコストが見える）
  B. TSP: 通行禁止区間を使う最短路（15.657）を post_hoc が違反として検出。constrained は 19.214 の遵守解
  C. 矛盾した依頼（必須 2 件 > 上限 1 件、総距離上限 < 最小可能距離）をソルバ実行前に拒否

実行: python sandbox/enterprise_02_business_constraint_guard.py
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Tuple

from qudas.algorithms import ClassicalExact, SimulatedAnnealing
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    TSPRouteOptimizationAdapter,
)

CHECKS: List[Tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    CHECKS.append((name, bool(ok)))
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")


# ---------------------------------------------------------------------
# A. Knapsack（案件選択）
# ---------------------------------------------------------------------
ITEMS = [
    {"name": "A", "value": 10, "weight": 5},
    {"name": "B", "value": 7, "weight": 4},
    {"name": "C", "value": 6, "weight": 3},
    {"name": "D", "value": 4, "weight": 2},
    {"name": "E", "value": 3, "weight": 2},
]
CAPACITY = 9


def naive_capacity_only_optimum() -> Tuple[float, List[str]]:
    """業務制約を知らない素朴な最適化（容量のみ）。多くのソルバ直結パイプラインの出力に相当。"""
    best_v, best_set = -1.0, []
    for mask in range(1 << len(ITEMS)):
        sel = [ITEMS[i] for i in range(len(ITEMS)) if (mask >> i) & 1]
        if sum(i["weight"] for i in sel) <= CAPACITY:
            v = float(sum(i["value"] for i in sel))
            if v > best_v:
                best_v, best_set = v, [i["name"] for i in sel]
    return best_v, best_set


def part_a() -> None:
    print("\n=== A. Knapsack: 制約なし最適 vs 業務制約つき最適 ===")
    constraints = {"required_items": ["E"], "excluded_items": ["A"], "max_items": 3}
    app_input = {"items": ITEMS, "capacity": CAPACITY, "constraints": constraints}

    naive_v, naive_set = naive_capacity_only_optimum()
    print(f"  素朴な最適化（容量のみ）: value={naive_v} items={naive_set}")

    post = KnapsackResourceAllocationAdapter(constraint_mode="post_hoc").execute(
        app_input, ClassicalExact()
    )
    print(f"  Qudas post_hoc  : value={post['total_value']} items={post['selected_items']} "
          f"feasible={post['feasibility']}")
    for v in post["constraint_checks"]["violations"]:
        print(f"      違反: {v}")

    con_adapter = KnapsackResourceAllocationAdapter(constraint_mode="constrained")
    for solver in (ClassicalExact(), SimulatedAnnealing(num_reads=64, num_sweeps=500, seed=1)):
        con = con_adapter.execute(app_input, solver)
        print(f"  Qudas constrained [{solver.algorithm_id}]: value={con['total_value']} "
              f"items={con['selected_items']} feasible={con['feasibility']}")
        check(f"constrained/{solver.algorithm_id} は業務制約を満たす", con["feasibility"])
        check(
            f"constrained/{solver.algorithm_id} の価値は制約なし最適以下（制約のコスト {naive_v - con['total_value']:.0f}）",
            con["total_value"] <= naive_v,
        )

    check("素朴な最適解は業務制約違反（post_hoc が検出）", not post["feasibility"])
    check("違反理由が人間可読な文字列で得られる", len(post["constraint_checks"]["violations"]) >= 1)


# ---------------------------------------------------------------------
# B. TSP（配送ルート）
# ---------------------------------------------------------------------
CITIES = [
    {"name": "HQ", "x": 0, "y": 0},
    {"name": "A", "x": 4, "y": 0},
    {"name": "B", "x": 4, "y": 3},
    {"name": "C", "x": 0, "y": 3},
    {"name": "D", "x": 2, "y": 5},
]


def part_b() -> None:
    print("\n=== B. TSP: 通行禁止区間（A-B 双方向）と出発地点 ===")
    app_input = {
        "cities": CITIES,
        "constraints": {
            "start_city": "HQ",
            "forbidden_edges": [["A", "B"], ["B", "A"]],  # 橋の通行止め等
        },
    }
    post = TSPRouteOptimizationAdapter(constraint_mode="post_hoc").execute(app_input, ClassicalExact())
    print(f"  post_hoc    : dist={post['total_distance']:.3f} route={post['route']} feasible={post['feasibility']}")
    for v in post["constraint_checks"]["violations"]:
        print(f"      違反: {v}")

    con_adapter = TSPRouteOptimizationAdapter(constraint_mode="constrained")
    dists: Dict[str, float] = {}
    for solver in (ClassicalExact(), SimulatedAnnealing(num_reads=200, num_sweeps=1000, seed=1)):
        con = con_adapter.execute(app_input, solver)
        dists[solver.algorithm_id] = con["total_distance"]
        print(f"  constrained [{solver.algorithm_id}]: dist={con['total_distance']:.3f} "
              f"route={con['route']} feasible={con['feasibility']}")
        check(f"constrained/{solver.algorithm_id} は禁止区間を通らず出発地点も守る", con["feasibility"])

    check("post_hoc は禁止区間の利用を違反として検出", not post["feasibility"])
    check(
        "制約遵守の最適経路は、制約なし最短より長い（コストが可視化される）",
        dists["classical.exact"] > post["total_distance"],
    )


# ---------------------------------------------------------------------
# C. ソルバ実行前の構造的な実行不可能性検査（Pre-flight）
# ---------------------------------------------------------------------
def part_c() -> None:
    print("\n=== C. Pre-flight: 矛盾した依頼をソルバ実行前に拒否 ===")

    k = KnapsackResourceAllocationAdapter.analyze_problem_feasibility(
        ITEMS, CAPACITY, {"required_items": ["A", "B"], "max_items": 1}
    )
    print(f"  Knapsack  structurally_feasible={k['structurally_feasible']} reason={k['reason']}")
    check("Knapsack: 必須 2 件 > 上限 1 件 を実行前に不可能と判定", k["structurally_feasible"] is False)

    names = [c["name"] for c in CITIES]
    dist = [
        [math.hypot(a["x"] - b["x"], a["y"] - b["y"]) for b in CITIES] for a in CITIES
    ]
    t = TSPRouteOptimizationAdapter.analyze_problem_feasibility(
        names, dist, {"max_total_distance": 5.0}
    )
    print(f"  TSP       structurally_feasible={t['structurally_feasible']} reason={t['reason']}")
    check("TSP: 総距離上限 5 < 最小可能距離 を実行前に不可能と判定", t["structurally_feasible"] is False)

    # 総当たりで本当に不可能であることを独立に確認（判定の健全性チェック）
    best = min(
        sum(dist[p[i]][p[(i + 1) % len(p)]] for i in range(len(p)))
        for p in itertools.permutations(range(len(names)))
    )
    check(f"独立検算: 全巡回路の最短 {best:.3f} > 5.0", best > 5.0)

    ok = TSPRouteOptimizationAdapter.analyze_problem_feasibility(
        names, dist, {"max_total_distance": 20.0}
    )
    check("実行可能な依頼は不可能と誤判定しない（偽陽性なし）", ok["structurally_feasible"] is True)


def main() -> None:
    part_a()
    part_b()
    part_c()
    failed = [n for n, ok in CHECKS if not ok]
    print(f"\n検証 {len(CHECKS)} 件中 失敗 {len(failed)} 件")
    if failed:
        raise SystemExit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    main()
