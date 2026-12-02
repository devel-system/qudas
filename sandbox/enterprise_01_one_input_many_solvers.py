"""【企業価値 1】同一の業務データで、解法（Classical / Annealing / QAOA）を 1 行で差し替える。

背景（他者との比較で効く点）
----------------------------
一般に、dimod / Amplify / Qiskit などの SDK を直接使うと、
  - 問題ごと（MaxCut / ナップサック / TSP）に QUBO 定式化コードが必要
  - ソルバごとに入出力形式（BQM / Poly / 回路・counts）が異なり、結果の解釈コードも別
  - 「ソルバが返した値が本当に業務目的関数と一致するか」は利用者側の再計算に依存
となり、ソルバの追加・入れ替えのたびに業務コードが変わりがちです。

Qudas では、業務データ（dict）を Application Adapter に渡し、Algorithm だけを差し替えます。
各結果には「独立再評価（objective_consistent）」が付き、ソルバ間で同じ業務出力スキーマになります。

このスクリプトが示すこと（実測のみ。大規模での優位性は主張しない）
  * 3 つの業務ドメイン × 複数 Solver が、業務コード無変更で動く
  * Solver の適合性は ``compatible_problems`` で機械的に判定できる（QAOA は MaxCut のみ等）
  * 出力は JSON 化可能な同一スキーマで、独立再評価の一致が全 Solver で確認できる
  * 最適解が複数ある場合（例: Knapsack の SA）は、異なる選択でも同値の目的値になり得る
  * 「実行可能・再評価一致」と「最適」は別。ヒューリスティクス（SA / QAOA）の
    最適性ギャップ（gap）も同じ表で見える（gap=0 が厳密解と同値）

実行: python sandbox/enterprise_01_one_input_many_solvers.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from qudas.algorithms import QAOA, ClassicalExact, DimodExact, SimulatedAnnealing
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    TSPRouteOptimizationAdapter,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"


# ---------------------------------------------------------------------
# 1. 業務データ（dict / JSON 互換。Qudas 固有の型は一切使わない）
# ---------------------------------------------------------------------
NETWORK_INPUT = {
    "nodes": ["core", "edgeA", "edgeB", "edgeC", "edgeD", "edgeE"],
    "edges": [
        {"u": "core", "v": "edgeA", "weight": 3.0},
        {"u": "core", "v": "edgeB", "weight": 2.0},
        {"u": "edgeA", "v": "edgeC", "weight": 2.0},
        {"u": "edgeB", "v": "edgeC", "weight": 3.0},
        {"u": "edgeC", "v": "edgeD", "weight": 4.0},
        {"u": "edgeD", "v": "edgeE", "weight": 1.0},
        {"u": "edgeE", "v": "core", "weight": 2.0},
    ],
    "constraints": {"min_group_size": 2},
}

PROJECT_INPUT = {
    "items": [
        {"name": "AI-PoC", "value": 10, "weight": 5},
        {"name": "Cloud-Migration", "value": 7, "weight": 4},
        {"name": "Security-Audit", "value": 6, "weight": 3},
        {"name": "Data-Catalog", "value": 4, "weight": 2},
        {"name": "Training", "value": 3, "weight": 2},
    ],
    "capacity": 9,  # 予算（人月）
}

# 4 拠点（厳密解法 DimodExact が数秒以内に終わる規模）
ROUTE_INPUT = {
    "cities": [
        {"name": "HQ", "x": 0, "y": 0},
        {"name": "Depot-A", "x": 4, "y": 0},
        {"name": "Depot-B", "x": 4, "y": 3},
        {"name": "Depot-C", "x": 0, "y": 3},
    ],
    "constraints": {"start_city": "HQ"},
}


# ---------------------------------------------------------------------
# 2. ドメイン定義（Adapter / 入力 / 見出し指標の取り出し方）
# ---------------------------------------------------------------------
def _qaoa_available() -> bool:
    try:
        import qiskit_aer  # noqa: F401

        return True
    except ImportError:
        return False


def solver_pool() -> List[Any]:
    pool: List[Any] = [
        ClassicalExact(),
        DimodExact(),
        SimulatedAnnealing(num_reads=64, num_sweeps=500, seed=42),
    ]
    if _qaoa_available():
        pool.append(QAOA(p=1, shots=256, opt_steps=8, seed=42))
    return pool


# (表示名, Adapter, 業務入力, problem_id, 見出し文字列, 数値目的値, sense)
Domain = Tuple[str, Any, Dict[str, Any], str, Callable[[Dict[str, Any]], Any], Callable[[Dict[str, Any]], float], str]

DOMAINS: List[Domain] = [
    (
        "ネットワーク分割 (MaxCut)",
        MaxCutNetworkPartitionAdapter(),
        NETWORK_INPUT,
        "maxcut",
        lambda o: f"cut={o['cut_value']}",
        lambda o: float(o["cut_value"]),
        "maximize",
    ),
    (
        "案件選択 (Knapsack)",
        KnapsackResourceAllocationAdapter(constraint_mode="constrained"),
        PROJECT_INPUT,
        "knapsack",
        lambda o: f"value={o['total_value']} items={o['selected_items']}",
        lambda o: float(o["total_value"]),
        "maximize",
    ),
    (
        "配送ルート (TSP)",
        TSPRouteOptimizationAdapter(constraint_mode="constrained"),
        ROUTE_INPUT,
        "tsp",
        lambda o: f"dist={o['total_distance']:.3f} route={o['route']}",
        lambda o: float(o["total_distance"]),
        "minimize",
    ),
]


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    report: Dict[str, Any] = {}
    all_consistent = True

    for title, adapter, app_input, problem_id, headline, objective, sense in DOMAINS:
        print(f"\n=== {title} ===")
        rows: List[Dict[str, Any]] = []
        reference: float = float("nan")
        for solver in solver_pool():
            if problem_id not in solver.compatible_problems:
                print(f"  - {solver.algorithm_id:<30} skip (compatible_problems={solver.compatible_problems})")
                continue

            # ★ 業務コードは同一。差し替わるのは solver だけ。
            out = adapter.execute(app_input, solver)

            ev = out["evaluation"]
            timing = ev.get("timing") or {}
            obj = objective(out)
            if solver.algorithm_id == "classical.exact":
                reference = obj  # 厳密解を基準に最適性ギャップを併記する
            gap = (reference - obj) if sense == "maximize" else (obj - reference)
            all_consistent &= bool(ev["objective_consistent"]) and bool(out["feasibility"])
            rows.append(
                {
                    "algorithm": ev["algorithm"],
                    "backend": ev["backend"],
                    "headline": headline(out),
                    "feasible": out["feasibility"],
                    "objective_consistent": ev["objective_consistent"],
                    "objective": obj,
                    "gap_vs_exact": gap,
                    "total_s": timing.get("total_s"),
                }
            )
            total_s = timing.get("total_s")
            t_txt = f"{total_s:.4f}s" if isinstance(total_s, (int, float)) else "n/a"
            print(
                f"  - {ev['algorithm']:<30} {headline(out):<58} "
                f"feasible={out['feasibility']} consistent={ev['objective_consistent']} "
                f"gap={gap:+.3f} t={t_txt}"
            )
        report[title] = rows

    path = OUT_DIR / "enterprise_01_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {path}")
    print(f"全 Solver・全ドメインで 実行可能かつ独立再評価一致: {all_consistent}")


if __name__ == "__main__":
    main()
