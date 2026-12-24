"""Direct dimod: MaxCut（Exact）最小実装 + 同等アプリ機能の手書き部分。"""

from __future__ import annotations

import itertools
import sys
from collections import defaultdict
from pathlib import Path

import dimod

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import (
    MAXCUT_EDGES,
    MAXCUT_NODES,
    exact_maxcut_value,
    maxcut_qubo_dict,
)  # noqa: E402


def build_bqm():
    qubo = maxcut_qubo_dict()
    return dimod.BinaryQuadraticModel.from_qubo(qubo)


def evaluate_cut(assignment):
    cut = 0.0
    for u, v, w in MAXCUT_EDGES:
        if int(assignment[u]) != int(assignment[v]):
            cut += w
    return cut


def main() -> None:
    print("style=direct-dimod-maxcut")
    bqm = build_bqm()

    # --- 比較①: 最小限の Algorithm 実行 ---
    sampleset = dimod.ExactSolver().sample(bqm)
    best = sampleset.first
    assignment = {int(k): int(v) for k, v in best.sample.items()}
    cut = evaluate_cut(assignment)
    opt, _ = exact_maxcut_value()
    print(f"energy={best.energy} cut={cut} exact_opt={opt}")

    # --- 比較②相当: 入力検証・目的再評価・全探索検算（利用者が自前実装） ---
    # 入力検証（例）
    nodes = set(MAXCUT_NODES)
    for u, v, w in MAXCUT_EDGES:
        assert u in nodes and v in nodes
        assert u != v
        assert w == w  # not NaN

    # 独立検算
    brute = 0.0
    for bits in itertools.product([0, 1], repeat=len(MAXCUT_NODES)):
        val = evaluate_cut({i: bits[i] for i in MAXCUT_NODES})
        brute = max(brute, val)
    print(f"brute_force_opt={brute}")
    print(f"groups={{0:[n for n,b in assignment.items() if b==0],1:[...]}}")
    g0 = [n for n, b in assignment.items() if b == 0]
    g1 = [n for n, b in assignment.items() if b == 1]
    print(f"partition_groups={g0},{g1}")


if __name__ == "__main__":
    main()
