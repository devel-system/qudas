"""共通問題定義（評価A/Bで同一入力を使用）。"""

from __future__ import annotations

# 4ノード重み付きグラフ（古典 brute-force で最適カットが検証可能）
MAXCUT_EDGES = [
    (0, 1, 1.0),
    (1, 2, 1.5),
    (2, 3, 1.0),
    (3, 0, 1.5),
    (0, 2, 0.5),
]
MAXCUT_NODES = [0, 1, 2, 3]
SEED = 42
SHOTS = 256
QAOA_P = 1
QAOA_OPT_STEPS = 5
REPEAT = 5

# Application 層入力（ネットワーク分割）— 実スキーマは u/v/weight
MAXCUT_APP_INPUT = {
    "nodes": MAXCUT_NODES,
    "edges": [{"u": u, "v": v, "weight": w} for u, v, w in MAXCUT_EDGES],
}


def maxcut_qubo_dict():
    """MaxCut QUBO（最小化エネルギー）を手計算で構築。

    MaxCut maximize sum w_uv (x_u + x_v - 2 x_u x_v)
    => minimize -sum w_uv (x_u + x_v - 2 x_u x_v)
    """
    from collections import defaultdict

    linear = defaultdict(float)
    quadratic = {}
    for u, v, w in MAXCUT_EDGES:
        linear[u] -= w
        linear[v] -= w
        key = (min(u, v), max(u, v))
        quadratic[key] = quadratic.get(key, 0.0) + 2.0 * w
    qubo = {}
    for i, c in linear.items():
        qubo[(i, i)] = c
    qubo.update(quadratic)
    return qubo


def exact_maxcut_value():
    """全探索による最適カット値。"""
    import itertools

    best = 0.0
    best_assign = None
    for bits in itertools.product([0, 1], repeat=len(MAXCUT_NODES)):
        cut = 0.0
        for u, v, w in MAXCUT_EDGES:
            if bits[u] != bits[v]:
                cut += w
        if cut > best:
            best = cut
            best_assign = bits
    return best, best_assign
