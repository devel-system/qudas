"""Qudas v0.3.6 問題サイズ依存性 (C2) & 企業価値・移植性比較 (C4) 計測スクリプト。

設計原則:
- 同一機能範囲（入力検証・問題構築・変数/ビット順序変換・再評価・制約判定）で
  「Qudas 未使用 (SDK 直書き)」と「Qudas 利用 (3階層 I/O)」を比較する。
- AST により docstring・空行・コメントを厳密除外したユーザ記述行数と、
  ライブラリ側の共通実装コスト（LOC）を併記し、隠蔽や過大主張をしない。
- 問題サイズ依存性（問題変換 / Pipeline 構築・検証 / IR 変換 / アルゴリズム実行 /
  Result 正規化 / 可視化 / メモリ使用量 / モデル保存サイズ・読込時間）を分離測定する。
- 未実測の開発工数削減率（人日・ROI 等）や大規模量子優位性への外挿は一切行わない。
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List, Sequence, Tuple

# =====================================================================
# 1. Qudas 未使用実装（アプリ毎に SDK 個別変換・制約判定・再評価を記述）
# =====================================================================


def non_qudas_maxcut_classical(
    nodes: List[str], edges: List[Tuple[str, str, float]]
) -> Dict[str, Any]:
    n = len(nodes)
    best_cut = -1.0
    best_assign: Dict[str, int] = {}
    for mask in range(1 << n):
        assign = {nodes[i]: (mask >> i) & 1 for i in range(n)}
        cut = sum(w for u, v, w in edges if assign[u] != assign[v])
        if cut > best_cut:
            best_cut = cut
            best_assign = assign
    return {
        "algorithm": "classical",
        "assignment": best_assign,
        "cut_value": float(best_cut),
    }


def non_qudas_maxcut_dimod(
    nodes: List[str], edges: List[Tuple[str, str, float]]
) -> Dict[str, Any]:
    import dimod

    linear: Dict[str, float] = {u: 0.0 for u in nodes}
    quadratic: Dict[Tuple[str, str], float] = {}
    for u, v, w in edges:
        linear[u] = linear.get(u, 0.0) - w
        linear[v] = linear.get(v, 0.0) - w
        key = (u, v) if u <= v else (v, u)
        quadratic[key] = quadratic.get(key, 0.0) + 2.0 * w
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, 0.0, vartype="BINARY")
    best = dimod.ExactSolver().sample(bqm).first
    assign = {u: int(best.sample[u]) for u in nodes}
    cut = sum(w for u, v, w in edges if assign[u] != assign[v])
    return {"algorithm": "dimod", "assignment": assign, "cut_value": float(cut)}


def non_qudas_maxcut_neal(
    nodes: List[str],
    edges: List[Tuple[str, str, float]],
    *,
    num_reads: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    import dimod
    import neal

    linear: Dict[str, float] = {u: 0.0 for u in nodes}
    quadratic: Dict[Tuple[str, str], float] = {}
    for u, v, w in edges:
        linear[u] = linear.get(u, 0.0) - w
        linear[v] = linear.get(v, 0.0) - w
        key = (u, v) if u <= v else (v, u)
        quadratic[key] = quadratic.get(key, 0.0) + 2.0 * w
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, 0.0, vartype="BINARY")
    best = (
        neal.SimulatedAnnealingSampler()
        .sample(bqm, num_reads=num_reads, seed=seed)
        .first
    )
    assign = {u: int(best.sample[u]) for u in nodes}
    cut = sum(w for u, v, w in edges if assign[u] != assign[v])
    return {"algorithm": "neal", "assignment": assign, "cut_value": float(cut)}


def non_qudas_maxcut_qaoa(
    nodes: List[str],
    edges: List[Tuple[str, str, float]],
    *,
    shots: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    n = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    rng = np.random.default_rng(seed)
    gamma = float(rng.random() * np.pi)
    beta = float(rng.random() * np.pi)
    qc = QuantumCircuit(n, n)
    for i in range(n):
        qc.h(i)
    for u, v, w in edges:
        qi, qj = idx_map[u], idx_map[v]
        qc.cx(qi, qj)
        qc.rz(2.0 * gamma * w, qj)
        qc.cx(qi, qj)
    for i in range(n):
        qc.rx(2.0 * beta, i)
    qc.measure(range(n), range(n))
    counts = (
        AerSimulator().run(qc, shots=shots, seed_simulator=seed).result().get_counts()
    )
    top_bits = max(counts.items(), key=lambda kv: kv[1])[0]
    rev = top_bits[::-1]
    assign = {nodes[i]: int(rev[i]) for i in range(n)}
    cut = sum(w for u, v, w in edges if assign[u] != assign[v])
    return {"algorithm": "qaoa", "assignment": assign, "cut_value": float(cut)}


def non_qudas_knapsack_dimod(
    items: List[Dict[str, Any]], capacity: int
) -> Dict[str, Any]:
    import dimod

    n = len(items)
    P = (sum(abs(float(it["value"])) for it in items) + 1.0) * 10.0
    slack_bits = max(1, capacity.bit_length())
    linear: Dict[str, float] = {}
    quadratic: Dict[Tuple[str, str], float] = {}
    terms: List[Tuple[str, float]] = [
        (f"x{i}", float(items[i]["weight"])) for i in range(n)
    ]
    for k in range(slack_bits):
        terms.append((f"s{k}", float(1 << k)))
    for i in range(n):
        linear[f"x{i}"] = -float(items[i]["value"])
    for var, w in terms:
        linear[var] = linear.get(var, 0.0) - 2.0 * P * capacity * w + P * (w**2)
    for i, (v1, w1) in enumerate(terms):
        for v2, w2 in terms[i + 1 :]:
            key = (v1, v2) if v1 <= v2 else (v2, v1)
            quadratic[key] = quadratic.get(key, 0.0) + 2.0 * P * w1 * w2
    bqm = dimod.BinaryQuadraticModel(
        linear, quadratic, P * (capacity**2), vartype="BINARY"
    )
    best = dimod.ExactSolver().sample(bqm).first.sample
    selected = [items[i]["name"] for i in range(n) if int(best[f"x{i}"]) == 1]
    val = sum(float(items[i]["value"]) for i in range(n) if int(best[f"x{i}"]) == 1)
    wt = sum(float(items[i]["weight"]) for i in range(n) if int(best[f"x{i}"]) == 1)
    return {
        "algorithm": "dimod",
        "selected_items": selected,
        "total_value": float(val),
        "feasible": wt <= capacity,
    }


def non_qudas_tsp_dimod(cities: List[str], dist: List[List[float]]) -> Dict[str, Any]:
    import dimod

    n = len(cities)
    P = (sum(dist[i][j] for i in range(n) for j in range(n)) + 1.0) * 10.0
    linear: Dict[str, float] = {}
    quadratic: Dict[Tuple[str, str], float] = {}

    def vname(i: int, t: int) -> str:
        return f"x_{i}_{t}"

    for t in range(n):
        for i in range(n):
            linear[vname(i, t)] = linear.get(vname(i, t), 0.0) - P
        for i in range(n):
            for j in range(i + 1, n):
                key = (vname(i, t), vname(j, t))
                quadratic[key] = quadratic.get(key, 0.0) + 2.0 * P
    for i in range(n):
        for t in range(n):
            linear[vname(i, t)] = linear.get(vname(i, t), 0.0) - P
        for t1 in range(n):
            for t2 in range(t1 + 1, n):
                key = (vname(i, t1), vname(i, t2))
                quadratic[key] = quadratic.get(key, 0.0) + 2.0 * P
    for t in range(n):
        t_next = (t + 1) % n
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                k1, k2 = vname(i, t), vname(j, t_next)
                key = (k1, k2) if k1 <= k2 else (k2, k1)
                quadratic[key] = quadratic.get(key, 0.0) + float(dist[i][j])
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, 2.0 * n * P, vartype="BINARY")
    best = dimod.ExactSolver().sample(bqm).first.sample
    tour_idx = []
    for t in range(n):
        chosen = [i for i in range(n) if int(best[vname(i, t)]) == 1]
        if len(chosen) == 1:
            tour_idx.append(chosen[0])
    feasible = len(tour_idx) == n and len(set(tour_idx)) == n
    total_d = (
        sum(dist[tour_idx[t]][tour_idx[(t + 1) % n]] for t in range(n))
        if feasible
        else None
    )
    return {
        "algorithm": "dimod",
        "tour": [cities[i] for i in tour_idx],
        "total_distance": total_d,
        "feasible": feasible,
    }


# =====================================================================
# 2. Qudas 利用実装（3階層統一 I/O + Adapter）
# =====================================================================


def qudas_unified_maxcut_workflow(app_input: Dict[str, Any]) -> List[Dict[str, Any]]:
    from qudas.algorithms import ClassicalExact, DimodExact, QAOA, SimulatedAnnealing
    from qudas.application import MaxCutNetworkPartitionAdapter

    adapter = MaxCutNetworkPartitionAdapter()
    algs = [
        ClassicalExact(),
        DimodExact(),
        SimulatedAnnealing(num_reads=32, seed=42),
        QAOA(p=1, shots=128, opt_steps=3, seed=42),
    ]
    return [adapter.execute(app_input, alg) for alg in algs]


def qudas_unified_knapsack_workflow(app_input: Dict[str, Any]) -> List[Dict[str, Any]]:
    from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
    from qudas.application import KnapsackResourceAllocationAdapter

    adapter = KnapsackResourceAllocationAdapter()
    return [
        adapter.execute(app_input, alg)
        for alg in (
            ClassicalExact(),
            DimodExact(),
            SimulatedAnnealing(num_reads=32, seed=42),
        )
    ]


def qudas_unified_tsp_workflow(app_input: Dict[str, Any]) -> List[Dict[str, Any]]:
    from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
    from qudas.application import TSPRouteOptimizationAdapter

    adapter = TSPRouteOptimizationAdapter()
    return [
        adapter.execute(app_input, alg)
        for alg in (
            ClassicalExact(),
            DimodExact(),
            SimulatedAnnealing(num_reads=32, seed=42),
        )
    ]


# =====================================================================
# 3. 公平な AST 行数計測（docstring・空行・コメントを除外）
# =====================================================================


def count_effective_code_lines(target: Any) -> int:
    """関数またはファイルから docstring・コメント・空行を除いた実行コード行数を厳密集計する。"""
    if isinstance(target, Path):
        src = target.read_text(encoding="utf-8")
    else:
        src = inspect.getsource(target)
    tree = ast.parse(src)
    docstring_lines: set = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                start = getattr(doc_node, "lineno", 0)
                end = getattr(doc_node, "end_lineno", start)
                for ln in range(start, end + 1):
                    docstring_lines.add(ln)

    count = 0
    for lineno, raw in enumerate(src.splitlines(), start=1):
        if lineno in docstring_lines:
            continue
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        count += 1
    return count


# =====================================================================
# 4. C2: 問題サイズ依存性・計算資源計測
# =====================================================================


def measure_size_scaling(tmp_dir: Path) -> Dict[str, Any]:
    """MaxCut・Knapsack・TSP の小〜中規模範囲で Qudas 処理オーバーヘッドと計算時間を分離計測する。"""
    import matplotlib

    matplotlib.use("Agg")
    from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
    from qudas.application import (
        KnapsackResourceAllocationAdapter,
        MaxCutNetworkPartitionAdapter,
        TSPRouteOptimizationAdapter,
    )
    from qudas.exchange import safe_convert
    from qudas.pipeline import QdPipelineModel
    from qudas.result import QdComparisonResult

    records: List[Dict[str, Any]] = []

    def _profile_case(
        domain: str,
        size: int,
        adapter: Any,
        app_input: Dict[str, Any],
        alg: Any,
    ) -> Dict[str, Any]:
        tracemalloc.start()
        t0 = time.perf_counter()
        prob = adapter.to_problem(app_input)
        t_prob = time.perf_counter() - t0

        t0 = time.perf_counter()
        model = adapter.build_pipeline_model(alg)
        errs = model.validate()
        assert errs == [], errs
        t_pipe = time.perf_counter() - t0

        t0 = time.perf_counter()
        ir = prob.to_model("annealing_ir")
        _bqm, _rep = safe_convert(
            ir, "annealing_ir", "dimod_bqm", allow_constant_shift=True
        )
        t_ir = time.perf_counter() - t0

        t0 = time.perf_counter()
        res = alg.run(prob)
        t_alg_wall = time.perf_counter() - t0

        t0 = time.perf_counter()
        app_out = adapter.from_result(res, app_input=app_input, problem=prob)
        t_dec = time.perf_counter() - t0

        t0 = time.perf_counter()
        comp = QdComparisonResult([res])
        fig_path = tmp_dir / f"{domain}_{size}_{alg.algorithm_id}.png"
        fig = comp.visualize_benchmark(show=False, save_path=fig_path)
        import matplotlib.pyplot as plt

        plt.close(fig)
        t_vis = time.perf_counter() - t0

        model_path = tmp_dir / f"{domain}_{size}_{alg.algorithm_id}.json"
        t0 = time.perf_counter()
        model.save(model_path)
        t_save = time.perf_counter() - t0
        model_bytes = model_path.stat().st_size

        t0 = time.perf_counter()
        _loaded = QdPipelineModel.load(model_path)
        t_load = time.perf_counter() - t0

        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return {
            "domain": domain,
            "size": size,
            "num_qubo_variables": len(prob.variables),
            "algorithm": alg.algorithm_id,
            "status": res.status,
            "feasible": app_out.get("feasibility"),
            "qudas_overhead_s": {
                "problem_build_s": round(t_prob, 6),
                "pipeline_build_validate_s": round(t_pipe, 6),
                "ir_convert_s": round(t_ir, 6),
                "result_decode_s": round(t_dec, 6),
                "visualize_s": round(t_vis, 6),
                "model_save_s": round(t_save, 6),
                "model_load_s": round(t_load, 6),
                "total_non_solver_s": round(t_prob + t_pipe + t_ir + t_dec, 6),
            },
            "solver_wall_s": round(t_alg_wall, 6),
            "solver_reported_total_s": res.timing.total_s,
            "peak_traced_kb": round(peak / 1024.0, 2),
            "model_json_bytes": model_bytes,
        }

    # MaxCut: n = 4, 6, 8, 10 (Exact), 12 (SA)
    mc_ad = MaxCutNetworkPartitionAdapter()
    for n in (4, 6, 8, 10, 12):
        mc_inp = {
            "nodes": [f"v{i}" for i in range(n)],
            "edges": [
                {"u": f"v{i}", "v": f"v{(i + 1) % n}", "weight": float((i % 3) + 1)}
                for i in range(n)
            ],
        }
        algs = [SimulatedAnnealing(num_reads=32, num_sweeps=200, seed=42)]
        if n <= 10:
            algs.insert(0, ClassicalExact())
            algs.insert(1, DimodExact())
        for alg in algs:
            records.append(_profile_case("maxcut", n, mc_ad, mc_inp, alg))

    # Knapsack: n = 3, 5, 7, 9
    ks_ad = KnapsackResourceAllocationAdapter()
    for n in (3, 5, 7, 9):
        ks_inp = {
            "items": [
                {
                    "name": f"it{i}",
                    "value": float(10 + i * 3),
                    "weight": int((i % 3) + 1),
                }
                for i in range(n)
            ],
            "capacity": int(n + 2),
        }
        algs = [
            ClassicalExact(),
            SimulatedAnnealing(num_reads=32, num_sweeps=200, seed=42),
        ]
        if n <= 5:
            algs.append(DimodExact())
        for alg in algs:
            records.append(_profile_case("knapsack", n, ks_ad, ks_inp, alg))

    # TSP: n = 3, 4 (n^2 variables: 9, 16; Exact brute force only up to n=4)
    tsp_ad = TSPRouteOptimizationAdapter()
    for n in (3, 4):
        dist = [
            [0.0 if i == j else float(abs(i - j) + ((i + j) % 3) + 1) for j in range(n)]
            for i in range(n)
        ]
        tsp_inp = {"cities": [f"C{i}" for i in range(n)], "distances": dist}
        algs = [
            ClassicalExact(),
            SimulatedAnnealing(num_reads=64, num_sweeps=400, seed=42),
        ]
        if n <= 3:
            algs.append(DimodExact())
        for alg in algs:
            records.append(_profile_case("tsp", n, tsp_ad, tsp_inp, alg))

    return {
        "measurement_scope": "exact_and_sa_small_to_moderate_feasible_sizes",
        "limitations": [
            "指数時間厳密解法は MaxCut n<=10, Knapsack n<=9, TSP n<=4 のみに限定した。",
            "小規模実測値から大規模問題での性能や量子優位性を外挿しない。",
        ],
        "records": records,
    }


# =====================================================================
# 5. C4: 公平性・企業価値評価集計
# =====================================================================


def evaluate_enterprise_value_metrics_v036() -> Dict[str, Any]:
    from qudas.algorithms import ClassicalExact, DimodExact, QAOA, SimulatedAnnealing
    from qudas.api import benchmark, solve
    from qudas.application import (
        KnapsackResourceAllocationAdapter,
        MaxCutNetworkPartitionAdapter,
        TSPRouteOptimizationAdapter,
    )
    from qudas.core.contract import DataContract, IOLayer, StepIOContract
    from qudas.exchange import safe_convert
    from qudas.exchange.verify import verify_framework_output_contract
    from qudas.gate.output import QdGateOutput
    from qudas.model import QdModelEnvelope
    from qudas.pipeline import QdPipelineModel, TypedPipeline
    from qudas.pipeline.base import OptimizerStep
    from qudas.pipeline.registry import ComponentRegistry
    from qudas.problem import MaxCutProblem
    from qudas.result import QdComparisonResult

    nodes = ["gw", "db", "api", "cache"]
    edges = [
        ("gw", "db", 3.0),
        ("gw", "api", 2.0),
        ("api", "cache", 1.5),
        ("db", "cache", 2.5),
    ]
    maxcut_input = {
        "nodes": nodes,
        "edges": [{"u": u, "v": v, "weight": w} for u, v, w in edges],
    }
    knapsack_input = {
        "items": [
            {"name": "A", "value": 10, "weight": 2},
            {"name": "B", "value": 15, "weight": 3},
            {"name": "C", "value": 18, "weight": 4},
        ],
        "capacity": 5,
    }
    tsp_input = {
        "cities": ["Tokyo", "Nagoya", "Osaka"],
        "distances": [[0.0, 2.0, 5.0], [2.0, 0.0, 3.0], [5.0, 3.0, 0.0]],
    }

    # 等価性確認
    assert (
        non_qudas_maxcut_classical(nodes, edges)["cut_value"]
        == qudas_unified_maxcut_workflow(maxcut_input)[0]["cut_value"]
    )
    assert (
        non_qudas_maxcut_dimod(nodes, edges)["cut_value"]
        == qudas_unified_maxcut_workflow(maxcut_input)[1]["cut_value"]
    )
    assert (
        non_qudas_knapsack_dimod(knapsack_input["items"], knapsack_input["capacity"])[
            "total_value"
        ]
        == qudas_unified_knapsack_workflow(knapsack_input)[1]["total_value"]
    )
    assert (
        non_qudas_tsp_dimod(tsp_input["cities"], tsp_input["distances"])[
            "total_distance"
        ]
        == qudas_unified_tsp_workflow(tsp_input)[1]["total_distance"]
    )

    non_qudas_user_loc = sum(
        count_effective_code_lines(fn)
        for fn in (
            non_qudas_maxcut_classical,
            non_qudas_maxcut_dimod,
            non_qudas_maxcut_neal,
            non_qudas_maxcut_qaoa,
            non_qudas_knapsack_dimod,
            non_qudas_tsp_dimod,
        )
    )
    qudas_user_loc = sum(
        count_effective_code_lines(fn)
        for fn in (
            qudas_unified_maxcut_workflow,
            qudas_unified_knapsack_workflow,
            qudas_unified_tsp_workflow,
        )
    )

    root = Path(__file__).resolve().parents[1]
    shared_library_paths = [
        root / "qudas" / "core" / "contract.py",
        root / "qudas" / "application" / "base.py",
        root / "qudas" / "application" / "maxcut.py",
        root / "qudas" / "application" / "knapsack.py",
        root / "qudas" / "application" / "tsp.py",
        root / "qudas" / "pipeline" / "model.py",
        root / "qudas" / "pipeline" / "typed.py",
    ]
    qudas_shared_library_loc = sum(
        count_effective_code_lines(p) for p in shared_library_paths if p.exists()
    )

    # Contract 早期エラー検出実測
    caught: List[str] = []
    reg = ComponentRegistry()

    class RadStep(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(layer=IOLayer.ALGORITHM, data_kind="v", unit="radians"),
            DataContract(layer=IOLayer.ALGORITHM, data_kind="v", unit="radians"),
        )

        def optimize(self, X=None, y=None):
            return X

    class EnergyStep(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(layer=IOLayer.ALGORITHM, data_kind="v", unit="energy"),
            DataContract(layer=IOLayer.ALGORITHM, data_kind="v", unit="energy"),
        )

        def optimize(self, X=None, y=None):
            return X

    reg.register("v036.rad", cls=RadStep)
    reg.register("v036.energy", cls=EnergyStep)
    tp = TypedPipeline("v036_unit_check", registry=reg)
    tp.add_step("a", "v036.rad").add_step("b", "v036.energy").connect("a", "b")
    if not tp.validate().valid:
        caught.append("unit_mismatch")

    gate_check = verify_framework_output_contract(
        QdGateOutput(
            {
                "block0": {
                    "solution": {"x0": 1},
                    "counts": {"0": 10},
                    "bit_order": "big_endian",
                }
            }
        ),
        bit_order="little_endian",
    )
    if not gate_check.passed:
        caught.append("bit_order_mismatch")

    from qudas.annealing import QdAnnealingIR

    try:
        safe_convert(
            QdAnnealingIR({("x0", "x0"): 1.0}, offset=5.0), "annealing_ir", "qubo"
        )
    except Exception:
        caught.append("constant_shift_loss_rejected")

    try:
        p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
        p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3)])
        QdComparisonResult(
            [solve(p1, ClassicalExact()), solve(p2, DimodExact())]
        ).summarize_by_algorithm("problem_objective", strict=True)
    except ValueError:
        caught.append("problem_fingerprint_mismatch")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        m_sec = TSPRouteOptimizationAdapter().build_pipeline_model(ClassicalExact())
        m_sec.parameters["api_key"] = "secret"
        try:
            m_sec.save(td_path / "sec.json")
        except ValueError:
            caught.append("secret_leak_blocked")

        try:
            QdModelEnvelope.from_json(
                json.dumps(
                    {"schema_version": "2.0.0", "model_type": "pipeline", "payload": {}}
                )
            )
        except ValueError:
            caught.append("schema_major_version_mismatch")

        scaling_report = measure_size_scaling(td_path)

    return {
        "measurement_scope": "self_contained_maxcut_knapsack_tsp_comparison_with_docstring_free_ast_loc",
        "limitations": [
            "実測対象は小規模ベンチマーク（MaxCut n=4..12, Knapsack n=3..9, TSP n=3..4）に限る。",
            "開発者の実労働時間（人日）および金銭的ROIは未実測であり算出しない。",
            "Qudas 利用時のコード量減少は、共有ライブラリ側（qudas_shared_library_loc）の事前実装を前提としている。",
        ],
        "enterprise_metrics": {
            "user_glue_loc_without_qudas": non_qudas_user_loc,
            "user_workflow_loc_with_qudas": qudas_user_loc,
            "qudas_shared_library_loc_counted_explicitly": qudas_shared_library_loc,
            "problems_unified_under_same_3layer_contract": [
                "maxcut",
                "knapsack",
                "tsp",
            ],
            "sdk_switch_edit_scope": {
                "without_qudas": "問題×SDK組合せ毎に QUBO/回路構築・ビット反転・制約デコード・再評価関数を個別記述",
                "with_qudas": "ApplicationAdapter と Schema を変更せず algorithm 引数のみ切替（3問題 × 3〜4アルゴリズム）",
            },
            "contract_early_error_detections": caught,
            "contract_early_error_count": len(caught),
        },
        "size_scaling": scaling_report,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate_enterprise_value_metrics_v036(), indent=2, ensure_ascii=False
        )
    )
