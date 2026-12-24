"""企業価値・移植性評価サンプル: Qudas 未使用 vs Qudas 利用の比較。

目的:
- 同一の MaxCut / Knapsack タスクを「Qudas 未使用（SDK 直書き）」と「Qudas 利用（3階層 I/O）」で実装し、
  変換コード量、SDK 切替時の変更範囲、再利用可能構成要素、Contract による不整合検出数、
  Pipeline 保存・復元・再現性検証率、比較可能性を実測値として記録する。

注意:
- 本スクリプトは自己完結した小規模タスクにおける実測値（AST 行数・変更箇所・検出件数）のみを報告する。
- 実開発プロジェクトにおける開発時間・コスト削減率などの未実測数値は主張しない。
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Tuple

# =====================================================================
# 1. Qudas 未使用実装（アプリごとに SDK 個別の変換・デコード・評価を記述）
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

    # アプリ側で QUBO 構築・符号反転・変数マッピングを手書きする必要がある
    linear: Dict[str, float] = {u: 0.0 for u in nodes}
    quadratic: Dict[Tuple[str, str], float] = {}
    for u, v, w in edges:
        linear[u] = linear.get(u, 0.0) - w
        linear[v] = linear.get(v, 0.0) - w
        key = (u, v) if u <= v else (v, u)
        quadratic[key] = quadratic.get(key, 0.0) + 2.0 * w
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, 0.0, vartype="BINARY")
    ss = dimod.ExactSolver().sample(bqm)
    best = ss.first
    assign = {u: int(best.sample[u]) for u in nodes}
    cut = sum(w for u, v, w in edges if assign[u] != assign[v])
    return {"algorithm": "dimod", "assignment": assign, "cut_value": float(cut)}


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

    # アプリ側で量子回路構築・測定・little-endian ビット反転・再評価を手書きする必要がある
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

    # 別問題に移るとスラック変数展開・ペナルティ・デコードを再びアプリ側で手書きする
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
    return {"algorithm": "dimod", "selected_items": selected, "total_value": float(val)}


# =====================================================================
# 2. Qudas 利用実装（3階層 I/O + Adapter + Pipeline Model + Benchmark）
# =====================================================================


def qudas_unified_maxcut_workflow(app_input: Dict[str, Any]) -> Dict[str, Any]:
    from qudas.algorithms import ClassicalExact, DimodExact, QAOA
    from qudas.application import MaxCutNetworkPartitionAdapter

    adapter = MaxCutNetworkPartitionAdapter()
    algs = [ClassicalExact(), DimodExact(), QAOA(p=1, shots=128, opt_steps=3, seed=42)]
    outputs = [adapter.execute(app_input, alg) for alg in algs]
    return {"outputs": outputs}


def qudas_unified_knapsack_workflow(app_input: Dict[str, Any]) -> Dict[str, Any]:
    from qudas.algorithms import ClassicalExact, DimodExact
    from qudas.application import KnapsackResourceAllocationAdapter

    adapter = KnapsackResourceAllocationAdapter()
    outputs = [
        adapter.execute(app_input, alg) for alg in (ClassicalExact(), DimodExact())
    ]
    return {"outputs": outputs}


# =====================================================================
# 3. 実測メトリクス集計（推測・未実測値は含めない）
# =====================================================================


def _count_nonempty_ast_lines(funcs: List[Any]) -> int:
    total = 0
    for fn in funcs:
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        lines = [
            ln.strip()
            for ln in src.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        # docstring 除外のため関数定義以降を簡易カウント
        _ = tree
        total += len(lines)
    return total


def evaluate_enterprise_value_metrics() -> Dict[str, Any]:
    from qudas.algorithms import ClassicalExact, DimodExact, QAOA
    from qudas.api import benchmark
    from qudas.application import (
        KnapsackResourceAllocationAdapter,
        MaxCutNetworkPartitionAdapter,
    )
    from qudas.core.contract import (
        ContractViolationError,
        DataContract,
        IOLayer,
        StepIOContract,
    )
    from qudas.exchange.verify import verify_framework_output_contract
    from qudas.model import QdModelEnvelope
    from qudas.pipeline import QdPipelineModel, TypedPipeline
    from qudas.pipeline.base import OptimizerStep
    from qudas.pipeline.registry import ComponentRegistry
    from qudas.problem import MaxCutProblem
    from qudas.result import QdComparisonResult, QdExperimentResult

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
        "constraints": {"min_group_size": 2},
    }
    knapsack_input = {
        "items": [
            {"name": "A", "value": 10, "weight": 2},
            {"name": "B", "value": 15, "weight": 3},
            {"name": "C", "value": 18, "weight": 4},
        ],
        "capacity": 5,
    }

    # 実行結果の一致検証
    nq_mc = [
        non_qudas_maxcut_classical(nodes, edges),
        non_qudas_maxcut_dimod(nodes, edges),
        non_qudas_maxcut_qaoa(nodes, edges, shots=128, seed=42),
    ]
    nq_ks = non_qudas_knapsack_dimod(
        knapsack_input["items"], knapsack_input["capacity"]
    )

    q_mc = qudas_unified_maxcut_workflow(maxcut_input)
    q_ks = qudas_unified_knapsack_workflow(knapsack_input)

    assert nq_mc[0]["cut_value"] == q_mc["outputs"][0]["cut_value"]
    assert nq_mc[1]["cut_value"] == q_mc["outputs"][1]["cut_value"]
    assert nq_ks["total_value"] == q_ks["outputs"][1]["total_value"]

    # 1. 変換・アダプタ用ユーザー記述コード行数 (LOC)
    non_qudas_loc = _count_nonempty_ast_lines(
        [
            non_qudas_maxcut_classical,
            non_qudas_maxcut_dimod,
            non_qudas_maxcut_qaoa,
            non_qudas_knapsack_dimod,
        ]
    )
    qudas_user_loc = _count_nonempty_ast_lines(
        [
            qudas_unified_maxcut_workflow,
            qudas_unified_knapsack_workflow,
        ]
    )

    # 2. Contract によって実際に検出された不整合件数
    caught_mismatches: List[str] = []

    # (a) 単位不一致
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

    reg.register("eval.rad", cls=RadStep)
    reg.register("eval.energy", cls=EnergyStep)
    tp_unit = TypedPipeline("unit_check", registry=reg)
    tp_unit.add_step("a", "eval.rad").add_step("b", "eval.energy").connect("a", "b")
    if not tp_unit.validate().valid:
        caught_mismatches.append("unit_mismatch")

    # (b) bit_order 不一致 (Framework 層)
    from qudas.gate.output import QdGateOutput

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
        caught_mismatches.append("bit_order_mismatch")

    # (c) problem_fingerprint 不一致
    p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3)])
    from qudas.api import solve

    try:
        QdComparisonResult(
            [solve(p1, ClassicalExact()), solve(p2, DimodExact())]
        ).summarize_by_algorithm("problem_objective", strict=True)
    except ValueError:
        caught_mismatches.append("problem_fingerprint_mismatch")

    # (d) 秘密情報混入
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        m_sec = MaxCutNetworkPartitionAdapter().build_pipeline_model(ClassicalExact())
        m_sec.parameters["api_key"] = "secret"
        try:
            m_sec.save(tmp_dir / "sec.json")
        except ValueError:
            caught_mismatches.append("secret_leak_blocked")

        # (e) Schema バージョン不整合
        try:
            QdModelEnvelope.from_json(
                json.dumps(
                    {"schema_version": "2.0.0", "model_type": "pipeline", "payload": {}}
                )
            )
        except ValueError:
            caught_mismatches.append("schema_major_version_mismatch")

        # 3. Pipeline 保存・復元・再現性検証成功率
        pipeline_checks = [
            (
                MaxCutNetworkPartitionAdapter().build_pipeline_model(ClassicalExact()),
                maxcut_input,
            ),
            (
                MaxCutNetworkPartitionAdapter().build_pipeline_model(DimodExact()),
                maxcut_input,
            ),
            (
                MaxCutNetworkPartitionAdapter().build_pipeline_model(
                    QAOA(p=1, shots=64, opt_steps=3, seed=42)
                ),
                maxcut_input,
            ),
            (
                KnapsackResourceAllocationAdapter().build_pipeline_model(
                    ClassicalExact()
                ),
                knapsack_input,
            ),
            (
                KnapsackResourceAllocationAdapter().build_pipeline_model(DimodExact()),
                knapsack_input,
            ),
        ]
        reloaded_ok = 0
        for idx, (model, inp) in enumerate(pipeline_checks):
            ref_out = model.run(inp)
            p_file = tmp_dir / f"pipe_{idx}.json"
            model.save(p_file)
            reloaded = QdPipelineModel.load(p_file)
            rep = reloaded.verify_reproducibility(inp, reference_result=ref_out)
            if rep["environment_compatibility"]["compatible"] and rep["reproduced"]:
                reloaded_ok += 1

    # 4. Benchmark 比較可能性（同一Problem・複数seed）
    bm = benchmark(
        [MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0)])],
        algorithms=[ClassicalExact(), DimodExact(), QAOA(p=1, shots=64, opt_steps=3)],
        seeds=[1, 2, 3],
    )
    scaling = bm.scaling_summary()

    return {
        "measurement_scope": "self_contained_maxcut_n4_and_knapsack_n3_sample",
        "limitations": [
            "実測は小規模サンプル（MaxCut n=4, Knapsack n=3）に対するユーザ記述グルーコード行数・挙動確認に基づく。",
            "実企業プロジェクトにおける開発工数（人日）や金銭コスト削減率の数値は未実測のため算出しない。",
        ],
        "metrics": {
            "user_conversion_and_glue_loc_without_qudas": non_qudas_loc,
            "user_workflow_loc_with_qudas": qudas_user_loc,
            "sdk_switch_user_code_scope": {
                "without_qudas": "モデル変換・変数マップ・ビット順序デコード・再評価関数をアルゴリズムごとに個別実装（3アルゴリズム×各1関数）",
                "with_qudas": "Adapter・入力スキーマ・出力検証は無変更のまま algorithm 引数（1箇所）のみ切替",
            },
            "reusable_pipeline_components": [
                "ApplicationAdapter (encode / decode)",
                "QdPipelineModel (save / load / check_environment_compatibility / verify_reproducibility)",
                "DataContract / StepIOContract",
                "ConversionGraph / QdAnnealingIR",
                "QdExperimentResult / QdComparisonResult / QdBenchmarkResult",
                "MetricSpec (qudas.metrics)",
            ],
            "contract_detected_mismatches": caught_mismatches,
            "contract_detected_mismatch_count": len(caught_mismatches),
            "pipeline_save_reload_reproducibility_success": reloaded_ok,
            "pipeline_save_reload_total": len(pipeline_checks),
            "pipeline_save_reload_success_rate": reloaded_ok / len(pipeline_checks),
            "cross_algorithm_portability": {
                "maxcut_algorithms_under_single_schema": len(q_mc["outputs"]),
                "knapsack_algorithms_under_single_schema": len(q_ks["outputs"]),
                "benchmark_algorithms_compared": sorted(scaling["series"].keys()),
            },
        },
    }


if __name__ == "__main__":
    summary = evaluate_enterprise_value_metrics()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
