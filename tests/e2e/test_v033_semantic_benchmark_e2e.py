"""Qudas v0.3.3 3階層 I/O・意味保存・再現性・Benchmark E2E 検証 (E2E-A ～ E2E-E)。"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pytest

from qudas import metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import benchmark, compare_experiments, solve
from qudas.application import (
    ApplicationAdapter,
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
)
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
)
from qudas.exchange import (
    normalize_framework_output,
    verify_annealing_equivalence,
    verify_framework_output_contract,
    verify_measurement_objective_correspondence,
)
from qudas.model import ConversionKind, QdModelEnvelope, verify_result_reproducibility
from qudas.pipeline import QdPipelineModel, TypedPipeline
from qudas.pipeline.base import OptimizerStep
from qudas.pipeline.registry import ComponentRegistry
from qudas.problem import KnapsackProblem, MaxCutProblem
from qudas.result import QdBenchmarkResult, QdComparisonResult, QdExperimentResult


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# =====================================================================
# E2E-A: MaxCut 3階層 E2E
# =====================================================================


def test_e2e_a_maxcut_full_three_layer_semantic_benchmark_and_reload(tmp_path):
    app_input = {
        "nodes": ["gw", "db", "api", "cache"],
        "edges": [
            {"u": "gw", "v": "db", "weight": 3.0},
            {"u": "gw", "v": "api", "weight": 2.0},
            {"u": "api", "v": "cache", "weight": 1.5},
            {"u": "db", "v": "cache", "weight": 2.5},
        ],
        "constraints": {
            "min_cut_weight": 4.0,
            "min_group_size": 2,
            "must_group_together": [["gw", "db"]],
        },
    }

    adapter_post = MaxCutNetworkPartitionAdapter(constraint_mode="post_hoc")
    adapter_cons = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")

    # 1. 同一入力スキーマ & 同一 Problem 定義の検証
    prob_cons = adapter_cons.to_problem(app_input)
    prob_post = adapter_post.to_problem(app_input)
    assert prob_cons.enforce_constraints is True
    assert prob_post.enforce_constraints is False

    # 2. QUBO ↔ Ising ↔ dimod_bqm 意味保存の独立検証
    eq_bqm = verify_annealing_equivalence(
        prob_cons.to_model("annealing_ir"),
        "annealing_ir",
        prob_cons.to_model("dimod_bqm"),
        "dimod_bqm",
    )
    assert eq_bqm.passed, eq_bqm.message
    eq_ising = verify_annealing_equivalence(
        prob_cons.to_model("annealing_ir"),
        "annealing_ir",
        prob_cons.to_model("ising"),
        "ising",
    )
    assert eq_ising.passed, eq_ising.message

    # 3. ClassicalExact / DimodExact / QAOA を共通 Problem 上で実行・比較
    algs = [
        ClassicalExact(),
        DimodExact(),
        QAOA(p=1, shots=128, opt_steps=5, seed=42),
    ]
    comp = compare_experiments(prob_cons, algorithms=algs)
    fps = {r.provenance["problem_fingerprint"] for r in comp.results}
    assert len(fps) == 1  # 全アルゴリズムが同一 Problem fingerprint

    # Framework 出力正規化・コントラクト検証（Dimod / QAOA）
    res_cls, res_dimod, res_qaoa = comp.results
    from qudas.annealing import QdAnnealingOutput
    from qudas.gate import QdGateOutput

    ann_out = QdAnnealingOutput(res_dimod.raw["annealing_output"])
    assert verify_framework_output_contract(ann_out).passed
    norm_ann = normalize_framework_output(
        ann_out, variables=prob_cons.variables, problem=prob_cons
    )
    assert norm_ann.problem_objective == pytest.approx(res_dimod.problem_objective)

    gate_out = QdGateOutput(res_qaoa.raw["gate_output"])
    assert verify_framework_output_contract(gate_out, bit_order="little_endian").passed
    corr = verify_measurement_objective_correspondence(
        gate_out.results["block0"]["counts"],
        prob_cons,
        bit_order="little_endian",
    )
    assert corr.passed
    assert (
        res_qaoa.problem_objective in corr.details["per_bitstring_objectives"].values()
    )

    # 4. 共通 Output Schema 復元 + 制約評価 + 独立再評価
    outs = [
        adapter_cons.from_result(r, app_input=app_input, problem=prob_cons)
        for r in comp.results
    ]
    for o in outs:
        assert (
            adapter_cons.validate_output(o, app_input=app_input, problem=prob_cons)
            == []
        )
        assert o["evaluation"]["objective_consistent"] is True
        assert o["constraint_checks"]["enforcement_mode"] == "in_problem_constraints"
    assert outs[0]["cut_value"] == pytest.approx(4.5)
    assert outs[1]["cut_value"] == pytest.approx(4.5)
    assert outs[0]["evaluation"]["constrained_optimal_certified"] is True
    assert outs[1]["evaluation"]["constrained_optimal_certified"] is True
    assert outs[2]["evaluation"]["constrained_optimal_certified"] is False

    # post_hoc では無制約最適(9.0)は制約違反となり、制約付き最適とはみなされない
    out_post = adapter_post.execute(app_input, ClassicalExact())
    assert out_post["feasibility"] is False
    assert out_post["evaluation"]["is_valid_constrained_solution"] is False
    assert out_post["evaluation"]["constrained_optimal_certified"] is False

    # 5. Metric 比較 & 可視化
    summary = comp.summarize_by_algorithm(
        "problem_objective", reference_algorithm="classical.exact"
    )
    assert summary["groups"]["classical.exact"]["optimality_gap"][
        "mean"
    ] == pytest.approx(0.0)
    assert summary["groups"]["annealing.dimod_exact"]["optimality_gap"][
        "mean"
    ] == pytest.approx(0.0)
    fig_path = tmp_path / "e2e_a_compare.png"
    fig = comp.visualize_benchmark(show=False, save_path=fig_path)
    assert isinstance(fig, Figure) and fig_path.exists() and fig_path.stat().st_size > 0

    # 6. 3階層 Pipeline Model 保存・復元・再現性検証
    pipe_model = adapter_cons.build_pipeline_model(DimodExact())
    model_path = tmp_path / "e2e_a_pipeline.json"
    pipe_model.save(model_path)
    reloaded = QdPipelineModel.load(model_path)
    rep = reloaded.verify_reproducibility(app_input, reference_result=outs[1])
    assert rep["environment_compatibility"]["compatible"] is True
    assert rep["reproducibility"] == "exact"
    assert rep["reproduced"] is True


# =====================================================================
# E2E-B: 別 Problem (Knapsack) での共通 Application / Algorithm 契約検証
# =====================================================================


def test_e2e_b_knapsack_common_adapter_contract_and_separation(tmp_path):
    mc_adapter = MaxCutNetworkPartitionAdapter()
    ks_adapter = KnapsackResourceAllocationAdapter(constraint_mode="constrained")
    assert isinstance(mc_adapter, ApplicationAdapter)
    assert isinstance(ks_adapter, ApplicationAdapter)

    # 共通 IOLayer 契約構造が MaxCut 専用でないことを検証
    for ad in (mc_adapter, ks_adapter):
        assert ad.input_contract.layer == IOLayer.APPLICATION
        assert ad.output_contract.layer == IOLayer.APPLICATION
        assert ad.problem_contract.layer == IOLayer.ALGORITHM
        assert ad.result_contract.layer == IOLayer.ALGORITHM

    app_input = {
        "items": [
            {"name": "gpu", "value": 30, "weight": 4},
            {"name": "cpu", "value": 18, "weight": 2},
            {"name": "fpga", "value": 16, "weight": 2},
        ],
        "capacity": 4,
        "constraints": {"excluded_items": ["gpu"], "min_total_value": 30},
    }
    prob = ks_adapter.to_problem(app_input)
    assert isinstance(prob, KnapsackProblem)
    comp = compare_experiments(prob, algorithms=[ClassicalExact(), DimodExact()])
    assert len({r.provenance["problem_fingerprint"] for r in comp.results}) == 1

    out_cls = ks_adapter.from_result(comp.results[0], app_input=app_input, problem=prob)
    out_dimod = ks_adapter.from_result(
        comp.results[1], app_input=app_input, problem=prob
    )
    for out in (out_cls, out_dimod):
        assert out["feasibility"] is True
        assert set(out["selected_items"]) == {"cpu", "fpga"}
        assert out["total_value"] == pytest.approx(34.0)
        assert out["total_weight"] == pytest.approx(4.0)
        assert out["capacity_remaining"] == pytest.approx(0.0)
        assert out["evaluation"]["objective_consistent"] is True

    model = ks_adapter.build_pipeline_model(DimodExact())
    p = tmp_path / "e2e_b_knapsack.json"
    model.save(p)
    reloaded = QdPipelineModel.load(p)
    rep = reloaded.verify_reproducibility(app_input, reference_result=out_dimod)
    assert rep["reproducibility"] == "exact"


# =====================================================================
# E2E-C: Hybrid Iterative Pipeline (VQE風 & FMQA風) の意味・分離・再現性
# =====================================================================


def test_e2e_c_hybrid_iterative_pipelines_state_separation_and_reproducibility():
    from qudas.annealing import (
        QdAnnealingBlock,
        QdAnnealingExecutor,
        QdAnnealingIR,
        QdAnnealingInput,
    )
    from qudas.core.contract import make_annealing_input_contract

    # --- VQE-like (古典パラメータ <-> Gate 回路評価) ---
    reg = ComponentRegistry()
    param_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="vqe_state",
        python_types=(dict,),
        role="variational_params",
        unit="radians",
        bit_order="little_endian",
        schema={"type": "object", "required": ["theta", "history"]},
    )
    eval_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="vqe_eval",
        python_types=(dict,),
        role="quantum_expectation",
        unit="energy",
        bit_order="little_endian",
        schema={"type": "object", "required": ["theta", "energy", "history"]},
    )

    class VQEEval(OptimizerStep):
        io_contract = StepIOContract(param_c, eval_c)

        def optimize(self, X=None, y=None):
            theta = float(X["theta"])
            p0 = math.cos(theta / 2.0) ** 2
            exp_z = 2.0 * p0 - 1.0
            ctx = self.get_context()
            ctx["last_energy"] = exp_z
            hist = list(X["history"]) + [{"theta": theta, "energy": exp_z}]
            return {"theta": theta, "energy": exp_z, "history": hist}

    class VQEUpdate(OptimizerStep):
        io_contract = StepIOContract(eval_c, param_c)

        def __init__(self, lr: float = 0.7) -> None:
            super().__init__()
            self.lr = float(lr)

        def optimize(self, X=None, y=None):
            theta = float(X["theta"])
            grad = -math.sin(theta)
            return {"theta": theta - self.lr * grad, "history": list(X["history"])}

    reg.register("e2e_c.vqe_eval", cls=VQEEval)
    reg.register("e2e_c.vqe_update", cls=VQEUpdate)

    vqe = TypedPipeline("vqe_sample_e2e", registry=reg)
    vqe.add_step("q_eval", "e2e_c.vqe_eval")
    vqe.add_step("c_upd", "e2e_c.vqe_update", parameters={"lr": 0.7})
    vqe.connect("q_eval", "c_upd")
    vqe.set_loop(
        iterations=8,
        max_iterations=8,
        terminate_when={"path": "context.last_energy", "op": "le", "value": -0.95},
    )
    assert vqe.validate().valid
    init_state = {"theta": 0.8, "history": []}
    out_1 = vqe.run(init_state)
    out_2 = vqe.run(init_state)
    # 実行状態 (init_state/history) は Algorithm 設定 (c_upd.lr) から分離され、初期入力も汚染されない
    assert init_state["history"] == []
    assert out_1 == out_2
    assert out_1["history"][-1]["energy"] <= -0.90

    # --- FMQA-like (代理QUBO <-> Annealing Executor <-> ブラックボックス評価) ---
    ds_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="fmqa_ds",
        python_types=(dict,),
        role="surrogate_dataset",
        bit_order="variable_keyed",
        schema={"type": "object", "required": ["X", "y", "variables", "best_y"]},
    )
    qubo_c = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="fmqa_qubo_ir",
        python_types=(dict,),
        role="annealing_ir_payload",
        unit="energy",
        bit_order="variable_keyed",
    )
    res_c = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="fmqa_candidate",
        python_types=(dict,),
        role="annealing_candidate",
        bit_order="variable_keyed",
    )

    import numpy as np

    def bb(vec: List[int]) -> float:
        return float(sum((a - b) ** 2 for a, b in zip(vec, [1, 0, 1])))

    class FitQubo(OptimizerStep):
        io_contract = StepIOContract(ds_c, qubo_c)

        def optimize(self, X=None, y=None):
            Xm = np.asarray(X["X"], dtype=float)
            yv = np.asarray(X["y"], dtype=float)
            vs = list(X["variables"])
            d = len(vs)
            cols = (
                [Xm[:, i] for i in range(d)]
                + [Xm[:, i] * Xm[:, j] for i in range(d) for j in range(i + 1, d)]
                + [np.ones(len(Xm))]
            )
            phi = np.column_stack(cols)
            coef = np.linalg.solve(
                phi.T @ phi + 1e-4 * np.eye(phi.shape[1]), phi.T @ yv
            )
            qubo: Dict[tuple, float] = {
                (vs[i], vs[i]): float(coef[i]) for i in range(d)
            }
            idx = d
            for i in range(d):
                for j in range(i + 1, d):
                    qubo[(vs[i], vs[j])] = float(coef[idx])
                    idx += 1
            return {
                "ir": QdAnnealingIR(qubo=qubo, offset=float(coef[-1])),
                "dataset": dict(X),
            }

    class AnnealStep(OptimizerStep):
        io_contract = StepIOContract(qubo_c, res_c)

        def optimize(self, X=None, y=None):
            ann_in = QdAnnealingInput(blocks=[QdAnnealingBlock(X["ir"], label="fmqa")])
            make_annealing_input_contract().assert_valid(ann_in)
            ann_out = QdAnnealingExecutor(provider="dimod").run(ann_in)
            norm = normalize_framework_output(
                ann_out, variables=X["dataset"]["variables"], algorithm="fmqa.sample"
            )
            return {"candidate": dict(norm.solution), "dataset": dict(X["dataset"])}

    class EvalStep(OptimizerStep):
        io_contract = StepIOContract(res_c, ds_c)

        def optimize(self, X=None, y=None):
            ds = dict(X["dataset"])
            vs = list(ds["variables"])
            vec = [int(X["candidate"][v]) for v in vs]
            seen = {tuple(r) for r in ds["X"]}
            if tuple(vec) in seen:
                for i in range(len(vec)):
                    cand = list(vec)
                    cand[i] = 1 - cand[i]
                    if tuple(cand) not in seen:
                        vec = cand
                        break
            y_new = list(ds["y"]) + [bb(vec)]
            best_y = float(min(y_new))
            self.get_context()["best_y"] = best_y
            return {
                "X": list(ds["X"]) + [vec],
                "y": y_new,
                "variables": vs,
                "best_y": best_y,
            }

    reg.register("e2e_c.fit", cls=FitQubo)
    reg.register("e2e_c.anneal", cls=AnnealStep)
    reg.register("e2e_c.eval", cls=EvalStep)

    fmqa = TypedPipeline("fmqa_sample_e2e", registry=reg)
    fmqa.add_step("fit", "e2e_c.fit").add_step("ann", "e2e_c.anneal").add_step(
        "upd", "e2e_c.eval"
    )
    fmqa.connect("fit", "ann").connect("ann", "upd")
    fmqa.set_loop(
        iterations=6,
        max_iterations=6,
        terminate_when={"path": "context.best_y", "op": "le", "value": 0.0},
    )
    assert fmqa.validate().valid
    init_X = [[0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 1, 0]]
    fm_in = {
        "X": init_X,
        "y": [bb(r) for r in init_X],
        "variables": ["x0", "x1", "x2"],
        "best_y": 1.0,
    }
    fm_1 = fmqa.run(fm_in)
    fm_2 = fmqa.run(fm_in)
    assert fm_1 == fm_2
    assert fm_1["best_y"] == pytest.approx(0.0)


# =====================================================================
# E2E-D: Model Exchange / Security
# =====================================================================


def test_e2e_d_model_exchange_security_and_incompatibility_suite(tmp_path):
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = {
        "nodes": ["a", "b", "c"],
        "edges": [
            {"u": "a", "v": "b", "weight": 2.0},
            {"u": "b", "v": "c", "weight": 1.0},
        ],
    }
    model = adapter.build_pipeline_model(QAOA(p=1, shots=64, opt_steps=3, seed=5))
    path = tmp_path / "secure_model.json"
    model.save(path)

    # 1. 保存・復元前後の意味保存
    loaded = QdPipelineModel.load(path)
    ref_out = model.run(app_input)
    rep = loaded.verify_reproducibility(app_input, reference_result=ref_out)
    assert rep["reproducibility"] == "exact"

    # 2. スキーマの不整合
    bad_schema_data = json.loads(path.read_text(encoding="utf-8"))
    bad_schema_data["schema_version"] = "9.0.0"
    with pytest.raises(ValueError, match="Unsupported schema major version"):
        QdModelEnvelope.from_dict(bad_schema_data)

    # 3. 未登録 Component
    bad_comp = json.loads(path.read_text(encoding="utf-8"))
    bad_comp["payload"]["nodes"][1]["type_id"] = "untrusted.exec"
    p_comp = tmp_path / "bad_comp.json"
    p_comp.write_text(json.dumps(bad_comp), encoding="utf-8")
    loaded_comp = QdPipelineModel.load(p_comp)
    assert any("Unregistered" in e for e in loaded_comp.validate())
    with pytest.raises(RuntimeError):
        loaded_comp.run(app_input)

    # 4. 不正な変換経路 (gate_input -> annealing_input)
    reg = ComponentRegistry()

    class GStep(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(
                layer=IOLayer.FRAMEWORK,
                data_kind="gate_input",
                conversion_format="gate_input",
            ),
            DataContract(
                layer=IOLayer.FRAMEWORK,
                data_kind="gate_input",
                conversion_format="gate_input",
            ),
        )

        def optimize(self, X=None, y=None):
            return X

    class AStep(OptimizerStep):
        io_contract = StepIOContract(
            DataContract(
                layer=IOLayer.FRAMEWORK,
                data_kind="annealing_input",
                conversion_format="annealing_input",
            ),
            DataContract(layer=IOLayer.FRAMEWORK, data_kind="annealing_output"),
        )

        def optimize(self, X=None, y=None):
            return X

    reg.register("e2e_d.g", cls=GStep)
    reg.register("e2e_d.a", cls=AStep)
    bad_conv = TypedPipeline("bad_conv_e2e", registry=reg)
    bad_conv.add_step("g", "e2e_d.g").add_step("a", "e2e_d.a").connect(
        "g", "a", allow_conversion=True
    )
    assert not bad_conv.validate().valid

    # 5. 秘密情報の混入
    sec_model = adapter.build_pipeline_model(ClassicalExact())
    sec_model.parameters["token"] = "secret-xyz"
    with pytest.raises(ValueError, match="secret"):
        sec_model.save(tmp_path / "sec.json")

    # 6. 実行環境の不一致 & 7. 依存 SDK 不足 & 8. Backend Capability 不足
    incompat = QdPipelineModel.load(path)
    incompat.execution_requirements["python"] = ">=99.0"
    incompat.dependencies.append("missing_quantum_sdk")
    incompat.backend_capabilities["requires_qpu"] = True
    compat_rep = incompat.check_environment_compatibility(
        available_capabilities=["classical", "local_simulator"]
    )
    assert compat_rep["compatible"] is False
    assert compat_rep["incompatible_requirements"]
    assert "missing_quantum_sdk" in compat_rep["missing_dependencies"]
    assert "qpu" in compat_rep["missing_capabilities"]


# =====================================================================
# E2E-E: Benchmark の信頼性 & 企業価値評価スクリプト検証
# =====================================================================


def test_e2e_e_benchmark_reliability_and_enterprise_value_sample(tmp_path):
    problems = [
        MaxCutProblem.from_edge_list([(i, (i + 1) % n, 1.0) for i in range(n)])
        for n in (3, 4)
    ]
    bm = benchmark(
        problems,
        algorithms=[
            ClassicalExact(),
            DimodExact(),
            QAOA(p=1, shots=64, opt_steps=4),
        ],
        seeds=[1, 2, 3],
    )
    assert isinstance(bm, QdBenchmarkResult)
    scaling = bm.scaling_summary()

    # Classical Exact を参照として独立再評価と統計整合を検証
    for idx, prob in enumerate(problems):
        comp = bm.comparisons[idx]
        ref = prob.classical_brute_force()["objective"]
        summary = comp.summarize_by_algorithm(
            "problem_objective", reference_algorithm="classical.exact"
        )
        assert summary["reference_objective"] == pytest.approx(ref)
        for res in comp.results:
            if res.status == "ok":
                assert res.problem_objective == pytest.approx(
                    prob.reevaluate(res.solution)["objective"]
                )
                # 保存・復元後も値・provenance が保持される
                rp = tmp_path / f"res_{idx}_{res.algorithm}_{res.random_seed}.json"
                res.save(rp)
                reloaded_res = QdExperimentResult.load(rp)
                rep = verify_result_reproducibility(res, reloaded_res)
                assert rep["reproducibility"] == "exact"

    # スケーリング可視化 PNG 出力確認
    fig_path = tmp_path / "e2e_e_scaling.png"
    fig = bm.visualize_scaling(show=False, save_path=fig_path)
    assert isinstance(fig, Figure) and fig_path.exists() and fig_path.stat().st_size > 0
    assert scaling["sizes"] == [3, 4]

    # Checkpoint 7: 企業価値比較サンプルスクリプトの実行検証
    example_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "evaluation"
        / "benchmark_value_comparison.py"
    )
    spec = importlib.util.spec_from_file_location(
        "benchmark_value_comparison", example_path
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    val_summary = mod.evaluate_enterprise_value_metrics()
    assert val_summary["metrics"]["pipeline_save_reload_success_rate"] == pytest.approx(
        1.0
    )
    assert val_summary["metrics"]["contract_detected_mismatch_count"] >= 5
