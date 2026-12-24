"""v0.3.27 Checkpoint B: 代表的 E2E（小規模・高速）。

- E2E-A: Knapsack / MaxCut の複数 Algorithm 比較 + Pipeline 保存・復元
- E2E-B: ProbabilityEstimation / IQAE 軽量経路 + 可視化スモーク（show=False）
- E2E-C: VQE / FMQA ハイブリッド軽量経路 + 保存・復元

新規機能は追加せず既存 API のみを使用する。Optional SDK 欠如時は importorskip で明示スキップする。
"""

from __future__ import annotations

import importlib.util
import json
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pytest

from qudas import metrics
from qudas.algorithms import (
    ClassicalExact,
    DimodExact,
    FMQA,
    IterativeAmplitudeEstimation,
    SimulatedAnnealing,
    VQE,
)
from qudas.api import compare_experiments, solve
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
)
from qudas.applications import (
    BinaryDesignOptimization,
    FeatureSelection,
    ProbabilityEstimation,
    VQEGroundState,
)
from qudas.pipeline.model import QdPipelineModel
from qudas.result import QdComparisonResult, QdExperimentResult


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _has(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def _gate_backend() -> str:
    """利用可能な Gate SDK を 1 つ選ぶ（無ければスキップ）。"""
    if _has("pennylane", "scipy"):
        return "pennylane"
    if _has("qiskit", "qiskit_aer", "scipy"):
        return "qiskit"
    pytest.skip("No gate SDK (pennylane or qiskit+qiskit_aer, with scipy) installed")


KNAPSACK_INPUT: Dict[str, Any] = {
    "items": [
        {"name": "a", "value": 10, "weight": 2},
        {"name": "b", "value": 14, "weight": 3},
        {"name": "c", "value": 7, "weight": 2},
        {"name": "d", "value": 3, "weight": 1},
    ],
    "capacity": 5,
}
KNAPSACK_OPTIMUM = 24.0  # a + b (weight 5 == capacity)

MAXCUT_INPUT: Dict[str, Any] = {
    "nodes": ["n0", "n1", "n2", "n3", "n4"],
    "edges": [
        {"u": "n0", "v": "n1", "weight": 2.0},
        {"u": "n1", "v": "n2", "weight": 1.0},
        {"u": "n2", "v": "n3", "weight": 2.0},
        {"u": "n3", "v": "n4", "weight": 1.0},
        {"u": "n4", "v": "n0", "weight": 2.0},
    ],
}


# ---------------------------------------------------------------------------
# E2E-A
# ---------------------------------------------------------------------------
class TestE2EAMultiAlgorithmCompareAndPipeline:
    def test_knapsack_multi_algorithm_compare_and_pipeline_roundtrip(self, tmp_path):
        pytest.importorskip("dimod")
        pytest.importorskip("neal")
        adapter = KnapsackResourceAllocationAdapter(constraint_mode="constrained")
        algorithms = [
            ClassicalExact(),
            DimodExact(),
            SimulatedAnnealing(num_reads=64, num_sweeps=200, seed=1),
        ]

        # Application 層: Algorithm を交換しても Output Schema と制約充足は同一
        outs = [adapter.execute(KNAPSACK_INPUT, alg) for alg in algorithms]
        assert len({frozenset(o) for o in outs}) == 1
        for o in outs:
            assert adapter.validate_output(o, app_input=KNAPSACK_INPUT) == []
            assert o["evaluation"]["objective_consistent"] is True
        assert outs[0]["evaluation"]["reevaluated_total_value"] == pytest.approx(
            KNAPSACK_OPTIMUM
        )
        assert outs[0]["total_weight"] <= KNAPSACK_INPUT["capacity"]

        # Algorithm 層: 同一 Problem で比較 → 型付き Comparison + 可視化
        problem = adapter.to_problem(KNAPSACK_INPUT)
        comp = compare_experiments(problem, algorithms=algorithms)
        assert isinstance(comp, QdComparisonResult) and len(comp.results) == 3
        assert all(r.status == "ok" for r in comp.results)
        best = comp.best(metrics.problem_objective)
        assert best.problem_objective == pytest.approx(KNAPSACK_OPTIMUM)
        # exact 系は最適値に一致、SA は最適値を超えない（maximize）
        for r in comp.results:
            assert r.problem_objective <= KNAPSACK_OPTIMUM + 1e-9
        fig_path = tmp_path / "knapsack_compare.png"
        fig = comp.visualize(
            metrics=[metrics.problem_objective, metrics.total_time],
            show=False,
            save_path=fig_path,
        )
        assert isinstance(fig, Figure) and fig_path.stat().st_size > 0

        # Pipeline 層: 保存 → 復元 → 再現
        model = adapter.build_pipeline_model(ClassicalExact())
        ref = model.run(KNAPSACK_INPUT)
        path = tmp_path / "knapsack_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        assert loaded.validate() == []
        rep = loaded.verify_reproducibility(KNAPSACK_INPUT, reference_result=ref)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproducibility"] == "exact"
        assert loaded.run(KNAPSACK_INPUT)["total_value"] == pytest.approx(
            KNAPSACK_OPTIMUM
        )

    def test_maxcut_classical_vs_annealing_and_model_swap_of_algorithm(self, tmp_path):
        """保存済み Pipeline の Algorithm ノードだけを差し替えても Application I/O が保たれる。"""
        pytest.importorskip("dimod")
        adapter = MaxCutNetworkPartitionAdapter()
        ref_model = adapter.build_pipeline_model(ClassicalExact())
        swap_model = adapter.build_pipeline_model(DimodExact())
        for m, name in ((ref_model, "ref"), (swap_model, "swap")):
            m.save(tmp_path / f"{name}.json")
        out_ref = QdPipelineModel.load(tmp_path / "ref.json").run(MAXCUT_INPUT)
        out_swap = QdPipelineModel.load(tmp_path / "swap.json").run(MAXCUT_INPUT)
        assert set(out_ref) == set(
            out_swap
        ), "Application Output schema must be algorithm independent"
        assert out_ref["cut_value"] == pytest.approx(out_swap["cut_value"])
        # 両モデルは Algorithm ノードのみが異なる（Application encode/decode は同一）
        t_ref = [n.type_id for n in ref_model.nodes]
        t_swap = [n.type_id for n in swap_model.nodes]
        assert (
            t_ref[0] == t_swap[0] and t_ref[-1] == t_swap[-1] and t_ref[1] != t_swap[1]
        )


# ---------------------------------------------------------------------------
# E2E-B
# ---------------------------------------------------------------------------
class TestE2EBProbabilityEstimationIQAE:
    def test_event_probability_iqae_with_visualization(self, tmp_path):
        backend = _gate_backend()
        app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.78, "is_event": False},
                {"label": "fault", "probability": 0.22, "is_event": True},
            ],
            domain="failure_probability",
        )
        alg = IterativeAmplitudeEstimation(
            backend=backend, execution_mode="exact", epsilon=0.05, seed=3
        )

        out = app.solve(alg)
        assert app.adapter.validate_output(out, app_input=app.app_input) == []
        lo, hi = out["confidence_interval"]
        assert lo <= out["exact_probability"] <= hi
        assert out["estimated_probability"] == pytest.approx(0.22, abs=0.05)

        res = solve(app.to_problem(), alg)
        assert isinstance(res, QdExperimentResult) and res.status == "ok"
        assert (
            metrics.evaluate_metrics(res, ["estimation_error_bound"])[
                "estimation_error_bound"
            ]
            is not None
        )
        fig_path = tmp_path / "iqae.png"
        fig = res.visualize(show=False, save_path=fig_path)
        assert isinstance(fig, Figure) and fig_path.stat().st_size > 0

        # Pipeline 保存 → 復元 → 同一推定値
        model = app.build_pipeline_model(alg)
        path = tmp_path / "iqae_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        assert loaded.check_environment_compatibility()["compatible"] is True
        out2 = loaded.run(app.app_input)
        assert out2["estimated_probability"] == pytest.approx(
            out["estimated_probability"], abs=1e-9
        )

    def test_iqae_backend_swap_gives_equivalent_estimate(self):
        """両 SDK が入っている環境のみ: exact モードでは SDK を替えても推定値が一致。"""
        if not (_has("pennylane", "scipy") and _has("qiskit", "qiskit_aer")):
            pytest.skip("requires both pennylane and qiskit(+aer)")
        app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.7, "is_event": False},
                {"label": "fault", "probability": 0.3, "is_event": True},
            ]
        )
        vals = [
            app.solve(
                IterativeAmplitudeEstimation(
                    backend=b, execution_mode="exact", epsilon=0.05, seed=3
                )
            )["estimated_probability"]
            for b in ("pennylane", "qiskit")
        ]
        assert vals[0] == pytest.approx(vals[1], abs=0.02)


# ---------------------------------------------------------------------------
# E2E-C
# ---------------------------------------------------------------------------
class TestE2ECHybridVQEAndFMQA:
    def test_vqe_ground_state_with_save_restore(self, tmp_path):
        backend = _gate_backend()
        app = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8})
        alg = VQE(
            backend=backend, ansatz="real_amplitudes", reps=1, max_iter=15, seed=5
        )

        out = app.solve(alg)
        assert app.adapter.validate_output(out, app_input=app.app_input) == []
        assert out["exact_ground_energy"] == pytest.approx(-1.0)
        assert out["gap_to_exact"] < 1e-2
        assert out["global_optimality_guaranteed"] is False  # 過大主張しない

        model = app.build_pipeline_model(alg)
        path = tmp_path / "vqe_pipeline.json"
        model.save(path)
        assert "api_key" not in path.read_text(encoding="utf-8")
        loaded = QdPipelineModel.load(path)
        rep = loaded.verify_reproducibility(app.app_input, trials=2)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproduced"] is True

    def test_fmqa_design_optimization_with_save_restore_and_visualization(
        self, tmp_path
    ):
        pytest.importorskip("dimod")
        pytest.importorskip("neal")
        app = BinaryDesignOptimization(
            variables=["a", "b", "c"],
            evaluator_id="qudas.design.quadratic",
            evaluator_params={"linear": [-2.0, 1.0, -1.5], "constant": 0.5},
        )
        alg = FMQA(
            latent_dim=2,
            initial_samples=4,
            max_iterations=4,
            sampler="dimod_exact",
            seed=9,
        )

        model = app.build_pipeline_model(alg)
        path = tmp_path / "fmqa_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        assert (
            "required_evaluator_ids"
            in json.loads(path.read_text())["payload"]["execution_requirements"]
        )

        rep = loaded.verify_reproducibility(app.app_input, trials=2)
        assert rep["environment_compatibility"]["compatible"] is True
        assert rep["reproduced"] is True

        out = loaded.run(app.app_input)
        assert app.adapter.validate_output(out, app_input=app.app_input) == []
        # 3 変数 = 8 通りなので exact 評価の最小値と比較可能（FMQA は heuristic: 過大主張しない）
        assert out["num_evaluations"] >= 4
        res = solve(app.to_problem(), alg)
        fig = res.visualize(show=False, save_path=tmp_path / "fmqa.png")
        assert isinstance(fig, Figure) and (tmp_path / "fmqa.png").exists()

    def test_fmqa_feature_selection_registered_evaluator_roundtrip(self, tmp_path):
        pytest.importorskip("dimod")
        pytest.importorskip("neal")
        app = FeatureSelection(
            features=[
                [0.1, 0.8, 0.2],
                [0.2, 0.7, 0.1],
                [0.9, 0.1, 0.8],
                [0.8, 0.2, 0.9],
                [0.3, 0.6, 0.2],
                [0.7, 0.2, 0.8],
            ],
            targets=[0.1, 0.2, 0.9, 0.8, 0.3, 0.7],
            evaluator_id="qudas.fs.ridge_mse",
        )
        model = app.build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="dimod_exact",
                seed=9,
            )
        )
        path = tmp_path / "fs.json"
        model.save(path)
        rep = QdPipelineModel.load(path).verify_reproducibility(app.app_input, trials=2)
        assert rep["reproduced"] is True
