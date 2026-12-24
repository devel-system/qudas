"""Qudas v0.3.1 統合 E2E 検証スイート（E2E-1 〜 E2E-5 + Checkpoint 5）。"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pytest

from qudas import QdAnnealingOutput, QdGateOutput, QdPipeline, QdPipelineModel, metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import compare, compare_experiments, solve
from qudas.core.contract import ContractViolationError
from qudas.pipeline.artifacts import ClassicalArtifact
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import QdComparisonResult, QdExperimentResult


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestE2E1AlgorithmAPI:
    """E2E-1: 同一 MaxCut に対して ClassicalExact / DimodExact / QAOA と文字列 ID の到達一致。"""

    def test_maxcut_all_algorithms_and_string_equivalence(self):
        problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
        r_cls = solve(problem, ClassicalExact())
        r_dim = solve(problem, DimodExact())
        assert r_cls.status == "ok" and r_cls.problem_objective == 4.0
        assert r_dim.status == "ok" and r_dim.problem_objective == 4.0

        # 文字列 ID との同一アルゴリズム到達
        assert (
            solve(problem, "classical.exact").problem_objective
            == r_cls.problem_objective
        )
        assert (
            solve(problem, "annealing.dimod_exact").problem_objective
            == r_dim.problem_objective
        )

        pytest.importorskip("qiskit_aer")
        qaoa = QAOA(p=1, shots=128, opt_steps=4, seed=42)
        r_qaoa = solve(problem, qaoa)
        r_qaoa_str = solve(problem, "qaoa.qiskit", p=1, shots=128, opt_steps=4, seed=42)
        assert r_qaoa.status == "ok"
        assert r_qaoa.algorithm == r_qaoa_str.algorithm == "qaoa.qiskit"
        assert r_qaoa.problem_objective == problem.evaluate(r_qaoa.solution)
        assert r_qaoa.resources.num_qubits == 4
        assert (
            r_qaoa.resources.circuit_depth is not None
            and r_qaoa.resources.circuit_depth > 0
        )


class TestE2E2MetricsAndComparison:
    """E2E-2: 正規化 Result / Metrics / 欠損値 / エラー / 最大化・最小化区別。"""

    def test_maxcut_and_tsp_metrics_comparison(self):
        maxcut = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        algs = [ClassicalExact(), DimodExact()]
        try:
            import qiskit_aer  # noqa: F401

            algs.append(QAOA(p=1, shots=128, opt_steps=3, seed=42))
        except ImportError:
            pass

        comp = compare_experiments(maxcut, algorithms=algs)
        assert isinstance(comp, QdComparisonResult)
        assert comp.sense == "maximize"
        assert comp.best(metrics.problem_objective).problem_objective == 2.0

        table = comp.summary_table(
            [
                metrics.problem_objective,
                metrics.total_time,
                metrics.feasibility,
                metrics.num_qubits,
            ]
        )
        by_alg = {row["algorithm"]: row for row in table}
        assert by_alg["classical.exact"]["problem_objective"] == 2.0
        assert by_alg["classical.exact"]["feasibility"] is True
        assert by_alg["classical.exact"]["num_qubits"] is None  # 0 ではない

        # 最小化問題 (TSP) の区別
        tsp = TSPProblem([[0, 1, 5], [1, 0, 2], [5, 2, 0]])
        comp_tsp = compare_experiments(tsp, algorithms=[ClassicalExact(), DimodExact()])
        assert comp_tsp.sense == "minimize"
        assert comp_tsp.best(metrics.problem_objective).problem_objective == 8.0

        # エラー混入（QAOA に非対応の Knapsack を渡した場合）
        ks = KnapsackProblem(values=[5, 7], weights=[2, 3], capacity=3)
        comp_err = compare_experiments(
            ks,
            algorithms=[ClassicalExact(), QAOA(p=1, shots=64, opt_steps=2)],
        )
        statuses = {r.algorithm: r.status for r in comp_err.results}
        assert statuses["classical.exact"] == "ok"
        assert statuses["qaoa.qiskit"] == "error"
        assert comp_err.best(metrics.problem_objective).algorithm == "classical.exact"


class TestE2E3Visualization:
    """E2E-3: Gate / Annealing / Result / Comparison の自動可視化テスト。"""

    def test_end_to_end_visualization_pipeline(self, tmp_path):
        problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        algs = [ClassicalExact(), DimodExact()]
        try:
            import qiskit_aer  # noqa: F401

            algs.append(QAOA(p=1, shots=64, opt_steps=2, seed=42))
        except ImportError:
            pass

        comp = compare_experiments(problem, algorithms=algs)
        for i, res in enumerate(comp.results):
            out_file = tmp_path / f"result_{i}.png"
            fig = res.visualize(show=False, save_path=out_file)
            assert isinstance(fig, Figure)
            assert out_file.exists() and out_file.stat().st_size > 0

        comp_file = tmp_path / "comparison.png"
        fig_comp = comp.visualize(
            metrics=[metrics.problem_objective, metrics.total_time],
            show=False,
            save_path=comp_file,
        )
        assert isinstance(fig_comp, Figure)
        assert comp_file.exists() and comp_file.stat().st_size > 0


class TestE2E4PipelineIntegration:
    """E2E-4 / Checkpoint 5: 10 項目の Pipeline 統合シナリオ検証。"""

    def test_checkpoint5_full_workflow(self, tmp_path):
        p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0)])

        # 1. Algorithm クラス生成
        classical = ClassicalExact()
        dimod_alg = DimodExact()
        algs = [classical, dimod_alg]
        has_qiskit = False
        try:
            import qiskit_aer  # noqa: F401

            qaoa = QAOA(p=1, shots=128, opt_steps=3, seed=42)
            algs.append(qaoa)
            has_qiskit = True
        except ImportError:
            qaoa = None

        # 2. 単独で Problem を解く
        r1 = solve(p1, dimod_alg)
        assert r1.problem_objective == 2.0

        # 3. 同じインスタンスを別 Problem に再利用
        r2 = solve(p2, dimod_alg)
        assert r2.problem_objective == 4.0

        # 4. 複数 Algorithm を比較
        comp = compare_experiments(p1, algorithms=algs)
        assert comp.best(metrics.problem_objective).problem_objective == 2.0

        # 5. Algorithm を Pipeline Step として組み込む
        target_alg = qaoa if has_qiskit and qaoa is not None else dimod_alg
        pipeline = QdPipeline([("solver", target_alg)])

        # 6. Pipeline の入出力契約検証（不正入力は ContractViolationError）
        with pytest.raises(ContractViolationError):
            pipeline.optimize("not_a_problem")
        if has_qiskit:
            with pytest.raises(ContractViolationError):
                pipeline.optimize(KnapsackProblem([1, 2], [1, 1], 1))

        # ArtifactBase 経由の Problem 受け渡しも動作
        pipe_out = pipeline.optimize(ClassicalArtifact(p1))
        assert "solver" in pipe_out

        # 7. 共通 Result を取得
        pipe_result = pipe_out["solver"]
        assert isinstance(pipe_result, QdExperimentResult)
        assert pipe_result.status == "ok"

        # 8. Metrics を指定して評価
        evals = pipe_result.evaluate_metrics(
            [metrics.problem_objective, metrics.total_time, metrics.feasibility]
        )
        assert evals["problem_objective"] == p1.evaluate(pipe_result.solution)
        assert evals["total_time"] is not None
        assert evals["feasibility"] is True

        # 9. 結果を可視化
        fig_single = pipe_result.visualize(
            show=False, save_path=tmp_path / "pipe_res.png"
        )
        fig_comp = comp.visualize(
            metrics=[metrics.problem_objective, metrics.total_time],
            show=False,
            save_path=tmp_path / "pipe_comp.png",
        )
        assert isinstance(fig_single, Figure)
        assert isinstance(fig_comp, Figure)

        # 10. Pipeline Model への変換・保存・復元・再実行
        model = pipeline.to_model(name="unified_maxcut_pipeline")
        assert model.validate() == []
        model_path = tmp_path / "unified_pipeline.json"
        model.save(model_path)

        reloaded_model = QdPipelineModel.load(model_path)
        assert reloaded_model.validate() == []
        rerun_out = reloaded_model.run(p1, mode="optimize")
        assert isinstance(rerun_out["solver"], QdExperimentResult)
        assert rerun_out["solver"].status == "ok"
        assert rerun_out["solver"].algorithm == target_alg.algorithm_id


class TestE2E5ThreeLayerIOConsistency:
    """E2E-5: MaxCut による 3階層 I/O 境界の一貫性検証。"""

    def test_three_layer_io_trace_maxcut(self):
        # 1. Application Input (業務データ: グラフエッジ + 重み)
        app_edges = [(0, 1, 2.0), (1, 2, 1.0), (2, 0, 3.0)]

        # 2. Application -> Problem
        problem = MaxCutProblem.from_edge_list(app_edges)
        assert problem.validate() == []
        assert problem.sense == "maximize"
        assert problem.variables == ["x0", "x1", "x2"]

        # 3. Problem -> Algorithm / Pipeline (StepIOContract 検証)
        alg = DimodExact()
        assert alg.io_contract.validate_input(problem) == []
        pipe = QdPipeline([("solve", alg)])

        # 4. Framework Input 境界（QUBO / Annealing IR）
        qubo = problem.to_model("qubo")
        assert isinstance(qubo, dict) and len(qubo) > 0

        # 5. Pipeline 実行 -> Framework Output -> Algorithm Result
        pipe_res = pipe.optimize(problem)["solve"]
        assert alg.io_contract.validate_output(pipe_res) == []

        # Framework Output が raw に保持されていること
        assert "annealing_output" in pipe_res.raw
        ann_out = QdAnnealingOutput(pipe_res.raw["annealing_output"])
        assert ann_out.solution is not None

        # 意味保存: QUBO 最小化エネルギー = -カット重み
        assert pipe_res.problem_objective == pytest.approx(5.0)
        assert pipe_res.minimized_energy == pytest.approx(-5.0)

        # 6. Algorithm Result -> Application Output（業務上のノード分割復元 + 独立検算）
        decoded = problem.decode(pipe_res.solution)
        partition_a = [n for n in problem.nodes if decoded[f"x{n}"] == 0]
        partition_b = [n for n in problem.nodes if decoded[f"x{n}"] == 1]
        assert set(partition_a) | set(partition_b) == set(problem.nodes)
        assert set(partition_a) & set(partition_b) == set()
        assert problem.cut_value(decoded) == pytest.approx(pipe_res.problem_objective)
