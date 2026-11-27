"""Checkpoint 2: Algorithm クラス API と既存文字列 ID 互換性のテスト。"""

from __future__ import annotations

import inspect
from typing import Any, Dict

import pytest

from qudas.algorithm import AlgorithmPackage
from qudas.algorithm.registry import ALGORITHM_REGISTRY
from qudas.algorithm.runners import _RUNNERS
from qudas.algorithms import (
    ALGORITHM_CLASS_REGISTRY,
    ClassicalExact,
    DimodExact,
    QAOA,
    QdAlgorithm,
    register_custom_algorithm,
)
from qudas.api import catalog, compare, compare_experiments, solve
from qudas.core.contract import ContractViolationError
from qudas.pipeline import QdPipeline, QdPipelineModel
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import QdExperimentResult, TimingBreakdown


def test_algorithm_init_type_annotations_exist():
    sig = inspect.signature(QAOA.__init__)
    for name in ("p", "shots", "opt_steps", "lr", "seed"):
        assert name in sig.parameters
        assert sig.parameters[name].annotation is not inspect.Parameter.empty


def test_qaoa_parameter_validation_rejects_invalid_values():
    with pytest.raises(ValueError):
        QAOA(p=0)
    with pytest.raises(TypeError):
        QAOA(p=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QAOA(p="2")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        QAOA(shots=0)
    with pytest.raises(ValueError):
        QAOA(opt_steps=0)
    with pytest.raises(ValueError):
        QAOA(lr=0.0)
    with pytest.raises(ValueError):
        QAOA(lr=float("nan"))
    with pytest.raises(ValueError):
        QAOA(seed=-1)
    with pytest.raises(TypeError):
        QAOA(seed=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QAOA(unknown_param=1)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        QAOA.validate_parameters({"token": "secret-value"})


def test_classical_and_dimod_reject_unexpected_params():
    with pytest.raises(TypeError):
        ClassicalExact(shots=100)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        DimodExact(p=2)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        ClassicalExact().run(
            MaxCutProblem.from_edge_list([(0, 1)]),
            shots=100,
        )


def test_algorithm_config_separated_from_runtime_state():
    p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0)])

    solver = DimodExact()
    r1 = solve(p1, solver)
    r2 = solve(p2, solver)
    assert r1.problem_objective == 2.0
    assert r2.problem_objective == 4.0

    # Pipeline 経由でも solver 自体に実行状態が付着しない
    pipe = QdPipeline([("solver", solver)])
    pipe_res = pipe.optimize(p1)
    assert pipe_res["solver"].problem_objective == 2.0
    assert not hasattr(solver, "results")
    assert not hasattr(solver, "models")
    assert not hasattr(solver, "global_params")

    # get_parameters() の変更が内部設定を汚染しない
    q = QAOA(p=2, shots=256, opt_steps=5, seed=7)
    params = q.get_parameters()
    params["p"] = 999
    assert q.p == 2
    q2 = q.with_parameters(shots=512)
    assert q.shots == 256
    assert q2.shots == 512


def test_class_api_matches_legacy_string_ids():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

    r_cls_obj = solve(p, ClassicalExact())
    r_cls_str = solve(p, "classical.exact")
    assert r_cls_obj.algorithm == r_cls_str.algorithm == "classical.exact"
    assert r_cls_obj.problem_objective == r_cls_str.problem_objective == 2.0

    r_dim_obj = solve(p, DimodExact())
    r_dim_str = solve(p, "annealing.dimod_exact")
    assert r_dim_obj.algorithm == r_dim_str.algorithm == "annealing.dimod_exact"
    assert r_dim_obj.problem_objective == r_dim_str.problem_objective == 2.0

    pytest.importorskip("qiskit_aer")
    r_qaoa_obj = solve(p, QAOA(p=1, shots=128, opt_steps=3, seed=42))
    r_qaoa_str = solve(p, "qaoa.qiskit", p=1, shots=128, opt_steps=3, seed=42)
    assert r_qaoa_obj.algorithm == r_qaoa_str.algorithm == "qaoa.qiskit"
    assert r_qaoa_obj.status == r_qaoa_str.status == "ok"
    assert r_qaoa_obj.parameters == r_qaoa_str.parameters


def test_algorithm_json_roundtrip_and_package_compatibility(tmp_path):
    q = QAOA(p=2, shots=256, opt_steps=10, lr=0.25, seed=42)
    path = tmp_path / "qaoa_alg.json"
    q.save(path)

    loaded_alg = QdAlgorithm.load(path)
    assert isinstance(loaded_alg, QAOA)
    assert loaded_alg == q

    # 既存 AlgorithmPackage.load でも同じ JSON が読み込める
    loaded_pkg = AlgorithmPackage.load(path)
    assert loaded_pkg.algorithm_id == "qaoa.qiskit"
    assert loaded_pkg.parameters["p"] == 2
    assert loaded_pkg.parameters["shots"] == 256

    # to_json / from_json 往復
    restored = QdAlgorithm.from_json(q.to_json())
    assert restored == q


def test_qaoa_rejects_incompatible_problem():
    knapsack = KnapsackProblem(values=[3, 4], weights=[2, 3], capacity=4)
    with pytest.raises(ContractViolationError):
        solve(knapsack, QAOA(p=1, shots=64, opt_steps=2))


def test_custom_algorithm_registration_and_pipeline_roundtrip(tmp_path):
    class GreedyMaxCut(QdAlgorithm):
        algorithm_id = "custom.greedy_maxcut_test"
        name = "Greedy MaxCut Test"
        compatible_problems = ("maxcut",)

        def __init__(self, initial_bit: int = 0) -> None:
            super().__init__(initial_bit=initial_bit)

        @classmethod
        def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
            super().validate_parameters(params)
            bit = params.get("initial_bit", 0)
            if bit not in (0, 1):
                raise ValueError("initial_bit must be 0 or 1")
            return {"initial_bit": bit}

        def execute(self, problem: MaxCutProblem) -> QdExperimentResult:
            bit = self._parameters["initial_bit"]
            sol = {
                f"x{n}": (bit if i % 2 == 0 else 1 - bit)
                for i, n in enumerate(problem.nodes)
            }
            obj = problem.evaluate(sol)
            return QdExperimentResult(
                solution=sol,
                objective_value=obj,
                problem_objective=obj,
                feasibility=True,
                timing=TimingBreakdown(total_s=0.001),
                backend="classical",
                algorithm=self.algorithm_id,
                parameters=self.get_parameters(),
                sense=problem.sense,
                provenance={"problem_id": problem.problem_id},
            )

    register_custom_algorithm(GreedyMaxCut, overwrite=True)
    try:
        problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0)])
        alg = GreedyMaxCut(initial_bit=1)

        # 単独実行
        res = solve(problem, alg)
        assert res.problem_objective == 4.0

        # 比較実行
        comp = compare_experiments(problem, algorithms=[ClassicalExact(), alg])
        assert len(comp) == 2

        # Pipeline + Model 保存・復元・再実行
        pipe = QdPipeline([("custom_solver", alg)])
        out = pipe.optimize(problem)
        assert out["custom_solver"].problem_objective == 4.0

        model = pipe.to_model(name="custom_pipe")
        save_path = tmp_path / "custom_pipe.json"
        model.save(save_path)
        reloaded = QdPipelineModel.load(save_path)
        out2 = reloaded.run(problem, mode="optimize")
        assert out2["custom_solver"].problem_objective == 4.0
    finally:
        ALGORITHM_CLASS_REGISTRY.pop("custom.greedy_maxcut_test", None)
        ALGORITHM_REGISTRY.pop("custom.greedy_maxcut_test", None)
        _RUNNERS.pop("custom.greedy_maxcut_test", None)


def test_catalog_exposes_algorithm_classes():
    c = catalog()
    assert "algorithm_classes" in c
    ids = {item["algorithm_id"] for item in c["algorithm_classes"]}
    assert {"classical.exact", "annealing.dimod_exact", "qaoa.qiskit"} <= ids


def test_dimod_reused_across_different_problem_types():
    dimod_alg = DimodExact()
    mc = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    ks = KnapsackProblem(values=[3, 4], weights=[1, 2], capacity=2)
    tsp = TSPProblem([[0, 1, 2], [1, 0, 1], [2, 1, 0]])

    assert solve(mc, dimod_alg).problem_objective == 2.0
    assert solve(ks, dimod_alg).problem_objective == 4.0
    assert solve(tsp, dimod_alg).problem_objective == 4.0
