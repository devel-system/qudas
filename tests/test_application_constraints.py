"""Checkpoint 3: Application I/O 業務制約の意味・5ケース検証 & Knapsack Adapter。"""

from __future__ import annotations

import pytest

from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import catalog
from qudas.application import (
    ApplicationValidationError,
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    get_application_adapter,
)
from qudas.core.contract import IOLayer
from qudas.pipeline import QdPipelineModel
from qudas.result import QdExperimentResult


def _diamond_network(constraints=None):
    # 無制約最適: gw=0, cache=0, db=1, api=1 => cut = 3+2+1.5+2.5 = 9.0
    # もし gw と db を must_group_together にすると:
    # (gw=0, db=0, api=1, cache=1) => edges (gw,api)=2 + (db,cache)=2.5 = 4.5 (feas!)
    data = {
        "nodes": ["gw", "db", "api", "cache"],
        "edges": [
            {"u": "gw", "v": "db", "weight": 3.0},
            {"u": "gw", "v": "api", "weight": 2.0},
            {"u": "api", "v": "cache", "weight": 1.5},
            {"u": "db", "v": "cache", "weight": 2.5},
        ],
    }
    if constraints is not None:
        data["constraints"] = constraints
    return data


def test_maxcut_case1_unconstrained_optimum_satisfies_constraints():
    app_input = _diamond_network(
        constraints={
            "min_cut_weight": 8.0,
            "min_group_size": 2,
            "must_separate": [["gw", "db"]],
            "must_group_together": [["gw", "cache"]],
            "pinned_groups": {"gw": 0},
        }
    )
    for mode in ("post_hoc", "constrained"):
        adapter = MaxCutNetworkPartitionAdapter(constraint_mode=mode)
        out = adapter.execute(app_input, ClassicalExact())
        assert out["cut_value"] == pytest.approx(9.0)
        assert out["feasibility"] is True
        assert out["constraint_checks"]["problem_structurally_feasible"] is True
        assert out["constraint_checks"]["feasibility_status"] == "feasible"
        assert out["evaluation"]["is_valid_constrained_solution"] is True
        assert out["evaluation"]["constrained_optimal_certified"] is True


def test_maxcut_case2_unconstrained_optimum_violates_post_hoc_not_treated_as_valid():
    # gw-db の辺は重み 3.0 なので無制約最適では必ず分離される。
    # must_group_together=[["gw", "db"]] を課すと、post_hoc では無制約解(cut=9.0)を返し違反と報告する。
    app_input = _diamond_network(
        constraints={"must_group_together": [["gw", "db"]], "min_group_size": 2}
    )
    adapter = MaxCutNetworkPartitionAdapter(constraint_mode="post_hoc")
    out = adapter.execute(app_input, ClassicalExact())
    assert out["cut_value"] == pytest.approx(9.0)
    assert out["feasibility"] is False
    assert out["constraint_checks"]["enforcement_mode"] == "post_hoc_evaluation_only"
    assert out["constraint_checks"]["problem_structurally_feasible"] is True
    assert (
        out["constraint_checks"]["feasibility_status"]
        == "solver_no_feasible_solution_found"
    )
    # 制約違反解を制約付き最適解として扱わない
    assert out["evaluation"]["is_valid_constrained_solution"] is False
    assert out["evaluation"]["constrained_optimal_certified"] is False


def test_maxcut_case3_constrained_mode_finds_feasible_optimum_for_exact_and_dimod():
    # 無制約最適(9.0)は違反するが、制約下で実行可能解(cut=5.5: {gw,db,cache}? No, min_group=2 -> {gw,db} vs {api,cache} cut=4.5,
    # または {gw,db,api} vs {cache} は min_group_size=2 違反。よって最適は {gw,db} vs {api,cache} = 2.0+2.5 = 4.5)
    app_input = _diamond_network(
        constraints={"must_group_together": [["gw", "db"]], "min_group_size": 2}
    )
    adapter = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")
    out_exact = adapter.execute(app_input, ClassicalExact())
    out_dimod = adapter.execute(app_input, DimodExact())

    for out in (out_exact, out_dimod):
        assert out["feasibility"] is True
        assert out["cut_value"] == pytest.approx(4.5)
        assert out["constraint_checks"]["enforcement_mode"] == "in_problem_constraints"
        assert out["constraint_checks"]["feasibility_status"] == "feasible"
        assert out["evaluation"]["is_valid_constrained_solution"] is True
        assert out["evaluation"]["constrained_optimal_certified"] is True
        assert out["assignment"]["gw"] == out["assignment"]["db"]

    # QAOA は発見的手法のため、実行可能解を得ても厳密最適認証は False
    out_qaoa = adapter.execute(app_input, QAOA(p=1, shots=64, seed=7, opt_steps=4))
    assert out_qaoa["evaluation"]["constrained_optimal_certified"] is False
    if out_qaoa["feasibility"]:
        assert out_qaoa["assignment"]["gw"] == out_qaoa["assignment"]["db"]


def test_maxcut_case4_structurally_infeasible_distinguished():
    # (1) 奇数長サイクル in must_separate (3ノードで全ペア分離は不可能)
    odd_cycle_input = {
        "nodes": ["a", "b", "c"],
        "edges": [
            {"u": "a", "v": "b", "weight": 1.0},
            {"u": "b", "v": "c", "weight": 1.0},
        ],
        "constraints": {"must_separate": [["a", "b"], ["b", "c"], ["c", "a"]]},
    }
    # (2) must_group_together で3ノード結合 + min_group_size=2 in 4ノード
    size_conflict_input = _diamond_network(
        constraints={
            "must_group_together": [["gw", "db"], ["db", "api"]],
            "min_group_size": 2,
        }
    )
    # (3) 達成可能カット上限を超える min_cut_weight
    weight_conflict_input = _diamond_network(constraints={"min_cut_weight": 100.0})

    for bad_input in (odd_cycle_input, size_conflict_input, weight_conflict_input):
        for mode in ("post_hoc", "constrained"):
            adapter = MaxCutNetworkPartitionAdapter(constraint_mode=mode)
            out = adapter.execute(bad_input, ClassicalExact())
            assert out["feasibility"] is False
            assert out["constraint_checks"]["problem_structurally_feasible"] is False
            assert (
                out["constraint_checks"]["feasibility_status"]
                == "problem_structurally_infeasible"
            )
            assert out["evaluation"]["is_valid_constrained_solution"] is False
            assert out["evaluation"]["constrained_optimal_certified"] is False


def test_maxcut_case5_solver_failed_to_find_feasible_solution_when_problem_feasible():
    # 問題は実行可能だが、Solver が全ノード同グループという違反解のみを返した場合
    app_input = _diamond_network(
        constraints={"must_separate": [["gw", "db"]], "min_group_size": 2}
    )
    adapter = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")
    problem = adapter.to_problem(app_input)

    # 問題自体は実行可能
    feas_info = adapter.analyze_problem_feasibility(
        list(problem.nodes), list(problem.edges), app_input["constraints"]
    )
    assert feas_info["structurally_feasible"] is True

    # Solver が違反解 {x_i: 0} を返した状況を再現
    infeasible_res = QdExperimentResult(
        solution={"xgw": 0, "xdb": 0, "xapi": 0, "xcache": 0},
        objective_value=0.0,
        problem_objective=0.0,
        feasibility=False,
        algorithm="mock.heuristic",
        backend="mock",
    )
    out = adapter.from_result(infeasible_res, app_input=app_input, problem=problem)
    assert out["feasibility"] is False
    assert out["constraint_checks"]["problem_structurally_feasible"] is True
    assert (
        out["constraint_checks"]["feasibility_status"]
        == "solver_no_feasible_solution_found"
    )
    assert out["evaluation"]["is_valid_constrained_solution"] is False
    assert out["evaluation"]["constrained_optimal_certified"] is False


def test_maxcut_constrained_pipeline_model_preserves_constraint_mode(tmp_path):
    adapter = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")
    app_input = _diamond_network(
        constraints={"must_group_together": [["gw", "db"]], "min_group_size": 2}
    )
    model = adapter.build_pipeline_model(DimodExact())
    path = tmp_path / "maxcut_constrained_3layer.json"
    model.save(path)

    reloaded = QdPipelineModel.load(path)
    out = reloaded.run(app_input)
    assert out["feasibility"] is True
    assert out["cut_value"] == pytest.approx(4.5)
    assert out["constraint_checks"]["enforcement_mode"] == "in_problem_constraints"


def test_knapsack_adapter_second_problem_and_constraints(tmp_path):
    assert any(
        item["adapter_id"] == "knapsack.resource_allocation"
        for item in catalog()["application_adapters"]
    )
    adapter = get_application_adapter("knapsack.resource_allocation")
    assert isinstance(adapter, KnapsackResourceAllocationAdapter)
    assert adapter.input_contract.layer == IOLayer.APPLICATION
    assert adapter.output_contract.layer == IOLayer.APPLICATION
    assert adapter.problem_contract.layer == IOLayer.ALGORITHM
    assert adapter.result_contract.layer == IOLayer.ALGORITHM

    # Case 1: 容量制約のみ -> Exact と Dimod で一致 (A+B: value=25, weight=5)
    base_input = {
        "items": [
            {"name": "A", "value": 10, "weight": 2},
            {"name": "B", "value": 15, "weight": 3},
            {"name": "C", "value": 18, "weight": 4},
        ],
        "capacity": 5,
    }
    out_exact = adapter.execute(base_input, ClassicalExact())
    out_dimod = adapter.execute(base_input, DimodExact())
    for out in (out_exact, out_dimod):
        assert out["feasibility"] is True
        assert out["total_value"] == pytest.approx(25.0)
        assert out["total_weight"] == pytest.approx(5.0)
        assert out["capacity_remaining"] == pytest.approx(0.0)
        assert set(out["selected_items"]) == {"A", "B"}
        assert out["evaluation"]["objective_consistent"] is True
        assert (
            out["constraint_checks"]["enforcement_mode"] == "capacity_only_in_problem"
        )

    # Case 2 vs Case 3: excluded_items=["B"]
    # post_hoc では無制約解(A+B)を返し違反; constrained では C(value=18, weight=4) を選択
    biz_input = {
        **base_input,
        "constraints": {"excluded_items": ["B"], "min_total_value": 16},
    }
    out_post = adapter.execute(biz_input, ClassicalExact(), constraint_mode="post_hoc")
    assert out_post["feasibility"] is False
    assert (
        out_post["constraint_checks"]["enforcement_mode"]
        == "capacity_in_problem_business_post_hoc"
    )
    assert out_post["evaluation"]["constrained_optimal_certified"] is False

    out_cons_exact = adapter.execute(
        biz_input, ClassicalExact(), constraint_mode="constrained"
    )
    out_cons_dimod = adapter.execute(
        biz_input, DimodExact(), constraint_mode="constrained"
    )
    for out in (out_cons_exact, out_cons_dimod):
        assert out["feasibility"] is True
        assert out["selected_items"] == ["C"]
        assert out["total_value"] == pytest.approx(18.0)
        assert out["constraint_checks"]["enforcement_mode"] == "in_problem_constraints"
        assert out["evaluation"]["constrained_optimal_certified"] is True

    # Case 4: 構造的実行不可能 (required_items=["B", "C"] の重み7 > capacity 5)
    infeas_input = {
        **base_input,
        "constraints": {"required_items": ["B", "C"]},
    }
    out_inf = adapter.execute(
        infeas_input, ClassicalExact(), constraint_mode="constrained"
    )
    assert out_inf["feasibility"] is False
    assert out_inf["constraint_checks"]["problem_structurally_feasible"] is False
    assert (
        out_inf["constraint_checks"]["feasibility_status"]
        == "problem_structurally_infeasible"
    )
    assert out_inf["evaluation"]["constrained_optimal_certified"] is False

    # Case 5: 実行可能問題に対して Solver が容量超過解を返した場合
    problem = KnapsackResourceAllocationAdapter(
        constraint_mode="constrained"
    ).to_problem(biz_input)
    bad_res = QdExperimentResult(
        solution={"x0": 1, "x1": 1, "x2": 1},
        objective_value=43.0,
        problem_objective=43.0,
        feasibility=False,
        algorithm="mock.heuristic",
        backend="mock",
    )
    out_solver_fail = KnapsackResourceAllocationAdapter(
        constraint_mode="constrained"
    ).from_result(bad_res, app_input=biz_input, problem=problem)
    assert out_solver_fail["feasibility"] is False
    assert out_solver_fail["constraint_checks"]["problem_structurally_feasible"] is True
    assert (
        out_solver_fail["constraint_checks"]["feasibility_status"]
        == "solver_no_feasible_solution_found"
    )

    # 3階層 Pipeline Model 保存・復元・実行
    model = KnapsackResourceAllocationAdapter(
        constraint_mode="constrained"
    ).build_pipeline_model(ClassicalExact())
    p = tmp_path / "knapsack_3layer.json"
    model.save(p)
    reloaded = QdPipelineModel.load(p)
    out_pipe = reloaded.run(biz_input)
    assert out_pipe["feasibility"] is True
    assert out_pipe["selected_items"] == ["C"]

    # 不正入力拒否
    with pytest.raises(ApplicationValidationError):
        adapter.to_problem({"items": [], "capacity": 5})
