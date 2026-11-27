"""Checkpoint 2: Application I/O 層 (ApplicationAdapter / MaxCut) の検証。"""

from __future__ import annotations

import pytest

from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import catalog
from qudas.application import (
    APPLICATION_ADAPTER_REGISTRY,
    ApplicationAdapter,
    ApplicationValidationError,
    MaxCutNetworkPartitionAdapter,
    get_application_adapter,
    list_application_adapters,
    register_application_adapter,
)
from qudas.core.contract import ContractViolationError, IOLayer
from qudas.pipeline import QdPipelineModel
from qudas.problem import KnapsackProblem
from qudas.result import QdExperimentResult


def _sample_network_input(*, constraints=None):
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


def test_maxcut_adapter_schemas_and_contracts():
    adapter = MaxCutNetworkPartitionAdapter()
    assert adapter.input_contract.layer == IOLayer.APPLICATION
    assert adapter.output_contract.layer == IOLayer.APPLICATION
    assert adapter.problem_contract.layer == IOLayer.ALGORITHM
    assert adapter.result_contract.layer == IOLayer.ALGORITHM

    assert "nodes" in adapter.input_schema["required"]
    assert "edges" in adapter.input_schema["required"]
    assert {"groups", "cut_value", "feasibility", "evaluation"} <= set(
        adapter.output_schema["required"]
    )
    assert any(
        item["adapter_id"] == "maxcut.network_partition"
        for item in catalog()["application_adapters"]
    )


def test_maxcut_adapter_input_validation_errors():
    adapter = MaxCutNetworkPartitionAdapter()

    bad_inputs = [
        "not_a_dict",
        {"nodes": [], "edges": []},
        {"nodes": ["a", "a"], "edges": []},
        {"nodes": ["a", "b"], "edges": [{"u": "a", "v": "z", "weight": 1.0}]},
        {"nodes": ["a", "b"], "edges": [{"u": "a", "v": "a", "weight": 1.0}]},
        {"nodes": ["a", "b"], "edges": [{"u": "a", "v": "b", "weight": float("nan")}]},
        {
            "nodes": ["a", "b"],
            "edges": [{"u": "a", "v": "b"}],
            "constraints": {"min_group_size": 2},
        },
        {
            "nodes": ["a", "b"],
            "edges": [{"u": "a", "v": "b"}],
            "constraints": {
                "must_separate": [["a", "b"]],
                "must_group_together": [["a", "b"]],
            },
        },
        {
            "nodes": ["a", "b"],
            "edges": [{"u": "a", "v": "b"}],
            "constraints": {
                "must_separate": [["a", "b"]],
                "pinned_groups": {"a": 0, "b": 0},
            },
        },
    ]

    for bad in bad_inputs:
        with pytest.raises(ApplicationValidationError):
            adapter.to_problem(bad)


def test_maxcut_adapter_switches_classical_dimod_and_qaoa_with_same_input():
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = _sample_network_input(
        constraints={"min_cut_weight": 5.0, "min_group_size": 1}
    )

    algorithms = [
        ClassicalExact(),
        DimodExact(),
        QAOA(p=1, shots=128, seed=42, opt_steps=6),
    ]
    outputs = []
    for alg in algorithms:
        out = adapter.execute(app_input, alg)
        assert adapter.validate_output(out, app_input=app_input) == []
        assert set(out["groups"]["group_a"]) | set(out["groups"]["group_b"]) == set(
            app_input["nodes"]
        )
        assert not (
            set(out["groups"]["group_a"]) & set(out["groups"]["group_b"])
        )
        # Application 側に SDK 固有のビット列や x0/q0 キーを要求しない
        assert set(out["assignment"].keys()) == set(app_input["nodes"])
        assert out["evaluation"]["objective_consistent"] is True
        assert out["evaluation"]["timing"]["total_s"] is not None
        assert out["evaluation"]["resources"] is not None
        # 独立にカット辺の重み合計を検算
        recomputed = sum(e["weight"] for e in out["cut_edges"])
        assert out["cut_value"] == pytest.approx(recomputed)
        outputs.append(out)

    # Classical Exact と Dimod Exact は厳密最適解 (cut=9.0) に一致
    assert outputs[0]["cut_value"] == pytest.approx(9.0)
    assert outputs[1]["cut_value"] == pytest.approx(9.0)
    assert outputs[0]["feasibility"] is True
    assert outputs[1]["feasibility"] is True
    # QAOA も同一 Output Schema に正規化され有効解を返す
    assert outputs[2]["cut_value"] >= 0.0
    assert set(outputs[0].keys()) == set(outputs[2].keys())


def test_maxcut_adapter_business_constraint_violation_and_error_handling():
    adapter = MaxCutNetworkPartitionAdapter()
    # 完全2部で最大カット=9.0 だが、min_cut_weight=100.0 で業務制約未充足となるケース
    app_input = _sample_network_input(constraints={"min_cut_weight": 100.0})
    out = adapter.execute(app_input, ClassicalExact())
    assert out["cut_value"] == pytest.approx(9.0)
    assert out["feasibility"] is False
    assert out["constraint_checks"]["feasible"] is False
    assert any("min_cut_weight" in v for v in out["constraint_checks"]["violations"])

    # Algorithm 失敗 Result に対するエラー処理
    failed = QdExperimentResult(
        status="error",
        message="backend timeout",
        algorithm="mock",
    )
    with pytest.raises(ApplicationValidationError, match="backend timeout"):
        adapter.from_result(failed, app_input=app_input)

    # 不正 Output 検出（ノード重複や目的値不整合）
    bad_out = dict(out)
    bad_out["groups"] = {"group_a": ["gw", "db"], "group_b": ["db", "api", "cache"]}
    with pytest.raises(ApplicationValidationError):
        adapter.assert_valid_output(bad_out, app_input=app_input)


def test_custom_application_adapter_registration_and_extension():
    @register_application_adapter("custom.knapsack.budget_test")
    class _BudgetAdapter(ApplicationAdapter):
        problem_id = "knapsack"
        schema_version = "1.0.0"

        @property
        def input_schema(self):
            return {
                "type": "object",
                "required": ["items", "budget"],
                "properties": {
                    "items": {"type": "array", "minItems": 1},
                    "budget": {"type": "integer", "minimum": 1},
                },
            }

        @property
        def output_schema(self):
            return {
                "type": "object",
                "required": ["selected_items", "total_value", "feasible"],
                "properties": {
                    "selected_items": {"type": "array"},
                    "total_value": {"type": "number"},
                    "feasible": {"type": "boolean"},
                },
            }

        def _build_problem(self, app_input):
            values = [int(i["value"]) for i in app_input["items"]]
            weights = [int(i["cost"]) for i in app_input["items"]]
            return KnapsackProblem(
                values=values, weights=weights, capacity=int(app_input["budget"])
            )

        def _build_output(self, result, problem, *, app_input=None):
            reeval = problem.reevaluate(result.solution)
            selected = reeval["solution"].get("selected_items", [])
            names = [app_input["items"][idx]["name"] for idx in selected]
            return {
                "selected_items": names,
                "total_value": float(reeval["objective"]),
                "feasible": bool(reeval["feasible"]),
            }

    try:
        # 重複登録は overwrite=True 無しでは拒否される
        with pytest.raises(ValueError, match="already registered"):

            @register_application_adapter("custom.knapsack.budget_test")
            class _DupAdapter(_BudgetAdapter):
                pass

        adapter = get_application_adapter("custom.knapsack.budget_test")
        out = adapter.execute(
            {
                "items": [
                    {"name": "A", "value": 10, "cost": 2},
                    {"name": "B", "value": 15, "cost": 3},
                    {"name": "C", "value": 20, "cost": 4},
                ],
                "budget": 5,
            },
            ClassicalExact(),
        )
        assert out["total_value"] == pytest.approx(25.0)
        assert set(out["selected_items"]) == {"A", "B"}
        assert out["feasible"] is True
        assert any(
            a["adapter_id"] == "custom.knapsack.budget_test"
            for a in list_application_adapters()
        )
    finally:
        APPLICATION_ADAPTER_REGISTRY.pop("custom.knapsack.budget_test", None)


def test_maxcut_adapter_pipeline_model_save_reload_and_execute(tmp_path):
    adapter = get_application_adapter("maxcut.network_partition")
    app_input = _sample_network_input()

    model = adapter.build_pipeline_model(DimodExact())
    assert model.validate() == []
    assert model.validate_contracts().valid

    path = tmp_path / "maxcut_3layer.json"
    model.save(path)

    reloaded = QdPipelineModel.load(path)
    assert reloaded.validate() == []
    assert reloaded.validate_contracts().valid
    assert reloaded.metadata["three_layer_io"] is True

    app_output = reloaded.run(app_input)
    assert adapter.validate_output(app_output, app_input=app_input) == []
    assert app_output["cut_value"] == pytest.approx(9.0)
    assert app_output["feasibility"] is True

    # 不正入力を 3階層 Pipeline に渡すと ContractViolationError で拒否される
    with pytest.raises(ContractViolationError):
        reloaded.run({"nodes": [], "edges": []})
