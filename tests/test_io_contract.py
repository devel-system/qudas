"""Checkpoint 1: 3階層統一 I/O Contract（DataContract / StepIOContract）の検証。"""

from __future__ import annotations

import pytest

from qudas.algorithm.registry import get_algorithm
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    make_experiment_result_contract,
    make_problem_input_contract,
)
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem
from qudas.result import QdExperimentResult


def test_problem_input_contract_accepts_compatible_problem():
    contract = make_problem_input_contract(
        ["maxcut"],
        required_attrs=("evaluate", "nodes", "edges"),
        semantics={"bit_order": "little_endian"},
    )
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2)])
    assert contract.validate(p) == []
    contract.assert_valid(p)


def test_problem_input_contract_rejects_none_and_wrong_objects():
    contract = make_problem_input_contract(["maxcut"])

    violations = contract.validate(None)
    assert violations
    with pytest.raises(ContractViolationError) as exc_info:
        contract.assert_valid(None, context="test_step")
    assert "test_step" in str(exc_info.value)
    assert exc_info.value.violations

    with pytest.raises(ContractViolationError):
        contract.assert_valid({"not": "a_problem"})


def test_problem_input_contract_rejects_incompatible_problem_id():
    qaoa_contract = QAOA().io_contract.input_contract
    knapsack = KnapsackProblem(values=[10, 20], weights=[1, 2], capacity=2)
    violations = qaoa_contract.validate(knapsack)
    assert any("knapsack" in v for v in violations)
    with pytest.raises(ContractViolationError):
        qaoa_contract.assert_valid(knapsack)


def test_problem_input_contract_propagates_problem_validate_errors():
    # 空変数リストの不正 Problem
    bad_problem = MaxCutProblem(nodes=[], edges=[])
    contract = ClassicalExact().io_contract.input_contract
    violations = contract.validate(bad_problem)
    assert any("Problem validation error" in v for v in violations)


def test_experiment_result_contract_validation():
    contract = make_experiment_result_contract()
    res = QdExperimentResult(problem_objective=2.0)
    assert contract.validate(res) == []
    with pytest.raises(ContractViolationError):
        contract.assert_valid({"problem_objective": 2.0})


def test_contract_integrates_with_existing_schemas():
    for alg_id in ("classical.exact", "annealing.dimod_exact", "qaoa.qiskit"):
        spec = get_algorithm(alg_id)
        assert isinstance(spec.input_schema, dict)
        assert "x-qudas-contract" in spec.input_schema
        assert spec.input_schema["x-qudas-contract"]["layer"] == IOLayer.ALGORITHM.value
        assert isinstance(spec.output_schema, dict)
        assert "x-qudas-contract" in spec.output_schema
        assert (
            spec.output_schema["x-qudas-contract"]["data_kind"] == "experiment_result"
        )

    model = QAOA(p=1, shots=64, opt_steps=2).to_pipeline_model()
    assert model.input_schema is not None
    assert model.input_schema["x-qudas-contract"]["semantics"]["bit_order"] == "little_endian"
    assert model.output_schema is not None


def test_step_io_contract_to_dict():
    step_contract = StepIOContract(
        input_contract=make_problem_input_contract(["maxcut", "tsp"]),
        output_contract=make_experiment_result_contract(),
    )
    d = step_contract.to_dict()
    assert "input_schema" in d and "output_schema" in d
    assert d["input_schema"]["x-qudas-contract"]["compatible_problem_ids"] == [
        "maxcut",
        "tsp",
    ]
    tsp = TSPProblem([[0, 1], [1, 0]])
    assert step_contract.validate_input(tsp) == []
