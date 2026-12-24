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
    assert (
        model.input_schema["x-qudas-contract"]["semantics"]["bit_order"]
        == "little_endian"
    )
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

    # JSON round-trip 復元
    restored = StepIOContract.from_dict(d)
    assert restored.validate_input(tsp) == []


def test_data_contract_shape_dtype_unit_bit_order_roundtrip():
    import numpy as np

    contract = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="parameter_vector",
        python_types=(np.ndarray, list),
        shape=(3,),
        ndim=1,
        dtype="float",
        role="variational_params",
        unit="rad",
        required=True,
        variable_order=("theta0", "theta1", "theta2"),
        bit_order="little_endian",
        schema_version="1.2.0",
    )
    assert contract.validate(np.array([0.1, 0.2, 0.3], dtype=float)) == []
    assert contract.validate([0.1, 0.2, 0.3]) == []
    # 形状・次元不一致
    assert any("Shape" in v for v in contract.validate([0.1, 0.2]))
    assert any("Dimension" in v for v in contract.validate([[0.1, 0.2, 0.3]]))
    # dtype 不一致
    assert any("Dtype" in v for v in contract.validate(["a", "b", "c"]))

    # JSON 往復
    schema = contract.to_schema_dict()
    restored = DataContract.from_schema_dict(schema)
    assert restored.shape == (3,)
    assert restored.ndim == 1
    assert restored.dtype == "float"
    assert restored.role == "variational_params"
    assert restored.unit == "rad"
    assert restored.variable_order == ("theta0", "theta1", "theta2")
    assert restored.bit_order == "little_endian"
    assert restored.schema_version == "1.2.0"
    assert restored.validate([0.1, 0.2, 0.3]) == []


def test_data_contract_compatibility_checks_and_artifact_validation():
    from qudas.core.contract import check_contract_compatibility, make_artifact_contract
    from qudas.pipeline.artifacts import ClassicalArtifact, QuantumArtifact

    c_rad = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_vec",
        python_types=(list,),
        shape=(2,),
        unit="rad",
        bit_order="little_endian",
    )
    c_deg = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_vec",
        python_types=(list,),
        shape=(2,),
        unit="deg",
        bit_order="little_endian",
    )
    c_big = DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="angle_vec",
        python_types=(list,),
        shape=(2,),
        unit="rad",
        bit_order="big_endian",
    )
    assert c_rad.is_compatible_with(c_rad)
    assert not check_contract_compatibility(c_rad, c_deg).compatible
    assert not check_contract_compatibility(c_rad, c_big).compatible

    art_contract = make_artifact_contract(
        "measurement_counts",
        artifact_type=QuantumArtifact,
        python_types=(dict,),
        bit_order="little_endian",
    )
    q_art = QuantumArtifact(
        data={"counts": {"01": 10}},
        metadata={"bit_order": "little_endian"},
        contract=art_contract,
    )
    assert q_art.validate() == []
    assert art_contract.validate(q_art) == []

    wrong_art = ClassicalArtifact(
        data={"counts": {"01": 10}},
        metadata={"bit_order": "big_endian"},
    )
    errs = art_contract.validate(wrong_art)
    assert any("QuantumArtifact" in e for e in errs)
    assert any("Bit order" in e for e in errs)
