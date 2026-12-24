"""v0.3.25: Bounded Compilation / Resource Reliability."""

from __future__ import annotations

import pytest

from qudas.application.business_constraints import compile_business_problem
from qudas.application.oracle_resource import ResourceBudget, ResourceBudgetExceeded
from qudas.application.resource_contract import (
    STATUS_UPPER_BOUND,
    ResourceMetricEntry,
    RESOURCE_STAGE_DECOMPOSED,
    snapshot_from_synthesis_result,
)
from qudas.application.reversible_oracle import synthesize_reversible_cnf_qiskit
from qudas.problem.grover import GroverSearchProblem


def _card_spec(n: int, k: int):
    return compile_business_problem(
        items=[f"x{i}" for i in range(n)],
        constraints=[
            {
                "kind": "at_most_k",
                "variables": [f"x{i}" for i in range(n)],
                "k": k,
            }
        ],
        cardinality_synthesis="reversible_counter",
    )


def test_bounded_decompose_complete_small():
    syn = synthesize_reversible_cnf_qiskit(_card_spec(4, 2), include_state_prep=False)
    rep = syn.resources["decomposition_report"]
    assert rep["status"] == "complete"
    assert syn.resources["oracle_decomposed_gate_count"] is not None
    assert syn.resources["oracle_decomposed_gate_count_estimated"] is not None


def test_large_circuit_skips_or_estimates_without_zero_fill():
    syn = synthesize_reversible_cnf_qiskit(_card_spec(32, 16), include_state_prep=False)
    # logical gates for n=32 exceed default 400 → skip
    assert syn.resources.get("oracle_decomposed_gate_count") is None
    assert syn.resources.get("decompose_skipped") is True
    # 未計測を 0 埋めしない
    assert syn.resources.get("oracle_decomposed_gate_count") is None
    est = syn.resources.get("oracle_decomposed_gate_count_estimated")
    ub = syn.resources.get("oracle_decomposed_gate_count_upper_bound")
    assert est is None or isinstance(est, int)
    assert ub is None or isinstance(ub, int)
    snap = snapshot_from_synthesis_result(syn)
    measured = snap.get("decomposed_gate_count", resource_stage="decomposed")
    assert measured is not None
    assert measured.value is None
    assert measured.measurement_status == "not_available"
    # measured metric stays not_available when skipped
    m = snap.get("decomposed_gate_count")
    assert m is not None
    assert m.value is None
    assert m.measurement_status == "not_available"


def test_upper_bound_budget_rejects_before_success():
    with pytest.raises(ResourceBudgetExceeded):
        synthesize_reversible_cnf_qiskit(
            _card_spec(16, 8),
            include_state_prep=False,
            resource_budget=ResourceBudget(
                max_decomposed_gates=1,
                resource_stage="decomposed",
            ),
        )


def test_require_verified_resources_rejects_unknown():
    with pytest.raises(ResourceBudgetExceeded):
        synthesize_reversible_cnf_qiskit(
            _card_spec(32, 16),
            include_state_prep=False,
            resource_budget=ResourceBudget(
                max_decomposed_gates=10_000_000,
                resource_stage="decomposed",
                require_verified_resources=True,
            ),
        )


def test_reject_unknown_resources():
    with pytest.raises(ResourceBudgetExceeded):
        synthesize_reversible_cnf_qiskit(
            _card_spec(32, 16),
            include_state_prep=False,
            resource_budget=ResourceBudget(
                max_decomposed_gates=10_000_000,
                resource_stage="decomposed",
                reject_unknown_resources=True,
            ),
        )


def test_grover_handles_skipped_decompose_none():
    # Grover 探索空間上限は 12。分解スキップは budget で強制する。
    spec = _card_spec(8, 4)
    problem = GroverSearchProblem(
        8,
        marked_states=None,
        oracle_synthesis="reversible_cnf",
        boolean_oracle_spec=spec,
        synthesis_strategy="standard",
        resource_budget={
            "resource_stage": "logical",
            "decompose_max_logical_gates": 1,
        },
    )
    # Should not raise TypeError on int(None) when decomposed metrics are missing
    out = problem.build_state_preparation_circuit()
    assert out is not None


def test_resource_budget_roundtrip_new_fields():
    b = ResourceBudget(
        require_verified_resources=True,
        reject_unknown_resources=True,
        decompose_max_logical_gates=100,
        allow_partial_decompose=False,
    )
    b2 = ResourceBudget.from_dict(b.to_dict())
    assert b2.require_verified_resources is True
    assert b2.decompose_max_logical_gates == 100
    # old dict without new keys
    b3 = ResourceBudget.from_dict({"max_qubits": 10})
    assert b3.require_verified_resources is False


def test_upper_bound_metric_status():
    m = ResourceMetricEntry(
        resource_stage=RESOURCE_STAGE_DECOMPOSED,
        metric_name="decomposed_gate_count_upper_bound",
        value=100,
        measurement_status=STATUS_UPPER_BOUND,
    )
    assert m.measurement_status == STATUS_UPPER_BOUND
    with pytest.raises(Exception):
        ResourceMetricEntry(
            resource_stage=RESOURCE_STAGE_DECOMPOSED,
            metric_name="x",
            value=None,
            measurement_status=STATUS_UPPER_BOUND,
        )


def test_partial_decompose_with_tiny_budget():
    syn = synthesize_reversible_cnf_qiskit(
        _card_spec(6, 3),
        include_state_prep=False,
        resource_budget=ResourceBudget(
            max_decomposed_gates=50,
            allow_partial_decompose=True,
            resource_stage="logical",  # avoid reject on decomposed
        ),
    )
    rep = syn.resources.get("decomposition_report") or {}
    # either partial or skipped due to upper bound — measured count stays None if not complete
    if rep.get("status") == "complete":
        assert syn.resources["oracle_decomposed_gate_count"] is not None
    else:
        assert syn.resources.get("oracle_decomposed_gate_count") is None
        assert rep.get("status") in ("partial", "skipped")
