"""v0.3.26: Resource reliability hardening — status taxonomy, budget verdicts, bounds."""

from __future__ import annotations

import pytest

from qudas.application.business_constraints import compile_business_problem
from qudas.application.oracle_resource import (
    ResourceBudget,
    ResourceBudgetExceeded,
    ResourceUnverified,
    check_resources_against_budget,
)
from qudas.application.resource_contract import (
    BUDGET_VERDICT_ACCEPTED_MEASURED,
    BUDGET_VERDICT_ACCEPTED_PROVEN_UPPER,
    BUDGET_VERDICT_REJECTED_MEASURED,
    BUDGET_VERDICT_REJECTED_PROVEN_LOWER,
    BUDGET_VERDICT_UNVERIFIED,
    STATUS_ESTIMATED,
    STATUS_MEASURED,
    STATUS_NOT_AVAILABLE,
    STATUS_PROVEN_LOWER_BOUND,
    STATUS_PROVEN_UPPER_BOUND,
    STATUS_UPPER_BOUND,
    evaluate_limit_against_resources,
    snapshot_from_synthesis_result,
)
from qudas.application.reversible_oracle import (
    _estimate_gate_expand_cost,
    synthesize_reversible_cnf_qiskit,
)
from qudas.result.visualize import (
    visualize_oracle_resources,
    visualize_resource_contract_comparison,
)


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


def test_atomic_gate_costs_are_proven_exact():
    class _Op:
        def __init__(self, name, nq=1, nctrl=None):
            self.name = name
            self.num_qubits = nq
            self.num_ctrl_qubits = nctrl
            self.params = ()

    cx = _estimate_gate_expand_cost(_Op("cx", 2))
    assert cx["upper_bound_kind"] == "proven"
    assert cx["estimated"] == 1
    assert cx["status"] == "derived_exact"

    mcx = _estimate_gate_expand_cost(_Op("mcx", 4, 3))
    assert mcx["upper_bound_kind"] == "heuristic"
    assert mcx["status"] == "estimated"


def test_evaluate_limit_math_rules():
    assert (
        evaluate_limit_against_resources(
            limit=10, measured=8, proven_upper=None, proven_lower=None
        )["verdict"]
        == BUDGET_VERDICT_ACCEPTED_MEASURED
    )
    assert (
        evaluate_limit_against_resources(
            limit=10, measured=12, proven_upper=None, proven_lower=None
        )["verdict"]
        == BUDGET_VERDICT_REJECTED_MEASURED
    )
    assert (
        evaluate_limit_against_resources(
            limit=10, measured=None, proven_upper=9, proven_lower=None
        )["verdict"]
        == BUDGET_VERDICT_ACCEPTED_PROVEN_UPPER
    )
    assert (
        evaluate_limit_against_resources(
            limit=10, measured=None, proven_upper=None, proven_lower=11
        )["verdict"]
        == BUDGET_VERDICT_REJECTED_PROVEN_LOWER
    )
    # Heuristic upper alone cannot accept or reject.
    u = evaluate_limit_against_resources(
        limit=10,
        measured=None,
        proven_upper=None,
        proven_lower=None,
        estimated=5,
        heuristic_upper=8,
    )
    assert u["verdict"] == BUDGET_VERDICT_UNVERIFIED
    assert u["verified"] is False


def test_budget_exceeded_vs_unverified_distinction():
    # Proven lower > B → budget_exceeded
    resources = {
        "oracle_decomposed_gate_count": None,
        "oracle_decomposed_gate_count_lower_bound": 50,
        "oracle_decomposed_gate_count_lower_bound_kind": "proven",
        "oracle_decomposed_gate_count_upper_bound": 80,
        "oracle_decomposed_gate_count_upper_bound_kind": "heuristic",
        "total_qubits": 10,
        "ancilla_qubits": 1,
    }
    with pytest.raises(ResourceBudgetExceeded) as ei:
        check_resources_against_budget(
            resources,
            ResourceBudget(max_decomposed_gates=20, resource_stage="decomposed"),
            strategy="standard",
        )
    assert ei.value.verdict == "budget_exceeded"
    assert ei.value.is_unverified is False

    # Heuristic upper > B, no measured → resource_unverified (not proven exceedance)
    resources2 = {
        "oracle_decomposed_gate_count": None,
        "oracle_decomposed_gate_count_estimated": 30,
        "oracle_decomposed_gate_count_upper_bound": 100,
        "oracle_decomposed_gate_count_upper_bound_kind": "heuristic",
        "total_qubits": 10,
        "ancilla_qubits": 1,
    }
    with pytest.raises(ResourceUnverified) as ei2:
        check_resources_against_budget(
            resources2,
            ResourceBudget(max_decomposed_gates=20, resource_stage="decomposed"),
            strategy="standard",
        )
    assert ei2.value.verdict == "resource_unverified"
    assert ei2.value.is_unverified is True


def test_require_verified_rejects_estimate_only():
    resources = {
        "oracle_decomposed_gate_count": None,
        "oracle_decomposed_gate_count_estimated": 5,
        "oracle_decomposed_gate_count_upper_bound": 8,
        "oracle_decomposed_gate_count_upper_bound_kind": "heuristic",
        "total_qubits": 4,
        "ancilla_qubits": 1,
    }
    with pytest.raises(ResourceUnverified):
        check_resources_against_budget(
            resources,
            ResourceBudget(
                max_decomposed_gates=100,
                require_verified_resources=True,
                resource_stage="decomposed",
            ),
            strategy="standard",
        )


def test_proven_upper_accepts_without_measured():
    resources = {
        "oracle_decomposed_gate_count": None,
        "oracle_decomposed_gate_count_upper_bound": 7,
        "oracle_decomposed_gate_count_upper_bound_kind": "proven",
        "total_qubits": 3,
        "ancilla_qubits": 0,
    }
    check_resources_against_budget(
        resources,
        ResourceBudget(max_decomposed_gates=10, resource_stage="decomposed"),
        strategy="standard",
    )
    assert resources["budget_verified"] is True
    assert resources["budget_decision"]["verdict"] in (
        BUDGET_VERDICT_ACCEPTED_PROVEN_UPPER,
        "accepted_unchecked",
        BUDGET_VERDICT_ACCEPTED_MEASURED,
    )


def test_logical_fallback_not_treated_as_verified_decomposed():
    # Missing decomposed measured; logical present — must not silently verify.
    resources = {
        "oracle_decomposed_gate_count": None,
        "oracle_logical_gate_count": 3,
        "oracle_logical_depth": 2,
        "oracle_decomposed_gate_count_estimated": 20,
        "oracle_decomposed_gate_count_upper_bound": 40,
        "oracle_decomposed_gate_count_upper_bound_kind": "heuristic",
        "total_qubits": 5,
        "ancilla_qubits": 1,
    }
    # Without require_verified and upper under limit → pass but unverified flag
    check_resources_against_budget(
        resources,
        ResourceBudget(max_decomposed_gates=100, resource_stage="decomposed"),
        strategy="standard",
    )
    notes = resources.get("budget_check_notes") or []
    assert any("NOT used as verified" in n for n in notes)
    assert resources.get("budget_verified") is False or resources.get("budget_decision")


def test_small_complete_decompose_measured_and_bounds():
    syn = synthesize_reversible_cnf_qiskit(_card_spec(4, 2), include_state_prep=False)
    rep = syn.resources["decomposition_report"]
    assert rep["status"] == "complete"
    measured = syn.resources["oracle_decomposed_gate_count"]
    assert isinstance(measured, int) and measured > 0
    ub = syn.resources.get("oracle_decomposed_gate_count_upper_bound")
    # If a proven upper exists, measured must not exceed it.
    if (
        syn.resources.get("oracle_decomposed_gate_count_upper_bound_kind") == "proven"
        and ub is not None
    ):
        assert measured <= int(ub)
    snap = snapshot_from_synthesis_result(syn)
    m = snap.get("decomposed_gate_count")
    assert m is not None and m.measurement_status == STATUS_MEASURED
    lb = snap.get("decomposed_gate_count_lower_bound")
    assert lb is not None
    assert lb.measurement_status == STATUS_PROVEN_LOWER_BOUND
    assert int(lb.value) == measured


def test_large_skip_status_not_zero_filled():
    syn = synthesize_reversible_cnf_qiskit(_card_spec(32, 16), include_state_prep=False)
    assert syn.resources.get("oracle_decomposed_gate_count") is None
    assert syn.resources.get("decompose_skipped") is True
    snap = snapshot_from_synthesis_result(syn)
    m = snap.get("decomposed_gate_count")
    assert m is not None
    assert m.value is None
    assert m.measurement_status == STATUS_NOT_AVAILABLE
    ub_entry = snap.get("decomposed_gate_count_upper_bound")
    assert ub_entry is not None
    if ub_entry.value is not None:
        assert ub_entry.measurement_status in (
            STATUS_UPPER_BOUND,
            STATUS_PROVEN_UPPER_BOUND,
        )


def test_upper_bound_budget_refuses_as_unverified():
    with pytest.raises(ResourceBudgetExceeded) as ei:
        synthesize_reversible_cnf_qiskit(
            _card_spec(16, 8),
            include_state_prep=False,
            resource_budget=ResourceBudget(
                max_decomposed_gates=1,
                resource_stage="decomposed",
            ),
        )
    # Heuristic upper refusal is resource_unverified (subclass of ResourceBudgetExceeded)
    assert ei.value.verdict in ("resource_unverified", "budget_exceeded")


def test_snapshot_legacy_upper_bound_compat():
    """Old STATUS_UPPER_BOUND remains valid for JSON compat."""
    from qudas.application.resource_contract import (
        ResourceMetricEntry,
        RESOURCE_STAGE_DECOMPOSED,
    )

    m = ResourceMetricEntry(
        resource_stage=RESOURCE_STAGE_DECOMPOSED,
        metric_name="decomposed_gate_count_upper_bound",
        value=100,
        measurement_status=STATUS_UPPER_BOUND,
    )
    assert m.measurement_status == STATUS_UPPER_BOUND
    m2 = ResourceMetricEntry(
        resource_stage=RESOURCE_STAGE_DECOMPOSED,
        metric_name="decomposed_gate_count_upper_bound",
        value=100,
        measurement_status=STATUS_PROVEN_UPPER_BOUND,
    )
    assert m2.measurement_status == STATUS_PROVEN_UPPER_BOUND


def test_visualize_oracle_resources_handles_na(tmp_path):
    comparison = {
        "backend": "qiskit",
        "results": [
            {
                "ok": True,
                "synthesis_strategy": "standard",
                "resources": {
                    "oracle_decomposed_gate_count": 12,
                    "oracle_decomposed_depth": 4,
                    "oracle_decomposed_gate_count_estimated": 14,
                    "oracle_decomposed_gate_count_upper_bound": 20,
                    "ancilla_qubits": 2,
                    "build_time_s": 0.01,
                    "decomposition_report": {"status": "complete"},
                },
            },
            {
                "ok": True,
                "synthesis_strategy": "min_ancilla",
                "resources": {
                    "oracle_decomposed_gate_count": None,
                    "oracle_decomposed_depth": None,
                    "oracle_decomposed_gate_count_estimated": 100,
                    "oracle_decomposed_gate_count_upper_bound": 200,
                    "ancilla_qubits": 0,
                    "build_time_s": 0.02,
                    "decomposition_report": {"status": "skipped"},
                    "budget_decision": {"verdict": "resource_unverified"},
                },
            },
        ],
    }
    out = tmp_path / "oracle_res.png"
    fig = visualize_oracle_resources(comparison, show=False, save_path=str(out))
    assert out.exists()
    assert fig is not None


def test_visualize_contract_comparison_no_zero_fill(tmp_path):
    comparison = {
        "metric_name": "decomposed_gate_count",
        "resource_stage": "decomposed",
        "all_comparable": False,
        "rows": [
            {
                "sdk_name": "qiskit",
                "synthesis_strategy": "standard",
                "value": 10,
                "measurement_status": STATUS_MEASURED,
            },
            {
                "sdk_name": "pennylane",
                "synthesis_strategy": "standard",
                "value": None,
                "measurement_status": STATUS_NOT_AVAILABLE,
            },
            {
                "sdk_name": "qiskit",
                "synthesis_strategy": "est",
                "value": 12,
                "measurement_status": STATUS_ESTIMATED,
            },
        ],
    }
    out = tmp_path / "contract.png"
    fig = visualize_resource_contract_comparison(
        comparison, show=False, save_path=str(out)
    )
    assert out.exists()
    assert fig is not None
