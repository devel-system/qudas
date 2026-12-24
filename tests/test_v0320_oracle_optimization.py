"""v0.3.20 Resource-Aware Reversible Oracle — 合成方式・予算・意味保存。"""

from __future__ import annotations

import pytest

from qudas.application.boolean_oracle_spec import BooleanOracleSpec
from qudas.application.boolean_oracles import (
    get_enumeration_blocked_attempts,
    get_enumeration_call_count,
    reset_enumeration_counters,
)
from qudas.application.oracle_resource import (
    ResourceBudget,
    ResourceBudgetExceeded,
    compare_synthesis_strategies,
    select_synthesis_strategy,
)
from qudas.application.reversible_oracle import (
    synthesize_reversible_cnf,
    verify_bit_oracle_on_basis_qiskit,
    verify_strategies_unitary_equivalent_qiskit,
)
from qudas.applications import BooleanFeasibilitySearch
from qudas.problem.grover import GroverSearchProblem


def _nontrivial_spec() -> BooleanOracleSpec:
    # (x0∨x1) ∧ (¬x0∨x2) ∧ (x1∨¬x2∨x3) ∧ (¬x1∨¬x3)
    return BooleanOracleSpec.from_cnf(
        num_variables=4,
        clauses=[[1, 2], [-1, 3], [2, -3, 4], [-2, -4]],
    )


@pytest.fixture(autouse=True)
def _reset_enum_counters():
    reset_enumeration_counters()
    yield


def test_standard_synthesis_still_works_without_enumeration():
    spec = _nontrivial_spec()
    before = get_enumeration_call_count()
    syn = synthesize_reversible_cnf(
        spec, backend="qiskit", include_state_prep=False, synthesis_strategy="standard"
    )
    assert syn.resources["classical_enumerations_during_synthesis"] == 0
    assert get_enumeration_call_count() == before
    assert get_enumeration_blocked_attempts() == 0
    assert syn.num_ancilla == 4
    assert syn.total_qubits == 9


def test_strategies_semantic_and_resource_tradeoff():
    spec = _nontrivial_spec()
    cmp = compare_synthesis_strategies(
        spec, backend="qiskit", verify_semantics=True, include_state_prep=False
    )
    assert not cmp["failures"]
    by = {r["synthesis_strategy"]: r for r in cmp["results"]}
    assert by["standard"]["semantic_verification"]["ok"]
    assert by["min_ancilla"]["semantic_verification"]["ok"]
    assert by["min_depth"]["semantic_verification"]["ok"]
    assert by["sdk_hls"]["semantic_verification"]["ok"]

    std = by["standard"]["resources"]
    mina = by["min_ancilla"]["resources"]
    mind = by["min_depth"]["resources"]

    # ancilla トレードオフ: min_ancilla は作業 ancilla 0
    assert mina["ancilla_qubits"] < std["ancilla_qubits"]
    assert mina["total_qubits"] < std["total_qubits"]

    # depth トレードオフ: min_depth は分解後 depth が standard 以下（悪化なら記録）
    # 本ケースでは改善を期待。悪化した場合は明示 fail ではなく測定を残す。
    assert mind["oracle_decomposed_depth"] is not None
    assert std["oracle_decomposed_depth"] is not None
    assert mind["oracle_decomposed_depth"] <= std["oracle_decomposed_depth"]

    eq = verify_strategies_unitary_equivalent_qiskit(spec)
    assert eq["ok"] is True


def test_resource_budget_rejects_standard_accepts_min_ancilla():
    spec = _nontrivial_spec()
    budget = ResourceBudget(max_ancilla=0, max_qubits=6)
    with pytest.raises(ResourceBudgetExceeded):
        synthesize_reversible_cnf(
            spec,
            backend="qiskit",
            include_state_prep=False,
            synthesis_strategy="standard",
            resource_budget=budget,
        )
    syn = synthesize_reversible_cnf(
        spec,
        backend="qiskit",
        include_state_prep=False,
        synthesis_strategy="min_ancilla",
        resource_budget=budget,
    )
    assert syn.num_ancilla == 0
    chosen = select_synthesis_strategy(spec, backend="qiskit", resource_budget=budget)
    assert chosen in ("min_ancilla", "sdk_hls")


def test_pennylane_min_ancilla_and_standard():
    qml = pytest.importorskip("pennylane")
    _ = qml
    spec = BooleanOracleSpec.from_cnf(num_variables=3, clauses=[[1, 2], [-1, 3]])
    std = synthesize_reversible_cnf(
        spec,
        backend="pennylane",
        include_state_prep=False,
        synthesis_strategy="standard",
    )
    mina = synthesize_reversible_cnf(
        spec,
        backend="pennylane",
        include_state_prep=False,
        synthesis_strategy="min_ancilla",
    )
    assert std.num_ancilla == 2
    assert mina.num_ancilla == 0
    assert mina.total_qubits == 4
    assert std.resources["classical_enumerations_during_synthesis"] == 0
    assert mina.resources["classical_enumerations_during_synthesis"] == 0


def test_grover_bbht_with_min_ancilla_strategy():
    pytest.importorskip("qiskit")
    spec = BooleanOracleSpec.from_cnf(
        num_variables=3,
        clauses=[[1, 2], [-1, 3], [2, -3]],
        variable_names=["a", "b", "c"],
    )
    problem = GroverSearchProblem(
        num_state_qubits=3,
        marked_states=[],
        variable_names=["a", "b", "c"],
        oracle_synthesis="reversible_cnf",
        boolean_oracle_spec=spec,
        synthesis_strategy="min_ancilla",
    )
    assert problem.num_ancilla == 0
    assert problem.num_qubits == 4
    from qudas.algorithms import AmplitudeAmplification

    out = AmplitudeAmplification(
        solution_count="unknown",
        max_oracle_queries=64,
        backend="qiskit",
        execution_mode="exact",
        seed=7,
        oracle_synthesis="reversible_cnf",
        synthesis_strategy="min_ancilla",
    ).run(problem)
    assert out.status == "ok"
    sol = out.solution if isinstance(out.solution, dict) else {}
    outcome = sol.get("outcome") or out.raw.get("outcome")
    assert outcome in ("solution_found", "not_found_within_budget")
    assert out.raw.get("cost_info", {}).get("synthesis_strategy") == "min_ancilla"
    assert int(out.raw.get("cost_info", {}).get("ancilla_qubits", -1)) == 0


def test_boolean_feasibility_search_passes_strategy():
    pytest.importorskip("qiskit")
    app = BooleanFeasibilitySearch(
        num_variables=3,
        clauses=[[1, 2], [-1, 3]],
        oracle_synthesis="reversible_cnf",
        synthesis_strategy="min_ancilla",
        resource_budget={"max_ancilla": 0},
    )
    problem = app.to_problem()
    assert problem.synthesis_strategy == "min_ancilla"
    assert problem.num_ancilla == 0


def test_budget_exceeded_outcome_from_runner():
    pytest.importorskip("qiskit")
    spec = _nontrivial_spec()
    problem = GroverSearchProblem(
        num_state_qubits=4,
        marked_states=[],
        oracle_synthesis="reversible_cnf",
        boolean_oracle_spec=spec,
        synthesis_strategy="standard",
        resource_budget={"max_ancilla": 0},
        marked_count=1,
    )
    from qudas.algorithms import AmplitudeAmplification

    out = AmplitudeAmplification(
        backend="qiskit",
        execution_mode="exact",
        iterations=0,
        oracle_synthesis="reversible_cnf",
        synthesis_strategy="standard",
        resource_budget={"max_ancilla": 0},
    ).run(problem)
    assert out.status == "error"
    assert out.raw.get("outcome") == "resource_budget_exceeded"


def test_independent_verification_all_strategies_small():
    pytest.importorskip("qiskit")
    spec = BooleanOracleSpec.from_cnf(
        num_variables=3, clauses=[[1, -2], [2, 3], [-1, -3]]
    )
    for strat in ("standard", "min_ancilla", "min_depth", "sdk_hls"):
        ver = verify_bit_oracle_on_basis_qiskit(spec, synthesis_strategy=strat)
        assert ver["ok"], (strat, ver["mismatches"])
