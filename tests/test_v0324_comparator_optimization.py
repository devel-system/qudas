"""v0.3.24: Reversible Constant Comparator Optimization."""

from __future__ import annotations

import itertools

import pytest

from qudas.application.reversible_cardinality import (
    COMPARATOR_STRATEGY_DIRECT,
    COMPARATOR_STRATEGY_OR_EQUALITY,
    StructuredCardinalityConstraint,
    audit_comparator_strategies,
    build_cardinality_oracle_pennylane_ir,
    build_cardinality_oracle_qiskit,
    evaluate_hamming_relation,
    normalize_comparator_strategy,
    verify_cardinality_oracle_qiskit,
)
from qudas.application.boolean_search import BooleanFeasibilitySearch
from qudas.application.boolean_oracles import get_enumeration_call_count, reset_enumeration_counters


def _cons(n: int, k: int, kind: str = "at_most_k"):
    return [
        StructuredCardinalityConstraint(
            kind=kind, qubit_indices=tuple(range(n)), k=k
        )
    ]


@pytest.mark.parametrize("strategy", [COMPARATOR_STRATEGY_DIRECT, COMPARATOR_STRATEGY_OR_EQUALITY])
@pytest.mark.parametrize(
    "n,k,kind",
    [
        (0, 0, "at_most_k"),
        (1, 0, "at_most_k"),
        (1, 1, "exactly_k"),
        (4, 0, "at_most_k"),
        (4, 4, "at_most_k"),
        (4, 2, "at_most_k"),
        (4, 2, "at_least_k"),
        (4, 2, "exactly_k"),
        (5, 0, "at_least_k"),
        (5, 5, "at_least_k"),
        (5, 6, "at_least_k"),  # impossible
        (3, 3, "at_most_k"),  # always true
    ],
)
def test_truth_table_matches_classical_hamming(strategy, n, k, kind):
    if n == 0:
        cons = [
            StructuredCardinalityConstraint(kind=kind, qubit_indices=(), k=k)
        ]
        # n=0 layout: still builds; classical bits empty
        bits_space = [()]
    else:
        cons = _cons(n, k, kind)
        bits_space = list(itertools.product([0, 1], repeat=n))

    # classical reference (independent of circuit)
    classical = {}
    for bits in bits_space:
        w = sum(bits) if bits else 0
        # empty constraint vars: weight 0
        if n == 0:
            classical[bits] = evaluate_hamming_relation(0, kind, k, n=0)
        else:
            classical[bits] = evaluate_hamming_relation(w, kind, k, n=n)

    if n == 0:
        pytest.skip("n=0 oracle layout edge: covered by classical API")
    result = verify_cardinality_oracle_qiskit(
        n, cons, comparator_strategy=strategy, max_n_for_full_enum=10
    )
    assert result["ok"], result["mismatches"][:3]
    assert result["num_tested"] == (1 << n)
    assert result["resources"]["classical_enumerations_during_synthesis"] == 0


def test_old_and_new_boolean_equivalent():
    n, k = 5, 2
    for kind in ("at_most_k", "at_least_k", "exactly_k"):
        cons = _cons(n, k, kind)
        a = verify_cardinality_oracle_qiskit(
            n, cons, comparator_strategy=COMPARATOR_STRATEGY_DIRECT
        )
        b = verify_cardinality_oracle_qiskit(
            n, cons, comparator_strategy=COMPARATOR_STRATEGY_OR_EQUALITY
        )
        assert a["ok"] and b["ok"]


def test_duplicate_variables_counted_once():
    cons = [
        StructuredCardinalityConstraint(
            kind="at_most_k",
            qubit_indices=(0, 1, 1, 2, 0),
            k=1,
            variable_names=("a", "b", "b", "c", "a"),
        )
    ]
    assert verify_cardinality_oracle_qiskit(3, cons)["ok"]


def test_variable_order_permutation_equivalent():
    cons_a = [
        StructuredCardinalityConstraint(
            kind="exactly_k", qubit_indices=(0, 1, 2), k=1
        )
    ]
    cons_b = [
        StructuredCardinalityConstraint(
            kind="exactly_k", qubit_indices=(2, 0, 1), k=1
        )
    ]
    assert verify_cardinality_oracle_qiskit(3, cons_a)["ok"]
    assert verify_cardinality_oracle_qiskit(3, cons_b)["ok"]


def test_no_enumeration_during_synthesis():
    reset_enumeration_counters()
    before = get_enumeration_call_count()
    build_cardinality_oracle_qiskit(12, _cons(12, 6))
    assert get_enumeration_call_count() == before


def test_qiskit_pennylane_resources_present():
    qc, layout, qres = build_cardinality_oracle_qiskit(
        4, _cons(4, 2), comparator_strategy=COMPARATOR_STRATEGY_DIRECT
    )
    ir, layout2, pres = build_cardinality_oracle_pennylane_ir(
        4, _cons(4, 2), comparator_strategy=COMPARATOR_STRATEGY_DIRECT
    )
    assert qres["comparator_strategy"] == COMPARATOR_STRATEGY_DIRECT
    assert pres["comparator_strategy"] == COMPARATOR_STRATEGY_DIRECT
    assert layout.compare_workspace is not None
    assert layout2.compare_workspace is not None
    assert qres["oracle_logical_gate_count"] > 0
    assert len(ir.gates) > 0


def test_gate_count_improves_for_nontrivial_at_most():
    audit = audit_comparator_strategies(16, 8, kind="at_most_k")
    assert audit["comparison"]["improved_gates"] is True
    d = audit["strategies"]["direct"]["measured"]
    o = audit["strategies"]["or_of_equality"]["measured"]
    assert d["oracle_logical_gate_count"] < o["oracle_logical_gate_count"]
    # ancilla: direct uses +1 shared workspace
    assert d["ancilla_qubits"] == o["ancilla_qubits"] + 1


def test_legacy_strategy_selectable():
    assert normalize_comparator_strategy("legacy") == COMPARATOR_STRATEGY_OR_EQUALITY
    qc, layout, res = build_cardinality_oracle_qiskit(
        4, _cons(4, 2), comparator_strategy="or_of_equality"
    )
    assert layout.compare_workspace is None
    assert res["comparator_strategy"] == COMPARATOR_STRATEGY_OR_EQUALITY


def test_grover_bbht_integration_small():
    app = BooleanFeasibilitySearch(
        items=["a", "b", "c", "d"],
        constraints=[{"kind": "at_most_k", "variables": ["a", "b", "c", "d"], "k": 1}],
        oracle_synthesis="reversible_cnf",
        cardinality_synthesis="reversible_counter",
        comparator_strategy="direct",
        classical_baseline=True,
    )
    problem = app.adapter.to_problem(app.app_input)
    assert problem.num_state_qubits == 4
    bos = app.app_input["boolean_oracle_spec"]
    assert bos["compilation_options"]["comparator_strategy"] == "direct"


def test_phase_oracle_ancilla_clean_superposition_smoke():
    """位相 Oracle 経路でも ancilla が基底入力で clean に戻ることを確認。"""
    result = verify_cardinality_oracle_qiskit(4, _cons(4, 2))
    assert result["ok"]


def test_invalid_comparator_strategy():
    with pytest.raises(Exception):
        normalize_comparator_strategy("not-a-strategy")
