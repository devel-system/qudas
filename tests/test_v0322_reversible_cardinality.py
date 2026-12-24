"""v0.3.22 Reversible Cardinality Compilation."""

from __future__ import annotations

import pytest

from qudas.application.business_constraints import (
    MAX_BINOMIAL_CLAUSES,
    compile_business_problem,
    encode_at_most_k_binomial,
)
from qudas.application.reversible_cardinality import (
    CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
    StructuredCardinalityConstraint,
    audit_binomial_vs_reversible,
    build_cardinality_oracle_qiskit,
    counter_width,
    evaluate_structured_cardinality,
    verify_cardinality_oracle_qiskit,
)
from qudas.application.reversible_oracle import (
    synthesize_reversible_cnf,
    verify_bit_oracle_on_basis_qiskit,
)
from qudas.application.boolean_oracles import (
    get_enumeration_call_count,
    reset_enumeration_counters,
)
from qudas.applications import BooleanFeasibilitySearch
from qudas.algorithms import AmplitudeAmplification


def test_binomial_audit_limits():
    small = audit_binomial_vs_reversible(12, 6, relation="at_most_k")
    assert small["binomial"]["within_limit"] is True
    large = audit_binomial_vs_reversible(16, 8, relation="at_most_k")
    assert large["binomial"]["within_limit"] is False
    assert large["reversible_counter"]["within_construction_limit"] is True
    assert large["reversible_counter"]["auxiliary_search_qubits"] == 0


@pytest.mark.parametrize(
    "kind,k",
    [("at_most_k", 1), ("at_least_k", 2), ("exactly_k", 2)],
)
def test_reversible_counter_truth_and_uncompute(kind, k):
    pytest.importorskip("qiskit")
    cons = [StructuredCardinalityConstraint(kind, (0, 1, 2, 3), k)]
    report = verify_cardinality_oracle_qiskit(4, cons)
    assert report["ok"] is True
    assert report["search_space_qubits"] == 4
    assert report["resources"]["ancilla_kind"] == "clean"
    # 探索空間は 2^4、ancilla は作業用
    assert report["resources"]["total_qubits"] > 4


def test_duplicate_variables_counted_once():
    spec = compile_business_problem(
        items=["A", "B", "C"],
        constraints=[{"type": "exactly_k", "items": ["A", "A", "B", "C"], "k": 1}],
        cardinality_synthesis="reversible_counter",
    )
    structured = spec.compilation_options["structured_cardinality"]
    assert structured[0]["variable_names"] == ["A", "B", "C"]
    # A が二重に計数されない: weight(A,B,C)==1
    assert spec.evaluate([1, 0, 0]) is True
    assert spec.evaluate([1, 1, 0]) is False


def test_edge_cases_k0_kn_unsat():
    names = ["A", "B", "C"]
    spec0 = compile_business_problem(
        items=names,
        constraints=[{"type": "at_most_k", "items": names, "k": 0}],
        cardinality_synthesis="reversible_counter",
    )
    assert spec0.evaluate([0, 0, 0]) is True
    assert spec0.evaluate([1, 0, 0]) is False

    spec_n = compile_business_problem(
        items=names,
        constraints=[{"type": "at_least_k", "items": names, "k": 3}],
        cardinality_synthesis="reversible_counter",
    )
    assert spec_n.evaluate([1, 1, 1]) is True
    assert spec_n.evaluate([1, 1, 0]) is False

    unsat = compile_business_problem(
        items=names,
        constraints=[{"type": "exactly_k", "items": names, "k": 4}],
        cardinality_synthesis="reversible_counter",
    )
    assert all(not unsat.evaluate([(i >> q) & 1 for q in range(3)]) for i in range(8))


def test_no_enumeration_during_synthesis_and_beyond_binomial():
    pytest.importorskip("qiskit")
    reset_enumeration_counters()
    before = get_enumeration_call_count()
    # 二項係数では拒否される規模
    with pytest.raises(ValueError, match="binomial"):
        encode_at_most_k_binomial(list(range(1, 17)), 8)

    items = [f"x{i}" for i in range(16)]
    spec = compile_business_problem(
        items=items,
        constraints=[{"type": "exactly_k", "items": items, "k": 8}],
        cardinality_synthesis="reversible_counter",
    )
    syn = synthesize_reversible_cnf(spec, backend="qiskit", include_state_prep=False)
    after = get_enumeration_call_count()
    assert syn.resources["classical_enumerations_during_synthesis"] == 0
    assert after == before  # EnumerationGuard 外の enumerate 呼び出しも増えない
    assert syn.resources["search_space_qubits"] == 16
    assert syn.num_ancilla >= counter_width(16)  # counter + flag 以上
    assert (
        syn.resources["cardinality_synthesis"]
        == CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER
    )


def test_qiskit_pennylane_build_and_small_qiskit_semantics():
    pytest.importorskip("qiskit")
    pytest.importorskip("pennylane")
    spec = compile_business_problem(
        items=["A", "B", "C", "D"],
        constraints=[{"type": "exactly_k", "items": ["A", "B", "C", "D"], "k": 2}],
        cardinality_synthesis="reversible_counter",
    )
    q = synthesize_reversible_cnf(spec, backend="qiskit", include_state_prep=False)
    p = synthesize_reversible_cnf(spec, backend="pennylane", include_state_prep=False)
    assert q.num_state_qubits == p.num_state_qubits == 4
    assert q.resources["classical_enumerations_during_synthesis"] == 0
    assert p.resources["classical_enumerations_during_synthesis"] == 0
    assert q.resources["cardinality_synthesis"] == p.resources["cardinality_synthesis"]
    ver = verify_bit_oracle_on_basis_qiskit(spec)
    assert ver["ok"] is True


def test_hybrid_cnf_and_cardinality():
    pytest.importorskip("qiskit")
    spec = compile_business_problem(
        items=["A", "B", "C", "D"],
        constraints=[
            {"type": "required", "item": "A"},
            {"type": "implies", "if": "B", "then": "C"},
            {"type": "at_most_k", "items": ["A", "B", "C", "D"], "k": 2},
        ],
        cardinality_synthesis="reversible_counter",
    )
    ver = verify_bit_oracle_on_basis_qiskit(spec)
    assert ver["ok"] is True
    sols = [
        bits
        for i in range(16)
        for bits in [[(i >> q) & 1 for q in range(4)]]
        if spec.evaluate(bits)
    ]
    assert all(bits[0] == 1 for bits in sols)
    assert all(sum(bits) <= 2 for bits in sols)
    assert all((bits[1] == 0 or bits[2] == 1) for bits in sols)


def test_backward_compatible_binomial_default():
    spec = compile_business_problem(
        items=["A", "B", "C"],
        constraints=[{"type": "exactly_one", "items": ["A", "B", "C"]}],
    )
    assert spec.metadata["encoding"]["cardinality_synthesis"] == "binomial"
    assert (
        "structured_cardinality" not in spec.compilation_options
        or not spec.compilation_options.get("structured_cardinality")
    )
    assert (
        sum(1 for i in range(8) if spec.evaluate([(i >> q) & 1 for q in range(3)])) == 3
    )


def test_application_api_cardinality_synthesis_classical_and_grover():
    pytest.importorskip("qiskit")
    app = BooleanFeasibilitySearch(
        items=["A", "B", "C"],
        constraints=[
            {"type": "exactly_k", "items": ["A", "B", "C"], "k": 1},
            {"type": "forbid", "item": "C"},
        ],
        oracle_synthesis="reversible_cnf",
        cardinality_synthesis="reversible_counter",
        classical_baseline=True,
    )
    classical = app.solve_classical()
    assert classical["found"] is True
    assert sum(classical["assignment_bits"]) == 1
    assert classical["assignment"]["C"] == 0

    out = app.solve(
        AmplitudeAmplification(
            solution_count="unknown",
            max_oracle_queries=64,
            backend="qiskit",
            execution_mode="exact",
            seed=3,
        )
    )
    assert out["oracle_synthesis"] == "reversible_cnf"
    assert out.get("num_variables") == 3
    # ancilla は探索変数に含まれない
    assert out.get("num_variables") == 3


def test_phase_oracle_and_known_m_grover():
    pytest.importorskip("qiskit")
    app = BooleanFeasibilitySearch(
        items=["A", "B", "C", "D"],
        constraints=[{"type": "exactly_k", "items": ["A", "B", "C", "D"], "k": 2}],
        oracle_synthesis="reversible_cnf",
        cardinality_synthesis="reversible_counter",
        marked_count=6,
    )
    out = app.solve(
        AmplitudeAmplification(
            solution_count="known",
            backend="qiskit",
            execution_mode="exact",
            seed=1,
        )
    )
    assert out["found"] is True or float(out.get("best_probability") or 0) > 0.05


def test_large_sizes_resource_only():
    pytest.importorskip("qiskit")
    rows = []
    for n, k in [(12, 6), (16, 8), (20, 10), (32, 16)]:
        audit = audit_binomial_vs_reversible(n, k, relation="exactly_k")
        items = [f"x{i}" for i in range(n)]
        spec = compile_business_problem(
            items=items,
            constraints=[{"type": "exactly_k", "items": items, "k": k}],
            cardinality_synthesis="reversible_counter",
        )
        syn = synthesize_reversible_cnf(
            spec, backend="qiskit", include_state_prep=False
        )
        rows.append(
            {
                "n": n,
                "k": k,
                "binomial_ok": audit["binomial"]["within_limit"],
                "total_qubits": syn.total_qubits,
                "ancilla": syn.num_ancilla,
                "logical_gates": syn.resources.get("oracle_logical_gate_count"),
                "build_time_s": syn.build_time_s,
                "enumerations": syn.resources.get(
                    "classical_enumerations_during_synthesis"
                ),
            }
        )
        assert syn.resources["classical_enumerations_during_synthesis"] == 0
        assert syn.resources["search_space_qubits"] == n
    # 少なくとも二項係数超過のサイズを構築できていること
    assert any(not r["binomial_ok"] for r in rows)
    assert rows[-1]["n"] == 32


def test_model_exchange_roundtrip():
    spec = compile_business_problem(
        items=["A", "B", "C", "D"],
        constraints=[{"type": "at_least_k", "items": ["A", "B", "C", "D"], "k": 2}],
        cardinality_synthesis="reversible_counter",
    )
    from qudas.application.boolean_oracle_spec import BooleanOracleSpec

    restored = BooleanOracleSpec.from_dict(spec.to_dict())
    for i in range(16):
        bits = [(i >> q) & 1 for q in range(4)]
        assert restored.evaluate(bits) == spec.evaluate(bits)
    assert (
        restored.compilation_options.get("cardinality_synthesis")
        == "reversible_counter"
    )
