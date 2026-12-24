"""v0.3.21 Business Constraint DSL / Application / Pipeline."""

from __future__ import annotations

import json

import pytest

from qudas.application.business_constraints import (
    compile_business_problem,
    encode_at_most_k_binomial,
    expand_business_constraints_to_cnf,
)
from qudas.application.boolean_oracle_spec import BooleanOracleSpec
from qudas.application.oracle_resource import compare_synthesis_strategies
from qudas.applications import BooleanFeasibilitySearch
from qudas.algorithms import AmplitudeAmplification
from qudas.result import visualize_oracle_resources


def test_cardinality_binomial_no_aux_search_qubits():
    spec = compile_business_problem(
        items=["A", "B", "C", "D"],
        constraints=[{"type": "exactly_k", "items": ["A", "B", "C", "D"], "k": 2}],
    )
    assert spec.metadata["encoding"]["auxiliary_search_qubits"] == 0
    assert spec.num_variables == 4
    # ちょうど 2 つ選択のみ
    ok = []
    for i in range(16):
        bits = [(i >> q) & 1 for q in range(4)]
        if spec.evaluate(bits):
            ok.append(bits)
    assert all(sum(b) == 2 for b in ok)
    assert len(ok) == 6  # C(4,2)


def test_business_aliases_and_implies_mutex_required():
    spec = compile_business_problem(
        items=["A", "B", "C", "D", "E"],
        constraints=[
            {"type": "required", "item": "A"},
            {"type": "implies", "if": "A", "then": "B"},
            {"type": "mutually_exclusive", "items": ["C", "D"]},
            {"type": "exactly_k", "items": ["A", "B", "C", "D", "E"], "k": 2},
        ],
    )
    sols = [
        bits
        for i in range(32)
        for bits in [[(i >> q) & 1 for q in range(5)]]
        if spec.evaluate(bits)
    ]
    assert sols == [[1, 1, 0, 0, 0]]


def test_unknown_constraint_rejected():
    with pytest.raises(ValueError, match="Unknown constraint"):
        expand_business_constraints_to_cnf(
            [{"type": "maximize_profit", "items": ["A"]}],
            variable_names=["A"],
        )


def test_binomial_limit_guard():
    items = [f"x{i}" for i in range(20)]
    with pytest.raises(ValueError, match="binomial"):
        encode_at_most_k_binomial(list(range(1, 21)), 5)


def test_application_from_business_classical_and_quantum():
    pytest.importorskip("qiskit")
    app = BooleanFeasibilitySearch.from_business(
        {
            "items": ["A", "B", "C"],
            "constraints": [
                {"type": "exactly_one", "items": ["A", "B", "C"]},
                {"type": "forbid", "item": "C"},
            ],
            "classical_baseline": True,
        }
    )
    classical = app.solve_classical()
    assert classical["found"] is True
    assert classical["assignment"]["C"] == 0
    assert sum(classical["assignment_bits"]) == 1

    out = app.solve(
        AmplitudeAmplification(
            solution_count="unknown",
            max_oracle_queries=64,
            backend="qiskit",
            execution_mode="exact",
            seed=2,
            synthesis_strategy="min_ancilla",
        )
    )
    assert out["oracle_synthesis"] == "reversible_cnf"
    assert out.get("classical_baseline", {}).get("found") is True
    if out["found"]:
        assert out["is_feasible"] is True
        assert out["assignment"]["C"] == 0


def test_pipeline_model_roundtrip_business():
    app = BooleanFeasibilitySearch(
        items=["F1", "F2", "F3"],
        constraints=[
            {"type": "implies", "if": "F1", "then": "F2"},
            {"type": "at_most_k", "items": ["F1", "F2", "F3"], "k": 2},
        ],
    )
    pm = app.build_pipeline_model(
        AmplitudeAmplification(solution_count="unknown", max_oracle_queries=16, seed=0)
    )
    data = json.loads(json.dumps(pm.to_dict()))
    assert data
    # callable 非永続
    dumped = json.dumps(data)
    assert "function" not in dumped.lower() or "boolean" in dumped.lower()


def test_boolean_oracle_spec_accepts_at_most_k_kind():
    spec = BooleanOracleSpec.from_cnf(
        variable_names=["a", "b", "c"],
        clauses=[[1, 2, 3]],
        constraints=[{"kind": "at_most_k", "variables": ["a", "b", "c"], "k": 1}],
    )
    # base clause requires at least one true; at_most_one forbids two+
    assert spec.evaluate([1, 1, 0]) is False
    assert spec.evaluate([1, 0, 0]) is True
    assert spec.evaluate([0, 0, 0]) is False


def test_visualize_oracle_resources_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    spec = BooleanOracleSpec.from_cnf(num_variables=3, clauses=[[1, 2], [-1, 3]])
    cmp = compare_synthesis_strategies(spec, backend="qiskit")
    fig = visualize_oracle_resources(cmp, show=False, save_path=tmp_path / "oracle.png")
    assert fig is not None
    assert (tmp_path / "oracle.png").exists()
