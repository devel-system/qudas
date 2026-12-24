"""Qudas v0.3.17: BBHT unknown-M Grover search."""

from __future__ import annotations

import pytest

from qudas.algorithms import AmplitudeAmplification
from qudas.applications import BooleanFeasibilitySearch
from qudas.pipeline.model import QdPipelineModel
from qudas.problem.grover import GroverSearchProblem


@pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
def test_bbht_finds_unique_marked(backend):
    problem = GroverSearchProblem(num_state_qubits=3, marked_states=[5], name="m1")
    alg = AmplitudeAmplification(
        backend=backend,
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=64,
        seed=7,
    )
    res = alg.run(problem)
    assert res.status == "ok"
    sol = res.solution
    assert sol["search_mode"] == "bbht"
    assert sol["solution_count"] == "unknown"
    assert sol["found"] is True
    assert sol["outcome"] == "solution_found"
    assert sol["candidate_state"] == 5
    assert sol["bbht"]["total_oracle_applications"] <= 64
    assert sol["does_not_prove_unsatisfiability"] is True
    # 固定 k 最適経路とは履歴構造が異なる
    assert "history" in sol["bbht"]
    assert len(sol["bbht"]["history"]) >= 1


def test_bbht_multiple_marked_and_seeds():
    problem = GroverSearchProblem(num_state_qubits=4, marked_states=[1, 7, 12])
    for seed in (1, 2, 3):
        res = AmplitudeAmplification(
            backend="pennylane",
            execution_mode="exact",
            solution_count="unknown",
            max_oracle_queries=128,
            seed=seed,
        ).run(problem)
        assert res.solution["found"] is True
        assert res.solution["candidate_state"] in {1, 7, 12}


def test_bbht_m_equals_n_and_m_zero():
    all_marked = list(range(8))
    res_all = AmplitudeAmplification(
        backend="qiskit",
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=16,
        seed=0,
    ).run(GroverSearchProblem(3, all_marked))
    assert res_all.solution["found"] is True

    res0 = AmplitudeAmplification(
        backend="qiskit",
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=20,
        seed=1,
    ).run(GroverSearchProblem(3, []))
    assert res0.solution["found"] is False
    assert res0.solution["outcome"] == "not_found_within_budget"
    assert res0.solution["does_not_prove_unsatisfiability"] is True


def test_bbht_budget_exhaustion_not_proof():
    problem = GroverSearchProblem(num_state_qubits=5, marked_states=[31])  # rare
    res = AmplitudeAmplification(
        backend="pennylane",
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=3,  # intentionally tiny
        seed=99,
    ).run(problem)
    # may or may not find; if not, must be budget outcome
    if not res.solution["found"]:
        assert res.solution["outcome"] == "not_found_within_budget"
        assert res.solution["does_not_prove_unsatisfiability"] is True


def test_known_mode_still_uses_optimal_k():
    problem = GroverSearchProblem(3, [1])
    res = AmplitudeAmplification(
        backend="pennylane", execution_mode="exact", solution_count="known"
    ).run(problem)
    assert res.solution["iterations"] == problem.optimal_iterations()
    assert (
        res.solution.get("search_mode") in (None, "known") or "bbht" not in res.solution
    )


def test_boolean_feasibility_bbht_pipeline(tmp_path):
    app = BooleanFeasibilitySearch(
        3,
        oracle_spec={"kind": "truth_table", "marked_states": [5]},
    )
    alg = AmplitudeAmplification(
        backend="pennylane",
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=64,
        seed=4,
    )
    path = tmp_path / "bbht.json"
    app.build_pipeline_model(alg).save(path)
    out = QdPipelineModel.load(path).run(app.app_input)
    assert out["found"] is True
    assert out["is_feasible"] is True
