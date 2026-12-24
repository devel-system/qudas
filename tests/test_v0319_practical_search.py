"""Qudas v0.3.19: practical constraint search Application I/O and classical baselines."""

from __future__ import annotations

import json

import pytest

from qudas.algorithms import AmplitudeAmplification
from qudas.application import (
    BooleanFeasibilitySearch,
    BooleanOracleSpec,
    classical_sat_baseline,
    get_enumeration_call_count,
    reset_enumeration_counters,
)
from qudas.pipeline.model import QdPipelineModel


class TestClassicalBaseline:
    def test_brute_and_dpll_agree_on_sat(self):
        spec = BooleanOracleSpec.from_cnf(
            num_variables=4,
            clauses=[[1, 2], [-1, 3], [4]],
        )
        b = classical_sat_baseline(spec, method="brute_force")
        d = classical_sat_baseline(spec, method="dpll_like")
        assert b["found"] and d["found"]
        assert spec.evaluate(b["assignment_bits"])
        assert spec.evaluate(d["assignment_bits"])

    def test_dpll_proves_unsat(self):
        spec = BooleanOracleSpec.from_cnf(num_variables=2, clauses=[[1], [-1]])
        d = classical_sat_baseline(spec, method="dpll_like")
        assert d["found"] is False
        assert d["proves_unsatisfiability"] is True


class TestApplicationIO:
    def test_business_constraints_to_structural_search(self):
        reset_enumeration_counters()
        search = BooleanFeasibilitySearch(
            variable_names=["a", "b", "c"],
            clauses=[[1, 2]],
            constraints=[
                {"kind": "exactly_one", "variables": ["a", "b", "c"]},
            ],
            oracle_synthesis="reversible_cnf",
            classical_baseline="brute_force",
        )
        out = search.solve(
            AmplitudeAmplification(
                execution_mode="exact",
                backend="qiskit",
                solution_count="unknown",
                max_oracle_queries=48,
                seed=5,
            )
        )
        assert get_enumeration_call_count() == 0
        assert out["found"] is True
        assert sum(out["assignment_bits"]) == 1
        assert out["classical_baseline"]["found"] is True
        assert out["quantum_classical_comparison"]["quantum_advantage_claimed"] is False

    def test_solve_classical_only(self):
        search = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1], [2, 3]]},
            oracle_synthesis="reversible_cnf",
        )
        out = search.solve_classical(method="brute_force")
        assert out["oracle_synthesis"] == "classical_only"
        assert out["found"] is True
        assert out["assignment"]["x0"] == 1

    def test_pipeline_model_with_structural_oracle(self):
        search = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1, -2], [3]]},
            oracle_synthesis="reversible_cnf",
        )
        pm = search.build_pipeline_model(
            AmplitudeAmplification(
                solution_count="unknown", max_oracle_queries=32, seed=1
            )
        )
        assert isinstance(pm, QdPipelineModel)
        blob = json.loads(json.dumps(pm.to_dict()))
        assert blob
        # roundtrip model
        pm2 = QdPipelineModel.from_dict(blob)
        assert pm2 is not None


class TestReuseAcrossAlgorithms:
    def test_same_app_classical_grover_bbht(self):
        search = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1], [-2, 3]]},
            oracle_synthesis="reversible_cnf",
            marked_count=3,
        )
        c = search.solve_classical()
        g = search.solve(
            AmplitudeAmplification(execution_mode="exact", backend="qiskit", seed=2)
        )
        b = search.solve(
            AmplitudeAmplification(
                execution_mode="exact",
                backend="qiskit",
                solution_count="unknown",
                max_oracle_queries=40,
                seed=2,
            )
        )
        assert c["found"] and g["found"] and b["found"]
        assert g["is_feasible"] and b["is_feasible"]
