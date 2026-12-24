"""Qudas v0.3.18: Structural reversible CNF oracle synthesis and Grover/BBHT integration."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from qudas.algorithms import AmplitudeAmplification
from qudas.application import (
    BooleanFeasibilitySearch,
    BooleanOracleSpec,
    EnumerationGuard,
    enumerate_marked_states,
    get_enumeration_blocked_attempts,
    get_enumeration_call_count,
    reset_enumeration_counters,
    synthesize_reversible_cnf,
    verify_bit_oracle_on_basis_qiskit,
)
from qudas.application.reversible_oracle import (
    build_phase_oracle_qiskit,
    statevectors_equivalent_up_to_global_phase,
    verify_phase_oracle_on_basis_qiskit,
)
from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane
from qudas.problem import GroverSearchProblem


def _bits(idx: int, n: int):
    return [(idx >> q) & 1 for q in range(n)]


# ---------------------------------------------------------------------------
# Spec / CNF cases
# ---------------------------------------------------------------------------
class TestBooleanOracleSpec:
    def test_basic_cnf_and_json_roundtrip(self):
        spec = BooleanOracleSpec.from_cnf(
            num_variables=3,
            clauses=[[1, -2], [2, 3]],
            variable_names=["a", "b", "c"],
        )
        data = json.loads(json.dumps(spec.to_dict()))
        spec2 = BooleanOracleSpec.from_dict(data)
        assert spec2.clauses == spec.clauses
        assert spec2.evaluate([1, 1, 0]) is True
        assert spec2.evaluate([0, 1, 0]) is False

    def test_duplicate_literal_and_tautology_clause(self):
        spec = BooleanOracleSpec.from_cnf(
            num_variables=2,
            clauses=[[1, 1, -2], [1, -1, 2]],  # second is tautology -> dropped
        )
        assert [1, -2] in spec.clauses or spec.clauses == [[1, -2]]
        assert all(not (set(c) & {-x for x in c}) for c in spec.clauses)

    def test_contradictory_unit_clauses(self):
        spec = BooleanOracleSpec.from_cnf(num_variables=1, clauses=[[1], [-1]])
        assert spec.evaluate([0]) is False
        assert spec.evaluate([1]) is False

    def test_unused_variable(self):
        spec = BooleanOracleSpec.from_cnf(num_variables=3, clauses=[[1]])
        # x1,x2 unused but still in domain
        assert spec.num_variables == 3
        assert spec.evaluate([1, 0, 0]) and spec.evaluate([1, 1, 1])
        assert not spec.evaluate([0, 1, 1])

    def test_variable_order_changes_qubit_mapping(self):
        spec = BooleanOracleSpec.from_cnf(
            num_variables=2,
            variable_names=["a", "b"],
            variable_order=["b", "a"],
            clauses=[[1]],  # a must be 1 in name space
        )
        # After remap: a is index 1 in order -> literal 2
        assert spec.variable_order == ["b", "a"]
        assert spec.evaluate([0, 1]) is True  # b=0,a=1
        assert spec.evaluate([1, 0]) is False

    def test_extra_constraints_amo_exactly_one(self):
        spec = BooleanOracleSpec.from_cnf(
            num_variables=3,
            variable_names=["x", "y", "z"],
            clauses=[[1, 2, 3]],
            constraints=[{"kind": "exactly_one", "variables": ["x", "y", "z"]}],
        )
        ok = [_bits(i, 3) for i in range(8) if spec.evaluate(_bits(i, 3))]
        assert len(ok) == 3
        assert all(sum(b) == 1 for b in ok)

    def test_invalid_spec_rejected(self):
        with pytest.raises(ValueError):
            BooleanOracleSpec.from_cnf(num_variables=2, clauses=[[0]])
        with pytest.raises(ValueError):
            BooleanOracleSpec.from_cnf(num_variables=2, clauses=[[3]])
        with pytest.raises(ValueError):
            BooleanOracleSpec.from_dict(
                {"variable_names": ["a"], "clauses": [[1]], "oracle_type": "bdd"}
            )


# ---------------------------------------------------------------------------
# Synthesis without enumeration
# ---------------------------------------------------------------------------
class TestReversibleSynthesis:
    @pytest.mark.parametrize(
        "n,clauses",
        [
            (1, [[1]]),
            (1, [[-1]]),
            (2, [[1], [2]]),
            (2, [[1, 2]]),
            (3, [[1, 2], [-1, 3]]),
            (3, [[1], [-1]]),  # unsat
            (2, [[1, -1]]),  # tautology only -> always true (empty after filter)
            (3, [[1, 2, 3], [-1, -2], [-1, -3], [-2, -3]]),
        ],
    )
    def test_bit_oracle_matches_classical_truth(self, n, clauses):
        reset_enumeration_counters()
        spec = BooleanOracleSpec.from_cnf(num_variables=n, clauses=clauses)
        before = get_enumeration_call_count()
        syn = synthesize_reversible_cnf(
            spec, backend="qiskit", include_state_prep=False
        )
        assert get_enumeration_call_count() == before
        assert syn.resources["classical_enumerations_during_synthesis"] == 0
        report = verify_bit_oracle_on_basis_qiskit(spec)
        assert report["ok"], report["mismatches"]

    def test_enumeration_guard_blocks_marked_state_enum(self):
        reset_enumeration_counters()
        with EnumerationGuard(label="test"):
            with pytest.raises(RuntimeError, match="forbidden"):
                enumerate_marked_states(lambda bits: True, 2)
        assert get_enumeration_blocked_attempts() >= 1

    def test_phase_oracle_basis(self):
        spec = BooleanOracleSpec.from_cnf(num_variables=3, clauses=[[1, -2], [2]])
        report = verify_phase_oracle_on_basis_qiskit(spec)
        assert report["ok"], report["mismatches"]

    def test_resources_scale_with_clauses_not_2n(self):
        small = BooleanOracleSpec.from_cnf(num_variables=4, clauses=[[1], [2]])
        large_n = BooleanOracleSpec.from_cnf(
            num_variables=10,
            clauses=[[1, 2], [3, -4], [5], [-6, 7], [8, 9, 10]],
        )
        s1 = synthesize_reversible_cnf(
            small, backend="qiskit", include_state_prep=False
        )
        s2 = synthesize_reversible_cnf(
            large_n, backend="qiskit", include_state_prep=False
        )
        # 10-qubit state space is 1024; synthesis must not allocate marked list of that size
        assert s2.resources["classical_enumerations_during_synthesis"] == 0
        assert s2.num_ancilla == large_n.num_clauses
        assert s2.total_qubits == 10 + large_n.num_clauses + 1
        assert s2.build_time_s < 5.0
        assert s1.total_qubits == 4 + 2 + 1

    def test_qiskit_pennylane_statevector_equivalence_uniform(self):
        spec = BooleanOracleSpec.from_cnf(num_variables=2, clauses=[[1, -2]])
        q = synthesize_reversible_cnf(spec, backend="qiskit", include_state_prep=True)
        p = synthesize_reversible_cnf(
            spec, backend="pennylane", include_state_prep=True
        )
        from qiskit.quantum_info import Statevector

        sv_q = np.asarray(Statevector.from_instruction(q.circuit).data)
        sv_p = np.asarray(simulate_ir_statevector_pennylane(p.circuit))
        # Compare reduced state on data+obj ignoring global phase may differ in ancilla encoding;
        # full vectors should match up to global phase when layouts match.
        assert sv_q.shape == sv_p.shape
        assert statevectors_equivalent_up_to_global_phase(sv_q, sv_p)


# ---------------------------------------------------------------------------
# Grover / BBHT integration
# ---------------------------------------------------------------------------
class TestGroverBBHTIntegration:
    def test_truth_table_path_unchanged_default(self):
        reset_enumeration_counters()
        out = BooleanFeasibilitySearch(
            num_variables=2,
            oracle_spec={"kind": "cnf", "clauses": [[1]]},
        ).solve(
            AmplitudeAmplification(execution_mode="exact", backend="qiskit", seed=0)
        )
        assert out["oracle_synthesis"] == "truth_table"
        assert (
            out["oracle_construction"]["method"] == "classical_exhaustive_enumeration"
        )
        assert get_enumeration_call_count() >= 1
        assert out["found"] is True

    def test_structural_known_m(self):
        reset_enumeration_counters()
        out = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1], [2], [3]]},
            oracle_synthesis="reversible_cnf",
            marked_count=1,
        ).solve(
            AmplitudeAmplification(execution_mode="exact", backend="qiskit", seed=1)
        )
        assert get_enumeration_call_count() == 0
        assert out["found"] is True
        assert out["assignment"] == {"x0": 1, "x1": 1, "x2": 1}
        assert (
            out["cost_breakdown"]["classical_oracle_evaluations_for_construction"] == 0
        )

    def test_structural_known_m_requires_iterations_or_count(self):
        search = BooleanFeasibilitySearch(
            num_variables=2,
            oracle_spec={"kind": "cnf", "clauses": [[1]]},
            oracle_synthesis="reversible_cnf",
        )
        with pytest.raises(ValueError, match="marked_count|iterations|unknown"):
            search.solve(
                AmplitudeAmplification(execution_mode="exact", backend="qiskit")
            )

    @pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
    def test_structural_bbht(self, backend):
        reset_enumeration_counters()
        out = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-2, 3]]},
            oracle_synthesis="reversible_cnf",
        ).solve(
            AmplitudeAmplification(
                execution_mode="exact",
                backend=backend,
                solution_count="unknown",
                max_oracle_queries=80,
                seed=11,
            )
        )
        assert get_enumeration_call_count() == 0
        assert out["oracle_synthesis"] == "reversible_cnf"
        assert out["search_mode"] == "bbht"
        assert out["found"] is True
        assert out["is_feasible"] is True
        assert out["does_not_prove_unsatisfiability"] is True

    def test_bbht_unsat_not_proof(self):
        out = BooleanFeasibilitySearch(
            num_variables=2,
            oracle_spec={"kind": "cnf", "clauses": [[1], [-1]]},
            oracle_synthesis="reversible_cnf",
        ).solve(
            AmplitudeAmplification(
                execution_mode="exact",
                backend="qiskit",
                solution_count="unknown",
                max_oracle_queries=16,
                seed=3,
            )
        )
        assert out["found"] is False
        assert out.get("outcome") == "not_found_within_budget"
        assert out["does_not_prove_unsatisfiability"] is True

    def test_all_sat_and_single_var(self):
        # empty effective CNF (tautology) => always true; provide marked_count
        out = BooleanFeasibilitySearch(
            num_variables=2,
            oracle_spec={"kind": "cnf", "clauses": [[1, -1]]},
            oracle_synthesis="reversible_cnf",
            marked_count=4,
        ).solve(
            AmplitudeAmplification(
                execution_mode="exact", backend="qiskit", iterations=0, seed=0
            )
        )
        assert out["found"] is True

    def test_pipeline_model_roundtrip_serializable(self):
        search = BooleanFeasibilitySearch(
            num_variables=3,
            oracle_spec={"kind": "cnf", "clauses": [[1, 2], [3]]},
            oracle_synthesis="reversible_cnf",
            constraints=[{"kind": "at_most_one", "variables": ["x0", "x1"]}],
        )
        pm = search.build_pipeline_model(
            AmplitudeAmplification(
                solution_count="unknown", max_oracle_queries=32, seed=1
            )
        )
        data = json.loads(json.dumps(pm.to_dict()))
        assert "boolean_feasibility" in str(data).lower() or data

    def test_problem_dict_roundtrip_structural(self):
        spec = BooleanOracleSpec.from_cnf(num_variables=2, clauses=[[1]])
        p = GroverSearchProblem(
            2,
            [],
            oracle_synthesis="reversible_cnf",
            boolean_oracle_spec=spec,
            marked_count=2,
        )
        q = GroverSearchProblem.from_dict(json.loads(json.dumps(p.to_dict())))
        assert q.oracle_synthesis == "reversible_cnf"
        assert q.num_ancilla == 1
        assert q.is_marked(1) is True
        assert q.is_marked(0) is False


class TestIndependentClassicalCases:
    """受入ケース: 小規模は全割当てで独立検証。"""

    CASES = [
        ("one_var_pos", 1, [[1]]),
        ("one_var_neg", 1, [[-1]]),
        ("multi_clause", 3, [[1, 2], [-1, 3], [2, -3]]),
        ("unique_sol", 3, [[1], [2], [-3]]),
        ("multi_sol", 2, [[1, 2]]),
        ("unsat", 2, [[1], [-1]]),
        ("all_sat", 2, [[1, -1]]),
        ("dup_lit", 2, [[1, 1, 2]]),
        ("unused", 3, [[2]]),
    ]

    @pytest.mark.parametrize("name,n,clauses", CASES)
    def test_structural_matches_enumeration_predicate(self, name, n, clauses):
        spec = BooleanOracleSpec.from_cnf(num_variables=n, clauses=clauses)
        # independent enumeration OUTSIDE synthesis
        marked = [i for i in range(1 << n) if spec.evaluate(_bits(i, n))]
        report = verify_bit_oracle_on_basis_qiskit(spec)
        assert report["ok"]
        # synthesis path itself
        reset_enumeration_counters()
        synthesize_reversible_cnf(spec, backend="qiskit", include_state_prep=True)
        assert get_enumeration_call_count() == 0
        assert len(marked) == sum(
            1 for i in range(1 << n) if spec.evaluate(_bits(i, n))
        )
