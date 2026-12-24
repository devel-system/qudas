"""Qudas v0.3.15: Grover search / amplitude amplification (aa.grover) and search.boolean_feasibility."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import qudas.algorithms.amplitude_amplification as aa_mod
import qudas.algorithms.amplitude_estimation as ae_mod
from qudas.algorithms import (
    ALGORITHM_CLASS_REGISTRY,
    AmplitudeAmplification,
    IterativeAmplitudeEstimation,
    QdAlgorithm,
)
from qudas.api import catalog, solve
from qudas.application import (
    APPLICATION_ADAPTER_REGISTRY,
    BOOLEAN_ORACLE_REGISTRY,
    ApplicationValidationError,
    BooleanFeasibilitySearch,
    BooleanFeasibilitySearchAdapter,
    assert_boolean_oracle_serializable_input,
    enumerate_marked_states,
    get_application_adapter,
    register_boolean_oracle,
    resolve_boolean_oracle,
)
from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import GroverSearchProblem, get_problem_class, list_problems
from qudas.result.common import QdExperimentResult

BACKENDS = ("qiskit", "pennylane")


def _theory(n: int, m: int, k: int) -> float:
    theta = math.asin(math.sqrt(m / float(1 << n)))
    return math.sin((2 * k + 1) * theta) ** 2


# ---------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------
class TestGroverSearchProblem:
    def test_registered_and_listed(self):
        assert get_problem_class("grover_search") is GroverSearchProblem
        ids = {p["problem_id"] for p in list_problems()}
        assert "grover_search" in ids

    def test_basic_quantities(self):
        p = GroverSearchProblem(4, [3, 9])
        assert p.num_states == 16 and p.num_marked == 2 and p.num_qubits == 5
        assert p.objective_qubit == 4
        assert p.marked_fraction == pytest.approx(2 / 16)
        assert math.sin(p.theta) ** 2 == pytest.approx(2 / 16)
        assert p.index_to_bits(9) == [1, 0, 0, 1]
        assert p.bits_to_index([1, 0, 0, 1]) == 9
        assert p.classical_expected_queries() == pytest.approx(8.0)
        assert p.validate() == []

    @pytest.mark.parametrize(
        "n,marked,expected_k",
        [
            (2, [1], 1),
            (3, [5], 2),
            (4, [7], 3),
            (4, [1, 2, 3, 4], 1),
            (3, [], 0),
            (3, list(range(8)), 0),
        ],
    )
    def test_optimal_iterations(self, n, marked, expected_k):
        p = GroverSearchProblem(n, marked)
        assert p.optimal_iterations() == expected_k
        if 0 < len(marked) < (1 << n):
            assert p.theoretical_success_probability(p.optimal_iterations()) > 0.8

    @pytest.mark.parametrize(
        "n,marked,fragment",
        [
            (0, [], "num_state_qubits"),
            (13, [], "num_state_qubits"),
            (3, [8], "out of range"),
            (3, [-1], "out of range"),
            (3, [1, 1], "Duplicate"),
            (3, [1.5], "must be int"),
            (3, [True], "must be int"),
            (3, "abc", "sequence"),
        ],
    )
    def test_invalid_problems_rejected(self, n, marked, fragment):
        errs = GroverSearchProblem(n, marked).validate()
        assert errs and any(fragment in e for e in errs)

    def test_variable_names_validation(self):
        assert GroverSearchProblem(2, [1], variable_names=["a"]).validate()
        assert GroverSearchProblem(2, [1], variable_names=["a", "a"]).validate()

    def test_to_dict_from_dict_json_roundtrip(self):
        p = GroverSearchProblem(
            3, [6, 1], variable_names=["a", "b", "c"], metadata={"k": "v"}
        )
        data = json.loads(json.dumps(p.to_dict()))
        q = GroverSearchProblem.from_dict(data)
        assert q.marked_states == [1, 6] and q.variable_names == ["a", "b", "c"]
        assert q.metadata == {"k": "v"} and q.to_dict() == p.to_dict()

    def test_invalid_problem_raises_in_circuit_builders(self):
        with pytest.raises(ValueError, match="out of range"):
            GroverSearchProblem(2, [9]).build_state_preparation_circuit()
        with pytest.raises(ValueError, match="Unsupported backend"):
            GroverSearchProblem(2, [1]).build_state_preparation_ir(backend="nope")

    @pytest.mark.parametrize("marked", [[0], [3], [1, 2], [], [0, 1, 2, 3]])
    def test_qiskit_and_pennylane_state_prep_agree(self, marked):
        from qiskit.quantum_info import Statevector

        p = GroverSearchProblem(2, marked)
        a_qc, cost_q = p.build_state_preparation_circuit()
        a_ir, cost_p = p.build_state_preparation_ir(backend="pennylane")
        sv_q = np.asarray(Statevector.from_instruction(a_qc).data)
        sv_p = simulate_ir_statevector_pennylane(a_ir)
        assert abs(np.vdot(sv_q, sv_p)) == pytest.approx(1.0, abs=1e-7)
        assert (
            cost_q["decomposition_sdk"] == "qiskit"
            and cost_p["decomposition_sdk"] == "pennylane"
        )
        assert cost_q["num_marked"] == len(marked)
        assert cost_q["oracle_construction"] == "explicit_marked_state_enumeration"
        assert "no quantum speedup" in cost_q["oracle_construction_note"]


# ---------------------------------------------------------------------------
# Algorithm: reuse, parameters, registry
# ---------------------------------------------------------------------------
class TestAmplitudeAmplificationClass:
    def test_reuses_iqae_grover_builders_without_reimplementation(self):
        for fn in (
            "build_grover_operator_circuit",
            "build_grover_power_circuit",
            "build_grover_operator_ir",
            "build_grover_power_ir",
        ):
            assert getattr(aa_mod, fn) is getattr(ae_mod, fn)

    def test_registration_and_metadata(self):
        assert ALGORITHM_CLASS_REGISTRY["aa.grover"] is AmplitudeAmplification
        alg = AmplitudeAmplification()
        assert alg.algorithm_id == "aa.grover"
        assert alg.compatible_problems == ("grover_search",)
        assert alg.get_parameters() == {
            "backend": "qiskit",
            "iterations": None,
            "execution_mode": "shots",
            "shots": 1024,
            "seed": None,
            "solution_count": "known",
            "max_oracle_queries": None,
            "bbht_lambda": 1.2,
            "oracle_synthesis": None,
            "synthesis_strategy": None,
            "resource_budget": None,
        }
        # IQAE remains untouched
        assert IterativeAmplitudeEstimation.algorithm_id == "qae.iterative"
        assert "qae.iterative" in ALGORITHM_CLASS_REGISTRY

    def test_pennylane_backend_dependencies(self):
        alg = AmplitudeAmplification(backend="pennylane")
        assert alg.required_dependencies == ("pennylane",)
        assert "pennylane" in alg.backend_requirements

    @pytest.mark.parametrize(
        "kwargs,exc",
        [
            ({"backend": "cirq"}, ValueError),
            ({"execution_mode": "sampling"}, ValueError),
            ({"iterations": -1}, ValueError),
            ({"iterations": 1.5}, TypeError),
            ({"iterations": True}, TypeError),
            ({"iterations": 10**6}, ValueError),
            ({"shots": 0}, ValueError),
            ({"seed": -3}, ValueError),
        ],
    )
    def test_invalid_parameters_rejected(self, kwargs, exc):
        with pytest.raises(exc):
            AmplitudeAmplification(**kwargs)

    def test_unknown_and_secret_parameters_rejected(self):
        with pytest.raises(ValueError, match="unknown parameters"):
            AmplitudeAmplification.validate_parameters({"epsilon": 0.1})
        with pytest.raises(ValueError, match="secret"):
            AmplitudeAmplification.validate_parameters({"token": "x"})

    def test_dict_and_pipeline_roundtrip(self):
        alg = AmplitudeAmplification(
            iterations=2, shots=64, execution_mode="exact", seed=3, backend="pennylane"
        )
        alg2 = QdAlgorithm.from_dict(json.loads(json.dumps(alg.to_dict())))
        assert alg2 == alg and isinstance(alg2, AmplitudeAmplification)
        pm = alg.to_pipeline_model()
        assert {n.id: n for n in pm.nodes}["solve"].parameters[
            "algorithm_id"
        ] == "aa.grover"
        assert alg.io_contract.input_contract.data_kind == "grover_search_problem"

    def test_rejects_incompatible_problem(self):
        from qudas.problem.amplitude import AmplitudeEstimationProblem

        with pytest.raises(Exception):
            AmplitudeAmplification(execution_mode="exact").run(
                AmplitudeEstimationProblem([0.5, 0.5], good_states=[1])
            )
        with pytest.raises(ValueError, match="requires GroverSearchProblem"):
            aa_mod.run_amplitude_amplification(object(), {})

    def test_invalid_problem_rejected_by_runner(self):
        with pytest.raises(Exception, match="out of range"):
            AmplitudeAmplification(execution_mode="exact").run(
                GroverSearchProblem(3, [99])
            )

    def test_catalog_entry(self):
        cat = catalog()
        entry = {e["algorithm_id"]: e for e in cat["algorithm_catalog"]}["aa.grover"]
        assert entry["category"] == "amplitude_amplification"
        assert set(entry["supported_backends"]) == {"qiskit", "pennylane"}
        assert "iterations" in entry["typed_parameters"]
        assert entry["compatible_problems"] == ["grover_search"]
        assert any(
            "advantage" in s.lower() for s in entry["constraints_and_limitations"]
        )
        assert "grover_search" in {p["problem_id"] for p in cat["problems"]}

    def test_solve_by_string_id(self):
        res = solve(GroverSearchProblem(3, [5]), "aa.grover", execution_mode="exact")
        assert isinstance(res, QdExperimentResult) and res.status == "ok"
        assert res.algorithm == "aa.grover"
        assert res.solution["candidate_state"] == 5


# ---------------------------------------------------------------------------
# Math: P_k = sin^2((2k+1) theta), exact statevector
# ---------------------------------------------------------------------------
class TestGroverMathExact:
    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        "n,marked",
        [
            (1, [1]),
            (2, [0]),
            (2, [3]),
            (3, [5]),  # M = 1
            (3, [1, 6]),  # M > 1
            (3, [0, 3, 5]),  # M = 3
            (4, [9]),
            (4, [2, 7, 11, 14]),  # M = 4
        ],
    )
    def test_exact_matches_theory_for_all_k(self, backend, n, marked):
        p = GroverSearchProblem(n, marked)
        for k in (0, 1, 2, 3, p.optimal_iterations()):
            res = AmplitudeAmplification(
                execution_mode="exact", backend=backend, iterations=k
            ).run(p)
            sol = res.solution
            theory = _theory(n, len(marked), k)
            assert res.status == "ok"
            assert abs(sol["success_probability"] - theory) < 1e-9
            assert abs(sol["theoretical_success_probability"] - theory) < 1e-9
            assert sol["absolute_error_vs_theory"] < 1e-9
            # flag-qubit marginal equals marked-state probability
            assert abs(sol["objective_qubit_probability"] - theory) < 1e-9
            assert sol["iterations"] == k

    @pytest.mark.parametrize("n,marked", [(3, [5]), (3, [1, 6]), (2, [2])])
    def test_qiskit_and_pennylane_distributions_agree(self, n, marked):
        p = GroverSearchProblem(n, marked)
        k = p.optimal_iterations()
        d = {}
        for backend in BACKENDS:
            res = AmplitudeAmplification(
                execution_mode="exact", backend=backend, iterations=k
            ).run(p)
            d[backend] = res.raw["state_distribution"]
        assert set(d["qiskit"]) == set(d["pennylane"])
        for key in d["qiskit"]:
            assert d["qiskit"][key] == pytest.approx(d["pennylane"][key], abs=1e-9)

    def test_exact_distribution_is_uniform_over_marked_and_normalised(self):
        p = GroverSearchProblem(4, [2, 7, 11, 14])
        res = AmplitudeAmplification(execution_mode="exact").run(p)
        dist = res.sampling_distribution
        assert sum(dist.values()) == pytest.approx(1.0, abs=1e-9)
        marked_probs = [
            dist[format(s, "04b")] for s in p.marked_states if format(s, "04b") in dist
        ]
        assert len(marked_probs) == 4
        assert max(marked_probs) - min(marked_probs) < 1e-9
        unmarked = [v for key, v in dist.items() if int(key, 2) not in p.marked_states]
        assert max(unmarked, default=0.0) <= max(marked_probs)

    def test_k_sweep_matches_theory_curve(self):
        p = GroverSearchProblem(3, [4])
        ks = list(range(0, 5))
        probs = [
            AmplitudeAmplification(execution_mode="exact", iterations=k)
            .run(p)
            .solution["success_probability"]
            for k in ks
        ]
        assert max(abs(a - _theory(3, 1, k)) for a, k in zip(probs, ks)) < 1e-9
        # peak at k_opt = 2, overshoot reduces probability again
        assert int(np.argmax(probs)) == p.optimal_iterations() == 2
        assert probs[4] < probs[2]

    def test_optimal_k_default_gives_high_success(self):
        for n, marked in [(3, [5]), (4, [3]), (4, [1, 2, 3, 4]), (5, [0])]:
            p = GroverSearchProblem(n, marked)
            res = AmplitudeAmplification(execution_mode="exact").run(p)
            assert res.solution["iterations"] == p.optimal_iterations()
            assert res.solution["success_probability"] > 0.9
            assert res.solution["found"] is True
            assert res.feasibility is True

    def test_five_qubit_search_both_backends(self):
        p = GroverSearchProblem(5, [21])
        for backend in BACKENDS:
            res = AmplitudeAmplification(execution_mode="exact", backend=backend).run(p)
            assert abs(res.solution["success_probability"] - _theory(5, 1, 4)) < 1e-9
            assert res.solution["candidate_bits"] == p.index_to_bits(21)

    def test_bit_order_candidate_matches_marked_assignment(self):
        p = GroverSearchProblem(3, [0b110])  # x0=0, x1=1, x2=1
        for backend in BACKENDS:
            sol = (
                AmplitudeAmplification(execution_mode="exact", backend=backend)
                .run(p)
                .solution
            )
            assert sol["candidate_state"] == 6
            assert sol["candidate_bits"] == [0, 1, 1]
            assert sol["candidate_bitstring"] == "110"


# ---------------------------------------------------------------------------
# Edge cases: M = 0, M = N
# ---------------------------------------------------------------------------
class TestGroverEdgeCases:
    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("mode", ["exact", "shots"])
    def test_no_marked_states_returns_not_found(self, backend, mode):
        p = GroverSearchProblem(3, [])
        res = AmplitudeAmplification(
            execution_mode=mode, backend=backend, shots=64, seed=1
        ).run(p)
        assert res.status == "ok"
        sol = res.solution
        assert sol["found"] is False and res.feasibility is False
        assert sol["num_marked"] == 0 and sol["iterations"] == 0
        assert (
            sol["success_probability"] == 0.0
            and sol["theoretical_success_probability"] == 0.0
        )
        assert sol["marked_states_observed"] == []
        assert "M=0" in res.message

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("mode", ["exact", "shots"])
    def test_no_marked_states_with_forced_iterations_stays_zero(self, backend, mode):
        p = GroverSearchProblem(2, [])
        res = AmplitudeAmplification(
            execution_mode=mode, backend=backend, iterations=3, shots=50, seed=2
        ).run(p)
        assert res.solution["success_probability"] == 0.0
        assert res.solution["found"] is False

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("mode", ["exact", "shots"])
    def test_all_states_marked_always_succeeds(self, backend, mode):
        p = GroverSearchProblem(2, [0, 1, 2, 3])
        for k in (0, 1, 2):
            res = AmplitudeAmplification(
                execution_mode=mode, backend=backend, iterations=k, shots=64, seed=4
            ).run(p)
            assert res.solution["success_probability"] == pytest.approx(1.0, abs=1e-9)
            assert res.solution["found"] is True
            assert res.solution["optimal_iterations"] == 0

    def test_single_variable_problem(self):
        for backend in BACKENDS:
            res = AmplitudeAmplification(execution_mode="exact", backend=backend).run(
                GroverSearchProblem(1, [1])
            )
            # N=2, M=1 -> theta = pi/4: P_k = 1/2 for every k (cannot be amplified)
            assert res.solution["candidate_state"] == 1
            assert res.solution["success_probability"] == pytest.approx(0.5, abs=1e-9)

    def test_half_marked_has_constant_probability_half(self):
        p = GroverSearchProblem(3, [0, 1, 2, 3])
        for k in (0, 1, 2, 5):
            sol = (
                AmplitudeAmplification(execution_mode="exact", iterations=k)
                .run(p)
                .solution
            )
            assert sol["success_probability"] == pytest.approx(0.5, abs=1e-9)


# ---------------------------------------------------------------------------
# Shots mode and exact+shots coexistence
# ---------------------------------------------------------------------------
class TestGroverShots:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_shots_frequency_close_to_theory_and_candidate_marked(self, backend):
        p = GroverSearchProblem(3, [5])
        shots = 2000
        res = AmplitudeAmplification(
            execution_mode="shots", backend=backend, shots=shots, seed=7
        ).run(p)
        sol = res.solution
        theory = _theory(3, 1, 2)
        sigma = math.sqrt(theory * (1 - theory) / shots)
        assert abs(sol["success_probability"] - theory) < 6 * sigma + 1e-9
        assert sol["found"] is True and sol["candidate_state"] == 5
        assert sol["probability_kind"] == "empirical_frequency"
        assert res.resources.shots == shots
        assert sum(res.sampling_distribution.values()) == shots

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_shots_multiple_marked_states_observed(self, backend):
        p = GroverSearchProblem(3, [1, 6])
        res = AmplitudeAmplification(
            execution_mode="shots", backend=backend, shots=500, seed=11
        ).run(p)
        assert res.solution["found"] is True
        assert set(res.solution["marked_states_observed"]) == {1, 6}
        assert res.solution["success_probability"] == pytest.approx(1.0, abs=1e-9)

    def test_qiskit_shots_seed_is_reproducible(self):
        p = GroverSearchProblem(3, [5])
        alg = AmplitudeAmplification(
            execution_mode="shots", iterations=1, shots=300, seed=5
        )
        r1, r2 = alg.run(p), alg.run(p)
        assert r1.sampling_distribution == r2.sampling_distribution

    def test_exact_and_shots_agree_within_sampling_error(self):
        p = GroverSearchProblem(4, [3])
        for backend in BACKENDS:
            ex = (
                AmplitudeAmplification(execution_mode="exact", backend=backend)
                .run(p)
                .solution
            )
            sh = (
                AmplitudeAmplification(
                    execution_mode="shots", backend=backend, shots=3000, seed=21
                )
                .run(p)
                .solution
            )
            assert ex["probability_kind"] == "statevector_exact"
            assert sh["probability_kind"] == "empirical_frequency"
            assert abs(ex["success_probability"] - sh["success_probability"]) < 0.05

    def test_exact_mode_does_not_report_shots(self):
        res = AmplitudeAmplification(execution_mode="exact", shots=999).run(
            GroverSearchProblem(2, [1])
        )
        assert res.resources.shots is None
        assert res.parameters["execution_mode"] == "exact"


# ---------------------------------------------------------------------------
# Result / provenance honesty
# ---------------------------------------------------------------------------
class TestResultAndProvenance:
    def test_cost_and_no_advantage_claims(self):
        p = GroverSearchProblem(4, [3])
        res = AmplitudeAmplification(execution_mode="exact").run(p)
        k = res.solution["iterations"]
        extra = res.resources.extra
        assert extra["oracle_applications_per_circuit"] == 2 * k + 1
        assert extra["grover_iterations"] == k
        assert res.resources.num_qubits == 5
        assert res.resources.gate_count and res.resources.circuit_depth
        assert extra["oracle_gate_count"] > 0
        comp = res.raw["classical_comparison"]
        assert comp["quantum_advantage_claimed"] is False
        assert comp["expected_oracle_queries_for_one_solution"] == pytest.approx(16.0)
        assert comp["classical_brute_force_evaluations_to_build_oracle"] == 16
        assert res.provenance["quantum_advantage_claimed"] is False
        assert "advantage" in res.provenance["cost_caveat"]
        assert res.provenance["algorithm_id"] == "aa.grover"

    def test_result_roundtrips_through_json(self):
        res = AmplitudeAmplification(execution_mode="exact", backend="pennylane").run(
            GroverSearchProblem(3, [2])
        )
        json.dumps(res.to_dict(), allow_nan=False)
        back = QdExperimentResult.from_dict(json.loads(json.dumps(res.to_dict())))
        assert back.solution["candidate_state"] == 2

    def test_m0_classical_expected_queries_none(self):
        res = AmplitudeAmplification(execution_mode="exact").run(
            GroverSearchProblem(2, [])
        )
        comp = res.raw["classical_comparison"]
        assert comp["expected_oracle_queries_for_one_solution"] is None
        assert comp["success_probability_with_same_oracle_applications"] is None


# ---------------------------------------------------------------------------
# Boolean oracles
# ---------------------------------------------------------------------------
class TestBooleanOracles:
    def _marked(self, spec, n):
        pred, prov = resolve_boolean_oracle({"oracle_spec": spec}, n)
        assert prov["mode"] == "declarative_spec" and prov["serializable"] is True
        return enumerate_marked_states(pred, n)

    def test_cnf_matches_brute_force(self):
        clauses = [[1, 2], [-1, 3], [-2, -3]]
        marked = self._marked({"kind": "cnf", "clauses": clauses}, 3)
        expected = [
            i
            for i in range(8)
            if all(
                any(((i >> (abs(l) - 1)) & 1) == (1 if l > 0 else 0) for l in c)
                for c in clauses
            )
        ]
        assert marked == expected and len(marked) > 0

    def test_truth_table_states_and_assignments(self):
        assert self._marked({"kind": "truth_table", "marked_states": [6, 1]}, 3) == [
            1,
            6,
        ]
        assert self._marked(
            {"kind": "truth_table", "assignments": [[0, 1, 1], [1, 0, 0]]}, 3
        ) == [1, 6]
        with pytest.raises(ValueError, match="requires"):
            resolve_boolean_oracle({"oracle_spec": {"kind": "truth_table"}}, 3)
        with pytest.raises(ValueError, match="out of range"):
            resolve_boolean_oracle(
                {"oracle_spec": {"kind": "truth_table", "marked_states": [8]}}, 3
            )

    @pytest.mark.parametrize("kind", ["cardinality", "linear_threshold"])
    def test_cardinality_and_linear_threshold(self, kind):
        marked = self._marked({"kind": kind, "relation": "==", "k": 2}, 4)
        assert marked == [i for i in range(16) if bin(i).count("1") == 2]
        marked = self._marked(
            {
                "kind": "linear_threshold",
                "weights": [3, 2, 1],
                "relation": "<=",
                "rhs": 3,
            },
            3,
        )
        assert marked == [
            i
            for i in range(8)
            if 3 * (i & 1) + 2 * ((i >> 1) & 1) + ((i >> 2) & 1) <= 3
        ]

    def test_parity_and_expression(self):
        assert self._marked({"kind": "parity", "parity": 1}, 3) == [
            i for i in range(8) if bin(i).count("1") % 2 == 1
        ]
        assert self._marked(
            {"kind": "parity", "parity": 0, "variables": [0, 2]}, 3
        ) == [i for i in range(8) if (((i >> 0) & 1) + ((i >> 2) & 1)) % 2 == 0]
        expr = {
            "op": "and",
            "args": [
                {"op": "or", "args": [{"var": 0}, {"var": 1}]},
                {
                    "op": "not",
                    "args": [{"op": "and", "args": [{"var": 0}, {"var": 1}]}],
                },
                {"op": "implies", "args": [{"var": 2}, {"var": 0}]},
            ],
        }
        marked = self._marked({"kind": "expression", "expression": expr}, 3)
        expected = []
        for i in range(8):
            x0, x1, x2 = i & 1, (i >> 1) & 1, (i >> 2) & 1
            if (x0 or x1) and not (x0 and x1) and ((not x2) or x0):
                expected.append(i)
        assert marked == expected
        assert self._marked(
            {
                "kind": "expression",
                "expression": {"op": "xor", "args": [{"var": 0}, {"var": 1}]},
            },
            2,
        ) == [1, 2]
        assert self._marked(
            {
                "kind": "expression",
                "expression": {"op": "iff", "args": [{"var": 0}, {"var": 1}]},
            },
            2,
        ) == [0, 3]
        assert self._marked(
            {"kind": "expression", "expression": {"const": True}}, 2
        ) == [0, 1, 2, 3]

    @pytest.mark.parametrize(
        "spec,fragment",
        [
            ({"kind": "unknown"}, "Unsupported declarative oracle_spec kind"),
            ({"kind": "cnf"}, "clauses"),
            ({"kind": "cnf", "clauses": [[0]]}, "invalid"),
            ({"kind": "cnf", "clauses": [[9]]}, "invalid"),
            ({"kind": "cnf", "clauses": [[]]}, "non-empty"),
            ({"kind": "cardinality", "relation": "~", "k": 1}, "relation"),
            ({"kind": "cardinality"}, "rhs"),
            ({"kind": "parity", "parity": 2}, "parity"),
            (
                {
                    "kind": "expression",
                    "expression": {"op": "nand", "args": [{"var": 0}]},
                },
                "Unsupported expression op",
            ),
            ({"kind": "expression", "expression": {"var": 7}}, "out of range"),
            (
                {
                    "kind": "expression",
                    "expression": {"op": "not", "args": [{"var": 0}, {"var": 1}]},
                },
                "exactly 1",
            ),
            (
                {"kind": "cnf", "clauses": [[1]], "eval": "__import__('os')"},
                "Forbidden unsafe key",
            ),
            (
                {"kind": "cnf", "clauses": [[1]], "pickle": "abc"},
                "Forbidden unsafe key",
            ),
        ],
    )
    def test_invalid_declarative_specs_rejected(self, spec, fragment):
        with pytest.raises(ValueError, match=fragment):
            resolve_boolean_oracle({"oracle_spec": spec}, 3)

    def test_expression_depth_limit(self):
        node = {"var": 0}
        for _ in range(80):
            node = {"op": "not", "args": [node]}
        with pytest.raises(ValueError, match="nesting"):
            resolve_boolean_oracle(
                {"oracle_spec": {"kind": "expression", "expression": node}}, 2
            )

    def test_oracle_source_exclusivity_and_missing(self):
        with pytest.raises(ValueError, match="at most one"):
            resolve_boolean_oracle(
                {"oracle_spec": {"kind": "parity"}, "oracle_id": "qudas.bool.parity"}, 2
            )
        with pytest.raises(ValueError, match="Missing oracle definition"):
            resolve_boolean_oracle({}, 2)
        with pytest.raises(ValueError, match="Unregistered boolean oracle_id"):
            resolve_boolean_oracle({"oracle_id": "evil.unknown"}, 2)
        with pytest.raises(TypeError, match="callable"):
            resolve_boolean_oracle({"oracle": "lambda x: True"}, 2)

    def test_registered_id_and_custom_registration(self):
        pred, prov = resolve_boolean_oracle(
            {"oracle_id": "qudas.bool.cnf", "oracle_params": {"clauses": [[1], [-2]]}},
            2,
        )
        assert prov["mode"] == "registered_id" and prov["serializable"] is True
        assert enumerate_marked_states(pred, 2) == [1]

        cid = "test.v0315.only_all_ones"
        try:
            register_boolean_oracle(
                cid,
                lambda params, n: (lambda bits: all(b == 1 for b in bits)),
                overwrite=True,
            )
            pred, _ = resolve_boolean_oracle({"oracle_id": cid}, 3)
            assert enumerate_marked_states(pred, 3) == [7]
            assert_boolean_oracle_serializable_input(
                {"num_variables": 3, "oracle_id": cid}
            )
        finally:
            BOOLEAN_ORACLE_REGISTRY.pop(cid, None)
        with pytest.raises(ValueError, match="unregistered"):
            assert_boolean_oracle_serializable_input(
                {"num_variables": 3, "oracle_id": cid}
            )

    def test_runtime_callable_marked_runtime_only_and_not_serializable(self):
        pred, prov = resolve_boolean_oracle(
            {"oracle": lambda bits: bits[0] == 1 and bits[1] == 0}, 2
        )
        assert prov["mode"] == "runtime_callable" and prov["serializable"] is False
        assert enumerate_marked_states(pred, 2) == [1]
        with pytest.raises(ValueError, match="arbitrary Python callable"):
            assert_boolean_oracle_serializable_input(
                {"num_variables": 2, "oracle": lambda b: True}
            )

    def test_invalid_callable_results_rejected(self):
        with pytest.raises(ValueError, match="must return bool"):
            enumerate_marked_states(lambda bits: "yes", 2)
        with pytest.raises(ValueError, match="must return bool"):
            enumerate_marked_states(lambda bits: 2, 2)
        with pytest.raises(ValueError, match="raised ZeroDivisionError"):
            enumerate_marked_states(lambda bits: 1 / 0, 2)
        assert enumerate_marked_states(lambda bits: np.bool_(bits[0] == 1), 2) == [1, 3]
        assert enumerate_marked_states(lambda bits: int(bits[1]), 2) == [2, 3]

    def test_serializable_input_guard_rejects_unsafe_payloads(self):
        with pytest.raises(ValueError, match="Forbidden unsafe key"):
            assert_boolean_oracle_serializable_input({"oracle_params": {"pickle": "x"}})
        with pytest.raises(ValueError, match="unsupported oracle_spec kind"):
            assert_boolean_oracle_serializable_input({"oracle_spec": {"kind": "magic"}})


# ---------------------------------------------------------------------------
# Application: search.boolean_feasibility
# ---------------------------------------------------------------------------
CNF_SPEC = {"kind": "cnf", "clauses": [[1, 2], [-1, 3], [-2, -3]]}


def _cnf_satisfied(bits):
    return all(
        any((bits[abs(l) - 1] == 1) == (l > 0) for l in c) for c in CNF_SPEC["clauses"]
    )


class TestBooleanFeasibilitySearchApplication:
    def test_adapter_registered_and_catalog(self):
        assert (
            APPLICATION_ADAPTER_REGISTRY["search.boolean_feasibility"]
            is BooleanFeasibilitySearchAdapter
        )
        adapter = get_application_adapter("search.boolean_feasibility")
        assert adapter.default_algorithm == "aa.grover"
        assert adapter.problem_id == "grover_search"
        entry = {e["adapter_id"]: e for e in catalog()["application_catalog"]}[
            "search.boolean_feasibility"
        ]
        assert entry["supported_algorithms"] == ["aa.grover"]
        assert set(entry["supported_backends"]) == {"qiskit", "pennylane"}
        assert entry["persistence"]["supports_pipeline_json"] is True
        assert any("advantage" in s for s in entry["constraints_and_limitations"])
        assert entry["io_contract"]["problem"]["data_kind"] == "grover_search_problem"
        assert any(
            i["id"] == "aa.grover.quantum_counting"
            for i in catalog()["partial_or_unimplemented"]
        )

    def test_applications_namespace_exports(self):
        import qudas.applications as apps

        assert apps.BooleanFeasibilitySearch is BooleanFeasibilitySearch
        assert apps.BooleanFeasibilitySearchAdapter is BooleanFeasibilitySearchAdapter
        assert "BooleanFeasibilitySearch" in apps.__all__

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("mode", ["exact", "shots"])
    def test_cnf_search_finds_feasible_assignment(self, backend, mode):
        app = BooleanFeasibilitySearch(
            variable_names=["a", "b", "c"], oracle_spec=CNF_SPEC, name="cnf3"
        )
        out = app.solve(backend=backend, execution_mode=mode, shots=400, seed=9)
        brute = [
            i for i in range(8) if _cnf_satisfied([(i >> j) & 1 for j in range(3)])
        ]
        assert out["num_marked"] == len(brute) and out["num_states"] == 8
        assert out["found"] is True and out["is_feasible"] is True
        bits = [out["assignment"][n] for n in ("a", "b", "c")]
        assert _cnf_satisfied(bits)
        assert out["assignment_bits"] == bits
        assert out["success_probability"] > 0.8
        assert (
            abs(
                out["theoretical_success_probability"]
                - _theory(3, len(brute), out["iterations"])
            )
            < 1e-9
        )
        assert out["quantum_advantage_claimed"] is False
        assert out["oracle_provenance"]["mode"] == "declarative_spec"
        assert (
            out["oracle_construction"]["method"] == "classical_exhaustive_enumeration"
        )
        assert out["oracle_construction"]["num_classical_oracle_evaluations"] == 8
        assert out["evaluation"]["algorithm"] == "aa.grover"
        assert (
            out["cost_breakdown"]["classical_oracle_evaluations_for_construction"] == 8
        )
        adapter = get_application_adapter("search.boolean_feasibility")
        assert adapter.validate_output(out) == []

    def test_exact_mode_probability_matches_theory_to_1e9(self):
        out = BooleanFeasibilitySearch(
            4, oracle_spec={"kind": "cardinality", "relation": "==", "k": 2}
        ).solve(execution_mode="exact", backend="pennylane")
        assert out["num_marked"] == 6
        assert out["probability_kind"] == "statevector_exact"
        assert (
            abs(out["success_probability"] - out["theoretical_success_probability"])
            < 1e-9
        )
        assert sum(out["assignment_bits"]) == 2

    def test_single_solution_registered_oracle(self):
        out = BooleanFeasibilitySearch(
            3, oracle_id="qudas.bool.truth_table", oracle_params={"marked_states": [5]}
        ).solve(execution_mode="exact")
        assert out["num_marked"] == 1 and out["assignment_bits"] == [1, 0, 1]
        assert out["iterations"] == 2 and out["success_probability"] == pytest.approx(
            0.9453125, abs=1e-9
        )
        assert out["oracle_provenance"]["mode"] == "registered_id"

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_unsatisfiable_oracle_m0(self, backend):
        spec = {"kind": "cnf", "clauses": [[1], [-1]]}
        out = BooleanFeasibilitySearch(2, oracle_spec=spec).solve(
            backend=backend, execution_mode="exact"
        )
        assert out["num_marked"] == 0
        assert out["found"] is False and out["is_feasible"] is False
        assert out["assignment"] is None and out["assignment_bits"] is None
        assert out["success_probability"] == 0.0
        assert out["marked_assignments_sample"] == []
        assert any("M=0" in n for n in out["notes"])
        assert (
            get_application_adapter("search.boolean_feasibility").validate_output(out)
            == []
        )

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_tautology_oracle_m_equals_n(self, backend):
        out = BooleanFeasibilitySearch(
            3, oracle_spec={"kind": "expression", "expression": {"const": True}}
        ).solve(backend=backend, execution_mode="shots", shots=50, seed=3)
        assert out["num_marked"] == 8 and out["found"] is True
        assert out["success_probability"] == pytest.approx(1.0)
        assert out["iterations"] == 0
        assert any("M=N" in n for n in out["notes"])

    def test_different_iterations_pass_through(self):
        app = BooleanFeasibilitySearch(
            3, oracle_spec={"kind": "truth_table", "marked_states": [2]}
        )
        for k in (0, 1, 2, 3):
            out = app.solve(execution_mode="exact", iterations=k)
            assert out["iterations"] == k
            assert abs(out["success_probability"] - _theory(3, 1, k)) < 1e-9
        assert out["optimal_iterations"] == 2

    def test_runtime_callable_runs_in_memory_but_pipeline_refused(self):
        app = BooleanFeasibilitySearch(
            3, oracle=lambda bits: bits[0] == 1 and bits[1] == 1 and bits[2] == 0
        )
        out = app.solve(execution_mode="exact")
        assert out["assignment_bits"] == [1, 1, 0]
        assert out["oracle_provenance"]["mode"] == "runtime_callable"
        assert out["oracle_provenance"]["serializable"] is False
        with pytest.raises(
            ApplicationValidationError, match="arbitrary Python callable"
        ):
            app.build_pipeline_model()

    def test_invalid_oracles_rejected_with_application_errors(self):
        with pytest.raises(
            ApplicationValidationError, match="Unsupported declarative oracle_spec kind"
        ):
            BooleanFeasibilitySearch(3, oracle_spec={"kind": "bogus"})
        with pytest.raises(
            ApplicationValidationError, match="Unregistered boolean oracle_id"
        ):
            BooleanFeasibilitySearch(3, oracle_id="untrusted.nope")
        with pytest.raises(ApplicationValidationError, match="Forbidden unsafe key"):
            BooleanFeasibilitySearch(
                3, oracle_spec={"kind": "cnf", "clauses": [[1]], "eval": "1+1"}
            )
        with pytest.raises(
            ApplicationValidationError, match="Missing oracle definition"
        ):
            BooleanFeasibilitySearch(3)
        with pytest.raises(ApplicationValidationError, match="at most one"):
            BooleanFeasibilitySearch(
                2, oracle_spec={"kind": "parity"}, oracle_id="qudas.bool.parity"
            )
        with pytest.raises(ApplicationValidationError, match="requires 'oracle_id'"):
            BooleanFeasibilitySearch(
                2, oracle_spec={"kind": "parity"}, oracle_params={"parity": 1}
            )

    @pytest.mark.parametrize("n", [0, 13, -1])
    def test_invalid_num_variables_rejected(self, n):
        with pytest.raises(ApplicationValidationError):
            BooleanFeasibilitySearch(n, oracle_spec={"kind": "parity"})
        with pytest.raises(ApplicationValidationError, match="num_variables"):
            BooleanFeasibilitySearch()

    def test_variable_name_validation(self):
        with pytest.raises(ApplicationValidationError, match="unique"):
            BooleanFeasibilitySearch(
                variable_names=["a", "a"], oracle_spec={"kind": "parity"}
            )
        adapter = BooleanFeasibilitySearchAdapter()
        errs = adapter.validate_input(
            {
                "num_variables": 3,
                "variable_names": ["a", "b"],
                "oracle_spec": {"kind": "parity"},
            }
        )
        assert any("variable_names length" in e for e in errs)
        assert adapter.validate_input({}) != []

    @pytest.mark.parametrize(
        "bad",
        [lambda bits: "maybe", lambda bits: 5, lambda bits: 1 / 0],
    )
    def test_invalid_runtime_oracle_behaviour_rejected_on_problem_build(self, bad):
        app = BooleanFeasibilitySearch(2, oracle=bad)
        with pytest.raises(ApplicationValidationError, match="Invalid oracle"):
            app.to_problem()
        with pytest.raises(ApplicationValidationError):
            app.solve(execution_mode="exact")

    def test_to_problem_builds_grover_problem_with_provenance(self):
        p = BooleanFeasibilitySearch(
            3, oracle_spec=CNF_SPEC, variable_names=["a", "b", "c"]
        ).to_problem()
        assert isinstance(p, GroverSearchProblem) and p.problem_id == "grover_search"
        assert p.variable_names == ["a", "b", "c"]
        assert p.metadata["oracle_provenance"]["spec_kind"] == "cnf"
        json.dumps(p.to_dict(), allow_nan=False)

    def test_algorithm_instance_and_string_id_both_supported(self):
        app = BooleanFeasibilitySearch(
            3, oracle_spec={"kind": "truth_table", "marked_states": [7]}
        )
        out1 = app.solve(AmplitudeAmplification(execution_mode="exact"))
        out2 = app.solve("aa.grover", execution_mode="exact")
        assert out1["assignment_bits"] == out2["assignment_bits"] == [1, 1, 1]

    def test_pipeline_json_roundtrip(self, tmp_path):
        app = BooleanFeasibilitySearch(
            variable_names=["a", "b", "c"], oracle_spec=CNF_SPEC, name="cnf_pipeline"
        )
        pm = app.build_pipeline_model(
            AmplitudeAmplification(execution_mode="exact", backend="pennylane", seed=1)
        )
        assert pm.execution_requirements["oracle_serializable"] is True
        assert pm.execution_requirements["required_oracle_ids"] == []
        path = tmp_path / "grover_pipeline.json"
        pm.save(path)
        text = path.read_text(encoding="utf-8")
        assert "pickle" not in text.lower() and "__code__" not in text
        loaded = QdPipelineModel.load(path)
        out1 = pm.run(app.app_input)
        out2 = loaded.run(app.app_input)
        assert out1["assignment_bits"] == out2["assignment_bits"]
        assert out1["success_probability"] == pytest.approx(
            out2["success_probability"], abs=1e-9
        )
        assert (
            out2["found"] is True and out2["oracle_provenance"]["serializable"] is True
        )

    def test_pipeline_with_registered_oracle_id_records_requirement(self, tmp_path):
        app = BooleanFeasibilitySearch(
            3, oracle_id="qudas.bool.truth_table", oracle_params={"marked_states": [3]}
        )
        pm = app.build_pipeline_model(execution_mode="exact")
        assert pm.execution_requirements["required_oracle_ids"] == [
            "qudas.bool.truth_table"
        ]
        path = tmp_path / "p.json"
        pm.save(path)
        out = QdPipelineModel.load(path).run(app.app_input)
        assert out["assignment_bits"] == [1, 1, 0]

    def test_default_pipeline_model_uses_aa_grover(self):
        app = BooleanFeasibilitySearch(
            2, oracle_spec={"kind": "truth_table", "marked_states": [1]}
        )
        pm = app.build_pipeline_model()
        solve_node = {n.id: n for n in pm.nodes}["solve"]
        assert solve_node.parameters["algorithm_id"] == "aa.grover"

    def test_default_algorithm_execute_via_adapter(self):
        adapter = BooleanFeasibilitySearchAdapter()
        out = adapter.execute(
            {
                "num_variables": 2,
                "oracle_spec": {"kind": "truth_table", "marked_states": [2]},
            },
            execution_mode="exact",
        )
        assert out["assignment_bits"] == [0, 1]

    def test_brute_force_cross_check_over_random_truth_tables(self):
        rng = np.random.default_rng(15)
        for _ in range(4):
            n = 3
            m = int(rng.integers(1, 5))
            marked = sorted(int(x) for x in rng.choice(8, size=m, replace=False))
            out = BooleanFeasibilitySearch(
                n, oracle_spec={"kind": "truth_table", "marked_states": marked}
            ).solve(execution_mode="exact", backend="qiskit")
            assert out["num_marked"] == m
            assert (
                abs(out["success_probability"] - _theory(n, m, out["iterations"]))
                < 1e-9
            )
            state = sum(b << j for j, b in enumerate(out["assignment_bits"]))
            assert state in marked


def test_iqae_unchanged_smoke():
    """IQAE の既存 API は変更されておらず、同じ Grover ビルダーで動作する。"""
    from qudas.problem.amplitude import AmplitudeEstimationProblem

    prob = AmplitudeEstimationProblem([0.75, 0.25], good_states=[1])
    res = IterativeAmplitudeEstimation(
        epsilon=0.1, execution_mode="exact", compare_classical_mc=False
    ).run(prob)
    assert res.status == "ok"
    assert abs(res.solution["estimated_probability"] - 0.25) <= 0.1


def test_all_exact_enumeration_pairs_cover_all_small_instances():
    """n=2 の全マーク集合 (2^4=16 通り) で P_k が理論式と一致する。"""
    for mask in range(16):
        marked = [i for i in range(4) if (mask >> i) & 1]
        p = GroverSearchProblem(2, marked)
        for k in (0, 1, 2):
            sol = (
                AmplitudeAmplification(execution_mode="exact", iterations=k)
                .run(p)
                .solution
            )
            assert abs(sol["success_probability"] - _theory(2, len(marked), k)) < 1e-9
