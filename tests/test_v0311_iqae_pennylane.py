"""Qudas v0.3.11 Phase C tests: IQAE PennyLane backend, math & statistical audit, and E2E."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.algorithms.amplitude_estimation import (
    build_grover_operator_circuit,
    build_grover_operator_ir,
    build_grover_power_circuit,
    build_grover_power_ir,
    invert_gate_ir,
)
from qudas.application.probability import (
    ProbabilityEstimation,
    ProbabilityEstimationAdapter,
)
from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane
from qudas.problem.amplitude import AmplitudeEstimationProblem


def _qiskit_sv_for_prob(qc) -> np.ndarray:
    from qiskit.quantum_info import Statevector

    return np.asarray(Statevector.from_instruction(qc).data, dtype=complex)


class TestIQAEGateIRMathAndBitOrder:
    @pytest.mark.parametrize(
        "probs,good_states,payoffs",
        [
            ([0.7, 0.3], [1], None),
            ([0.7, 0.3], [0], None),
            ([0.4, 0.25, 0.2, 0.15], [1, 2], None),
            ([0.4, 0.25, 0.2, 0.15], [0, 3], None),
            ([0.1, 0.2, 0.15, 0.05, 0.2, 0.1, 0.12, 0.08], [2, 5, 7], None),
            ([0.4, 0.25, 0.2, 0.15], None, [0.0, 2.0, 5.0, 10.0]),
            ([0.55, 0.45], None, [1.5, 4.5]),
        ],
    )
    def test_state_prep_and_grover_powers_match_qiskit_and_analytic(
        self, probs, good_states, payoffs
    ):
        prob = AmplitudeEstimationProblem(
            probabilities=probs,
            good_states=good_states,
            payoffs=payoffs,
        )
        obj_q = prob.objective_qubit
        a_exact = prob.exact_probability()
        theta = math.asin(math.sqrt(a_exact))

        a_qc, qk_cost = prob.build_state_preparation_circuit()
        q_qc = build_grover_operator_circuit(a_qc, obj_q)

        a_ir, pl_cost = prob.build_state_preparation_ir(backend="pennylane")
        q_ir = build_grover_operator_ir(a_ir, obj_q, backend="pennylane")

        assert qk_cost["decomposition_sdk"] == "qiskit"
        assert pl_cost["decomposition_sdk"] == "pennylane"
        assert pl_cost["num_total_qubits"] == prob.num_qubits

        # A |0> and Q^k A |0> up to global phase + exact P_k = sin^2((2k+1)*theta)
        for k in (0, 1, 2, 4):
            qc_k = build_grover_power_circuit(
                a_qc, q_qc, k, obj_q, measure_objective=False
            )
            ir_k = build_grover_power_ir(a_ir, q_ir, k, obj_q, measure_objective=False)

            sv_qk = _qiskit_sv_for_prob(qc_k)
            sv_pl = simulate_ir_statevector_pennylane(ir_k)

            # Up to global phase fidelity == 1.0
            overlap = abs(np.vdot(sv_qk, sv_pl))
            assert overlap == pytest.approx(1.0, abs=1e-7)

            # Marginal P(obj_q == 1)
            p1_pl = sum(
                float(abs(sv_pl[idx]) ** 2)
                for idx in range(len(sv_pl))
                if (idx >> obj_q) & 1
            )
            p1_analytic = math.sin((2 * k + 1) * theta) ** 2
            assert p1_pl == pytest.approx(p1_analytic, abs=1e-8)

    def test_edge_cases_zero_and_one_amplitude(self):
        # a = 0.0
        p_zero = AmplitudeEstimationProblem(probabilities=[0.6, 0.4], good_states=[])
        res_zero = IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.02, seed=1
        ).run(p_zero)
        assert res_zero.status == "ok"
        assert res_zero.solution["exact_probability"] == pytest.approx(0.0, abs=1e-12)
        assert res_zero.solution["estimated_probability"] <= 0.02

        # a = 1.0
        p_one = AmplitudeEstimationProblem(probabilities=[1.0, 0.0], good_states=[0])
        res_one = IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.02, seed=1
        ).run(p_one)
        assert res_one.status == "ok"
        assert res_one.solution["exact_probability"] == pytest.approx(1.0, abs=1e-12)
        assert res_one.solution["estimated_probability"] >= 0.98

    def test_invert_gate_ir_rejects_unsupported_gate(self):
        from qudas.gate.ir import QdGateIR

        with pytest.raises(ValueError, match="Unsupported gate"):
            invert_gate_ir(QdGateIR(gate="measure", targets=[0], clbits=[0]))


class TestIQAEPennylaneExecutionAndAudit:
    def test_exact_mode_qiskit_vs_pennylane_equivalence(self):
        prob = AmplitudeEstimationProblem(
            probabilities=[0.5, 0.25, 0.15, 0.10],
            good_states=[2, 3],
        )
        res_qk = IterativeAmplitudeEstimation(
            backend="qiskit",
            execution_mode="exact",
            epsilon=0.02,
            confidence=0.95,
            seed=7,
        ).run(prob)
        res_pl = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="exact",
            epsilon=0.02,
            confidence=0.95,
            seed=7,
        ).run(prob)

        assert res_qk.backend == "qiskit_statevector"
        assert res_pl.backend == "pennylane_exact"
        assert res_qk.solution["estimated_probability"] == pytest.approx(
            res_pl.solution["estimated_probability"], abs=1e-9
        )
        assert res_pl.solution["exact_within_ci"] is True
        assert (
            res_pl.provenance["sdk_circuit_provenance"]["decomposition_sdk"]
            == "pennylane"
        )
        assert (
            res_qk.provenance["sdk_circuit_provenance"]["decomposition_sdk"] == "qiskit"
        )

    def test_shots_mode_pennylane_and_statistical_audit(self):
        prob = AmplitudeEstimationProblem(
            probabilities=[0.55, 0.25, 0.12, 0.08],
            good_states=[1, 3],  # a = 0.33
        )
        alg = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.04,
            confidence=0.95,
            shots=120,
            seed=42,
        )
        assert alg.required_dependencies == ("pennylane", "scipy")
        res = alg.run(prob)
        assert res.status == "ok"
        assert res.backend == "pennylane_shots"
        assert res.solution["exact_within_ci"] is True
        assert res.solution["estimation_error_bound"] <= 0.04 + 1e-12
        assert abs(res.solution["estimated_probability"] - 0.33) <= 0.05

        audit = res.provenance["statistical_audit"]
        assert audit["ci_method"] == "beta_binomial_martingale_cs"
        assert (
            audit["alpha_allocation_policy"]
            == "ville_martingale_cs_plus_epoch_bonferroni"
        )
        assert audit["overall_coverage_guaranteed"] is True
        assert audit["alpha_per_epoch"] == pytest.approx(
            0.05 / float(audit["epoch_budget"])
        )
        assert audit["distinct_k_epochs_used"] <= audit["epoch_budget"]
        assert res.provenance["provider_job_metadata"]["provider"] == "pennylane"

        # Legacy unadjusted mode explicitly marks overall_coverage_guaranteed=False
        res_legacy = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.04,
            confidence=0.95,
            shots=120,
            seed=42,
            ci_method="clopper_pearson_bonferroni",
        ).run(prob)
        legacy_audit = res_legacy.provenance["statistical_audit"]
        assert legacy_audit["ci_method"] == "clopper_pearson_exact_binomial"
        assert legacy_audit["alpha_allocation_policy"] == "bonferroni_max_iterations"
        assert legacy_audit["alpha_per_iteration"] == pytest.approx(0.05 / 30.0)
        assert legacy_audit["overall_coverage_guaranteed"] is False
        assert "sequential peeking" in legacy_audit["overall_adaptive_ci_caveat"]

    def test_pennylane_backend_runs_without_qiskit_available(self, monkeypatch):
        """PennyLane IQAE must NOT import or depend on qiskit at runtime."""
        monkeypatch.setitem(sys.modules, "qiskit", None)
        monkeypatch.setitem(sys.modules, "qiskit_aer", None)

        prob = AmplitudeEstimationProblem(
            probabilities=[0.6, 0.2, 0.15, 0.05],
            good_states=[2, 3],
        )
        res = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.05,
            shots=80,
            seed=11,
        ).run(prob)
        assert res.status == "ok"
        assert res.backend == "pennylane_shots"
        assert res.solution["exact_within_ci"] is True

    def test_unknown_backend_rejected(self):
        with pytest.raises(ValueError, match="backend must be 'qiskit' or 'pennylane'"):
            IterativeAmplitudeEstimation(backend="cirq")


class TestProbabilityEstimationThreeDomainSwitching:
    @pytest.mark.parametrize(
        "domain,outcomes",
        [
            (
                "failure_probability",
                [
                    {"label": "normal", "probability": 0.72, "is_event": False},
                    {"label": "degraded", "probability": 0.18, "is_event": False},
                    {"label": "minor_fault", "probability": 0.07, "is_event": True},
                    {"label": "critical_fault", "probability": 0.03, "is_event": True},
                ],
            ),
            (
                "stockout_probability",
                [
                    {"label": "surplus", "probability": 0.45, "is_event": False},
                    {"label": "balanced", "probability": 0.35, "is_event": False},
                    {"label": "low_stock", "probability": 0.12, "is_event": True},
                    {"label": "stockout", "probability": 0.08, "is_event": True},
                ],
            ),
            (
                "expected_loss",
                [
                    {"label": "no_loss", "probability": 0.65, "loss": 0.0},
                    {"label": "small_loss", "probability": 0.20, "loss": 100.0},
                    {"label": "medium_loss", "probability": 0.10, "loss": 350.0},
                    {"label": "large_loss", "probability": 0.05, "loss": 800.0},
                ],
            ),
        ],
    )
    def test_qiskit_vs_pennylane_backend_switch_preserves_schema(
        self, domain, outcomes
    ):
        app = ProbabilityEstimation(outcomes=outcomes, domain=domain)
        out_qk = app.solve(
            backend="qiskit", execution_mode="shots", epsilon=0.04, shots=100, seed=19
        )
        out_pl = app.solve(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.04,
            shots=100,
            seed=19,
        )

        adapter = ProbabilityEstimationAdapter()
        assert set(adapter.output_schema["required"]).issubset(out_qk.keys())
        assert set(adapter.output_schema["required"]).issubset(out_pl.keys())

        assert out_qk["domain"] == out_pl["domain"] == domain
        assert out_qk["evaluation"]["backend"] == "qiskit_aer"
        assert out_pl["evaluation"]["backend"] == "pennylane_shots"
        assert out_qk["cost_breakdown"]["decomposition_sdk"] == "qiskit"
        assert out_pl["cost_breakdown"]["decomposition_sdk"] == "pennylane"
        assert out_qk["exact_within_ci"] is True
        assert out_pl["exact_within_ci"] is True
        assert (
            abs(out_qk["estimated_probability"] - out_pl["estimated_probability"])
            <= 0.08
        )

        # Exact expected loss check when applicable
        if domain == "expected_loss":
            assert out_pl["estimated_expected_loss"] is not None
            assert out_pl["exact_expected_loss"] == pytest.approx(95.0, abs=1e-9)
            assert abs(out_pl["estimated_expected_loss"] - 95.0) <= 60.0

    def test_pennylane_iqae_3layer_pipeline_save_load(self, tmp_path):
        from qudas.pipeline.model import QdPipelineModel

        outcomes = [
            {"label": "ok", "probability": 0.70, "is_event": False},
            {"label": "fault", "probability": 0.30, "is_event": True},
        ]
        app = ProbabilityEstimation(outcomes=outcomes, domain="failure_probability")
        alg = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.05,
            shots=80,
            seed=23,
        )
        pm = app.build_pipeline_model(alg)
        assert "pennylane" in pm.dependencies
        save_path = tmp_path / "iqae_pennylane_pipeline.json"
        pm.save(save_path)
        loaded = QdPipelineModel.load(save_path)

        out1 = pm.run(app.app_input)
        out2 = loaded.run(app.app_input)
        assert out1["evaluation"]["backend"] == "pennylane_shots"
        assert out2["evaluation"]["backend"] == "pennylane_shots"
        assert out1["estimated_probability"] == pytest.approx(
            out2["estimated_probability"], abs=1e-12
        )
        assert out1["exact_within_ci"] is True


class TestIQAEStatisticalAudit:
    def test_clopper_pearson_single_round_empirical_coverage(self):
        from qudas.algorithms.amplitude_estimation import _clopper_pearson_ci

        rng = np.random.default_rng(2026)
        alpha_per_iter = (
            0.05 / 30.0
        )  # Bonferroni allocation at confidence=0.95, max_iterations=30
        trials = 400
        shots = 100
        for p_true in (0.05, 0.25, 0.50, 0.85):
            hits_arr = rng.binomial(shots, p_true, size=trials)
            covered = 0
            for h in hits_arr:
                lo, hi = _clopper_pearson_ci(int(h), shots, alpha_per_iter)
                if lo <= p_true <= hi:
                    covered += 1
            assert covered / trials >= 1.0 - alpha_per_iter - 0.01

    def test_pennylane_multi_seed_empirical_iqae_coverage(self):
        prob = AmplitudeEstimationProblem(
            probabilities=[0.55, 0.25, 0.12, 0.08],
            good_states=[1, 3],
        )
        covered = 0
        seeds = [101, 102, 103, 104, 105, 106, 107, 108]
        for s in seeds:
            res = IterativeAmplitudeEstimation(
                backend="pennylane",
                execution_mode="shots",
                epsilon=0.05,
                confidence=0.95,
                shots=80,
                seed=s,
            ).run(prob)
            if res.solution["exact_within_ci"]:
                covered += 1
        assert covered / len(seeds) >= 0.85
