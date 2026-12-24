"""Qudas v0.3.12 (A1): IQAE Statistical Guarantee, Martingale CS, and Monte Carlo Audit."""

from __future__ import annotations

import math
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.algorithms.amplitude_estimation import (
    _beta_binomial_martingale_cs,
    _clopper_pearson_ci,
    _compute_epoch_budget,
    _find_next_k,
    _resolve_half_circle_and_base_period,
)
from qudas.applications import ProbabilityEstimation
from qudas.problem import AmplitudeEstimationProblem
from qudas.result.visualize import visualize_experiment_result


def simulate_iqae_binomial_trials(
    a_true: float,
    *,
    epsilon: float = 0.02,
    confidence: float = 0.95,
    shots: int = 50,
    max_iterations: int = 30,
    ci_method: str = "martingale_cs",
    n_trials: int = 200,
    seed: int = 2026,
) -> Dict[str, float]:
    """Run exact-Grover-law adaptive IQAE Monte Carlo trials for empirical coverage audit."""
    rng = np.random.default_rng(seed)
    theta_true = math.asin(math.sqrt(max(0.0, min(1.0, a_true))))
    alpha = 1.0 - confidence
    epoch_budget = _compute_epoch_budget(epsilon, max_iterations, r=2.0)
    alpha_per_epoch = alpha / float(epoch_budget)
    alpha_per_iter = alpha / float(max(max_iterations, 1))

    covered_final = 0
    covered_always = 0
    reached_eps = 0
    total_queries = 0
    max_epochs_seen = 0
    pooled_trials = 0

    for _ in range(n_trials):
        theta_min, theta_max = 0.0, math.pi / 2.0
        k_cur = 0
        upper = True
        accum_k = None
        accum_hits = 0
        accum_shots = 0
        epochs_used = 0
        always_in = True
        trial_pooled = False
        hw = 0.5

        for it in range(max_iterations):
            if it == 0:
                k_next, upper = 0, True
            elif ci_method == "martingale_cs" and epochs_used >= epoch_budget:
                k_next = k_cur
                upper, _, _ = _resolve_half_circle_and_base_period(
                    k_next, theta_min, theta_max
                )
            else:
                k_next, upper = _find_next_k(k_cur, theta_min, theta_max, upper)

            p_true_k = math.sin((2 * k_next + 1) * theta_true) ** 2
            hits = int(rng.binomial(shots, p_true_k))
            total_queries += (2 * k_next + 1) * shots

            if accum_k == k_next:
                accum_hits += hits
                accum_shots += shots
                trial_pooled = True
            else:
                epochs_used += 1
                accum_k = k_next
                accum_hits = hits
                accum_shots = shots
            k_cur = k_next

            if ci_method == "martingale_cs":
                p_lo, p_hi = _beta_binomial_martingale_cs(
                    accum_hits, accum_shots, alpha_per_epoch
                )
            elif ci_method == "naive_unadjusted_cp":
                p_lo, p_hi = _clopper_pearson_ci(accum_hits, accum_shots, alpha)
            else:
                p_lo, p_hi = _clopper_pearson_ci(
                    accum_hits, accum_shots, alpha_per_iter
                )

            K_val = 4 * k_cur + 2
            upper, base_period, _ = _resolve_half_circle_and_base_period(
                k_cur, theta_min, theta_max
            )
            cos_lo = max(-1.0, min(1.0, 1.0 - 2.0 * p_lo))
            cos_hi = max(-1.0, min(1.0, 1.0 - 2.0 * p_hi))
            if upper:
                phi_lo, phi_hi = math.acos(cos_lo), math.acos(cos_hi)
            else:
                phi_lo = 2.0 * math.pi - math.acos(cos_hi)
                phi_hi = 2.0 * math.pi - math.acos(cos_lo)

            cand_min = (base_period + phi_lo) / K_val
            cand_max = (base_period + phi_hi) / K_val
            new_min = max(theta_min, cand_min)
            new_max = min(theta_max, cand_max)
            if new_min <= new_max + 1e-12:
                theta_min = max(0.0, new_min)
                theta_max = min(math.pi / 2.0, max(theta_min, new_max))

            a_lo = math.sin(theta_min) ** 2
            a_hi = math.sin(theta_max) ** 2
            if not (a_lo - 1e-11 <= a_true <= a_hi + 1e-11):
                always_in = False
            hw = 0.5 * (a_hi - a_lo)
            if hw <= epsilon:
                break

        a_lo = math.sin(theta_min) ** 2
        a_hi = math.sin(theta_max) ** 2
        if a_lo - 1e-11 <= a_true <= a_hi + 1e-11:
            covered_final += 1
        if always_in:
            covered_always += 1
        if hw <= epsilon:
            reached_eps += 1
        if trial_pooled:
            pooled_trials += 1
        max_epochs_seen = max(max_epochs_seen, epochs_used)

    return {
        "final_coverage": covered_final / float(n_trials),
        "simultaneous_coverage": covered_always / float(n_trials),
        "reached_epsilon_rate": reached_eps / float(n_trials),
        "mean_oracle_queries": total_queries / float(n_trials),
        "max_epochs_used": float(max_epochs_seen),
        "epoch_budget": float(epoch_budget),
        "pooled_trial_rate": pooled_trials / float(n_trials),
    }


class TestIQAEMathematicalPrimitives:
    def test_martingale_cs_boundaries_and_monotonicity(self):
        # s=0 -> lower=0.0, upper<1.0
        lo0, hi0 = _beta_binomial_martingale_cs(0, 100, 0.05)
        assert lo0 == 0.0
        assert 0.0 < hi0 < 0.2

        # s=n -> upper=1.0, lower>0.0
        lo1, hi1 = _beta_binomial_martingale_cs(100, 100, 0.05)
        assert 0.8 < lo1 < 1.0
        assert hi1 == 1.0

        # Symmetry
        lo_a, hi_a = _beta_binomial_martingale_cs(20, 100, 0.05)
        lo_b, hi_b = _beta_binomial_martingale_cs(80, 100, 0.05)
        assert lo_a == pytest.approx(1.0 - hi_b, abs=1e-10)
        assert hi_a == pytest.approx(1.0 - lo_b, abs=1e-10)

        # Single shot edge case (shots=1) stays valid
        lo_s1, hi_s1 = _beta_binomial_martingale_cs(1, 1, 0.05)
        assert 0.0 <= lo_s1 < 1.0 and hi_s1 == 1.0

        # Tighter alpha yields wider interval
        lo_w, hi_w = _beta_binomial_martingale_cs(40, 100, 0.005)
        lo_n, hi_n = _beta_binomial_martingale_cs(40, 100, 0.05)
        assert lo_w <= lo_n and hi_w >= hi_n

    def test_sequential_peeking_martingale_vs_unadjusted_cp(self):
        """Under pure same-k adaptive peeking, martingale CS maintains >= 1-alpha
        while naive fixed-sample Clopper-Pearson collapses below nominal 1-alpha.
        """
        rng = np.random.default_rng(77)
        alpha = 0.05
        p_true = 0.45
        n_trials = 400
        batch = 10
        max_steps = 40

        cs_viol = 0
        naive_viol = 0
        for _ in range(n_trials):
            s = 0
            n = 0
            cs_out = False
            naive_out = False
            for _step in range(max_steps):
                s += int(rng.binomial(batch, p_true))
                n += batch
                lo_cs, hi_cs = _beta_binomial_martingale_cs(s, n, alpha)
                if not (lo_cs <= p_true <= hi_cs):
                    cs_out = True
                lo_cp, hi_cp = _clopper_pearson_ci(s, n, alpha)
                if not (lo_cp <= p_true <= hi_cp):
                    naive_out = True
            if cs_out:
                cs_viol += 1
            if naive_out:
                naive_viol += 1

        # Martingale CS simultaneous violation <= alpha (empirical <= 0.05 + finite-MC slack)
        assert 1.0 - (cs_viol / n_trials) >= 0.95
        # Naive peeking violates nominal 95% (typically ~0.20-0.30 violations -> <0.85 coverage)
        assert 1.0 - (naive_viol / n_trials) < 0.90

    def test_find_next_k_and_half_circle_no_wraparound_bug(self):
        # Interval near 2*pi boundary for K_next: [pi/3 - 1e-4, pi/3 + 1e-4] * 6 ~ [2*pi - 6e-4, 2*pi + 6e-4]
        # Must NOT pick k=1 (K=6) because it straddles 2*pi across m=1 and m=2!
        theta_min = math.pi / 3.0 - 1e-3
        theta_max = math.pi / 3.0 + 1e-3
        k_next, _upper = _find_next_k(0, theta_min, theta_max, True)
        K_next = 4 * k_next + 2
        m_lo = math.floor((K_next * theta_min + 1e-11) / math.pi)
        m_hi = math.floor((K_next * theta_max - 1e-11) / math.pi)
        assert m_lo == m_hi

        # Exact boundary theta_min = 2*pi/6 - 1e-15 (floating-point rounding below 2*pi)
        t_lo = (2.0 * math.pi) / 6.0 - 1e-15
        t_hi = t_lo + 0.05
        upper, base_period, m = _resolve_half_circle_and_base_period(1, t_lo, t_hi)
        assert m == 2
        assert upper is True
        assert base_period == pytest.approx(2.0 * math.pi, abs=1e-12)


class TestIQAEEndpointsAndBackendParity:
    @pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
    @pytest.mark.parametrize("mode", ["exact", "shots"])
    @pytest.mark.parametrize(
        "probs,good_states",
        [
            ([0.6, 0.4], []),  # a = 0.0
            ([1.0, 0.0], [0]),  # a = 1.0
            ([0.99, 0.01], [1]),  # a = 0.01 (near 0)
            ([0.01, 0.99], [1]),  # a = 0.99 (near 1)
            ([0.55, 0.25, 0.12, 0.08], [1, 3]),  # a = 0.33
        ],
    )
    def test_boundary_and_intermediate_amplitudes_both_backends(
        self, backend, mode, probs, good_states
    ):
        prob = AmplitudeEstimationProblem(probabilities=probs, good_states=good_states)
        alg = IterativeAmplitudeEstimation(
            backend=backend,
            execution_mode=mode,
            epsilon=0.05,
            confidence=0.95,
            shots=40 if mode == "shots" else 100,
            seed=17,
        )
        res = alg.run(prob)
        assert res.status == "ok"
        assert res.solution["exact_within_ci"] is True
        audit = res.provenance["statistical_audit"]
        assert audit["overall_coverage_guaranteed"] is True
        assert audit["distinct_k_epochs_used"] <= (audit["epoch_budget"] or 999)

    def test_small_shots_triggers_same_k_pooling_and_preserves_guarantee(self):
        prob = AmplitudeEstimationProblem(
            probabilities=[0.55, 0.25, 0.12, 0.08],
            good_states=[1, 3],
        )
        for seed in (1, 2, 3, 4, 5):
            res = IterativeAmplitudeEstimation(
                backend="pennylane",
                execution_mode="shots",
                epsilon=0.03,
                confidence=0.95,
                shots=10,
                max_iterations=25,
                seed=seed,
            ).run(prob)
            audit = res.provenance["statistical_audit"]
            assert audit["pooled_same_k_steps"] > 0
            assert audit["distinct_k_epochs_used"] <= audit["epoch_budget"]
            assert audit["overall_coverage_guaranteed"] is True
            assert res.solution["exact_within_ci"] is True

    def test_qiskit_and_pennylane_statistical_audit_semantics_match(self):
        app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.75, "is_event": False},
                {"label": "risk", "probability": 0.25, "is_event": True},
            ],
            domain="failure_probability",
        )
        out_qk = app.solve(
            backend="qiskit", execution_mode="shots", epsilon=0.04, shots=80, seed=9
        )
        out_pl = app.solve(
            backend="pennylane", execution_mode="shots", epsilon=0.04, shots=80, seed=9
        )

        assert (
            out_qk["statistical_audit"]["ci_method"]
            == out_pl["statistical_audit"]["ci_method"]
        )
        assert (
            out_qk["statistical_audit"]["alpha_allocation_policy"]
            == out_pl["statistical_audit"]["alpha_allocation_policy"]
        )
        assert out_qk["statistical_audit"]["overall_coverage_guaranteed"] is True
        assert out_pl["statistical_audit"]["overall_coverage_guaranteed"] is True

    def test_visualization_does_not_claim_guarantee_in_legacy_mode(self):
        prob = AmplitudeEstimationProblem(probabilities=[0.7, 0.3], good_states=[1])
        res_strict = IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="shots", epsilon=0.05, shots=60, seed=3
        ).run(prob)
        res_legacy = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.05,
            shots=60,
            seed=3,
            ci_method="clopper_pearson_bonferroni",
        ).run(prob)

        fig_strict = visualize_experiment_result(res_strict, show=False)
        lbl_strict = [t.get_text() for t in fig_strict.axes[0].get_legend().get_texts()]
        assert any("Simultaneous confidence sequence" in s for s in lbl_strict)

        fig_legacy = visualize_experiment_result(res_legacy, show=False)
        lbl_legacy = [t.get_text() for t in fig_legacy.axes[0].get_legend().get_texts()]
        assert any("NOT strictly guaranteed" in s for s in lbl_legacy)
        assert "legacy_unadjusted_ci=True" in res_legacy.message


class TestIQAEMonteCarloEmpiricalCoverage:
    @pytest.mark.parametrize(
        "a_true,shots,epsilon",
        [
            (0.0, 15, 0.05),
            (1.0, 15, 0.05),
            (0.03, 50, 0.025),
            (0.45, 10, 0.02),  # heavy pooling + max_iterations truncation
            (0.45, 80, 0.0125),
            (0.80, 40, 0.02),
        ],
    )
    def test_monte_carlo_simultaneous_coverage_above_nominal(
        self, a_true, shots, epsilon
    ):
        trials = 1000 if os.environ.get("QUDAS_RUN_HEAVY_MC") == "1" else 200
        stats = simulate_iqae_binomial_trials(
            a_true,
            epsilon=epsilon,
            confidence=0.95,
            shots=shots,
            max_iterations=30,
            ci_method="martingale_cs",
            n_trials=trials,
            seed=2026 + int(a_true * 1000) + shots,
        )
        assert stats["simultaneous_coverage"] >= 0.95
        assert stats["final_coverage"] >= 0.95
        assert stats["max_epochs_used"] <= stats["epoch_budget"]
