"""Qudas v0.3.14: Reliability Hardening — SVM calibration, IQAE re-audit, I/O contracts."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from qudas.algorithms.amplitude_estimation import (
    IterativeAmplitudeEstimation,
    _beta_binomial_martingale_cs,
    _compute_epoch_budget,
)
from qudas.application.classification import _fit_and_predict_precomputed_svm
from qudas.applications import ProbabilityEstimation, QuantumKernelClassification
from qudas.algorithms import QuantumKernel
from qudas.problem import AmplitudeEstimationProblem
from qudas.api import catalog


def _log_martingale(
    hits: int, shots: int, p: float, *, a0: float = 0.5, b0: float = 0.5
) -> float:
    """Independent recomputation of log M_n(p) for Jeffreys mixture supermartingale."""
    from scipy.special import betaln

    n = int(shots)
    s = max(0, min(n, int(hits)))
    p = min(max(float(p), 1e-15), 1.0 - 1e-15)
    return float(
        betaln(s + a0, n - s + b0)
        - betaln(a0, b0)
        - s * math.log(p)
        - (n - s) * math.log(1.0 - p)
    )


class TestSVMCalibratedClassifierMigration:
    def test_no_svc_probability_true_and_no_future_warning(self):
        # Precomputed RBF-like PSD kernel on a tiny separable set
        X = np.array(
            [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [3.0, 3.0], [3.1, 3.0], [3.0, 3.1]]
        )
        y = [0, 0, 0, 1, 1, 1]
        K = np.exp(-0.5 * ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
        Kt = K[[0, 5]]  # two test rows against train

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = _fit_and_predict_precomputed_svm(
                K, y, Kt, probability=True, random_state=0
            )
        assert out["predicted_probabilities"] is not None
        assert (
            out["calibration_meta"]["method"]
            == "sklearn_calibrated_classifier_cv_sigmoid"
        )
        assert out["calibration_meta"]["ensemble"] is False
        # Labels follow uncalibrated SVC margins; probabilities are separate
        assert len(out["decision_scores"]) == 2
        assert len(out["predicted_probabilities"]) == 2
        assert not any(
            "probability" in str(w.message).lower()
            and "deprecated" in str(w.message).lower()
            for w in caught
        )

    def test_probability_off_keeps_decision_scores_without_proba(self):
        K = np.eye(4)
        y = [0, 0, 1, 1]
        out = _fit_and_predict_precomputed_svm(K, y, K[:2], probability=False)
        assert out["predicted_probabilities"] is None
        assert out["calibration_meta"]["calibrated"] is False

    def test_refuses_calibration_when_class_count_insufficient(self):
        from qudas.application.base import ApplicationValidationError

        with pytest.raises(
            ApplicationValidationError, match="at least 2 training samples per class"
        ):
            QuantumKernelClassification(
                [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
                [0, 0, 1],  # class 1 has only 1 sample
                [[0.5, 0.5]],
                probability=True,
            )

    def test_application_reports_calibrated_classifier_cv_method(self):
        X_tr = [[0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [3.0, 3.0], [3.1, 3.1], [2.9, 3.0]]
        y_tr = [0, 0, 0, 1, 1, 1]
        X_te = [[0.05, 0.05], [3.05, 3.05]]
        out = QuantumKernelClassification(
            X_tr, y_tr, X_te, probability=True, random_state=1
        ).solve(QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact"))
        cal = out["probability_calibration"]
        assert cal["enabled"] is True
        assert cal["calibrated"] is True
        assert cal["method"] == "sklearn_calibrated_classifier_cv_sigmoid"
        assert cal["ensemble"] is False
        probs = np.asarray(out["predicted_probabilities"], dtype=float)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(probs)), atol=1e-6)
        # Decision scores remain present and are not probabilities
        assert out["decision_scores"] is not None
        assert out["predicted_probabilities"] is not None


class TestIQAEIndependentGuaranteeReaudit:
    def test_cs_matches_independent_martingale_threshold(self):
        alpha = 0.05
        for hits, shots in [(0, 40), (40, 40), (7, 40), (20, 40), (1, 1), (3, 10)]:
            lo, hi = _beta_binomial_martingale_cs(hits, shots, alpha)
            assert 0.0 <= lo <= hi <= 1.0
            # Interior points of CS must satisfy M_n(p) < 1/alpha
            grid = np.linspace(max(lo, 1e-6), min(hi, 1.0 - 1e-6), 21)
            for p in grid:
                assert (
                    _log_martingale(hits, shots, float(p))
                    < math.log(1.0 / alpha) + 1e-8
                )
            # Just outside (when non-degenerate) should violate
            if lo > 1e-6:
                assert (
                    _log_martingale(hits, shots, lo * 0.5)
                    >= math.log(1.0 / alpha) - 1e-5
                )
            if hi < 1.0 - 1e-6:
                assert (
                    _log_martingale(hits, shots, hi + 0.5 * (1.0 - hi))
                    >= math.log(1.0 / alpha) - 1e-5
                )

    def test_epoch_budget_formula_matches_documentation(self):
        for eps, max_it in [(0.05, 30), (0.02, 30), (0.01, 40), (0.2, 5)]:
            r = 2.0
            ratio = max(math.pi / (8.0 * eps), 1.0)
            expected = max(
                1, min(max_it, 2 + max(0, int(math.floor(math.log(ratio, r)))))
            )
            assert _compute_epoch_budget(eps, max_it, r=r) == expected

    def test_alpha_per_epoch_times_budget_equals_alpha(self):
        prob = AmplitudeEstimationProblem(probabilities=[0.7, 0.3], good_states=[1])
        res = IterativeAmplitudeEstimation(
            epsilon=0.04, confidence=0.95, shots=50, seed=2, backend="pennylane"
        ).run(prob)
        audit = res.provenance["statistical_audit"]
        assert audit["ci_method"] == "beta_binomial_martingale_cs"
        assert audit["overall_coverage_guaranteed"] is True
        assert (
            abs(audit["alpha_per_epoch"] * audit["epoch_budget"] - audit["alpha"])
            < 1e-12
        )
        assert audit["distinct_k_epochs_used"] <= audit["epoch_budget"]
        assert (
            "ideal" in audit["mathematical_guarantee_scope"].lower()
            or "noiseless" in audit["mathematical_guarantee_scope"].lower()
        )

    def test_target_epsilon_not_claimed_when_budget_insufficient(self):
        prob = AmplitudeEstimationProblem(
            probabilities=[0.55, 0.25, 0.12, 0.08],
            good_states=[1, 3],
        )
        res = IterativeAmplitudeEstimation(
            epsilon=0.001,
            confidence=0.95,
            shots=5,
            max_iterations=3,
            seed=0,
            backend="qiskit",
        ).run(prob)
        audit = res.provenance["statistical_audit"]
        # Coverage guarantee may still hold, but precision target need not be reached
        assert audit["overall_coverage_guaranteed"] is True
        assert audit["target_epsilon_achieved"] is False
        assert res.solution["target_epsilon_achieved"] is False

    def test_legacy_mode_explicitly_not_guaranteed(self):
        prob = AmplitudeEstimationProblem(probabilities=[0.6, 0.4], good_states=[1])
        res = IterativeAmplitudeEstimation(
            ci_method="clopper_pearson_bonferroni",
            epsilon=0.05,
            shots=40,
            seed=1,
            backend="pennylane",
        ).run(prob)
        audit = res.provenance["statistical_audit"]
        assert audit["overall_coverage_guaranteed"] is False
        assert audit["ci_method"] == "clopper_pearson_exact_binomial"


class TestUnifiedIOResultReliability:
    def test_metric_names_are_algorithm_scoped_in_catalog(self):
        cat = catalog()
        algs = {a["algorithm_id"]: a for a in cat["algorithms"]}
        # Distinct problem families must remain distinct entries
        assert "qae.iterative" in algs
        assert "quantum_kernel.qiskit" in algs
        assert "qaoa.qiskit" in algs
        assert "vqe.qiskit" in algs
        assert "fmqa.hybrid" in algs

    def test_probability_estimation_preserves_statistical_audit_through_application(
        self,
    ):
        app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.8, "is_event": False},
                {"label": "fail", "probability": 0.2, "is_event": True},
            ],
            domain="failure_probability",
        )
        out = app.solve(
            backend="qiskit", execution_mode="shots", epsilon=0.05, shots=60, seed=4
        )
        assert out["statistical_audit"]["overall_coverage_guaranteed"] is True
        assert out["unsupported_metrics"] == ["VaR", "CVaR"]
        assert "evaluation" in out

    def test_pipeline_roundtrip_for_probability_estimation(self, tmp_path):
        from qudas.pipeline.model import QdPipelineModel

        app = ProbabilityEstimation(
            outcomes=[
                {"label": "a", "probability": 0.9, "is_event": False},
                {"label": "b", "probability": 0.1, "is_event": True},
            ],
            domain="loss_probability",
        )
        alg = IterativeAmplitudeEstimation(
            epsilon=0.05, shots=40, seed=3, backend="pennylane"
        )
        out1 = app.solve(alg)
        path = tmp_path / "prob_pipeline.json"
        app.build_pipeline_model(alg).save(path)
        out2 = QdPipelineModel.load(path).run(app.app_input)
        assert out1["estimated_probability"] == pytest.approx(
            out2["estimated_probability"], abs=1e-12
        )
        assert (
            out1["statistical_audit"]["ci_method"]
            == out2["statistical_audit"]["ci_method"]
        )
        assert out1["statistical_audit"]["overall_coverage_guaranteed"] is True
