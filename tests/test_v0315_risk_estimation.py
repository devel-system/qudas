"""Qudas v0.3.15: Practical risk estimation Application expansion (IQAE reuse)."""

from __future__ import annotations

import math

import pytest

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.application.base import ApplicationValidationError
from qudas.applications import ProbabilityEstimation
from qudas.pipeline.model import QdPipelineModel

LOSS_OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def _exact_exceedance(threshold: float) -> float:
    return sum(o["probability"] for o in LOSS_OUTCOMES if o["loss"] >= threshold)


class TestThresholdExceedance:
    @pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
    def test_threshold_exceedance_matches_classical_exact(self, backend):
        thr = 50.0
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="threshold_exceedance",
            threshold=thr,
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend=backend, execution_mode="exact", epsilon=0.02, seed=1
            )
        )
        exact = _exact_exceedance(thr)
        assert out["mode"] == "threshold_exceedance"
        assert out["threshold"] == thr
        assert out["exact_probability"] == pytest.approx(exact, abs=1e-12)
        assert out["classical_exact_probability"] == pytest.approx(exact, abs=1e-12)
        assert out["estimated_probability"] == pytest.approx(exact, abs=1e-9)
        assert out["exact_within_ci"] is True
        assert out["unsupported_metrics"] == ["VaR", "CVaR"]
        assert "VaR" not in dir(app)
        assert not hasattr(ProbabilityEstimation, "var")
        assert not hasattr(ProbabilityEstimation, "cvar")

    def test_expected_loss_still_works(self):
        app = ProbabilityEstimation(LOSS_OUTCOMES, domain="expected_loss")
        out = app.solve(
            backend="pennylane", execution_mode="exact", epsilon=0.02, seed=2
        )
        exact = sum(o["probability"] * o["loss"] for o in LOSS_OUTCOMES)
        assert out["mode"] == "expected_loss"
        assert out["exact_expected_loss"] == pytest.approx(exact, abs=1e-9)
        assert (
            out["classical_monte_carlo_comparison"] is not None
            or out["exact_within_ci"] is True
        )


class TestMultiThreshold:
    def test_multi_threshold_bonferroni_and_classical_exact(self):
        thresholds = [10.0, 50.0, 200.0]
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="multi_threshold_risk",
            thresholds=thresholds,
            alpha_allocation="bonferroni",
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend="qiskit", execution_mode="shots", epsilon=0.05, shots=60, seed=7
            )
        )
        assert out["mode"] == "multi_threshold"
        assert out["thresholds"] == thresholds
        assert out["simultaneous_coverage"]["policy"] == "bonferroni"
        assert out["simultaneous_coverage"]["num_thresholds"] == 3
        # Bonferroni: 1 - 0.05/3
        assert out["simultaneous_coverage"][
            "effective_per_threshold_confidence"
        ] == pytest.approx(1.0 - 0.05 / 3.0, abs=1e-12)
        assert "VaR" in out["unsupported_metrics"]
        for row, thr in zip(out["threshold_results"], thresholds):
            assert row["threshold"] == thr
            assert row["exact_probability"] == pytest.approx(
                _exact_exceedance(thr), abs=1e-12
            )
            assert row["classical_exact_probability"] == row["exact_probability"]
            assert (
                row["statistical_audit_per_threshold"]["overall_coverage_guaranteed"]
                is True
            )
            assert row["classical_monte_carlo_comparison"] is not None

    def test_solve_multi_threshold_facade(self):
        outcomes = [{**o, "is_event": o["loss"] >= 50.0} for o in LOSS_OUTCOMES]
        app = ProbabilityEstimation(outcomes, domain="loss_probability")
        out = app.solve_multi_threshold(
            [10.0, 50.0],
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", seed=3
            ),
        )
        assert len(out["threshold_results"]) == 2
        assert out["simultaneous_coverage"]["policy"] == "bonferroni"

    def test_multi_threshold_pipeline_model_available(self, tmp_path):
        app = ProbabilityEstimation(
            LOSS_OUTCOMES, domain="multi_threshold_risk", thresholds=[10.0, 50.0]
        )
        model = app.build_pipeline_model(
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", seed=1
            )
        )
        assert model.control_flow.kind == "parallel"
        path = tmp_path / "mt_v0315_compat.json"
        model.save(path)
        out = QdPipelineModel.load(path).run(app.app_input)
        assert out["mode"] == "multi_threshold"
        assert len(out["threshold_results"]) == 2


class TestRiskPipelineAndSDK:
    def test_single_threshold_pipeline_roundtrip(self, tmp_path):
        app = ProbabilityEstimation(
            LOSS_OUTCOMES, domain="threshold_exceedance", threshold=50.0
        )
        alg = IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="shots", epsilon=0.05, shots=50, seed=11
        )
        path = tmp_path / "risk.json"
        app.build_pipeline_model(alg).save(path)
        out1 = app.solve(alg)
        out2 = QdPipelineModel.load(path).run(app.app_input)
        assert out1["estimated_probability"] == pytest.approx(
            out2["estimated_probability"], abs=1e-12
        )
        assert out1["mode"] == "threshold_exceedance"
        assert out2["classical_exact_probability"] == pytest.approx(
            _exact_exceedance(50.0)
        )
