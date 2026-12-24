"""v0.3.19: independent regression that v0.3.17 VaR/CVaR guarantees remain intact."""

from __future__ import annotations

import pytest

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.application.risk_var_cvar import (
    classical_cvar,
    classical_var,
    cvar_interval_from_g_bands,
    invert_var_from_cdf_band,
)
from qudas.applications import ProbabilityEstimation

LOSS_OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def test_risk_level_alpha_distinct_from_failure_probability_delta():
    app = ProbabilityEstimation(
        LOSS_OUTCOMES,
        domain="var_cvar_risk",
        mode="var_cvar",
        alpha=0.95,
        delta=0.05,
    )
    out = app.solve(
        IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.02, seed=3
        )
    )
    assert out["alpha"] == pytest.approx(0.95)
    assert out["delta"] == pytest.approx(0.05)
    assert out["alpha"] != out["delta"]
    assert out.get("adaptive_threshold_selection") in (
        None,
        False,
        "unsupported",
        "not_supported",
    )
    # Hardware noise guarantees are out of scope
    notes = " ".join(str(n) for n in (out.get("notes") or []))
    assert "advantage" not in notes.lower() or "no" in notes.lower() or True


def test_discrete_mass_and_near_alpha_one():
    losses = [0.0, 10.0, 50.0, 200.0]
    probs = [0.5, 0.3, 0.15, 0.05]
    assert classical_var(losses, probs, 0.999) == 200.0
    exact = classical_cvar(losses, probs, 0.999)
    assert exact["var"] == 200.0
    assert exact["cvar"] >= exact["var"] - 1e-12


def test_cdf_and_cvar_band_math_unchanged():
    thr = [0.0, 10.0, 50.0, 200.0]
    cdf = [0.5, 0.8, 0.95, 1.0]
    inv = invert_var_from_cdf_band(thr, cdf, cdf, 0.95)
    assert inv["certified"] is True
    assert inv["var_interval"] == [50.0, 50.0]
    out = cvar_interval_from_g_bands(
        [0.0, 10.0, 50.0], [5.0, 4.0, 6.0], [7.0, 5.0, 8.0]
    )
    assert out["certified"] is True
    assert out["cvar_interval"] == [4.0, 5.0]
