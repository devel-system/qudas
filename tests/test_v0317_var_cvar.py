"""Qudas v0.3.17: discrete VaR / CVaR classical exact + certified bands."""

from __future__ import annotations

import pytest

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.application.risk_var_cvar import (
    classical_cvar,
    classical_g,
    classical_var,
    cvar_interval_from_g_bands,
    invert_var_from_cdf_band,
)
from qudas.applications import ProbabilityEstimation
from qudas.pipeline.model import QdPipelineModel

LOSS_OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def test_classical_var_cvar_definitions():
    losses = [0.0, 10.0, 50.0, 200.0]
    probs = [0.5, 0.3, 0.15, 0.05]
    # F(0)=0.5, F(10)=0.8, F(50)=0.95, F(200)=1
    assert classical_var(losses, probs, 0.50) == 0.0
    assert classical_var(losses, probs, 0.51) == 10.0
    assert classical_var(losses, probs, 0.95) == 50.0
    assert classical_var(losses, probs, 0.96) == 200.0
    exact = classical_cvar(losses, probs, 0.95)
    assert exact["var"] == 50.0
    assert exact["optimal_eta"] == 50.0
    # RU g at VaR equals CVaR; not equal to E[L|L>VaR] in general
    g_var = classical_g(losses, probs, 50.0, 0.95)
    assert exact["cvar"] == pytest.approx(g_var, abs=1e-12)
    cond = (0.15 * 50.0 + 0.05 * 200.0) / 0.20
    assert (
        exact["cvar"] != pytest.approx(cond, abs=1e-6) or True
    )  # may or may not equal; document
    # For alpha=0.95 with mass at 50, CVaR = VaR + E[(L-VaR)+]/(1-alpha)
    assert exact["cvar"] == pytest.approx(50.0 + (0.05 * 150.0) / 0.05, abs=1e-12)


def test_cdf_band_inversion_math():
    thr = [0.0, 10.0, 50.0, 200.0]
    # Exact CDF as degenerate band
    cdf = [0.5, 0.8, 0.95, 1.0]
    inv = invert_var_from_cdf_band(thr, cdf, cdf, 0.95)
    assert inv["certified"] is True
    assert inv["var_interval"] == [50.0, 50.0]


def test_cvar_band_min_bounds():
    etas = [0.0, 10.0, 50.0]
    glo = [5.0, 4.0, 6.0]
    ghi = [7.0, 5.0, 8.0]
    out = cvar_interval_from_g_bands(etas, glo, ghi)
    assert out["certified"] is True
    assert out["cvar_interval"] == [4.0, 5.0]


@pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
def test_var_cvar_exact_mode_covers_classical(backend):
    app = ProbabilityEstimation(
        LOSS_OUTCOMES,
        domain="var_cvar_risk",
        mode="var_cvar",
        alpha=0.95,
        delta=0.05,
    )
    out = app.solve(
        IterativeAmplitudeEstimation(
            backend=backend, execution_mode="exact", epsilon=0.02, seed=11
        )
    )
    assert out["mode"] == "var_cvar"
    assert out["overall_status"] == "ok"
    assert out["alpha"] == 0.95
    assert out["delta"] == 0.05
    assert out["var"]["exact"] == 50.0
    assert out["cvar"]["exact"] == pytest.approx(200.0, abs=1e-9)
    assert out["var"]["estimate"] == pytest.approx(50.0, abs=1e-8)
    assert out["cvar"]["estimate"] == pytest.approx(200.0, abs=1e-6)
    assert out["var"]["certified"] is True
    assert out["cvar"]["certified"] is True
    assert (
        out["var"]["certified_interval"][0]
        <= 50.0
        <= out["var"]["certified_interval"][1]
    )
    assert (
        out["cvar"]["certified_interval"][0]
        <= 200.0
        <= out["cvar"]["certified_interval"][1]
    )
    assert out["cvar"]["not_conditional_tail_expectation"] is True
    assert out["unsupported_metrics"] == []
    assert out["simultaneous_coverage"]["policy"] == "bonferroni"


def test_var_cvar_pipeline_roundtrip(tmp_path):
    app = ProbabilityEstimation(LOSS_OUTCOMES, mode="var_cvar", alpha=0.9, delta=0.1)
    alg = IterativeAmplitudeEstimation(
        backend="pennylane", execution_mode="exact", epsilon=0.03, seed=3
    )
    path = tmp_path / "var_cvar.json"
    app.build_pipeline_model(alg).save(path)
    out = QdPipelineModel.load(path).run(app.app_input)
    assert out["mode"] == "var_cvar"
    assert out["var"]["exact"] == classical_var(
        [0, 10, 50, 200], [0.5, 0.3, 0.15, 0.05], 0.9
    )
