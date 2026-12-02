"""v0.3.15 measured developer-experience proxies (no ROI / quantum-advantage claims)."""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

from qudas.algorithms import AmplitudeAmplification, IterativeAmplitudeEstimation, QuantumKernel
from qudas.api import catalog
from qudas.applications import (
    BooleanFeasibilitySearch,
    ProbabilityEstimation,
    QuantumKernelClassification,
)
from qudas.pipeline.model import QdPipelineModel


def test_catalog_covers_new_and_existing_mappings():
    cat = catalog()
    alg_ids = {a["algorithm_id"] for a in cat["algorithms"]}
    app_ids = {a["adapter_id"] for a in cat["application_adapters"]}
    app_catalog_ids = {a["adapter_id"] for a in cat["application_catalog"]}
    assert "qae.iterative" in alg_ids
    assert "aa.grover" in alg_ids
    assert "quantum_kernel.qiskit" in alg_ids
    assert "probability.risk_estimation" in app_ids
    assert "search.boolean_feasibility" in app_ids
    assert "classification.quantum_kernel" in app_ids
    assert "search.boolean_feasibility" in app_catalog_ids
    unimplemented = {e["id"] for e in cat["partial_or_unimplemented"]}
    assert "probability.var_cvar.adaptive_threshold_search" in unimplemented


def test_facade_loc_and_sdk_switch_delta():
    # Measured proxy: user-facing solve wrappers stay small
    assert inspect.getsource(ProbabilityEstimation.solve).count("\n") <= 20
    assert inspect.getsource(BooleanFeasibilitySearch.solve).count("\n") <= 25

    outcomes = [
        {"label": "a", "probability": 0.7, "loss": 0.0},
        {"label": "b", "probability": 0.3, "loss": 10.0},
    ]
    app = ProbabilityEstimation(outcomes, domain="threshold_exceedance", threshold=10.0)
    # SDK switch is a single constructor argument change
    out_qk = app.solve(IterativeAmplitudeEstimation(backend="qiskit", execution_mode="exact", seed=1))
    out_pl = app.solve(IterativeAmplitudeEstimation(backend="pennylane", execution_mode="exact", seed=1))
    assert out_qk["exact_probability"] == out_pl["exact_probability"]
    assert abs(out_qk["estimated_probability"] - out_pl["estimated_probability"]) < 1e-9


def test_pipeline_success_and_contract_detection():
    app = ProbabilityEstimation(
        [
            {"label": "a", "probability": 0.8, "loss": 0.0},
            {"label": "b", "probability": 0.2, "loss": 5.0},
        ],
        domain="threshold_exceedance",
        threshold=5.0,
    )
    alg = IterativeAmplitudeEstimation(backend="pennylane", execution_mode="exact", seed=4)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "p.json"
        app.build_pipeline_model(alg).save(path)
        out2 = QdPipelineModel.load(path).run(app.app_input)
    out1 = app.solve(alg)
    assert out1["estimated_probability"] == out2["estimated_probability"]

    # Contract: invalid probability sum is rejected before run
    from qudas.application.base import ApplicationValidationError
    import pytest

    with pytest.raises(ApplicationValidationError):
        ProbabilityEstimation(
            [
                {"label": "a", "probability": 0.5, "loss": 0.0},
                {"label": "b", "probability": 0.6, "loss": 1.0},
            ],
            domain="threshold_exceedance",
            threshold=1.0,
        )


def test_algorithm_reuse_across_applications():
    # Same QuantumKernel algorithm class reused by classification
    X_tr = [[0.0, 0.0], [0.1, 0.0], [3.0, 3.0], [3.1, 3.0]]
    y_tr = [0, 0, 1, 1]
    X_te = [[0.05, 0.0], [3.05, 3.0]]
    out = QuantumKernelClassification(X_tr, y_tr, X_te).solve(
        QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact", backend="qiskit")
    )
    assert "predicted_labels" in out

    # Same AmplitudeAmplification reused by Boolean search
    out_g = BooleanFeasibilitySearch(
        num_variables=2,
        oracle_spec={"kind": "truth_table", "marked_states": [3]},
    ).solve(AmplitudeAmplification(backend="pennylane", execution_mode="exact", seed=0))
    assert out_g["quantum_advantage_claimed"] is False
    assert out_g["found"] is True
