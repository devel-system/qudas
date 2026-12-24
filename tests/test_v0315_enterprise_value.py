"""v0.3.15 measured developer-experience proxies (no ROI / quantum-advantage claims)."""

from __future__ import annotations

import ast
import inspect
import tempfile
import textwrap
from pathlib import Path

from qudas.algorithms import (
    AmplitudeAmplification,
    IterativeAmplitudeEstimation,
    QuantumKernel,
)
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


def _executable_source_lines(fn) -> int:
    """docstring を除いた wrapper 本体の行数。Examples 追加で水増ししない。"""
    source = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(source)
    docstring_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                start = getattr(doc_node, "lineno", 0)
                end = getattr(doc_node, "end_lineno", start)
                docstring_lines.update(range(start, end + 1))
    count = 0
    for idx, line in enumerate(source.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or idx in docstring_lines:
            continue
        count += 1
    return count


def test_facade_loc_and_sdk_switch_delta():
    # Measured proxy: user-facing solve wrappers stay small
    assert _executable_source_lines(ProbabilityEstimation.solve) <= 20
    assert _executable_source_lines(BooleanFeasibilitySearch.solve) <= 25

    outcomes = [
        {"label": "a", "probability": 0.7, "loss": 0.0},
        {"label": "b", "probability": 0.3, "loss": 10.0},
    ]
    app = ProbabilityEstimation(outcomes, domain="threshold_exceedance", threshold=10.0)
    # SDK switch is a single constructor argument change
    out_qk = app.solve(
        IterativeAmplitudeEstimation(backend="qiskit", execution_mode="exact", seed=1)
    )
    out_pl = app.solve(
        IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", seed=1
        )
    )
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
    alg = IterativeAmplitudeEstimation(
        backend="pennylane", execution_mode="exact", seed=4
    )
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
        QuantumKernel(
            feature_map="angle_ry", reps=1, execution_mode="exact", backend="qiskit"
        )
    )
    assert "predicted_labels" in out

    # Same AmplitudeAmplification reused by Boolean search
    out_g = BooleanFeasibilitySearch(
        num_variables=2,
        oracle_spec={"kind": "truth_table", "marked_states": [3]},
    ).solve(AmplitudeAmplification(backend="pennylane", execution_mode="exact", seed=0))
    assert out_g["quantum_advantage_claimed"] is False
    assert out_g["found"] is True
