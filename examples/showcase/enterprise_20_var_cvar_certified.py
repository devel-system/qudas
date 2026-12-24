"""企業向けサンプル: 離散損失の保証付き VaR / CVaR.

実行例::

    python examples/showcase/enterprise_20_var_cvar_certified.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.applications import ProbabilityEstimation
from qudas.pipeline.model import QdPipelineModel


OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def main() -> None:
    app = ProbabilityEstimation(
        OUTCOMES,
        mode="var_cvar",
        alpha=0.95,
        delta=0.05,
    )
    alg = IterativeAmplitudeEstimation(
        backend="pennylane",
        execution_mode="exact",
        epsilon=0.02,
        seed=42,
    )
    out = app.solve(alg)
    print("VaR exact/est:", out["var"]["exact"], out["var"]["estimate"])
    print("VaR certified interval:", out["var"]["certified_interval"])
    print("CVaR exact/est:", out["cvar"]["exact"], out["cvar"]["estimate"])
    print("CVaR certified interval:", out["cvar"]["certified_interval"])
    print("definition:", out["cvar"]["definition"])

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "var_cvar.json"
        app.build_pipeline_model(alg).save(path)
        restored = QdPipelineModel.load(path).run(app.app_input)
    assert restored["var"]["exact"] == out["var"]["exact"]
    print("OK: certified VaR/CVaR + Pipeline restore")


if __name__ == "__main__":
    main()
