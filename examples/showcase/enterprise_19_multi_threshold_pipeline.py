"""企業向けサンプル: 複数閾値リスク評価の Pipeline 保存・復元.

実行例::

    python examples/showcase/enterprise_19_multi_threshold_pipeline.py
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
    thresholds = [10.0, 50.0, 200.0]
    app = ProbabilityEstimation(
        OUTCOMES,
        domain="multi_threshold_risk",
        thresholds=thresholds,
        alpha_allocation="bonferroni",
    )
    alg = IterativeAmplitudeEstimation(
        backend="pennylane",
        execution_mode="exact",
        epsilon=0.02,
        seed=42,
        confidence=0.95,
    )

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "multi_threshold_risk.json"
        app.build_pipeline_model(alg).save(path)
        restored = QdPipelineModel.load(path).run(app.app_input)

    direct = app.solve(alg)
    print("mode:", restored["mode"])
    print("overall_status:", restored["overall_status"])
    print("simultaneous_coverage:", restored["simultaneous_coverage"])
    for row in restored["threshold_results"]:
        print(
            f"  tau={row['threshold']}: "
            f"est={row['estimated_probability']:.6f} "
            f"exact={row['exact_probability']:.6f} "
            f"ci={row['confidence_interval']}"
        )
    assert restored["overall_status"] == "ok"
    assert direct["simultaneous_coverage"]["policy"] == "bonferroni"
    print("OK: multi_threshold Pipeline save/restore")


if __name__ == "__main__":
    main()
