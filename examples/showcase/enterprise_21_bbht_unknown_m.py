"""企業向けサンプル: 未知解個数 BBHT Grover 探索.

実行例::

    python examples/showcase/enterprise_21_bbht_unknown_m.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from qudas.algorithms import AmplitudeAmplification
from qudas.applications import BooleanFeasibilitySearch
from qudas.pipeline.model import QdPipelineModel


def main() -> None:
    app = BooleanFeasibilitySearch(
        4,
        oracle_spec={"kind": "truth_table", "marked_states": [3, 9]},
        name="bbht_demo",
    )
    known = AmplitudeAmplification(
        backend="pennylane", execution_mode="exact", solution_count="known"
    )
    unknown = AmplitudeAmplification(
        backend="pennylane",
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=64,
        seed=42,
    )
    out_known = app.solve(known)
    out_bbht = app.solve(unknown)
    print("known-M found:", out_known["found"], "iterations:", out_known["iterations"])
    print(
        "BBHT found:",
        out_bbht["found"],
        "outcome:",
        out_bbht.get("outcome"),
        "oracle_apps:",
        (out_bbht.get("bbht") or {}).get("total_oracle_applications"),
    )
    assert out_bbht["does_not_prove_unsatisfiability"] is True or out_bbht["found"]

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bbht.json"
        app.build_pipeline_model(unknown).save(path)
        restored = QdPipelineModel.load(path).run(app.app_input)
    assert restored["found"] is True
    print("OK: BBHT vs known-M + Pipeline restore")


if __name__ == "__main__":
    main()
