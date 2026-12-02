"""【研究価値 8】既存 Gate Algorithm の Application 再利用（リスク閾値 + Grover 探索）。

示すこと:
  A. 同一 IQAE を threshold exceedance / multi-threshold に再利用し、古典厳密値と比較
  B. VaR/CVaR を公開しない理由（同時被覆）を出力で明示
  C. Grover の解析式 P_k と exact 回路が一致し、Qiskit/PennyLane で整合
  D. 利用者コード量が小さいこと（行数ベンチ）と Pipeline 保存成功率

実行: python sandbox/research_08_risk_and_grover_reuse.py
"""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

from qudas.algorithms import AmplitudeAmplification, IterativeAmplitudeEstimation
from qudas.applications import BooleanFeasibilitySearch, ProbabilityEstimation
from qudas.pipeline.model import QdPipelineModel

OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def main() -> None:
    checks = {}

    # A/B risk
    risk = ProbabilityEstimation(
        OUTCOMES, domain="multi_threshold_risk", thresholds=[10.0, 50.0, 200.0]
    ).solve(
        IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.03, seed=8
        )
    )
    checks["multi_threshold_exact_match"] = all(
        abs(r["estimated_probability"] - r["exact_probability"]) < 1e-9
        for r in risk["threshold_results"]
    )
    checks["var_cvar_unsupported"] = risk["unsupported_metrics"] == ["VaR", "CVaR"]
    checks["bonferroni_recorded"] = risk["simultaneous_coverage"]["policy"] == "bonferroni"

    # C grover
    # Mark only state index 5 via truth table
    app = BooleanFeasibilitySearch(
        num_variables=3,
        oracle_spec={"kind": "truth_table", "marked_states": [5]},
    )
    g_qk = app.solve(AmplitudeAmplification(backend="qiskit", execution_mode="exact", seed=1))
    g_pl = app.solve(AmplitudeAmplification(backend="pennylane", execution_mode="exact", seed=1))
    checks["grover_formula_qiskit"] = abs(
        g_qk["success_probability"] - g_qk["theoretical_success_probability"]
    ) < 1e-9
    checks["grover_formula_pennylane"] = abs(
        g_pl["success_probability"] - g_pl["theoretical_success_probability"]
    ) < 1e-9
    checks["grover_no_advantage_claim"] = (
        g_qk.get("quantum_advantage_claimed") is False
        and g_pl.get("quantum_advantage_claimed") is False
    )

    # D pipeline + LOC proxy
    thr_app = ProbabilityEstimation(
        OUTCOMES, domain="threshold_exceedance", threshold=50.0
    )
    alg = IterativeAmplitudeEstimation(backend="qiskit", execution_mode="exact", seed=2)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "risk.json"
        thr_app.build_pipeline_model(alg).save(path)
        restored = QdPipelineModel.load(path).run(thr_app.app_input)
    checks["pipeline_roundtrip"] = abs(
        thr_app.solve(alg)["estimated_probability"] - restored["estimated_probability"]
    ) < 1e-12

    # user-facing LOC: facade solve bodies are short
    risk_src = inspect.getsource(ProbabilityEstimation.solve)
    grover_src = inspect.getsource(BooleanFeasibilitySearch.solve)
    checks["facade_solve_loc_small"] = (
        risk_src.count("\n") <= 20 and grover_src.count("\n") <= 25
    )

    print("research_08 checks:")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if not all(checks.values()):
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
