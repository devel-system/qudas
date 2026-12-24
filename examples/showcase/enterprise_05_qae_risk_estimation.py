"""Enterprise Sample 05: Quantum Amplitude Estimation (IQAE) による確率・リスク推定。

同一の IterativeAmplitudeEstimation アルゴリズムを
1) 設備故障発生確率、2) 需要変動による欠品確率、3) 離散分布の期待損失
の 3 つの実問題へ再利用し、厳密値・古典モンテカルロ・回路構築コストを比較する。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.applications import ProbabilityEstimation
from qudas.pipeline.model import QdPipelineModel


def main() -> None:
    print("=" * 72)
    print("Enterprise 05: QAE Risk & Probability Estimation (3 Domains, 1 Algorithm)")
    print("=" * 72)

    # 同一の IQAE アルゴリズムインスタンスを 3 業務問題へ再利用
    iqae = IterativeAmplitudeEstimation(
        epsilon=0.03, confidence=0.95, shots=120, execution_mode="shots", seed=42
    )

    scenarios = [
        ProbabilityEstimation(
            domain="failure_probability",
            outcomes=[
                {"label": "normal", "probability": 0.72, "is_event": False},
                {"label": "degraded", "probability": 0.18, "is_event": False},
                {"label": "minor_fault", "probability": 0.07, "is_event": True},
                {"label": "critical_fault", "probability": 0.03, "is_event": True},
            ],
        ),
        ProbabilityEstimation(
            domain="stockout_probability",
            outcomes=[
                {"label": "low_demand", "probability": 0.30, "is_event": False},
                {"label": "normal_demand", "probability": 0.45, "is_event": False},
                {"label": "high_demand", "probability": 0.15, "is_event": True},
                {"label": "spike_demand", "probability": 0.10, "is_event": True},
            ],
        ),
        ProbabilityEstimation(
            domain="expected_loss",
            outcomes=[
                {"label": "no_loss", "probability": 0.65, "loss": 0.0},
                {"label": "small_loss", "probability": 0.20, "loss": 50.0},
                {"label": "medium_loss", "probability": 0.10, "loss": 200.0},
                {"label": "severe_loss", "probability": 0.05, "loss": 1000.0},
            ],
        ),
    ]

    for app in scenarios:
        out = app.solve(algorithm=iqae)
        mc = out["classical_monte_carlo_comparison"]
        cost = out["cost_breakdown"]
        print(f"\n[{out['domain']}] mode={out['mode']}")
        print(
            f"  IQAE prob = {out['estimated_probability']:.4f} "
            f"(CI=[{out['confidence_interval'][0]:.4f}, {out['confidence_interval'][1]:.4f}], "
            f"exact={out['exact_probability']:.4f}, in_CI={out['exact_within_ci']})"
        )
        if out["mode"] == "expected_loss":
            print(
                f"  IQAE E[loss] = {out['estimated_expected_loss']:.2f} "
                f"(CI=[{out['expected_loss_ci'][0]:.2f}, {out['expected_loss_ci'][1]:.2f}], "
                f"exact={out['exact_expected_loss']:.2f})"
            )
        print(
            f"  Classical MC (n={mc['num_samples']}): prob={mc['estimated_probability']:.4f}, "
            f"abs_err={mc['absolute_error_probability']:.4f}"
        )
        print(
            f"  Cost: qubits={cost['num_qubits']}, circuits={cost['num_circuits_executed']}, "
            f"oracle_queries={cost['total_oracle_queries']}, "
            f"state_prep_gates={cost['state_prep_gate_count']}, oracle_gates={cost['oracle_gate_count']}, "
            f"time={out['evaluation']['timing']['total_s']:.3f}s"
        )
        print(f"  Unsupported metrics (explicit): {out['unsupported_metrics']}")

    # 3階層 Pipeline の保存・復元確認
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "stockout_pipeline.json"
        scenarios[1].build_pipeline_model(iqae).save(p)
        reloaded = QdPipelineModel.load(p)
        res = reloaded.run(scenarios[1].app_input)
        out_r = res["decode"] if isinstance(res, dict) and "decode" in res else res
        print(
            f"\nPipeline save/load roundtrip OK: stockout_prob={out_r['estimated_probability']:.4f}"
        )


if __name__ == "__main__":
    main()
