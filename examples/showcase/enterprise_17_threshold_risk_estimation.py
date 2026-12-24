"""Enterprise Sample 17: 離散損失分布の閾値超過・複数閾値リスク評価（IQAE 再利用）。

VaR/CVaR は同時被覆未解決のため公開 API に含めず、閾値超過確率と期待損失に限定する。
"""

from __future__ import annotations

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.applications import ProbabilityEstimation

OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def main() -> None:
    print("=" * 72)
    print("Enterprise 17: Threshold / Multi-threshold Risk via IQAE")
    print("=" * 72)

    single = ProbabilityEstimation(
        OUTCOMES, domain="threshold_exceedance", threshold=50.0
    ).solve(
        IterativeAmplitudeEstimation(
            backend="qiskit", execution_mode="shots", epsilon=0.04, shots=80, seed=17
        )
    )
    print(
        f"P(L>=50): est={single['estimated_probability']:.4f} "
        f"exact={single['exact_probability']:.4f} "
        f"CI={single['confidence_interval']}"
    )

    multi = ProbabilityEstimation(
        OUTCOMES, domain="multi_threshold_risk", thresholds=[10.0, 50.0, 200.0]
    ).solve(
        IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="shots", epsilon=0.04, shots=80, seed=17
        )
    )
    cov = multi["simultaneous_coverage"]
    print(
        f"multi-threshold policy={cov['policy']} "
        f"effective_conf={cov['effective_per_threshold_confidence']:.4f}"
    )
    for row in multi["threshold_results"]:
        print(
            f"  tau={row['threshold']:>6.1f} "
            f"est={row['estimated_probability']:.4f} "
            f"exact={row['exact_probability']:.4f}"
        )
    print(f"unsupported_metrics={multi['unsupported_metrics']}")
    print(
        "NOTE: VaR/CVaR intentionally omitted (simultaneous quantile coverage unsolved)."
    )


if __name__ == "__main__":
    main()
