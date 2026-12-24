"""Enterprise Sample 12: IQAE の Qiskit / PennyLane 比較。

同一の `ProbabilityEstimation` Application（故障確率・欠品確率・期待損失の 3 領域）に対し、
`backend="qiskit"` と `backend="pennylane"` を 1 引数切替のみで実行し、
推定値・信頼区間・Grover 反復資源・SDK 回路分解 Provenance を比較する。
"""

from __future__ import annotations

from qudas.applications import ProbabilityEstimation


def main() -> None:
    print("=" * 72)
    print("Enterprise 12: IQAE Qiskit vs PennyLane across 3 Risk Domains")
    print("=" * 72)

    scenarios = [
        (
            "failure_probability",
            [
                {"label": "normal", "probability": 0.72, "is_event": False},
                {"label": "degraded", "probability": 0.18, "is_event": False},
                {"label": "minor_fault", "probability": 0.07, "is_event": True},
                {"label": "critical_fault", "probability": 0.03, "is_event": True},
            ],
        ),
        (
            "stockout_probability",
            [
                {"label": "surplus", "probability": 0.45, "is_event": False},
                {"label": "balanced", "probability": 0.35, "is_event": False},
                {"label": "low_stock", "probability": 0.12, "is_event": True},
                {"label": "stockout", "probability": 0.08, "is_event": True},
            ],
        ),
        (
            "expected_loss",
            [
                {"label": "no_loss", "probability": 0.65, "loss": 0.0},
                {"label": "small_loss", "probability": 0.20, "loss": 100.0},
                {"label": "medium_loss", "probability": 0.10, "loss": 350.0},
                {"label": "large_loss", "probability": 0.05, "loss": 800.0},
            ],
        ),
    ]

    for domain, outcomes in scenarios:
        app = ProbabilityEstimation(outcomes=outcomes, domain=domain)
        out_qk = app.solve(
            backend="qiskit", execution_mode="shots", epsilon=0.04, shots=120, seed=19
        )
        out_pl = app.solve(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.04,
            shots=120,
            seed=19,
        )
        print(f"\n[{domain}] exact_p={out_qk['exact_probability']:.4f}")
        for tag, out in [("Qiskit   ", out_qk), ("PennyLane", out_pl)]:
            cb = out["cost_breakdown"]
            extra = (
                f", est_loss={out['estimated_expected_loss']:.2f} (exact={out['exact_expected_loss']:.2f})"
                if out["estimated_expected_loss"] is not None
                else ""
            )
            print(
                f"  {tag}: a_hat={out['estimated_probability']:.4f}, "
                f"CI=[{out['confidence_interval'][0]:.4f}, {out['confidence_interval'][1]:.4f}], "
                f"in_ci={out['exact_within_ci']}, queries={cb['total_oracle_queries']}, "
                f"sdk={cb['decomposition_sdk']}, Q_gates={cb['grover_operator_gate_count']}{extra}"
            )


if __name__ == "__main__":
    main()
