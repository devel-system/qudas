"""Qudas v0.3.16: multi_threshold Pipeline / Model Exchange / 同時被覆."""

from __future__ import annotations

import math

import pytest

from qudas.algorithms import IterativeAmplitudeEstimation
from qudas.application.base import ApplicationValidationError
from qudas.application.risk_multi_threshold import allocate_simultaneous_confidence
from qudas.applications import ProbabilityEstimation
from qudas.pipeline.model import QdPipelineModel

LOSS_OUTCOMES = [
    {"label": "none", "probability": 0.50, "loss": 0.0},
    {"label": "small", "probability": 0.30, "loss": 10.0},
    {"label": "medium", "probability": 0.15, "loss": 50.0},
    {"label": "large", "probability": 0.05, "loss": 200.0},
]


def _exact_exceedance(threshold: float) -> float:
    return sum(o["probability"] for o in LOSS_OUTCOMES if o["loss"] >= threshold)


class TestBonferroniAllocation:
    def test_bonferroni_split(self):
        cov = allocate_simultaneous_confidence(0.95, 3, "bonferroni")
        assert cov["effective_per_threshold_confidence"] == pytest.approx(
            1.0 - 0.05 / 3.0
        )
        assert cov["nominal_confidence"] == 0.95
        assert (
            "VaR" not in cov["note"]
            or "NOT" in cov["note"]
            or "not" in cov["note"].lower()
        )

    def test_none_policy_keeps_nominal(self):
        cov = allocate_simultaneous_confidence(0.9, 4, "none")
        assert cov["effective_per_threshold_confidence"] == pytest.approx(0.9)

    def test_invalid_policy(self):
        with pytest.raises(ApplicationValidationError):
            allocate_simultaneous_confidence(0.95, 2, "sidak")


class TestMultiThresholdPipeline:
    def test_build_and_roundtrip_json(self, tmp_path):
        thresholds = [10.0, 50.0, 200.0]
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="multi_threshold_risk",
            thresholds=thresholds,
            alpha_allocation="bonferroni",
        )
        alg = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="exact",
            epsilon=0.03,
            seed=21,
            confidence=0.95,
        )
        model = app.build_pipeline_model(alg)
        assert model.control_flow.kind == "parallel"
        assert any(n.type_id == "qudas.subpipeline" for n in model.nodes)
        assert any(
            n.type_id == "qudas.application.multi_threshold_aggregate"
            for n in model.nodes
        )
        path = tmp_path / "multi_thr.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        out_pipe = loaded.run(app.app_input)
        out_direct = app.solve(alg)

        assert out_pipe["mode"] == "multi_threshold"
        assert out_pipe["overall_status"] == "ok"
        assert out_pipe["thresholds"] == thresholds
        assert out_pipe["simultaneous_coverage"]["policy"] == "bonferroni"
        assert out_pipe["simultaneous_coverage"][
            "effective_per_threshold_confidence"
        ] == pytest.approx(1.0 - 0.05 / 3.0)
        assert out_direct["simultaneous_coverage"][
            "effective_per_threshold_confidence"
        ] == pytest.approx(
            out_pipe["simultaneous_coverage"]["effective_per_threshold_confidence"]
        )
        for row, thr in zip(out_pipe["threshold_results"], thresholds):
            assert row["status"] == "ok"
            assert row["threshold"] == thr
            assert row["exact_probability"] == pytest.approx(
                _exact_exceedance(thr), abs=1e-12
            )
            assert row["estimated_probability"] == pytest.approx(
                _exact_exceedance(thr), abs=1e-8
            )
        # 資源集計: Oracle Queries は閾値数分の和
        assert out_pipe["cost_breakdown"]["num_thresholds"] == 3
        assert out_pipe["cost_breakdown"]["num_successful_thresholds"] == 3
        assert "state_prep_note" in out_pipe["cost_breakdown"]
        assert "VaR" in out_pipe["unsupported_metrics"]

    @pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
    def test_backend_schema_parity(self, backend):
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="multi_threshold_risk",
            thresholds=[50.0, 200.0],
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend=backend, execution_mode="exact", epsilon=0.02, seed=3
            )
        )
        assert set(out.keys()) >= {
            "domain",
            "mode",
            "threshold_results",
            "simultaneous_coverage",
            "cost_breakdown",
            "unsupported_metrics",
            "evaluation",
            "overall_status",
        }
        assert out["mode"] == "multi_threshold"
        assert len(out["threshold_results"]) == 2

    def test_single_threshold_via_multi_api(self):
        app = ProbabilityEstimation(
            LOSS_OUTCOMES, domain="multi_threshold_risk", thresholds=[50.0]
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", seed=1
            )
        )
        assert out["simultaneous_coverage"]["num_thresholds"] == 1
        assert out["simultaneous_coverage"][
            "effective_per_threshold_confidence"
        ] == pytest.approx(0.95)
        assert out["threshold_results"][0]["exact_probability"] == pytest.approx(
            _exact_exceedance(50.0)
        )

    def test_duplicate_thresholds(self):
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="multi_threshold_risk",
            thresholds=[50.0, 50.0],
            alpha_allocation="bonferroni",
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend="qiskit", execution_mode="exact", seed=2
            )
        )
        # 重複でも有限集合として n=2 で Bonferroni 配分
        assert out["simultaneous_coverage"]["num_thresholds"] == 2
        assert out["simultaneous_coverage"][
            "effective_per_threshold_confidence"
        ] == pytest.approx(1.0 - 0.05 / 2.0)
        assert len(out["threshold_results"]) == 2

    def test_boundary_and_invalid_threshold(self):
        # 境界: 最小損失未満 → 超過確率 1
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="multi_threshold_risk",
            thresholds=[-1.0, 0.0, 200.0, 1e9],
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", seed=4
            )
        )
        assert out["threshold_results"][0]["exact_probability"] == pytest.approx(1.0)
        assert out["threshold_results"][1]["exact_probability"] == pytest.approx(1.0)
        assert out["threshold_results"][2]["exact_probability"] == pytest.approx(0.05)
        assert out["threshold_results"][3]["exact_probability"] == pytest.approx(0.0)

        with pytest.raises(ApplicationValidationError):
            ProbabilityEstimation(
                LOSS_OUTCOMES, domain="multi_threshold_risk", thresholds=[]
            )

    def test_shots_mode_resources_aggregated(self):
        app = ProbabilityEstimation(
            LOSS_OUTCOMES,
            domain="multi_threshold_risk",
            thresholds=[10.0, 50.0],
        )
        out = app.solve(
            IterativeAmplitudeEstimation(
                backend="qiskit",
                execution_mode="shots",
                epsilon=0.08,
                shots=40,
                seed=9,
            )
        )
        assert out["cost_breakdown"]["total_oracle_queries_sum"] is not None
        assert out["cost_breakdown"]["total_oracle_queries_sum"] > 0
        # per-threshold と sum の整合
        per = [
            (r.get("cost_breakdown") or {}).get("total_oracle_queries") or 0
            for r in out["threshold_results"]
        ]
        assert out["cost_breakdown"]["total_oracle_queries_sum"] == sum(per)

    def test_pipeline_vs_direct_reproducibility(self, tmp_path):
        thresholds = [10.0, 200.0]
        app = ProbabilityEstimation(
            LOSS_OUTCOMES, domain="multi_threshold_risk", thresholds=thresholds
        )
        alg = IterativeAmplitudeEstimation(
            backend="pennylane",
            execution_mode="shots",
            epsilon=0.06,
            shots=50,
            seed=42,
        )
        path = tmp_path / "mt.json"
        app.build_pipeline_model(alg).save(path)
        a = app.solve(alg)
        b = QdPipelineModel.load(path).run(app.app_input)
        for ra, rb in zip(a["threshold_results"], b["threshold_results"]):
            assert ra["estimated_probability"] == pytest.approx(
                rb["estimated_probability"], abs=1e-12
            )
            assert ra["confidence_interval"] == rb["confidence_interval"]
