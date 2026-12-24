"""Phase C (v0.3.9): Gate Application Library (ProbabilityEstimation / QuantumKernelClustering / VQEGroundState) テスト。"""

from __future__ import annotations

import math

import pytest

from qudas.algorithms import IterativeAmplitudeEstimation, QuantumKernel, VQE
from qudas.api import catalog
from qudas.application import (
    ApplicationValidationError,
    ProbabilityEstimationAdapter,
    QuantumKernelClusteringAdapter,
    VQEGroundStateAdapter,
    get_application_adapter,
    list_application_adapters,
)
from qudas.applications import (
    ProbabilityEstimation,
    QuantumKernelClustering,
    VQEGroundState,
)
from qudas.pipeline.model import QdPipelineModel

# =========================================================================
# 1. ProbabilityEstimation (故障確率・欠品確率・期待損失)
# =========================================================================


class TestProbabilityEstimationApplication:
    def test_same_algorithm_reused_across_failure_stockout_and_expected_loss(self):
        # 同一 IQAE アルゴリズム設定を3つの異なる業務問題に再利用
        iqae = IterativeAmplitudeEstimation(
            epsilon=0.03, confidence=0.95, shots=100, execution_mode="shots", seed=42
        )

        # (a) 設備故障発生確率
        failure_app = ProbabilityEstimation(
            domain="failure_probability",
            outcomes=[
                {"label": "normal", "probability": 0.72, "is_event": False},
                {"label": "degraded", "probability": 0.18, "is_event": False},
                {"label": "minor_fault", "probability": 0.07, "is_event": True},
                {"label": "critical_fault", "probability": 0.03, "is_event": True},
            ],
        )
        out_fail = failure_app.solve(algorithm=iqae)
        assert out_fail["domain"] == "failure_probability"
        assert out_fail["mode"] == "event_probability"
        assert math.isclose(out_fail["exact_probability"], 0.10, abs_tol=1e-9)
        lo, hi = out_fail["confidence_interval"]
        assert lo <= 0.10 <= hi
        assert out_fail["unsupported_metrics"] == ["VaR", "CVaR"]
        assert out_fail["cost_breakdown"]["state_prep_gate_count"] > 0
        assert out_fail["classical_monte_carlo_comparison"] is not None
        assert out_fail["evaluation"]["timing"]["total_s"] > 0

        # (b) 需要変動による欠品確率
        stockout_app = ProbabilityEstimation(
            domain="stockout_probability",
            outcomes=[
                {"label": "low_demand", "probability": 0.30, "is_event": False},
                {"label": "normal_demand", "probability": 0.45, "is_event": False},
                {"label": "high_demand", "probability": 0.15, "is_event": True},
                {"label": "spike_demand", "probability": 0.10, "is_event": True},
            ],
        )
        out_stock = stockout_app.solve(algorithm=iqae)
        assert out_stock["domain"] == "stockout_probability"
        assert math.isclose(out_stock["exact_probability"], 0.25, abs_tol=1e-9)
        lo_s, hi_s = out_stock["confidence_interval"]
        assert lo_s <= 0.25 <= hi_s

        # (c) 離散分布の期待損失
        loss_app = ProbabilityEstimation(
            domain="expected_loss",
            outcomes=[
                {"label": "no_loss", "probability": 0.65, "loss": 0.0},
                {"label": "small_loss", "probability": 0.20, "loss": 50.0},
                {"label": "medium_loss", "probability": 0.10, "loss": 200.0},
                {"label": "severe_loss", "probability": 0.05, "loss": 1000.0},
            ],
        )
        out_loss = loss_app.solve(algorithm=iqae)
        # 0*0.65 + 50*0.20 + 200*0.10 + 1000*0.05 = 80.0
        assert out_loss["mode"] == "expected_loss"
        assert math.isclose(out_loss["exact_expected_loss"], 80.0, abs_tol=1e-9)
        lo_l, hi_l = out_loss["expected_loss_ci"]
        assert lo_l <= 80.0 <= hi_l
        assert out_loss["payoff_normalization"] is not None

    def test_probability_estimation_3layer_pipeline_save_load_and_validation(
        self, tmp_path
    ):
        # 不正入力は拒否
        with pytest.raises(ApplicationValidationError):
            ProbabilityEstimation(
                outcomes=[
                    {"label": "a", "probability": 0.4, "is_event": False},
                    {"label": "b", "probability": 0.4, "is_event": True},
                ]
            )

        app = ProbabilityEstimation(
            domain="loss_probability",
            outcomes=[
                {"label": "safe", "probability": 0.80, "is_event": False},
                {"label": "loss", "probability": 0.20, "is_event": True},
            ],
        )
        model = app.build_pipeline_model(
            IterativeAmplitudeEstimation(
                epsilon=0.04, confidence=0.95, shots=80, execution_mode="exact", seed=1
            )
        )
        path = tmp_path / "prob_risk_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        res_map = loaded.run(app.app_input)
        out = (
            res_map["decode"]
            if isinstance(res_map, dict) and "decode" in res_map
            else res_map
        )
        assert math.isclose(out["estimated_probability"], 0.20, abs_tol=1e-3)
        assert out["evaluation"]["timing"]["total_s"] > 0


# =========================================================================
# 2. QuantumKernelClustering
# =========================================================================


class TestQuantumKernelClusteringApplication:
    def test_quantum_kernel_clustering_spectral_and_agglomerative_with_classical_comparison(
        self,
    ):
        records = [
            {"id": "cust_a1", "features": [1.0, 1.1]},
            {"id": "cust_a2", "features": [1.2, 0.9]},
            {"id": "cust_a3", "features": [0.9, 1.0]},
            {"id": "cust_b1", "features": [9.0, 9.2]},
            {"id": "cust_b2", "features": [8.8, 9.1]},
            {"id": "cust_b3", "features": [9.1, 8.9]},
        ]
        app = QuantumKernelClustering(
            records=records,
            n_clusters=2,
            preprocess="minmax_pi",
            clustering_method="spectral",
            compare_classical_kernel="rbf",
            random_state=0,
        )
        out = app.solve(
            QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact")
        )
        labels = out["cluster_labels"]
        assert len(labels) == 6
        assert labels[0] == labels[1] == labels[2]
        assert labels[3] == labels[4] == labels[5]
        assert labels[0] != labels[3]

        # 量子・古典の役割分離が明示されていること
        assert out["computation_roles"]["quantum"] == "kernel_matrix_estimation"
        assert "clustering" in out["computation_roles"]["classical"]
        assert out["computation_roles"]["hybrid"] is True
        assert out["cluster_metrics"]["silhouette_score"] > 0.5
        assert out["classical_baseline_comparison"][
            "adjusted_rand_index_vs_classical"
        ] == pytest.approx(1.0)
        assert out["evaluation"]["timing"]["total_s"] > 0

        # Agglomerative + shots モードでも動作
        app_agg = QuantumKernelClustering(
            records=records,
            n_clusters=2,
            clustering_method="agglomerative",
            random_state=0,
        )
        out_sh = app_agg.solve(
            QuantumKernel(
                feature_map="angle_ry",
                reps=1,
                execution_mode="shots",
                shots=1024,
                enforce_psd=True,
                seed=7,
            )
        )
        assert out_sh["kernel_diagnostics"]["is_psd"] is True
        assert out_sh["evaluation"]["resources"]["shots"] > 0

    def test_quantum_kernel_clustering_3layer_pipeline_save_load(self, tmp_path):
        app = QuantumKernelClustering(
            features=[[0.1, 0.2], [0.2, 0.1], [5.0, 5.1], [5.1, 4.9]],
            sample_ids=["s0", "s1", "s2", "s3"],
            n_clusters=2,
        )
        model = app.build_pipeline_model(
            QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact")
        )
        path = tmp_path / "qkc_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        res_map = loaded.run(app.app_input)
        out = (
            res_map["decode"]
            if isinstance(res_map, dict) and "decode" in res_map
            else res_map
        )
        assert out["sample_ids"] == ["s0", "s1", "s2", "s3"]
        assert out["cluster_labels"][0] == out["cluster_labels"][1]
        assert out["cluster_labels"][2] == out["cluster_labels"][3]
        assert out["cluster_labels"][0] != out["cluster_labels"][2]


# =========================================================================
# 3. VQEGroundState Application
# =========================================================================


class TestVQEGroundStateApplication:
    def test_vqe_ground_state_application_and_3layer_pipeline(self, tmp_path):
        app = VQEGroundState(
            pauli_terms={"Z": 0.6, "X": 0.8},
            system_name="spin_1q_zx",
        )
        out = app.solve(
            VQE(
                ansatz="two_local",
                reps=1,
                optimizer="powell",
                expectation_mode="exact",
                max_iter=60,
                seed=42,
            )
        )
        assert out["system_name"] == "spin_1q_zx"
        assert out["num_qubits"] == 1
        assert math.isclose(out["exact_ground_energy"], -1.0, abs_tol=1e-9)
        assert abs(out["estimated_ground_energy"] - (-1.0)) < 1e-3
        assert out["global_optimality_guaranteed"] is False
        assert len(out["convergence_history"]) > 0
        assert out["evaluation"]["timing"]["total_s"] > 0

        # 3階層 Pipeline 保存・復元
        model = app.build_pipeline_model(
            VQE(
                ansatz="ry_cnot",
                reps=1,
                optimizer="powell",
                expectation_mode="exact",
                max_iter=40,
                seed=42,
            )
        )
        p = tmp_path / "vqe_app_pipe.json"
        model.save(p)
        loaded = QdPipelineModel.load(p)
        res_map = loaded.run(app.app_input)
        out2 = (
            res_map["decode"]
            if isinstance(res_map, dict) and "decode" in res_map
            else res_map
        )
        assert abs(out2["estimated_ground_energy"] - (-1.0)) < 1e-2


# =========================================================================
# 4. Registry & Catalog 整合性
# =========================================================================


def test_gate_applications_registered_in_registry_and_catalog():
    ids = [item["adapter_id"] for item in list_application_adapters()]
    assert "probability.risk_estimation" in ids
    assert "clustering.quantum_kernel" in ids
    assert "vqe.ground_state" in ids
    assert isinstance(
        get_application_adapter("probability.risk_estimation"),
        ProbabilityEstimationAdapter,
    )
    assert isinstance(
        get_application_adapter("clustering.quantum_kernel"),
        QuantumKernelClusteringAdapter,
    )
    assert isinstance(
        get_application_adapter("vqe.ground_state"), VQEGroundStateAdapter
    )

    cat = catalog()
    cat_ids = [item["adapter_id"] for item in cat["application_adapters"]]
    assert "probability.risk_estimation" in cat_ids
    assert "clustering.quantum_kernel" in cat_ids
    assert "vqe.ground_state" in cat_ids
