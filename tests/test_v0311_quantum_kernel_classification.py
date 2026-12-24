"""Phase B (v0.3.11): Quantum Kernel Supervised Classification (SVM) 検証スイート。"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from qudas.algorithms import QuantumKernel
from qudas.applications import (
    QuantumKernelClassification,
    QuantumKernelClassificationAdapter,
    QuantumKernelClustering,
)
from qudas.application.base import ApplicationValidationError
from qudas.pipeline.model import QdPipelineModel


def _make_separable_binary_dataset():
    X_train = [
        [0.05, 0.10],
        [0.12, 0.08],
        [0.18, 0.22],
        [0.08, 0.25],
        [4.80, 4.90],
        [5.10, 4.85],
        [4.95, 5.15],
        [5.20, 5.05],
    ]
    y_train = [0, 0, 0, 0, 1, 1, 1, 1]
    X_test = [
        [0.10, 0.15],
        [5.00, 4.95],
        [0.20, 0.12],
        [4.90, 5.10],
    ]
    y_test = [0, 1, 0, 1]
    return X_train, y_train, X_test, y_test


class TestQuantumKernelClassificationValidationAndLeakage:
    def test_preprocessing_fitted_on_train_only_no_test_leakage(self):
        X_train = [[0.0, 0.0], [1.0, 1.0], [0.2, 0.1], [0.9, 0.8]]
        y_train = [0, 1, 0, 1]
        # X_test に極端な外れ値があっても、X_train のスケーリング境界へ影響しないこと
        X_test_near = [[0.5, 0.5]]
        X_test_extreme = [[100.0, -50.0]]

        p_near = QuantumKernelClassification(
            X_train, y_train, X_test_near, preprocess="minmax_pi"
        ).to_problem()
        p_ext = QuantumKernelClassification(
            X_train, y_train, X_test_extreme, preprocess="minmax_pi"
        ).to_problem()

        np.testing.assert_allclose(p_near.X_train, p_ext.X_train, atol=1e-12)
        assert p_near.metadata["preprocessing"]["fitted_on"] == "X_train_only"
        assert p_near.metadata["preprocessing"]["min"] == [0.0, 0.0]
        assert p_near.metadata["preprocessing"]["max"] == [1.0, 1.0]
        # 外れ値 X_test も train の min/max=[0, 1] で線形変換されていること
        np.testing.assert_allclose(
            p_ext.X_test[0], [100.0 * math.pi, -50.0 * math.pi], atol=1e-10
        )

    def test_invalid_inputs_are_explicitly_rejected(self):
        with pytest.raises(ApplicationValidationError):
            # 単一クラスは学習不能として拒否
            QuantumKernelClassification([[0.1, 0.2], [0.3, 0.4]], [0, 0], [[0.2, 0.3]])
        with pytest.raises(ApplicationValidationError):
            # y_train 長さ不一致
            QuantumKernelClassification([[0.1, 0.2], [0.3, 0.4]], [0], [[0.2, 0.3]])
        with pytest.raises(ApplicationValidationError):
            # 特徴次元不一致
            QuantumKernelClassification(
                [[0.1, 0.2], [0.3, 0.4]], [0, 1], [[0.2, 0.3, 0.4]]
            )
        with pytest.raises(ApplicationValidationError):
            # NaN 混入
            QuantumKernelClassification(
                [[0.1, float("nan")], [0.3, 0.4]], [0, 1], [[0.2, 0.3]]
            )
        with pytest.raises(ApplicationValidationError):
            # 非正 C
            QuantumKernelClassification(
                [[0.1, 0.2], [0.3, 0.4]], [0, 1], [[0.2, 0.3]], C=-1.0
            )


class TestQuantumKernelClassificationCorrectnessAndPSD:
    def test_exact_classification_kernel_shapes_symmetry_psd_and_classical_baseline(
        self,
    ):
        X_tr, y_tr, X_te, y_te = _make_separable_binary_dataset()
        app = QuantumKernelClassification(
            X_tr,
            y_tr,
            X_te,
            y_test=y_te,
            train_sample_ids=[f"tr_{i}" for i in range(len(X_tr))],
            test_sample_ids=[f"te_{i}" for i in range(len(X_te))],
            preprocess="minmax_pi",
            C=2.0,
            probability=False,
        )
        qk = QuantumKernel(
            feature_map="angle_ry", reps=1, execution_mode="exact", backend="qiskit"
        )
        out = app.solve(qk)

        K_tr = np.asarray(out["train_kernel_matrix"], dtype=float)
        K_te = np.asarray(out["test_kernel_matrix"], dtype=float)
        assert K_tr.shape == (8, 8)
        assert K_te.shape == (4, 8)
        np.testing.assert_allclose(K_tr, K_tr.T, atol=1e-10)
        np.testing.assert_allclose(np.diag(K_tr), np.ones(8), atol=1e-10)

        assert out["kernel_diagnostics"]["train"]["is_symmetric"] is True
        assert out["kernel_diagnostics"]["train"]["is_psd"] is True
        assert out["kernel_diagnostics"]["test"]["psd_projection_applied"] is False
        assert out["kernel_diagnostics"]["test"]["shape_valid"] is True

        assert out["predicted_labels"] == y_te
        assert out["classification_metrics"]["accuracy"] == 1.0
        assert out["confusion_matrix"] == [[2, 0], [0, 2]]
        # decision_scores は未校正マージンであり確率ではない
        assert len(out["decision_scores"]) == 4
        assert out["predicted_probabilities"] is None
        assert out["probability_calibration"]["calibrated"] is False

        # サンプル順序保持
        assert out["train_sample_ids"] == [f"tr_{i}" for i in range(8)]
        assert out["test_sample_ids"] == [f"te_{i}" for i in range(4)]
        assert out["predictions"] == {"te_0": 0, "te_1": 1, "te_2": 0, "te_3": 1}

        # 古典 RBF ベースライン比較
        cls_cmp = out["classical_baseline_comparison"]
        assert cls_cmp["classical_kernel"] == "rbf"
        assert cls_cmp["classical_accuracy"] == 1.0
        assert cls_cmp["agreement_rate_with_quantum"] == 1.0
        assert "not assumed" in cls_cmp["scope_note"].lower()

        # JSON シリアライズ可能（numpy スカラーなし）
        json.dumps(out)

    def test_shots_mode_psd_projection_applied_only_to_train_not_test(self):
        X_tr, y_tr, X_te, y_te = _make_separable_binary_dataset()
        app = QuantumKernelClassification(X_tr, y_tr, X_te, y_test=y_te)

        res_no_psd = app.solve(
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="shots",
                shots=64,
                enforce_psd=False,
                seed=7,
                backend="qiskit",
            )
        )
        res_with_psd = app.solve(
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="shots",
                shots=64,
                enforce_psd=True,
                seed=7,
                backend="qiskit",
            )
        )
        # 同一 seed なので、Test Kernel Matrix には Train PSD 射影を絶対適用せず完全一致する
        np.testing.assert_allclose(
            np.asarray(res_no_psd["test_kernel_matrix"]),
            np.asarray(res_with_psd["test_kernel_matrix"]),
            atol=1e-12,
        )
        assert (
            res_with_psd["kernel_diagnostics"]["test"]["psd_projection_applied"]
            is False
        )
        assert res_with_psd["kernel_diagnostics"]["train"]["is_psd"] is True
        # 生の対角・最小固有値診断を明示保持
        assert "raw_min_eigenvalue" in res_with_psd["kernel_diagnostics"]["train"]

    def test_probability_calibration_only_when_requested_and_multiclass(self):
        # 3 クラス分類 + probability=True (Platt calibration)
        X_tr = [
            [0.0, 0.0],
            [0.1, 0.1],
            [0.2, 0.0],
            [2.5, 2.5],
            [2.6, 2.4],
            [2.4, 2.6],
            [5.0, 0.0],
            [5.1, 0.1],
            [4.9, 0.2],
        ]
        y_tr = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
        X_te = [[0.05, 0.05], [2.55, 2.5], [5.05, 0.05]]
        y_te = ["A", "B", "C"]

        app = QuantumKernelClassification(
            X_tr, y_tr, X_te, y_test=y_te, probability=True, random_state=42
        )
        out = app.solve(
            QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact")
        )
        assert out["probability_calibration"]["enabled"] is True
        assert out["probability_calibration"]["calibrated"] is True
        probs = np.asarray(out["predicted_probabilities"], dtype=float)
        assert probs.shape == (3, 3)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(3), atol=1e-6)
        assert out["predicted_labels"] == y_te


class TestQuantumKernelClassificationSDKPortabilityAndReuse:
    def test_qiskit_and_pennylane_equivalence_exact_and_shots(self):
        pennylane = pytest.importorskip("pennylane")
        assert pennylane is not None

        X_tr, y_tr, X_te, y_te = _make_separable_binary_dataset()
        app = QuantumKernelClassification(X_tr, y_tr, X_te, y_test=y_te, C=1.5)

        out_qk = app.solve(
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="exact",
                backend="qiskit",
            )
        )
        out_pl = app.solve(
            QuantumKernel(
                feature_map="zz_feature_map",
                reps=2,
                execution_mode="exact",
                backend="pennylane",
            )
        )

        # Exact モード: Train/Test Kernel・予測・Decision Score・Accuracy が数値同値
        np.testing.assert_allclose(
            np.asarray(out_qk["train_kernel_matrix"]),
            np.asarray(out_pl["train_kernel_matrix"]),
            atol=1e-11,
        )
        np.testing.assert_allclose(
            np.asarray(out_qk["test_kernel_matrix"]),
            np.asarray(out_pl["test_kernel_matrix"]),
            atol=1e-11,
        )
        assert out_qk["predicted_labels"] == out_pl["predicted_labels"]
        np.testing.assert_allclose(
            np.asarray(out_qk["decision_scores"]),
            np.asarray(out_pl["decision_scores"]),
            atol=1e-10,
        )
        assert (
            out_qk["classification_metrics"]["accuracy"]
            == out_pl["classification_metrics"]["accuracy"]
        )

        # Shots モード: 統計誤差許容範囲（完全一致を要求しない）
        sh_qk = app.solve(
            QuantumKernel(
                feature_map="angle_ry",
                reps=1,
                execution_mode="shots",
                shots=512,
                enforce_psd=True,
                seed=11,
                backend="qiskit",
            )
        )
        sh_pl = app.solve(
            QuantumKernel(
                feature_map="angle_ry",
                reps=1,
                execution_mode="shots",
                shots=512,
                enforce_psd=True,
                seed=11,
                backend="pennylane",
            )
        )
        diff_tr = np.max(
            np.abs(
                np.asarray(sh_qk["train_kernel_matrix"])
                - np.asarray(sh_pl["train_kernel_matrix"])
            )
        )
        assert diff_tr < 0.25
        assert sh_qk["classification_metrics"]["accuracy"] >= 0.75
        assert sh_pl["classification_metrics"]["accuracy"] >= 0.75

    def test_same_quantum_kernel_instance_reused_for_clustering_and_classification(
        self,
    ):
        qk = QuantumKernel(
            feature_map="angle_ry", reps=1, execution_mode="exact", backend="qiskit"
        )
        params_before = qk.get_parameters()

        cluster_app = QuantumKernelClustering(
            features=[[0.1, 0.1], [0.2, 0.15], [4.9, 5.0], [5.0, 4.8]],
            n_clusters=2,
        )
        c_out = cluster_app.solve(qk)

        X_tr, y_tr, X_te, y_te = _make_separable_binary_dataset()
        cls_app = QuantumKernelClassification(X_tr, y_tr, X_te, y_test=y_te)
        k_out = cls_app.solve(qk)

        assert c_out["cluster_labels"][0] == c_out["cluster_labels"][1]
        assert c_out["cluster_labels"][0] != c_out["cluster_labels"][2]
        assert k_out["predicted_labels"] == y_te
        assert qk.get_parameters() == params_before

    def test_pipeline_model_save_load_retrain_roundtrip_without_pickle(self, tmp_path):
        X_tr, y_tr, X_te, y_te = _make_separable_binary_dataset()
        app = QuantumKernelClassification(X_tr, y_tr, X_te, y_test=y_te, C=1.0)
        qk = QuantumKernel(
            feature_map="angle_ry", reps=1, execution_mode="exact", backend="qiskit"
        )

        direct = app.solve(qk)
        model = app.build_pipeline_model(qk)
        path = tmp_path / "qk_cls_pipeline.json"
        model.save(path)

        raw_json = path.read_text(encoding="utf-8")
        assert "pickle" not in raw_json.lower()
        assert model.validate() == []

        loaded = QdPipelineModel.load(path)
        assert loaded.validate() == []
        compat = loaded.check_environment_compatibility()
        assert compat["compatible"] is True

        restored_out = loaded.run(app.app_input)
        assert restored_out["predicted_labels"] == direct["predicted_labels"]
        np.testing.assert_allclose(
            np.asarray(restored_out["decision_scores"]),
            np.asarray(direct["decision_scores"]),
            atol=1e-11,
        )
        assert (
            restored_out["model_persistence"]["restoration_mode"]
            == "pipeline_retraining_on_rerun"
        )
        assert restored_out["model_persistence"]["trained_svm_persisted"] is False
