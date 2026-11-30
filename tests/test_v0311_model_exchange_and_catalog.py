"""Qudas v0.3.11 Phase E tests: Model Exchange, Reproducibility, Contracts, Metrics, Viz & Catalog."""

from __future__ import annotations

import pytest

from qudas.algorithms import FMQA, IterativeAmplitudeEstimation, QuantumKernel, VQE
from qudas.applications import (
    BinaryDesignOptimization,
    FeatureSelection,
    ProbabilityEstimation,
    QuantumKernelClassification,
    QuantumKernelClustering,
    VQEGroundState,
)
from qudas.pipeline.model import QdPipelineModel


class TestModelExchangeAndCompatibility:
    def test_verify_reproducibility_works_across_all_v03x_applications(self, tmp_path):
        # 1. ProbabilityEstimation (PennyLane)
        p_app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.75, "is_event": False},
                {"label": "fail", "probability": 0.25, "is_event": True},
            ],
            domain="failure_probability",
        )
        p_pm = p_app.build_pipeline_model(
            IterativeAmplitudeEstimation(backend="pennylane", execution_mode="exact", epsilon=0.03, seed=5)
        )
        assert p_pm.dependencies == ["qudas", "pennylane", "scipy"]
        rep_p = p_pm.verify_reproducibility(p_app.app_input, trials=2)
        assert rep_p["environment_compatibility"]["compatible"] is True
        assert rep_p["reproduced"] is True

        # 2. VQEGroundState (PennyLane)
        v_app = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8})
        v_pm = v_app.build_pipeline_model(
            VQE(backend="pennylane", ansatz="real_amplitudes", reps=1, max_iter=15, seed=5)
        )
        assert v_pm.dependencies == ["qudas", "pennylane", "scipy"]
        rep_v = v_pm.verify_reproducibility(v_app.app_input, trials=2)
        assert rep_v["environment_compatibility"]["compatible"] is True
        assert rep_v["reproduced"] is True

        # 3. QuantumKernelClassification (PennyLane)
        cls_app = QuantumKernelClassification(
            X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.6, 2.4]],
            y_train=[0, 0, 1, 1],
            X_test=[[0.15, 0.15], [2.5, 2.5]],
            y_test=[0, 1],
        )
        cls_pm = cls_app.build_pipeline_model(
            QuantumKernel(backend="pennylane", feature_map="angle_ry", reps=1, execution_mode="exact", seed=3)
        )
        assert "pennylane" in cls_pm.dependencies
        rep_c = cls_pm.verify_reproducibility(cls_app.app_input, trials=2)
        assert rep_c["environment_compatibility"]["compatible"] is True
        assert rep_c["reproduced"] is True

        # 4. FeatureSelection (FMQA)
        fs_app = FeatureSelection(
            features=[[0.1, 0.8, 0.2], [0.2, 0.7, 0.1], [0.9, 0.1, 0.8], [0.8, 0.2, 0.9], [0.3, 0.6, 0.2], [0.7, 0.2, 0.8]],
            targets=[0.1, 0.2, 0.9, 0.8, 0.3, 0.7],
            evaluator_id="qudas.fs.ridge_mse",
        )
        fs_pm = fs_app.build_pipeline_model(FMQA(latent_dim=2, initial_samples=4, max_iterations=4, sampler="dimod_exact", seed=9))
        rep_fs = fs_pm.verify_reproducibility(fs_app.app_input, trials=2)
        assert rep_fs["environment_compatibility"]["compatible"] is True
        assert rep_fs["reproduced"] is True

        # 5. BinaryDesignOptimization (FMQA)
        d_app = BinaryDesignOptimization(
            variables=["a", "b", "c"],
            evaluator_id="qudas.design.quadratic",
            evaluator_params={"linear": [-2.0, 1.0, -1.5], "constant": 0.5},
        )
        d_pm = d_app.build_pipeline_model(FMQA(latent_dim=2, initial_samples=4, max_iterations=4, sampler="dimod_exact", seed=9))
        d_path = tmp_path / "design.json"
        d_pm.save(d_path)
        loaded_d = QdPipelineModel.load(d_path)
        rep_d = loaded_d.verify_reproducibility(d_app.app_input, trials=2)
        assert rep_d["reproduced"] is True

    def test_environment_compatibility_detects_missing_registered_evaluator_and_pennylane_no_qiskit(self):
        d_app = BinaryDesignOptimization(
            variables=["a", "b", "c"],
            evaluator_id="qudas.design.quadratic",
            evaluator_params={"linear": [-1.0, 0.5, -0.5]},
        )
        d_pm = d_app.build_pipeline_model()
        d_pm.execution_requirements["required_evaluator_ids"] = ["nonexistent.evaluator.v1"]
        compat = d_pm.check_environment_compatibility()
        assert compat["compatible"] is False
        assert "nonexistent.evaluator.v1" in compat["missing_evaluators"]

        # PennyLane IQAE pipeline should NOT claim qiskit-aer is missing
        p_app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.7, "is_event": False},
                {"label": "fail", "probability": 0.3, "is_event": True},
            ]
        )
        p_pm = p_app.build_pipeline_model(
            IterativeAmplitudeEstimation(backend="pennylane", execution_mode="exact", epsilon=0.04, seed=1)
        )
        p_compat = p_pm.check_environment_compatibility()
        assert p_compat["compatible"] is True
        assert "qiskit-aer" not in p_compat["missing_dependencies"]
