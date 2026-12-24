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
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", epsilon=0.03, seed=5
            )
        )
        assert p_pm.dependencies == ["qudas", "pennylane", "scipy"]
        rep_p = p_pm.verify_reproducibility(p_app.app_input, trials=2)
        assert rep_p["environment_compatibility"]["compatible"] is True
        assert rep_p["reproduced"] is True

        # 2. VQEGroundState (PennyLane)
        v_app = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8})
        v_pm = v_app.build_pipeline_model(
            VQE(
                backend="pennylane",
                ansatz="real_amplitudes",
                reps=1,
                max_iter=15,
                seed=5,
            )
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
            QuantumKernel(
                backend="pennylane",
                feature_map="angle_ry",
                reps=1,
                execution_mode="exact",
                seed=3,
            )
        )
        assert "pennylane" in cls_pm.dependencies
        rep_c = cls_pm.verify_reproducibility(cls_app.app_input, trials=2)
        assert rep_c["environment_compatibility"]["compatible"] is True
        assert rep_c["reproduced"] is True

        # 4. FeatureSelection (FMQA)
        fs_app = FeatureSelection(
            features=[
                [0.1, 0.8, 0.2],
                [0.2, 0.7, 0.1],
                [0.9, 0.1, 0.8],
                [0.8, 0.2, 0.9],
                [0.3, 0.6, 0.2],
                [0.7, 0.2, 0.8],
            ],
            targets=[0.1, 0.2, 0.9, 0.8, 0.3, 0.7],
            evaluator_id="qudas.fs.ridge_mse",
        )
        fs_pm = fs_app.build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="dimod_exact",
                seed=9,
            )
        )
        rep_fs = fs_pm.verify_reproducibility(fs_app.app_input, trials=2)
        assert rep_fs["environment_compatibility"]["compatible"] is True
        assert rep_fs["reproduced"] is True

        # 5. BinaryDesignOptimization (FMQA)
        d_app = BinaryDesignOptimization(
            variables=["a", "b", "c"],
            evaluator_id="qudas.design.quadratic",
            evaluator_params={"linear": [-2.0, 1.0, -1.5], "constant": 0.5},
        )
        d_pm = d_app.build_pipeline_model(
            FMQA(
                latent_dim=2,
                initial_samples=4,
                max_iterations=4,
                sampler="dimod_exact",
                seed=9,
            )
        )
        d_path = tmp_path / "design.json"
        d_pm.save(d_path)
        loaded_d = QdPipelineModel.load(d_path)
        rep_d = loaded_d.verify_reproducibility(d_app.app_input, trials=2)
        assert rep_d["reproduced"] is True

    def test_environment_compatibility_detects_missing_registered_evaluator_and_pennylane_no_qiskit(
        self,
    ):
        d_app = BinaryDesignOptimization(
            variables=["a", "b", "c"],
            evaluator_id="qudas.design.quadratic",
            evaluator_params={"linear": [-1.0, 0.5, -0.5]},
        )
        d_pm = d_app.build_pipeline_model()
        d_pm.execution_requirements["required_evaluator_ids"] = [
            "nonexistent.evaluator.v1"
        ]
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
            IterativeAmplitudeEstimation(
                backend="pennylane", execution_mode="exact", epsilon=0.04, seed=1
            )
        )
        p_compat = p_pm.check_environment_compatibility()
        assert p_compat["compatible"] is True
        assert "qiskit-aer" not in p_compat["missing_dependencies"]


class TestMetricsVisualizationAndCatalog:
    def test_new_metrics_paradigms_and_semantic_comparison_guard(self):
        from qudas import metrics
        from qudas.metrics import (
            evaluate_metrics,
            infer_paradigm,
            validate_metric_comparison,
        )
        from qudas.result.common import QdExperimentResult, ResourceInfo
        from qudas.result.compare import infer_convergence_guarantee

        # 1. Paradigm inference for PennyLane & hybrid algorithms
        r_pl_iqae = QdExperimentResult(
            algorithm="qae.iterative",
            backend="pennylane_shots",
            problem_objective=0.31,
            provenance={
                "problem_id": "amplitude_estimation",
                "problem_fingerprint": "fp1",
                "objective_meaning": "probability",
            },
        )
        assert infer_paradigm(r_pl_iqae) == "gate"
        assert (
            infer_convergence_guarantee(r_pl_iqae)
            == "probabilistic_confidence_interval"
        )

        r_fmqa = QdExperimentResult(
            algorithm="fmqa.hybrid",
            backend="dwave_neal_sa",
            problem_objective=-4.2,
            resources=ResourceInfo(
                num_variables=5, extra={"num_blackbox_evaluations": 18}
            ),
            provenance={
                "problem_id": "blackbox_binary",
                "problem_fingerprint": "fp2",
                "objective_meaning": "blackbox_cost",
                "verification_results": {"fm_to_qubo_max_energy_mismatch": 1e-13},
            },
        )
        assert infer_paradigm(r_fmqa) == "annealing"
        assert infer_convergence_guarantee(r_fmqa) == "stochastic_surrogate_heuristic"
        m_vals = evaluate_metrics(r_fmqa, ["fm_qubo_mismatch", "blackbox_evaluations"])
        assert m_vals["fm_qubo_mismatch"] == pytest.approx(1e-13)
        assert m_vals["blackbox_evaluations"] == 18

        # 2. Classification & PSD delta metrics
        r_cls = QdExperimentResult(
            algorithm="quantum_kernel.qiskit",
            backend="pennylane_exact",
            problem_objective=0.88,
            solution={
                "classification_metrics": {"accuracy": 0.95, "f1_macro": 0.94},
                "diagnostics": {"raw_min_eigenvalue": -0.04, "min_eigenvalue": 0.0},
            },
            provenance={"problem_id": "quantum_kernel", "problem_fingerprint": "fp3"},
        )
        c_vals = evaluate_metrics(
            r_cls,
            [
                metrics.classification_accuracy,
                metrics.classification_f1,
                metrics.kernel_psd_delta,
            ],
        )
        assert c_vals["classification_accuracy"] == pytest.approx(0.95)
        assert c_vals["classification_f1"] == pytest.approx(0.94)
        assert c_vals["kernel_psd_delta"] == pytest.approx(0.04)

        # 3. Same metric name with different mathematical definitions MUST be marked non-comparable
        r_a = QdExperimentResult(
            algorithm="alg_a",
            backend="pennylane_exact",
            problem_objective=0.85,
            provenance={"objective_meaning": "classification_accuracy"},
        )
        r_b = QdExperimentResult(
            algorithm="alg_b",
            backend="qiskit_statevector",
            problem_objective=-1.25,
            provenance={"objective_meaning": "ground_state_energy"},
        )
        check = validate_metric_comparison([r_a, r_b], metrics.problem_objective)
        assert check["valid"] is False
        assert check["comparable"] is False
        assert any("incompatible mathematical meanings" in e for e in check["errors"])

    def test_fmqa_and_kernel_train_test_visualizations(self, tmp_path):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from qudas.result.common import QdExperimentResult
        from qudas.result.visualize import visualize_experiment_result

        # FMQA convergence plot
        r_fmqa = QdExperimentResult(
            algorithm="fmqa.hybrid",
            backend="dwave_neal_sa",
            problem_objective=-2.5,
            raw={
                "convergence_history": [
                    {
                        "iteration": 0,
                        "energy": -1.0,
                        "candidate_objective": -1.0,
                        "surrogate_prediction": -0.9,
                    },
                    {
                        "iteration": 1,
                        "energy": -2.5,
                        "candidate_objective": -2.5,
                        "surrogate_prediction": -2.4,
                    },
                ]
            },
        )
        fig_fm = visualize_experiment_result(
            r_fmqa, show=False, save_path=tmp_path / "fmqa.png"
        )
        assert fig_fm.axes[0].get_title().startswith("FMQA Hybrid Convergence")
        assert (tmp_path / "fmqa.png").exists()
        plt.close(fig_fm)

        # Kernel Train + Test side-by-side matrix plot
        r_kern = QdExperimentResult(
            algorithm="quantum_kernel.qiskit",
            backend="pennylane_exact",
            solution={
                "kernel_matrix": [[1.0, 0.2], [0.2, 1.0]],
                "test_kernel_matrix": [[0.9, 0.3]],
            },
        )
        fig_k = visualize_experiment_result(
            r_kern, show=False, save_path=tmp_path / "kern.png"
        )
        assert len(fig_k.axes) >= 2
        assert (tmp_path / "kern.png").exists()
        plt.close(fig_k)

    def test_v0311_catalog_completeness_and_status_separation(self):
        from qudas.api import catalog

        cat = catalog()
        alg_map = {e["algorithm_id"]: e for e in cat["algorithm_catalog"]}
        app_map = {e["adapter_id"]: e for e in cat["application_catalog"]}

        assert "pennylane" in alg_map["qae.iterative"]["supported_frameworks"]
        assert "pennylane" in alg_map["qae.iterative"]["supported_backends"]
        assert "epsilon" in alg_map["qae.iterative"]["typed_parameters"]
        assert "classification.quantum_kernel" in app_map
        assert "fmqa.feature_selection" in app_map
        assert "fmqa.design_optimization" in app_map

        for entry in cat["algorithm_catalog"]:
            assert entry["implementation_status"] == "implemented"
            assert isinstance(entry.get("typed_parameters"), dict)
            assert "persistence" in entry
            assert "available_metrics" in entry
            assert "constraints_and_limitations" in entry
            assert "recommended_uses" in entry
        assert len(alg_map["vqe.qiskit"]["typed_parameters"]) >= 5
        assert len(alg_map["fmqa.hybrid"]["typed_parameters"]) >= 5

        for entry in cat["application_catalog"]:
            assert entry["implementation_status"] == "implemented"
            assert "io_schema" in entry
            assert "supported_backends" in entry
            assert "persistence" in entry
            assert "constraints_and_limitations" in entry
            assert "recommended_uses" in entry

        # Partial and unimplemented items separated clearly
        part_ids = {item["id"]: item for item in cat["partial_or_unimplemented"]}
        assert "gate.cudaq_backend" in part_ids
        assert (
            part_ids["gate.cudaq_backend"]["implementation_status"] == "unimplemented"
        )
        assert "probability.var_cvar.adaptive_threshold_search" in part_ids
        assert (
            part_ids["probability.var_cvar.adaptive_threshold_search"][
                "implementation_status"
            ]
            == "unimplemented"
        )
        assert "iqae.statistical_adaptive_pooling_ci" not in part_ids
        assert "iqae.noisy_hardware_statistical_guarantee" in part_ids
        assert (
            part_ids["iqae.noisy_hardware_statistical_guarantee"][
                "implementation_status"
            ]
            == "unimplemented"
        )
        assert "classification.trained_svm_weight_persistence" in part_ids
        assert "fmqa.arbitrary_callable_json_persistence" in part_ids
        metric_ids = {m.metric_id for m in cat["metrics"]}
        assert "classification_accuracy" in metric_ids
        assert "fm_qubo_mismatch" in metric_ids
