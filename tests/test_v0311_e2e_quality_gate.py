"""Qudas v0.3.11 Phase G: Final E2E Integration & Quality Gate Verification."""

from __future__ import annotations

import json

import numpy as np
import pytest

import qudas
from qudas import metrics
from qudas.algorithms import FMQA, IterativeAmplitudeEstimation, QuantumKernel, VQE
from qudas.api import benchmark, compare_experiments
from qudas.applications import (
    BinaryDesignOptimization,
    FeatureSelection,
    ProbabilityEstimation,
    QuantumKernelClassification,
    QuantumKernelClustering,
    VQEGroundState,
)
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import AmplitudeEstimationProblem, MaxCutProblem
from qudas.result.common import QdExperimentResult
from qudas.result.compare import QdComparisonResult


class TestG1AlgorithmReuseAcrossApplications:
    def test_same_quantum_kernel_instance_reused_in_clustering_and_classification(self):
        kernel_alg = QuantumKernel(
            feature_map="angle_ry", reps=1, execution_mode="exact", backend="pennylane"
        )
        cls_out = QuantumKernelClassification(
            X_train=[[0.1, 0.2], [0.2, 0.1], [2.2, 2.3], [2.4, 2.1]],
            y_train=[0, 0, 1, 1],
            X_test=[[0.15, 0.15], [2.3, 2.2]],
            y_test=[0, 1],
            preprocess="minmax_pi",
        ).solve(kernel_alg)
        clu_out = QuantumKernelClustering(
            features=[[0.1, 0.2], [0.2, 0.1], [2.2, 2.3], [2.4, 2.1]],
            n_clusters=2,
            preprocess="minmax_pi",
        ).solve(kernel_alg)
        assert cls_out["classification_metrics"]["accuracy"] == pytest.approx(1.0)
        assert clu_out["cluster_labels"][0] == clu_out["cluster_labels"][1]
        assert clu_out["cluster_labels"][0] != clu_out["cluster_labels"][2]

    def test_same_fmqa_instance_reused_in_feature_selection_and_design_opt(self):
        fmqa_alg = FMQA(
            latent_dim=2,
            initial_samples=6,
            max_iterations=6,
            sampler="dimod_exact",
            seed=17,
        )
        rng = np.random.default_rng(7)
        X = rng.normal(size=(16, 4))
        y = 2.0 * X[:, 0] - 1.5 * X[:, 2]
        fs_out = FeatureSelection(
            features=X, targets=y, constraints={"max_features": 2}
        ).solve(fmqa_alg)
        des_out = BinaryDesignOptimization(
            variables=["d0", "d1", "d2", "d3"],
            constraints={"max_active": 2},
            evaluator_spec={
                "kind": "quadratic_binary",
                "params": {"linear": [-3.0, 1.0, -2.0, 2.0], "constant": 0.5},
            },
        ).solve(fmqa_alg)
        assert fs_out["constraints_satisfied"] is True
        assert des_out["constraints_satisfied"] is True
        assert fs_out["evaluation"]["algorithm"] == "fmqa.hybrid"
        assert des_out["evaluation"]["algorithm"] == "fmqa.hybrid"

    def test_same_iqae_instance_reused_across_three_risk_domains(self):
        iqae_alg = IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.03, seed=5
        )
        for domain, outcomes in [
            (
                "failure_probability",
                [
                    {"label": "ok", "probability": 0.85, "is_event": False},
                    {"label": "fail", "probability": 0.15, "is_event": True},
                ],
            ),
            (
                "stockout_probability",
                [
                    {"label": "ok", "probability": 0.8, "is_event": False},
                    {"label": "out", "probability": 0.2, "is_event": True},
                ],
            ),
            (
                "expected_loss",
                [
                    {"label": "none", "probability": 0.7, "loss": 0.0},
                    {"label": "high", "probability": 0.3, "loss": 100.0},
                ],
            ),
        ]:
            out = ProbabilityEstimation(outcomes=outcomes, domain=domain).solve(
                iqae_alg
            )
            assert out["domain"] == domain
            assert out["exact_within_ci"] is True
            assert out["evaluation"]["backend"] == "pennylane_exact"


class TestG2AndG4SDKPortabilityAndNoFrameworkLeak:
    def test_all_portable_gate_apps_switch_qiskit_pennylane_and_emit_pure_json(self):
        apps_and_algs = [
            (
                VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8}),
                lambda b: VQE(
                    backend=b, ansatz="real_amplitudes", reps=1, max_iter=20, seed=5
                ),
                "estimated_ground_energy",
            ),
            (
                ProbabilityEstimation(
                    outcomes=[
                        {"label": "ok", "probability": 0.75, "is_event": False},
                        {"label": "fail", "probability": 0.25, "is_event": True},
                    ],
                    domain="failure_probability",
                ),
                lambda b: IterativeAmplitudeEstimation(
                    backend=b, execution_mode="exact", epsilon=0.03, seed=5
                ),
                "estimated_probability",
            ),
            (
                QuantumKernelClustering(
                    features=[[0.1, 0.2], [0.2, 0.1], [2.2, 2.3], [2.4, 2.2]],
                    n_clusters=2,
                ),
                lambda b: QuantumKernel(
                    backend=b,
                    feature_map="zz_feature_map",
                    reps=1,
                    execution_mode="exact",
                ),
                "cluster_labels",
            ),
            (
                QuantumKernelClassification(
                    X_train=[[0.1, 0.2], [0.2, 0.1], [2.2, 2.3], [2.4, 2.2]],
                    y_train=[0, 0, 1, 1],
                    X_test=[[0.15, 0.15], [2.3, 2.25]],
                    y_test=[0, 1],
                ),
                lambda b: QuantumKernel(
                    backend=b,
                    feature_map="zz_feature_map",
                    reps=1,
                    execution_mode="exact",
                ),
                "predicted_labels",
            ),
        ]

        for app, make_alg, key in apps_and_algs:
            out_qk = app.solve(make_alg("qiskit"))
            out_pl = app.solve(make_alg("pennylane"))
            # Zero framework object leak: pure JSON serialization without custom encoders
            dumped_qk = json.dumps(out_qk, allow_nan=False)
            dumped_pl = json.dumps(out_pl, allow_nan=False)
            assert "QuantumCircuit" not in dumped_qk
            assert "QuantumTape" not in dumped_pl
            if isinstance(out_qk[key], float):
                assert out_qk[key] == pytest.approx(out_pl[key], abs=1e-4)
            else:
                assert out_qk[key] == out_pl[key]


class TestG5StatisticalBenchmarkAndSemanticSafety:
    def test_benchmark_multi_backend_and_small_sample_warning_and_missing_handling(
        self,
    ):
        prob = AmplitudeEstimationProblem(probabilities=[0.7, 0.3], good_states=[1])
        bench = benchmark(
            [prob],
            algorithms=[
                IterativeAmplitudeEstimation(
                    backend="qiskit", execution_mode="shots", epsilon=0.04, shots=80
                ),
                IterativeAmplitudeEstimation(
                    backend="pennylane", execution_mode="shots", epsilon=0.04, shots=80
                ),
            ],
            seeds=(1, 2),
            reference_algorithm=None,
        )
        summary = bench.scaling_summary()
        assert len(summary["by_size"]) == 1
        qae_stats = summary["by_size"][0]["algorithms"]["qae.iterative"]
        assert qae_stats["num_trials"] == 4
        assert qae_stats["small_sample_warning"] is True
        backends = {r.backend for r in bench.comparisons[0].results}
        assert backends == {"qiskit_aer", "pennylane_shots"}

        # Comparison with failed result does NOT fabricate 0.0
        ok_res = IterativeAmplitudeEstimation(
            backend="pennylane", execution_mode="exact", epsilon=0.04, seed=1
        ).run(prob)
        err_res = QdExperimentResult(
            status="error",
            algorithm="qae.iterative",
            backend="pennylane_shots",
            problem_objective=None,
            sense="estimate",
            provenance=dict(ok_res.provenance),
            message="Simulated backend failure",
        )
        cmp_res = QdComparisonResult(
            results=[ok_res, err_res],
            problem_id=prob.problem_id,
            sense=prob.sense,
        )
        table = cmp_res.summary_table(
            [metrics.problem_objective, metrics.estimation_error_bound]
        )
        assert len(table) == 2
        assert table[1]["problem_objective"] is None
        assert table[1]["estimation_error_bound"] is None

        # Same-named metric with incompatible objective_meaning is rejected by compare_metric
        mismatch_res = QdExperimentResult(
            status="ok",
            algorithm="classical.custom",
            backend="numpy",
            problem_objective=0.5,
            sense="estimate",
            provenance={
                **dict(ok_res.provenance),
                "objective_meaning": "log_likelihood_instead_of_amplitude",
            },
        )
        cmp_mismatch = QdComparisonResult(
            results=[ok_res, mismatch_res],
            problem_id=prob.problem_id,
            sense=prob.sense,
        )
        m_report = cmp_mismatch.compare_metric(metrics.problem_objective)
        assert m_report["validation"]["comparable"] is False

    def test_pennylane_pipeline_compat_never_demands_qiskit(self, monkeypatch):
        import importlib.util

        orig_find_spec = importlib.util.find_spec

        def _hide_gate_sdks(name, package=None):
            if name in ("qiskit", "qiskit_aer", "pennylane", "scipy"):
                return None
            return orig_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _hide_gate_sdks)
        app = ProbabilityEstimation(
            outcomes=[
                {"label": "ok", "probability": 0.8, "is_event": False},
                {"label": "fail", "probability": 0.2, "is_event": True},
            ]
        )
        compat_pl = app.build_pipeline_model(
            IterativeAmplitudeEstimation(backend="pennylane")
        ).check_environment_compatibility()
        assert compat_pl["compatible"] is False
        assert "pennylane" in compat_pl["missing_dependencies"]
        assert "qiskit" not in compat_pl["missing_dependencies"]
        assert "qiskit-aer" not in compat_pl["missing_dependencies"]

    def test_version_matches_release_file(self):
        from pathlib import Path

        expected = (
            (Path(__file__).resolve().parents[1] / "VERSION")
            .read_text(encoding="utf-8")
            .strip()
        )
        assert qudas.__version__ == expected
        assert expected.startswith("0.3.")
