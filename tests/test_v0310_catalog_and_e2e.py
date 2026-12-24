"""Phase F & G (v0.3.10): Catalog 網羅性・SDK 直書き比較・統合 E2E 品質ゲートテスト。"""

from __future__ import annotations

import math

import numpy as np

from qudas.api import catalog
from qudas.algorithms import FMQA, IterativeAmplitudeEstimation, QuantumKernel, VQE
from qudas.applications import (
    ProbabilityEstimation,
    QuantumKernelClustering,
    VQEGroundState,
)
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import BlackBoxBinaryProblem


class TestCatalogCompleteness:
    def test_catalog_exposes_all_required_metadata_and_only_implemented_entries(self):
        cat = catalog()
        alg_cat = {item["algorithm_id"]: item for item in cat["algorithm_catalog"]}
        app_cat = {item["adapter_id"]: item for item in cat["application_catalog"]}

        expected_algs = {
            "classical.exact",
            "annealing.dimod_exact",
            "annealing.simulated_annealing",
            "qaoa.qiskit",
            "vqe.qiskit",
            "qae.iterative",
            "quantum_kernel.qiskit",
            "fmqa.hybrid",
        }
        assert expected_algs.issubset(alg_cat.keys())
        for aid, entry in alg_cat.items():
            assert entry["implementation_status"] == "implemented"
            assert entry["name"]
            assert entry["category"]
            assert (
                isinstance(entry["compatible_problems"], list)
                and len(entry["compatible_problems"]) >= 1
            )
            assert (
                isinstance(entry["supported_frameworks"], list)
                and len(entry["supported_frameworks"]) >= 1
            )
            assert isinstance(entry["default_parameters"], dict)
            assert entry["io_contract"]["input"] is not None
            assert entry["io_contract"]["output"] is not None
            assert (
                isinstance(entry["recommended_metrics"], list)
                and len(entry["recommended_metrics"]) >= 1
            )
            assert (
                isinstance(entry["sample_code"], str) and len(entry["sample_code"]) > 0
            )

        expected_apps = {
            "maxcut.network_partition",
            "knapsack.resource_allocation",
            "tsp.route_optimization",
            "probability.risk_estimation",
            "clustering.quantum_kernel",
            "vqe.ground_state",
        }
        assert expected_apps.issubset(app_cat.keys())
        for app_id, entry in app_cat.items():
            assert entry["implementation_status"] == "implemented"
            assert entry["category"]
            assert entry["problem_id"]
            assert entry["io_contract"]["input"] is not None
            assert entry["io_contract"]["problem"] is not None
            assert entry["io_contract"]["output"] is not None
            assert (
                isinstance(entry["recommended_metrics"], list)
                and len(entry["recommended_metrics"]) >= 1
            )
            assert (
                isinstance(entry["sample_code"], str) and len(entry["sample_code"]) > 0
            )


class TestAcceptanceCriteriaEndToEnd:
    def test_all_new_applications_and_hybrid_algorithms_pipeline_roundtrip(
        self, tmp_path
    ):
        # 1. ProbabilityEstimation 3-layer roundtrip
        p_app = ProbabilityEstimation(
            domain="failure_probability",
            outcomes=[
                {"label": "ok", "probability": 0.85, "is_event": False},
                {"label": "fail", "probability": 0.15, "is_event": True},
            ],
        )
        p_file = tmp_path / "p.json"
        p_app.build_pipeline_model(
            IterativeAmplitudeEstimation(
                epsilon=0.04, confidence=0.95, shots=80, execution_mode="exact", seed=1
            )
        ).save(p_file)
        p_out = QdPipelineModel.load(p_file).run(p_app.app_input)
        p_dec = (
            p_out["decode"] if isinstance(p_out, dict) and "decode" in p_out else p_out
        )
        assert math.isclose(p_dec["estimated_probability"], 0.15, abs_tol=1e-3)

        # 2. QuantumKernelClustering 3-layer roundtrip
        c_app = QuantumKernelClustering(
            features=[[0.1, 0.1], [0.2, 0.15], [4.0, 4.1], [4.2, 3.9]],
            n_clusters=2,
        )
        c_file = tmp_path / "c.json"
        c_app.build_pipeline_model(
            QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact")
        ).save(c_file)
        c_out = QdPipelineModel.load(c_file).run(c_app.app_input)
        c_dec = (
            c_out["decode"] if isinstance(c_out, dict) and "decode" in c_out else c_out
        )
        assert c_dec["cluster_labels"][0] == c_dec["cluster_labels"][1]
        assert c_dec["cluster_labels"][0] != c_dec["cluster_labels"][2]

        # 3. VQEGroundState 3-layer roundtrip
        v_app = VQEGroundState(pauli_terms={"Z": 1.0, "X": 0.0}, system_name="z_only")
        v_file = tmp_path / "v.json"
        v_app.build_pipeline_model(
            VQE(
                ansatz="ry_cnot",
                reps=1,
                optimizer="powell",
                expectation_mode="exact",
                max_iter=30,
                seed=1,
            )
        ).save(v_file)
        v_out = QdPipelineModel.load(v_file).run(v_app.app_input)
        v_dec = (
            v_out["decode"] if isinstance(v_out, dict) and "decode" in v_out else v_out
        )
        assert abs(v_dec["estimated_ground_energy"] - (-1.0)) < 1e-3

        # 4. FMQA roundtrip
        bb = BlackBoxBinaryProblem(
            num_variables=4,
            evaluator=lambda b: 5.0 - 2.0 * b[0] - 1.5 * b[2] + 3.0 * b[1],
            sense="minimize",
        )
        f_file = tmp_path / "f.json"
        FMQA(
            latent_dim=2,
            initial_samples=4,
            max_iterations=6,
            sampler="dimod_exact",
            seed=3,
        ).to_pipeline_model().save(f_file)
        f_out = QdPipelineModel.load(f_file).run(bb)
        f_res = next(iter(f_out.values()))
        assert f_res.status == "ok"
