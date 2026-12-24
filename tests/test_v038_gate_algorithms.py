"""Phase B (v0.3.8): Gate Algorithm Library (VQE / IQAE / QuantumKernel) の独立数学検証・統合テスト。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithms import (
    IterativeAmplitudeEstimation,
    QuantumKernel,
    VQE,
    get_algorithm_class,
    list_algorithm_classes,
)
from qudas.algorithms.amplitude_estimation import (
    build_grover_operator_circuit,
    build_grover_power_circuit,
)
from qudas.api import catalog, solve
from qudas.pipeline.typed import TypedPipeline
from qudas.metrics.builtins import (
    absolute_estimation_error,
    estimation_error_bound,
    evaluate_metrics,
    kernel_alignment,
    kernel_min_eigenvalue,
    oracle_queries,
    vqe_exact_gap,
)
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import (
    AmplitudeEstimationProblem,
    HamiltonianProblem,
    MaxCutProblem,
    QuantumKernelProblem,
)

# =========================================================================
# 1. VQE: 独立固有値検算・exact/shots・収束履歴・Pipeline 保存復元
# =========================================================================


class TestVQE:
    def test_vqe_1qubit_matches_exact_eigenvalue(self):
        # H = 0.5 Z + 0.5 X -> 固有値は +/- 1/sqrt(2) ≈ +/- 0.70710678
        prob = HamiltonianProblem(
            terms=[("Z", 0.5), ("X", 0.5)],
            name="1q_zx",
        )
        exact = prob.exact_ground_state()
        assert math.isclose(exact["ground_energy"], -math.sqrt(0.5), abs_tol=1e-10)

        vqe = VQE(
            ansatz="two_local",
            reps=1,
            optimizer="powell",
            expectation_mode="exact",
            max_iter=60,
            seed=42,
        )
        res = solve(prob, vqe)

        assert res.status == "ok"
        assert res.algorithm == "vqe.qiskit"
        assert res.sense == "minimize"
        # 変分原理: E(theta) >= E_0 (数値誤差 1e-7 許容)
        assert res.objective_value >= exact["ground_energy"] - 1e-7
        assert abs(res.objective_value - exact["ground_energy"]) < 1e-3
        assert res.solution["global_optimality_guaranteed"] is False
        assert (
            res.provenance["verification_results"]["global_optimality_guaranteed"]
            is False
        )
        assert len(res.raw["convergence_history"]) > 0

        m = evaluate_metrics(
            res, [vqe_exact_gap, "total_time", "num_qubits", "circuit_depth"]
        )
        assert m["vqe_exact_gap"] is not None and m["vqe_exact_gap"] < 1e-3
        assert m["num_qubits"] == 1
        assert m["circuit_depth"] >= 1

    def test_vqe_2qubit_heisenberg_h2_like_exact_and_shots(self):
        # 2-qubit H2 型ハミルトニアン（実対称 + エンタングルメント項 XX, YY）
        prob = HamiltonianProblem(
            terms=[
                ("II", -1.0523),
                ("IZ", 0.3979),
                ("ZI", -0.3979),
                ("ZZ", -0.0112),
                ("XX", 0.1809),
                ("YY", 0.1809),
            ],
            name="h2_minimal",
        )
        exact_e = prob.exact_ground_state()["ground_energy"]

        vqe_exact = VQE(
            ansatz="two_local",
            reps=2,
            optimizer="powell",
            expectation_mode="exact",
            max_iter=80,
            seed=7,
        )
        res_exact = vqe_exact.run(prob)
        assert res_exact.status == "ok"
        assert res_exact.objective_value >= exact_e - 1e-7
        assert abs(res_exact.objective_value - exact_e) < 0.02

        vqe_shots = VQE(
            ansatz="ry_cnot",
            reps=1,
            optimizer="cobyla",
            expectation_mode="shots",
            shots=512,
            max_iter=15,
            seed=7,
        )
        res_shots = vqe_shots.run(prob)
        assert res_shots.status == "ok"
        assert res_shots.resources.shots == 512
        assert res_shots.resources.extra["num_circuits_executed"] > 0
        assert res_shots.solution["exact_ground_energy"] == pytest.approx(
            exact_e, abs=1e-9
        )

        # 収束履歴の可視化（非対話）
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = res_exact.visualize(show=False)
        assert fig is not None
        plt.close(fig)

    def test_vqe_pipeline_and_package_roundtrip_and_state_isolation(self, tmp_path):
        prob = HamiltonianProblem(terms=[("Z", 1.0), ("X", 0.3)])
        vqe = VQE(
            ansatz="ry_cnot",
            reps=1,
            optimizer="cobyla",
            expectation_mode="exact",
            max_iter=25,
            seed=11,
        )
        params_before = vqe.get_parameters()

        # AlgorithmPackage 保存・復元
        pkg_path = tmp_path / "vqe_pkg.json"
        vqe.to_package().save(pkg_path)
        pkg_loaded = AlgorithmPackage.load(pkg_path)
        r1 = pkg_loaded.run(prob)
        assert r1.status == "ok"

        # Pipeline 保存・復元
        model = vqe.to_pipeline_model(name="vqe_pipe")
        pipe_path = tmp_path / "vqe_pipe.json"
        model.save(pipe_path)
        loaded_model = QdPipelineModel.load(pipe_path)
        r2_map = loaded_model.run(prob)
        r2 = next(iter(r2_map.values()))
        assert r2.status == "ok"
        assert abs(r1.objective_value - r2.objective_value) < 1e-6

        # 設定と実行状態の分離: 実行してもインスタンス設定は変化しない
        assert vqe.get_parameters() == params_before

    def test_vqe_rejects_wrong_problem_type(self):
        mc = MaxCutProblem.from_edge_list([(0, 1, 1.0)])
        vqe = VQE(max_iter=5, seed=0)
        with pytest.raises(ValueError, match="contract violation|HamiltonianProblem"):
            vqe.run(mc)


# =========================================================================
# 2. IterativeAmplitudeEstimation (IQAE): Grover 厳密検算・確率/期待値・信頼区間
# =========================================================================


class TestIterativeAmplitudeEstimation:
    def test_grover_operator_matches_analytical_sin_squared_formula(self):
        """Q^k A|0> の P(obj=1) == sin^2((2k+1) * arcsin(sqrt(a))) を独立 Statevector で厳密検証。"""
        from qiskit.quantum_info import Statevector

        probs = [0.15, 0.25, 0.40, 0.20]
        prob = AmplitudeEstimationProblem(probabilities=probs, good_states=[1, 3])
        a_exact = prob.exact_probability()
        assert math.isclose(a_exact, 0.45, abs_tol=1e-12)
        theta_a = math.asin(math.sqrt(a_exact))

        a_qc, cost = prob.build_state_preparation_circuit()
        assert cost["state_prep_gate_count"] > 0
        assert cost["oracle_gate_count"] > 0
        q_qc = build_grover_operator_circuit(a_qc, prob.objective_qubit)

        for k in (0, 1, 2, 3):
            qc_k = build_grover_power_circuit(
                a_qc, q_qc, k, prob.objective_qubit, measure_objective=False
            )
            sv = Statevector.from_instruction(qc_k)
            p1_obs = float(np.real(sv.probabilities([prob.objective_qubit])[1]))
            p1_theory = math.sin((2 * k + 1) * theta_a) ** 2
            assert math.isclose(
                p1_obs, p1_theory, abs_tol=1e-10
            ), f"k={k}: observed={p1_obs}, theory={p1_theory}"

    def test_iqae_probability_estimation_exact_and_shots(self):
        probs = [0.55, 0.20, 0.15, 0.10]
        prob = AmplitudeEstimationProblem(
            probabilities=probs,
            good_states=[2, 3],
            name="stockout_event",
        )
        exact_a = prob.exact_probability()
        assert math.isclose(exact_a, 0.25, abs_tol=1e-12)

        est_exact = IterativeAmplitudeEstimation(
            epsilon=0.005, confidence=0.95, shots=100, execution_mode="exact", seed=42
        )
        r_exact = solve(prob, est_exact)
        assert r_exact.status == "ok"
        assert abs(r_exact.solution["estimated_probability"] - exact_a) < 1e-4

        est_shots = IterativeAmplitudeEstimation(
            epsilon=0.03, confidence=0.95, shots=120, execution_mode="shots", seed=42
        )
        r_shots = solve(prob, est_shots)
        assert r_shots.status == "ok"
        assert r_shots.sense == "estimate"
        assert r_shots.solution["estimation_error_bound"] <= 0.03 + 1e-9
        lo, hi = r_shots.solution["confidence_interval"]
        assert lo <= exact_a <= hi
        assert r_shots.raw["classical_monte_carlo"] is not None
        assert r_shots.resources.extra["total_oracle_queries"] > 0
        assert r_shots.resources.extra["state_prep_gate_count"] > 0

        m = evaluate_metrics(
            r_shots,
            [
                estimation_error_bound,
                absolute_estimation_error,
                oracle_queries,
                "shots",
                "circuit_depth",
            ],
        )
        assert m["estimation_error_bound"] <= 0.03 + 1e-9
        assert m["oracle_queries"] > 0

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = r_shots.visualize(show=False)
        assert fig is not None
        plt.close(fig)

    def test_iqae_expected_loss_with_payoff_normalization(self):
        # 離散損失分布: 損失額 [0, 100, 300, 1000]
        prob = AmplitudeEstimationProblem(
            probabilities=[0.70, 0.15, 0.10, 0.05],
            payoffs=[0.0, 100.0, 300.0, 1000.0],
            name="discrete_expected_loss",
        )
        exact_exp = prob.exact_expected_value()
        # 0*0.7 + 100*0.15 + 300*0.10 + 1000*0.05 = 95.0
        assert math.isclose(exact_exp, 95.0, abs_tol=1e-9)

        est = IterativeAmplitudeEstimation(
            epsilon=0.02, confidence=0.95, shots=100, execution_mode="shots", seed=123
        )
        res = est.run(prob)
        assert res.status == "ok"
        assert "payoff_min" in res.solution["payoff_normalization"]
        assert "payoff_max" in res.solution["payoff_normalization"]
        assert "rule" in res.solution["payoff_normalization"]
        lo_v, hi_v = res.solution["expected_value_ci"]
        assert lo_v <= exact_exp <= hi_v
        assert (
            abs(res.solution["estimated_expected_value"] - exact_exp)
            <= (hi_v - lo_v) + 1e-6
        )

    def test_iqae_rejects_invalid_distributions_and_supports_pipeline_roundtrip(
        self, tmp_path
    ):
        est_check = IterativeAmplitudeEstimation(
            epsilon=0.05, confidence=0.95, shots=50, seed=0
        )
        # 確率和 != 1
        bad1 = AmplitudeEstimationProblem(probabilities=[0.3, 0.3], good_states=[1])
        assert len(bad1.validate()) > 0
        with pytest.raises(ValueError):
            est_check.run(bad1)
        # 負の確率
        bad2 = AmplitudeEstimationProblem(probabilities=[-0.1, 1.1], good_states=[1])
        assert len(bad2.validate()) > 0
        with pytest.raises(ValueError):
            est_check.run(bad2)
        # 範囲外 good_states
        bad3 = AmplitudeEstimationProblem(probabilities=[0.5, 0.5], good_states=[5])
        assert len(bad3.validate()) > 0
        with pytest.raises(ValueError):
            est_check.run(bad3)
        # good_states も payoffs も未指定
        bad4 = AmplitudeEstimationProblem(probabilities=[0.5, 0.5])
        assert len(bad4.validate()) > 0
        with pytest.raises(ValueError):
            est_check.run(bad4)

        # Pipeline 保存復元
        prob = AmplitudeEstimationProblem(probabilities=[0.6, 0.4], good_states=[1])
        est = IterativeAmplitudeEstimation(
            epsilon=0.05, confidence=0.95, shots=80, seed=5
        )
        model = est.to_pipeline_model(name="iqae_pipe")
        p = tmp_path / "iqae_pipe.json"
        model.save(p)
        loaded = QdPipelineModel.load(p)
        r_map = loaded.run(prob)
        r = next(iter(r_map.values()))
        assert r.status == "ok"


# =========================================================================
# 3. QuantumKernel: 対称性・対角・PSD・train/test 分離・再現性・Pipeline 接続
# =========================================================================


class TestQuantumKernel:
    def test_quantum_kernel_exact_properties_and_train_test_separation(self):
        X_train = np.array(
            [
                [0.1, 0.2],
                [0.15, 0.25],
                [2.2, 2.3],
                [2.3, 2.1],
            ]
        )
        X_test = np.array([[0.12, 0.22], [2.25, 2.18]])
        prob = QuantumKernelProblem(
            X_train=X_train,
            X_test=X_test,
            train_sample_ids=["a0", "a1", "b0", "b1"],
            test_sample_ids=["q_a", "q_b"],
        )

        qk = QuantumKernel(
            feature_map="zz_feature_map", reps=2, execution_mode="exact", seed=42
        )
        res = solve(prob, qk)
        assert res.status == "ok"
        assert res.sense == "none"

        K_tr = np.asarray(res.solution["kernel_matrix"], dtype=float)
        K_te = np.asarray(res.solution["test_kernel_matrix"], dtype=float)
        assert K_tr.shape == (4, 4)
        assert K_te.shape == (2, 4)

        diag = res.solution["diagnostics"]
        assert diag["is_symmetric"] is True
        assert diag["diagonal_max_deviation_from_one"] < 1e-10
        assert diag["is_psd"] is True
        assert res.solution["train_sample_ids"] == ["a0", "a1", "b0", "b1"]
        assert res.solution["test_sample_ids"] == ["q_a", "q_b"]

        # 近い点同士のカーネル値が遠い点より高い（サンプル順序が保たれていること）
        assert K_te[0, 0] > K_te[0, 2]
        assert K_te[1, 2] > K_te[1, 0]

        m = evaluate_metrics(
            res, [kernel_alignment, kernel_min_eigenvalue, "num_qubits"]
        )
        assert m["kernel_alignment"] is not None
        assert m["kernel_min_eigenvalue"] >= -1e-8
        assert m["num_qubits"] == 2

        # 同一入力・同一条件の再現性
        res2 = qk.run(prob)
        np.testing.assert_allclose(
            res.solution["kernel_matrix"], res2.solution["kernel_matrix"], atol=1e-12
        )

    def test_quantum_kernel_shots_and_psd_projection_and_classical_ml_pipeline(
        self, tmp_path
    ):
        X = np.array([[0.1, 0.2], [0.2, 0.1], [2.1, 2.2], [2.2, 2.0]])
        prob = QuantumKernelProblem(X_train=X)

        qk_exact = QuantumKernel(feature_map="angle_ry", reps=1, execution_mode="exact")
        qk_shots = QuantumKernel(
            feature_map="angle_ry",
            reps=1,
            execution_mode="shots",
            shots=2048,
            enforce_psd=True,
            seed=99,
        )
        r_ex = qk_exact.run(prob)
        r_sh = qk_shots.run(prob)

        assert r_sh.status == "ok"
        assert r_sh.solution["diagnostics"]["is_symmetric"] is True
        assert r_sh.solution["diagnostics"]["is_psd"] is True
        np.testing.assert_allclose(
            np.asarray(r_sh.solution["kernel_matrix"]),
            np.asarray(r_ex.solution["kernel_matrix"]),
            atol=0.08,
        )

        # 同一 seed 再現性 (shots)
        r_sh2 = qk_shots.run(prob)
        np.testing.assert_allclose(
            r_sh.solution["kernel_matrix"], r_sh2.solution["kernel_matrix"], atol=1e-12
        )

        # Quantum Kernel → Classical ML (SpectralClustering) の TypedPipeline 接続
        from qudas.pipeline.registry import ComponentRegistry
        from sklearn.cluster import SpectralClustering

        class ClassicalSpectralStep:
            def __init__(self, n_clusters: int = 2, random_state: int = 0):
                self.n_clusters = int(n_clusters)
                self.random_state = int(random_state)

            def transform(self, exp_res):
                K = np.asarray(exp_res.solution["kernel_matrix"], dtype=float)
                K = np.clip(0.5 * (K + K.T), 0.0, 1.0)
                sc = SpectralClustering(
                    n_clusters=self.n_clusters,
                    affinity="precomputed",
                    random_state=self.random_state,
                )
                labels = sc.fit_predict(K).tolist()
                return {
                    "labels": labels,
                    "sample_ids": exp_res.solution["train_sample_ids"],
                }

        from qudas.pipeline.registry import default_registry

        reg = ComponentRegistry()
        for tid in default_registry.list_ids():
            reg.register(tid, factory=default_registry._factories[tid])
        reg.register("test.classical_spectral", cls=ClassicalSpectralStep)

        tpipe = TypedPipeline(name="qkernel_to_clustering", registry=reg)
        tpipe.add_step("quantum_kernel", qk_exact)
        tpipe.add_step(
            "classical_cluster",
            "test.classical_spectral",
            parameters={"n_clusters": 2, "random_state": 0},
        )
        tpipe.connect("quantum_kernel", "classical_cluster")
        t_out = tpipe.run(prob)
        labels = (
            t_out["labels"]
            if "labels" in t_out
            else t_out["classical_cluster"]["labels"]
        )
        assert labels[0] == labels[1]
        assert labels[2] == labels[3]
        assert labels[0] != labels[2]

        # 可視化
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = r_ex.visualize(show=False)
        assert fig is not None
        plt.close(fig)

        # PipelineModel 保存・復元
        model = qk_exact.to_pipeline_model(name="qkernel_pipe")
        path = tmp_path / "qkernel_pipe.json"
        model.save(path)
        r_loaded_map = QdPipelineModel.load(path).run(prob)
        r_loaded = next(iter(r_loaded_map.values()))
        np.testing.assert_allclose(
            r_loaded.solution["kernel_matrix"],
            r_ex.solution["kernel_matrix"],
            atol=1e-12,
        )


# =========================================================================
# 4. Registry / Catalog 統合確認
# =========================================================================


def test_gate_algorithms_registered_in_catalog_and_registry():
    cls_ids = [item["algorithm_id"] for item in list_algorithm_classes()]
    assert "vqe.qiskit" in cls_ids
    assert "qae.iterative" in cls_ids
    assert "quantum_kernel.qiskit" in cls_ids
    assert get_algorithm_class("vqe.qiskit") is VQE
    assert get_algorithm_class("qae.iterative") is IterativeAmplitudeEstimation
    assert get_algorithm_class("quantum_kernel.qiskit") is QuantumKernel

    cat = catalog()
    prob_ids = [p["problem_id"] if isinstance(p, dict) else p for p in cat["problems"]]
    alg_ids = [
        a["algorithm_id"] if isinstance(a, dict) else a for a in cat["algorithms"]
    ]
    assert "hamiltonian" in prob_ids
    assert "amplitude_estimation" in prob_ids
    assert "quantum_kernel" in prob_ids
    assert "vqe.qiskit" in alg_ids
    assert "qae.iterative" in alg_ids
    assert "quantum_kernel.qiskit" in alg_ids
