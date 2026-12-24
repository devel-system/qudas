"""Phase D (v0.3.10): FMQA ハイブリッドアルゴリズムの独立数学検証・再利用・Pipeline 保存復元テスト。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithms import FMQA, get_algorithm_class
from qudas.algorithms.fmqa import FactorizationMachineSurrogate, _evaluate_ir_energy
from qudas.api import catalog, solve
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import BlackBoxBinaryProblem


class TestFMQASurrogateAndQUBOExactness:
    def test_fm_to_qubo_preserves_constant_term_across_all_binary_assignments(self):
        """学習済み FM の予測値 y_hat(x) が、全 2^d 割当てで QUBO + offset と厳密一致すること。"""
        rng = np.random.default_rng(123)
        d = 6
        X = rng.integers(0, 2, size=(24, d)).astype(float)
        # 非ゼロ定数項 + 線形項 + 相互作用項を含む教師データ
        y = (
            7.5
            - 2.0 * X[:, 0]
            + 1.5 * X[:, 1]
            - 3.0 * X[:, 0] * X[:, 2]
            + 2.2 * X[:, 3] * X[:, 4]
        )

        fm = FactorizationMachineSurrogate(
            num_features=d, latent_dim=3, l2_reg=1e-3, seed=123
        )
        info = fm.fit(X, y)
        assert info["train_mse"] < 0.5
        assert abs(fm.w0) > 1e-3  # 非ゼロ定数項

        names = [f"v{i}" for i in range(d)]
        ir = fm.to_annealing_ir(variable_names=names)
        assert math.isclose(ir.offset, fm.w0, abs_tol=1e-12)

        # 全 2^6 = 64 割当てで FM 予測値 == QUBO + offset を厳密検証
        max_diff = 0.0
        for mask in range(1 << d):
            bits = [(mask >> i) & 1 for i in range(d)]
            pred_fm = float(fm.predict(np.asarray(bits, dtype=float))[0])
            e_ir = _evaluate_ir_energy(ir, bits, names)
            max_diff = max(max_diff, abs(pred_fm - e_ir))
        assert max_diff < 1e-11


class TestFMQAReuseAcrossBlackBoxDomains:
    def test_same_fmqa_reused_for_feature_selection_and_design_optimization(self):
        fmqa = FMQA(
            latent_dim=3,
            l2_reg=1e-2,
            initial_samples=6,
            max_iterations=18,
            patience=10,
            sampler="simulated_annealing",
            num_reads=40,
            seed=42,
        )
        params_before = fmqa.get_parameters()

        # --- 問題 1: 特徴量選択 (真の有効特徴量は feat_1, feat_4 のみ) ---
        rng = np.random.default_rng(7)
        X_data = rng.normal(0.0, 1.0, size=(60, 6))
        y_target = 3.0 * X_data[:, 1] - 2.5 * X_data[:, 4] + 0.05 * rng.normal(size=60)
        fs_prob = BlackBoxBinaryProblem.from_feature_selection(
            X_data,
            y_target,
            feature_names=[f"f{i}" for i in range(6)],
            sparsity_penalty=0.08,
        )
        fs_exact = fs_prob.exact_brute_force()
        assert fs_exact["best_binary"] == [0, 1, 0, 0, 1, 0]

        res_fs = solve(fs_prob, fmqa)
        assert res_fs.status == "ok"
        assert res_fs.algorithm == "fmqa.hybrid"
        assert (
            res_fs.provenance["verification_results"]["qubo_offset_preserved"] is True
        )
        assert (
            res_fs.provenance["verification_results"]["fm_to_qubo_max_energy_mismatch"]
            < 1e-10
        )
        # 真の有効特徴量 f1, f4 を両方含み、最適値近傍へ収束
        assert "f1" in res_fs.solution["selected_variables"]
        assert "f4" in res_fs.solution["selected_variables"]
        assert res_fs.objective_value <= fs_exact["best_objective"] + 0.08

        # --- 問題 2: 設計変数最適化（非線形相互作用を含む構造/材料パラメータ） ---
        def design_cost(bits):
            # 6 ビット設計変数: 特定組合せ [1, 0, 1, 1, 0, 1] で最小コスト
            x = np.asarray(bits, dtype=float)
            target = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
            hamming_err = float(np.sum((x - target) ** 2))
            coupling = -1.5 * x[0] * x[2] - 1.2 * x[3] * x[5] + 2.0 * x[1] * x[4]
            return 5.0 + 1.4 * hamming_err + coupling

        design_prob = BlackBoxBinaryProblem(
            num_variables=6,
            evaluator=design_cost,
            sense="minimize",
            variable_names=["mat_A", "coat_B", "rib_C", "alloy_D", "vent_E", "seal_F"],
            name="structural_design_opt",
            domain="design_variable_optimization",
        )
        design_exact = design_prob.exact_brute_force()
        res_design = solve(design_prob, fmqa)

        assert res_design.status == "ok"
        assert (
            res_design.solution["num_evaluations"]
            > fmqa.get_parameters()["initial_samples"]
        )
        assert res_design.objective_value <= design_exact["best_objective"] + 1.5
        assert res_design.raw["surrogate_summary"]["fm_to_qubo_max_mismatch"] < 1e-10

        # 実行状態分離: 2つの異なる問題を実行しても FMQA 設定は不変
        assert fmqa.get_parameters() == params_before

    def test_fmqa_pipeline_package_roundtrip_and_visualization(self, tmp_path):
        def toy_obj(bits):
            return (
                10.0
                - 3.0 * bits[0]
                - 2.0 * bits[1]
                + 4.0 * bits[2]
                - 2.5 * bits[0] * bits[3]
            )

        prob = BlackBoxBinaryProblem(
            num_variables=4, evaluator=toy_obj, sense="minimize"
        )
        fmqa = FMQA(
            latent_dim=2,
            initial_samples=4,
            max_iterations=8,
            patience=5,
            sampler="dimod_exact",
            seed=19,
        )

        # AlgorithmPackage 保存復元
        pkg_path = tmp_path / "fmqa_pkg.json"
        fmqa.to_package().save(pkg_path)
        r1 = AlgorithmPackage.load(pkg_path).run(prob)
        assert r1.status == "ok"
        assert r1.backend == "dimod_exact"

        # PipelineModel 保存復元
        pipe_path = tmp_path / "fmqa_pipe.json"
        fmqa.to_pipeline_model(name="fmqa_pipe").save(pipe_path)
        r2_map = QdPipelineModel.load(pipe_path).run(prob)
        r2 = next(iter(r2_map.values()))
        assert r2.status == "ok"
        assert math.isclose(r1.objective_value, r2.objective_value, abs_tol=1e-9)

        # 収束履歴の可視化
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = r1.visualize(show=False)
        assert fig is not None
        plt.close(fig)


def test_fmqa_registered_in_registry_and_catalog():
    assert get_algorithm_class("fmqa.hybrid") is FMQA
    cat = catalog()
    prob_ids = [p["problem_id"] if isinstance(p, dict) else p for p in cat["problems"]]
    alg_ids = [
        a["algorithm_id"] if isinstance(a, dict) else a for a in cat["algorithms"]
    ]
    assert "blackbox_binary" in prob_ids
    assert "fmqa.hybrid" in alg_ids
