"""Enterprise Sample 08: FMQA によるブラックボックス最適化（2ドメイン再利用）。

同一の FMQA アルゴリズム設定を
1) 特徴量選択 (Feature Selection)
2) 設計変数最適化 (Design Variable Optimization)
の 2 つの異なるブラックボックス評価問題へ再利用し、FM -> QUBO の定数項保存と
反復収束・実行状態分離を確認する。
"""

from __future__ import annotations

import numpy as np

from qudas.algorithms import FMQA
from qudas.api import solve
from qudas.problem import BlackBoxBinaryProblem


def main() -> None:
    print("=" * 72)
    print("Enterprise 08: FMQA Hybrid Black-Box Optimization (2 Domains Reuse)")
    print("=" * 72)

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

    # --- ドメイン 1: 特徴量選択 ---
    rng = np.random.default_rng(7)
    X_data = rng.normal(0.0, 1.0, size=(60, 6))
    y_target = 3.0 * X_data[:, 1] - 2.5 * X_data[:, 4] + 0.05 * rng.normal(size=60)
    fs_prob = BlackBoxBinaryProblem.from_feature_selection(
        X_data,
        y_target,
        feature_names=[f"feat_{i}" for i in range(6)],
        sparsity_penalty=0.08,
    )
    fs_exact = fs_prob.exact_brute_force()
    res_fs = solve(fs_prob, fmqa)
    print("\n[Domain 1: Feature Selection]")
    print(
        f"  FMQA selected  : {res_fs.solution['selected_variables']} (obj={res_fs.objective_value:.4f})"
    )
    print(
        f"  Brute-force opt: bits={fs_exact['best_binary']} (obj={fs_exact['best_objective']:.4f})"
    )
    print(
        f"  Surrogate audit: QUBO offset={res_fs.solution['final_qubo_offset']:.4f}, "
        f"FM-QUBO max mismatch={res_fs.raw['surrogate_summary']['fm_to_qubo_max_mismatch']:.2e}, "
        f"evals={res_fs.solution['num_evaluations']}, time={res_fs.timing.total_s:.3f}s"
    )

    # --- ドメイン 2: 設計変数最適化 ---
    def design_cost(bits):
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
        domain="design_variable_optimization",
    )
    design_exact = design_prob.exact_brute_force()
    res_design = solve(design_prob, fmqa)
    print("\n[Domain 2: Design Variable Optimization]")
    print(
        f"  FMQA selected  : {res_design.solution['selected_variables']} (obj={res_design.objective_value:.4f})"
    )
    print(
        f"  Brute-force opt: bits={design_exact['best_binary']} (obj={design_exact['best_objective']:.4f})"
    )
    print(
        f"  Surrogate audit: QUBO offset={res_design.solution['final_qubo_offset']:.4f}, "
        f"FM-QUBO max mismatch={res_design.raw['surrogate_summary']['fm_to_qubo_max_mismatch']:.2e}, "
        f"evals={res_design.solution['num_evaluations']}, time={res_design.timing.total_s:.3f}s"
    )


if __name__ == "__main__":
    main()
