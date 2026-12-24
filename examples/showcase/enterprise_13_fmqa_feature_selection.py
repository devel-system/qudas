"""Enterprise Sample 13: FMQA による特徴量選択アプリケーション。

特徴量データ・業務制約・スパース性ペナルティを受け取る `FeatureSelection` から開始し、
内部で共通 `BlackBoxBinaryProblem` と `FMQA`（FM 学習 -> QUBO 定数項保存変換 ->
Simulated Annealing -> 候補評価・データ更新）を再利用し、古典全探索と照合する。
"""

from __future__ import annotations

import numpy as np

from qudas.algorithms import FMQA
from qudas.applications import FeatureSelection


def main() -> None:
    print("=" * 72)
    print("Enterprise 13: FMQA Feature Selection Application")
    print("=" * 72)

    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(36, 5))
    # True underlying drivers: feature_0 and feature_2
    y = 2.4 * X[:, 0] - 1.9 * X[:, 2] + 0.05 * rng.normal(size=36)

    app = FeatureSelection(
        features=X,
        targets=y,
        feature_names=[
            "sensor_temp",
            "noise_a",
            "sensor_pressure",
            "noise_b",
            "deprecated_flag",
        ],
        sparsity_penalty=0.04,
        constraints={
            "min_features": 1,
            "max_features": 3,
            "excluded_features": ["deprecated_flag"],
        },
        constraint_penalty=25.0,
    )

    out = app.solve(
        FMQA(
            latent_dim=3,
            initial_samples=8,
            max_iterations=10,
            sampler="simulated_annealing",
            num_reads=50,
            seed=42,
        )
    )

    surr = out["surrogate_diagnostics"]
    base = out["classical_baseline_comparison"]
    print(f"  Selected features : {out['selected_features']}")
    print(f"  Best assignment   : {out['best_assignment']}")
    print(
        f"  Objective         : penalized={out['objective_value']:.4f}, raw={out['raw_objective']:.4f}, "
        f"feasible={out['constraints_satisfied']}"
    )
    print(
        f"  FM->QUBO verify   : offset_preserved={surr['qubo_offset_preserved']}, "
        f"max_mismatch={surr['fm_to_qubo_max_mismatch']:.2e}"
    )
    print(
        f"  Classical baseline: method={base['method']}, best_obj={base['best_objective']:.4f}, "
        f"fmqa_global_opt_guaranteed={base['global_optimality_guaranteed_by_fmqa']}"
    )
    print(f"  Evaluator mode    : {out['evaluator_provenance']}")


if __name__ == "__main__":
    main()
