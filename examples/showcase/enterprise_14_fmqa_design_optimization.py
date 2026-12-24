"""Enterprise Sample 14: FMQA による二値設計変数最適化アプリケーション。

同一の `FMQA` アルゴリズムを `BinaryDesignOptimization` へ再利用し、
業務制約（相互排他・含意・線形制約）下での設計最適化と、
登録済み評価関数 / 任意 Python Callable の保存境界（セキュリティ原則）を確認する。
"""

from __future__ import annotations

from qudas.algorithms import FMQA
from qudas.application.base import ApplicationValidationError
from qudas.applications import BinaryDesignOptimization


def main() -> None:
    print("=" * 72)
    print("Enterprise 14: FMQA Binary Design Optimization & Safe Evaluator Policy")
    print("=" * 72)

    alg = FMQA(
        latent_dim=3,
        initial_samples=8,
        max_iterations=10,
        sampler="dimod_exact",
        seed=7,
    )

    # 1. Declarative JSON evaluator_spec (safe to save & reload as Pipeline JSON)
    app_decl = BinaryDesignOptimization(
        variables=["module_A", "module_B", "module_C", "module_D", "module_E"],
        sense="minimize",
        constraints={
            "max_active": 3,
            "mutually_exclusive_pairs": [["module_B", "module_D"]],
            "implication_pairs": [["module_A", "module_C"]],
            "linear_constraints": [
                {
                    "weights": {
                        "module_A": 2.0,
                        "module_B": 3.0,
                        "module_C": 1.0,
                        "module_D": 4.0,
                        "module_E": 1.0,
                    },
                    "sense": "<=",
                    "rhs": 6.0,
                }
            ],
        },
        constraint_penalty=50.0,
        evaluator_spec={
            "kind": "engineering_design",
            "params": {
                "costs": [1.0, 2.5, 1.5, 3.0, 2.0],
                "gains": [2.0, 3.2, 2.4, 3.8, 1.0],
                "synergies": [[0, 2, 1.5]],
                "target_gain": 4.5,
                "shortfall_penalty": 20.0,
            },
        },
    )
    out = app_decl.solve(alg)
    print("\n[1. Declarative Spec Optimization]")
    print(f"  Active modules    : {out['active_variables']}")
    print(
        f"  Constraints ok    : {out['constraints_satisfied']} (checks={len(out['constraint_report']['checks'])})"
    )
    print(
        f"  FMQA vs BruteForce: fmqa={out['objective_value']:.4f}, exact={out['classical_baseline_comparison']['best_objective']:.4f}"
    )
    print(f"  Evaluator prov    : {out['evaluator_provenance']}")

    # 2. Runtime arbitrary Python callable (works in-memory, refused on Pipeline JSON export)
    app_rt = BinaryDesignOptimization(
        variables=["v0", "v1", "v2", "v3"],
        evaluator=lambda bits: float(
            2 * bits[0] - 3 * bits[1] + bits[2] - 2 * bits[0] * bits[3]
        ),
    )
    out_rt = app_rt.solve(alg)
    print("\n[2. Runtime Callable Boundary]")
    print(
        f"  In-memory result  : design={out_rt['best_design']}, serializable={out_rt['evaluator_provenance']['serializable']}"
    )
    try:
        app_rt.build_pipeline_model()
    except ApplicationValidationError as exc:
        print(f"  JSON save blocked : {exc}")


if __name__ == "__main__":
    main()
