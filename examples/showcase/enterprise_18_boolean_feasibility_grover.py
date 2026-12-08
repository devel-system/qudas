"""Enterprise Sample 18: Boolean 実行可能解探索（Grover / Amplitude Amplification）。

宣言的 Oracle で小規模充足可能性を解き、解析的成功確率と古典全探索を比較する。
Oracle 構築に古典全列挙が必要なため、量子優位性は主張しない。
"""

from __future__ import annotations

from qudas.algorithms import AmplitudeAmplification
from qudas.applications import BooleanFeasibilitySearch


def main() -> None:
    print("=" * 72)
    print("Enterprise 18: Boolean Feasibility Search via Grover")
    print("=" * 72)

    # (x1 OR x2) AND (NOT x1 OR x3) on 3 bits
    app = BooleanFeasibilitySearch(
        num_variables=3,
        oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
        name="small_cnf",
    )
    for backend in ("qiskit", "pennylane"):
        out = app.solve(
            AmplitudeAmplification(
                backend=backend, execution_mode="exact", seed=3
            )
        )
        print(
            f"[{backend}] found={out.get('found')} "
            f"assignment={out.get('assignment')} "
            f"P_emp={out.get('success_probability'):.4f} "
            f"P_theory={out.get('theoretical_success_probability'):.4f} "
            f"advantage_claimed={out.get('quantum_advantage_claimed', False)}"
        )
        classical = out.get("classical_comparison") or {}
        print(
            f"  classical_queries={classical.get('expected_oracle_queries_for_one_solution')} "
            f"oracle_build_evals={classical.get('classical_brute_force_evaluations_to_build_oracle')}"
        )


if __name__ == "__main__":
    main()
