"""v0.3.28 MaxCut: Application I/O + Algorithm 切替 + Result 正規化。

比較②（同等アプリケーション機能）側の Qudas 実装。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import (
    MAXCUT_APP_INPUT,
    SEED,
    SHOTS,
    QAOA_OPT_STEPS,
    QAOA_P,
)  # noqa: E402

from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import compare_experiments, solve
from qudas.application import MaxCutNetworkPartitionAdapter
from qudas import metrics


def main() -> None:
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = MAXCUT_APP_INPUT

    # Application Input → Problem（検証込み）
    problem = adapter.to_problem(app_input)
    print("style=v0.3.28-application-maxcut")
    print("nodes:", problem.nodes)
    print("exact:", problem.classical_brute_force())

    # 同一 Application Input で Algorithm 切替
    classical = adapter.execute(app_input, ClassicalExact())
    dimod_out = adapter.execute(app_input, DimodExact())
    print("classical cut:", classical["cut_value"], "groups:", classical.get("groups"))
    print("dimod cut:", dimod_out["cut_value"])

    # QAOA（近似 Algorithm — Exact とは別物）
    qaoa = QAOA(
        p=QAOA_P, shots=SHOTS, opt_steps=QAOA_OPT_STEPS, seed=SEED, backend="qiskit"
    )
    qaoa_out = adapter.execute(app_input, qaoa)
    print("qaoa cut:", qaoa_out["cut_value"], "note=approximate_algorithm")

    # 共通 Result / Metrics 比較（Problem 層）
    comparison = compare_experiments(
        problem,
        algorithms=[ClassicalExact(), DimodExact()],
        metrics=[metrics.problem_objective, metrics.total_time, metrics.feasibility],
    )
    for row in comparison.summary_table(
        [metrics.problem_objective, metrics.total_time, metrics.feasibility]
    ):
        print(
            f"- {row['algorithm']}: obj={row['problem_objective']} "
            f"time={row['total_time']:.6f}s feasible={row['feasibility']}"
        )

    # decode 経路の明示確認
    result = solve(problem, DimodExact())
    decoded = adapter.from_result(result, app_input=app_input, problem=problem)
    print("decoded cut:", decoded["cut_value"])


if __name__ == "__main__":
    main()
