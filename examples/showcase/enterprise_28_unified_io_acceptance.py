"""Enterprise Sample 28: 3 階層 Unified I/O 受入サンプル（Application → Algorithm → Framework）。

tests/e2e/test_v0327_representative_e2e.py の E2E-A（Knapsack 複数 Algorithm 比較 +
Pipeline 保存・復元）を、そのまま実行できるスクリプトとして示す。新規 API は使わない。

Optional 依存: ``dimod`` / ``dwave-neal``（無い場合は classical.exact のみで実行する）。
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from qudas import metrics
from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
from qudas.api import compare_experiments
from qudas.application import KnapsackResourceAllocationAdapter
from qudas.pipeline.model import QdPipelineModel

KNAPSACK_INPUT = {
    "items": [
        {"name": "a", "value": 10, "weight": 2},
        {"name": "b", "value": 14, "weight": 3},
        {"name": "c", "value": 7, "weight": 2},
        {"name": "d", "value": 3, "weight": 1},
    ],
    "capacity": 5,
}


def main() -> None:
    print("=" * 72)
    print("Enterprise 28: Unified 3-Layer I/O Acceptance (Knapsack)")
    print("=" * 72)

    adapter = KnapsackResourceAllocationAdapter(constraint_mode="constrained")

    algorithms = [ClassicalExact()]
    if importlib.util.find_spec("dimod") is not None:
        algorithms.append(DimodExact())
        if importlib.util.find_spec("neal") is not None:
            algorithms.append(SimulatedAnnealing(num_reads=64, num_sweeps=200, seed=1))
    else:
        print("[info] dimod が無いため classical.exact のみ実行します")

    # --- Application I/O: Algorithm を替えても Output Schema は不変 ---------
    print("\n[1] Application I/O（Algorithm 交換）")
    for alg in algorithms:
        out = adapter.execute(KNAPSACK_INPUT, alg)
        violations = adapter.validate_output(out, app_input=KNAPSACK_INPUT)
        print(
            f"  {alg.algorithm_id:<32} value={out['total_value']:>5} "
            f"weight={out['total_weight']:>4} consistent={out['evaluation']['objective_consistent']} "
            f"violations={violations}"
        )

    # --- Algorithm I/O: 同一 Problem で型付き比較 ---------------------------
    print("\n[2] Algorithm I/O（QdComparisonResult）")
    problem = adapter.to_problem(KNAPSACK_INPUT)
    comp = compare_experiments(problem, algorithms=algorithms)
    for row in comp.summary_table([metrics.problem_objective, metrics.total_time]):
        print(f"  {row}")
    best = comp.best(metrics.problem_objective)
    print(f"  best: {best.algorithm} objective={best.problem_objective}")

    # --- Pipeline Model: 保存 → 復元 → 再現性検証 --------------------------
    print("\n[3] Pipeline Model Exchange")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        model = adapter.build_pipeline_model(ClassicalExact())
        reference = model.run(KNAPSACK_INPUT)
        path = tmp_path / "knapsack_pipeline.json"
        model.save(path)
        loaded = QdPipelineModel.load(path)
        report = loaded.verify_reproducibility(
            KNAPSACK_INPUT, reference_result=reference
        )
        print(
            f"  valid={loaded.validate() == []} "
            f"compatible={report['environment_compatibility']['compatible']} "
            f"reproducibility={report['reproducibility']}"
        )

        fig_path = tmp_path / "knapsack_compare.png"
        comp.visualize(
            metrics=[metrics.problem_objective, metrics.total_time],
            show=False,
            save_path=fig_path,
        )
        print(f"  visualization saved: {fig_path.exists()}")


if __name__ == "__main__":
    main()
