"""v0.3.0 様式の MaxCut 比較コード。

出典: ca88c03 examples/maxcut_compare.py（実在ソースを評価用に再現実行可能な形で保存）
v0.3.0 時点の公開入口: MaxCutProblem / solve / compare / AlgorithmPackage
ApplicationAdapter・TypedPipeline・backend=pennylane は未整備（当時）。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import MAXCUT_EDGES  # noqa: E402

from qudas.algorithm import AlgorithmPackage, get_algorithm
from qudas.api import compare, solve
from qudas.problem import MaxCutProblem


def main() -> None:
    edges = [(u, v, w) for u, v, w in MAXCUT_EDGES]
    problem = MaxCutProblem.from_edge_list(edges)
    print("style=v0.3.0-problem-algorithm")
    print("nodes:", problem.nodes)
    print("optimal (classical):", problem.classical_brute_force())

    algorithms = ["classical.exact", "annealing.dimod_exact"]
    try:
        import qiskit_aer  # noqa: F401

        algorithms.append("qaoa.qiskit")
    except ImportError:
        print("qiskit-aer not installed; skip QAOA")

    table = compare(
        problem,
        algorithms=algorithms,
        p=1,
        shots=256,
        opt_steps=5,
        seed=42,
    )
    for row in table["comparison"]["rows"]:
        print(
            f"- {row['algorithm']}: objective={row['problem_objective']} "
            f"status={row['status']}"
        )

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "maxcut_annealing_package.json"
        pkg = AlgorithmPackage.from_spec(get_algorithm("annealing.dimod_exact"))
        pkg.save(path)
        other = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        reused = AlgorithmPackage.load(path).run(other)
        print("reused on triangle:", reused.problem_objective)

    # 単独実行も確認
    r = solve(problem, "annealing.dimod_exact")
    print("solve dimod objective:", r.problem_objective)


if __name__ == "__main__":
    main()
