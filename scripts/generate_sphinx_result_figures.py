#!/usr/bin/env python3
"""Regenerate Sphinx Result/Comparison figures (static assets under sphinx_docs/source/img/).

Prefer public APIs: compare_experiments + QdComparisonResult.visualize(save_path=...).
Requires core qudas; annealing.dimod_exact is used when dimod is installed (extra).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "sphinx_docs" / "source" / "img"


def main() -> None:
    from qudas import metrics
    from qudas.api import compare_experiments
    from qudas.problem import MaxCutProblem

    problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0), (0, 2)])
    algorithms = ["classical.exact"]
    try:
        import dimod  # noqa: F401

        algorithms.append("annealing.dimod_exact")
    except ImportError:
        pass

    comparison = compare_experiments(problem, algorithms=algorithms)
    out = IMG / "result_compare_objective.png"
    comparison.visualize(
        metrics=[metrics.problem_objective],
        show=False,
        save_path=out,
    )
    print(f"wrote {out} (algorithms={algorithms})")


if __name__ == "__main__":
    main()
