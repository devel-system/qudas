"""利用者向け高レベル API。

初心者: Problem → Algorithm クラス / 文字列 ID → 実行 → 比較 → 可視化
上級者: Pipeline / Pipeline Model / Algorithm Package を直接操作
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithm.registry import get_algorithm, list_algorithms
from qudas.algorithm.runners import _problem_provenance
from qudas.algorithms import QdAlgorithm, list_algorithm_classes
from qudas.metrics.builtins import (
    feasibility as _m_feasibility,
    problem_objective as _m_problem_objective,
    total_time as _m_total_time,
)
from qudas.metrics.registry import resolve_metric
from qudas.metrics.spec import MetricSpec
from qudas.problem.registry import list_problems
from qudas.result.benchmark import QdBenchmarkResult, run_benchmark
from qudas.result.common import QdExperimentResult
from qudas.result.compare import QdComparisonResult, compare_results

AlgorithmLike = Union[str, QdAlgorithm]


def solve(
    problem: Any,
    algorithm: AlgorithmLike = "classical.exact",
    **params: Any,
) -> QdExperimentResult:
    """問題を指定 Algorithm（クラスインスタンスまたは文字列 ID）で解く。"""
    if isinstance(algorithm, QdAlgorithm):
        return algorithm.run(problem, **params)
    if isinstance(algorithm, str):
        spec = get_algorithm(algorithm)
        pkg = AlgorithmPackage.from_spec(spec)
        return pkg.run(problem, **params)
    raise TypeError(
        f"algorithm must be a QdAlgorithm instance or str algorithm_id, "
        f"got {type(algorithm).__name__}"
    )


def solve_many(
    problem: Any,
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    **common_params: Any,
) -> List[QdExperimentResult]:
    """複数 Algorithm（クラスインスタンスまたは文字列 ID）で解き、Result リストを返す。"""
    if algorithms is None:
        algorithms = ["classical.exact", "annealing.dimod_exact"]
        # qaoa は MaxCut かつ qiskit があるときのみ
        if getattr(problem, "problem_id", None) == "maxcut":
            algorithms = list(algorithms) + ["qaoa.qiskit"]

    results: List[QdExperimentResult] = []
    for alg in algorithms:
        try:
            if isinstance(alg, QdAlgorithm):
                results.append(alg.run(problem, **common_params))
            else:
                results.append(solve(problem, alg, **common_params))
        except Exception as exc:  # noqa: BLE001
            from qudas.model.provenance import collect_execution_environment, sanitize_parameters

            alg_id = alg.algorithm_id if isinstance(alg, QdAlgorithm) else str(alg)
            alg_params = sanitize_parameters(
                alg.get_parameters()
                if isinstance(alg, QdAlgorithm)
                else dict(common_params)
            )
            results.append(
                QdExperimentResult(
                    status="error",
                    message=str(exc),
                    algorithm=alg_id,
                    parameters=alg_params,
                    sense=getattr(problem, "sense", "maximize"),
                    provenance={
                        **_problem_provenance(problem),
                        "environment": collect_execution_environment(),
                        "failure_info": {
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        },
                    },
                )
            )
    return results


def compare_experiments(
    problem: Any,
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    *,
    metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
    **common_params: Any,
) -> QdComparisonResult:
    """複数 Algorithm を同一 Problem 上で実行し、型付き `QdComparisonResult` を返す。"""
    results = solve_many(problem, algorithms=algorithms, **common_params)
    default_metrics = (
        [resolve_metric(m) for m in metrics]
        if metrics is not None
        else [_m_problem_objective, _m_total_time, _m_feasibility]
    )
    return QdComparisonResult(
        results=results,
        default_metrics=default_metrics,
        problem_id=getattr(problem, "problem_id", None),
        sense=getattr(problem, "sense", "maximize"),
    )


def compare(
    problem: Any,
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    **params: Any,
) -> Dict[str, Any]:
    """複数 Algorithm の比較結果を辞書で返す（v0.3.0 後方互換 API）。

    内部では `compare_experiments()` / `QdComparisonResult` と比較処理を共通化している。
    """
    comparison = compare_experiments(problem, algorithms=algorithms, **params)
    return {
        "results": [r.to_dict() for r in comparison.results],
        "comparison": comparison.to_legacy_comparison_dict(key="problem_objective"),
    }


def benchmark(
    problems: Union[Any, Sequence[Any]],
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    reference_algorithm: Optional[str] = "classical.exact",
    problem_sizes: Optional[Sequence[int]] = None,
    exact_single_trial: bool = False,
    **common_params: Any,
) -> QdBenchmarkResult:
    """複数 Problem / サイズ・複数 Algorithm・複数 seed で統計ベンチマークを実行する。"""
    algs = (
        list(algorithms)
        if algorithms is not None
        else ["classical.exact", "annealing.dimod_exact"]
    )
    return run_benchmark(
        problems,
        algs,
        seeds=seeds,
        reference_algorithm=reference_algorithm,
        problem_sizes=problem_sizes,
        exact_single_trial=exact_single_trial,
        **common_params,
    )


def catalog() -> Dict[str, Any]:
    from qudas.application import list_application_adapters

    return {
        "problems": list_problems(),
        "algorithms": list_algorithms(),
        "algorithm_classes": list_algorithm_classes(),
        "application_adapters": list_application_adapters(),
    }


__all__ = [
    "solve",
    "solve_many",
    "compare",
    "compare_experiments",
    "benchmark",
    "catalog",
]
