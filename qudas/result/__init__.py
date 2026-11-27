"""共通実験 Result と比較・可視化ユーティリティ。"""

from .common import QdExperimentResult, TimingBreakdown, ResourceInfo
from .compare import QdComparisonResult, compare_results, infer_convergence_guarantee
from .benchmark import QdBenchmarkResult, run_benchmark
from .visualize import (
    visualize_experiment_result,
    visualize_comparison,
    visualize_benchmark_distribution,
    visualize_algorithm_comparison,
    visualize_scaling,
)

__all__ = [
    "QdExperimentResult",
    "TimingBreakdown",
    "ResourceInfo",
    "QdComparisonResult",
    "compare_results",
    "infer_convergence_guarantee",
    "QdBenchmarkResult",
    "run_benchmark",
    "visualize_experiment_result",
    "visualize_comparison",
    "visualize_benchmark_distribution",
    "visualize_algorithm_comparison",
    "visualize_scaling",
]
