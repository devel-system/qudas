"""共通実験 Result と比較・可視化ユーティリティ。"""

from .common import QdExperimentResult, TimingBreakdown, ResourceInfo
from .compare import QdComparisonResult, compare_results, infer_convergence_guarantee
from .benchmark import QdBenchmarkResult, run_benchmark
from .provider import (
    ProviderJobMetadata,
    apply_provider_metadata,
    normalize_provider_metadata,
)
from .visualize import (
    visualize_experiment_result,
    visualize_comparison,
    visualize_benchmark_distribution,
    visualize_algorithm_comparison,
    visualize_scaling,
    visualize_oracle_resources,
    visualize_oracle_scaling,
    visualize_resource_contract_comparison,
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
    "ProviderJobMetadata",
    "normalize_provider_metadata",
    "apply_provider_metadata",
    "visualize_experiment_result",
    "visualize_comparison",
    "visualize_benchmark_distribution",
    "visualize_algorithm_comparison",
    "visualize_scaling",
    "visualize_oracle_resources",
    "visualize_oracle_scaling",
    "visualize_resource_contract_comparison",
]
