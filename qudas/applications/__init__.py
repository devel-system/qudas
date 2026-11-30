"""実問題から開始できる高レベル Application Library (`qudas.applications`)。

既存の ``qudas.application`` (`ApplicationAdapter` / Registry / 共通 Pipeline) の
薄い公開ファサードであり、独立した実行基盤を持たない。

Example
-------
>>> from qudas.applications import ProbabilityEstimation, QuantumKernelClustering, VQEGroundState
"""

from qudas.application import (
    APPLICATION_ADAPTER_REGISTRY,
    ApplicationAdapter,
    ApplicationValidationError,
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    ProbabilityEstimation,
    ProbabilityEstimationAdapter,
    QuantumKernelClassification,
    QuantumKernelClassificationAdapter,
    QuantumKernelClustering,
    QuantumKernelClusteringAdapter,
    TSPRouteOptimizationAdapter,
    VQEGroundState,
    VQEGroundStateAdapter,
    get_application_adapter,
    list_application_adapters,
    register_application_adapter,
)

__all__ = [
    "ProbabilityEstimation",
    "QuantumKernelClustering",
    "QuantumKernelClassification",
    "VQEGroundState",
    "ProbabilityEstimationAdapter",
    "QuantumKernelClusteringAdapter",
    "QuantumKernelClassificationAdapter",
    "VQEGroundStateAdapter",
    "MaxCutNetworkPartitionAdapter",
    "KnapsackResourceAllocationAdapter",
    "TSPRouteOptimizationAdapter",
    "ApplicationAdapter",
    "ApplicationValidationError",
    "APPLICATION_ADAPTER_REGISTRY",
    "get_application_adapter",
    "list_application_adapters",
    "register_application_adapter",
]
