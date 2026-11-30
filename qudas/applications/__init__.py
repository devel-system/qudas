"""実問題から開始できる高レベル Application Library (`qudas.applications`)。

既存の ``qudas.application`` (`ApplicationAdapter` / Registry / 共通 Pipeline) の
薄い公開ファサードであり、独立した実行基盤を持たない。

Example
-------
>>> from qudas.applications import ProbabilityEstimation, QuantumKernelClustering, VQEGroundState
"""

from qudas.application import (
    APPLICATION_ADAPTER_REGISTRY,
    BLACKBOX_EVALUATOR_REGISTRY,
    ApplicationAdapter,
    ApplicationValidationError,
    BinaryDesignOptimization,
    BinaryDesignOptimizationAdapter,
    FeatureSelection,
    FeatureSelectionAdapter,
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
    get_blackbox_evaluator,
    has_blackbox_evaluator,
    list_application_adapters,
    list_blackbox_evaluators,
    register_application_adapter,
    register_blackbox_evaluator,
)

__all__ = [
    "ProbabilityEstimation",
    "QuantumKernelClustering",
    "QuantumKernelClassification",
    "FeatureSelection",
    "BinaryDesignOptimization",
    "VQEGroundState",
    "ProbabilityEstimationAdapter",
    "QuantumKernelClusteringAdapter",
    "QuantumKernelClassificationAdapter",
    "FeatureSelectionAdapter",
    "BinaryDesignOptimizationAdapter",
    "VQEGroundStateAdapter",
    "MaxCutNetworkPartitionAdapter",
    "KnapsackResourceAllocationAdapter",
    "TSPRouteOptimizationAdapter",
    "ApplicationAdapter",
    "ApplicationValidationError",
    "APPLICATION_ADAPTER_REGISTRY",
    "BLACKBOX_EVALUATOR_REGISTRY",
    "get_application_adapter",
    "list_application_adapters",
    "register_application_adapter",
    "register_blackbox_evaluator",
    "get_blackbox_evaluator",
    "has_blackbox_evaluator",
    "list_blackbox_evaluators",
]
