"""Application I/O 層: 業務データ ↔ Problem / Result ↔ 業務出力。"""

from .base import (
    APPLICATION_ADAPTER_REGISTRY,
    ApplicationAdapter,
    ApplicationValidationError,
    get_application_adapter,
    list_application_adapters,
    register_application_adapter,
)
from .knapsack import KnapsackResourceAllocationAdapter
from .maxcut import MaxCutNetworkPartitionAdapter
from .tsp import (
    TSPRouteOptimizationAdapter,
    canonicalize_tour,
    is_symmetric_distances,
    tours_equivalent,
)
from .probability import ProbabilityEstimation, ProbabilityEstimationAdapter
from .clustering import QuantumKernelClustering, QuantumKernelClusteringAdapter
from .classification import QuantumKernelClassification, QuantumKernelClassificationAdapter
from .fmqa_app import (
    BinaryDesignOptimization,
    BinaryDesignOptimizationAdapter,
    FeatureSelection,
    FeatureSelectionAdapter,
    evaluate_constraints,
)
from .fmqa_evaluators import (
    BLACKBOX_EVALUATOR_REGISTRY,
    assert_pipeline_serializable_input,
    get_blackbox_evaluator,
    has_blackbox_evaluator,
    list_blackbox_evaluators,
    register_blackbox_evaluator,
)
from .vqe_app import VQEGroundState, VQEGroundStateAdapter

__all__ = [
    "APPLICATION_ADAPTER_REGISTRY",
    "ApplicationAdapter",
    "ApplicationValidationError",
    "get_application_adapter",
    "list_application_adapters",
    "register_application_adapter",
    "BLACKBOX_EVALUATOR_REGISTRY",
    "register_blackbox_evaluator",
    "get_blackbox_evaluator",
    "has_blackbox_evaluator",
    "list_blackbox_evaluators",
    "assert_pipeline_serializable_input",
    "evaluate_constraints",
    "MaxCutNetworkPartitionAdapter",
    "KnapsackResourceAllocationAdapter",
    "TSPRouteOptimizationAdapter",
    "ProbabilityEstimationAdapter",
    "ProbabilityEstimation",
    "QuantumKernelClusteringAdapter",
    "QuantumKernelClustering",
    "QuantumKernelClassificationAdapter",
    "QuantumKernelClassification",
    "FeatureSelectionAdapter",
    "FeatureSelection",
    "BinaryDesignOptimizationAdapter",
    "BinaryDesignOptimization",
    "VQEGroundStateAdapter",
    "VQEGroundState",
    "canonicalize_tour",
    "is_symmetric_distances",
    "tours_equivalent",
]
