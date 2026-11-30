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
from .vqe_app import VQEGroundState, VQEGroundStateAdapter

__all__ = [
    "APPLICATION_ADAPTER_REGISTRY",
    "ApplicationAdapter",
    "ApplicationValidationError",
    "get_application_adapter",
    "list_application_adapters",
    "register_application_adapter",
    "MaxCutNetworkPartitionAdapter",
    "KnapsackResourceAllocationAdapter",
    "TSPRouteOptimizationAdapter",
    "ProbabilityEstimationAdapter",
    "ProbabilityEstimation",
    "QuantumKernelClusteringAdapter",
    "QuantumKernelClustering",
    "QuantumKernelClassificationAdapter",
    "QuantumKernelClassification",
    "VQEGroundStateAdapter",
    "VQEGroundState",
    "canonicalize_tour",
    "is_symmetric_distances",
    "tours_equivalent",
]
