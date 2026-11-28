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
    "canonicalize_tour",
    "is_symmetric_distances",
    "tours_equivalent",
]
