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
from .boolean_oracles import (
    BOOLEAN_ORACLE_REGISTRY,
    EnumerationGuard,
    assert_boolean_oracle_serializable_input,
    enumerate_marked_states,
    get_boolean_oracle,
    get_enumeration_blocked_attempts,
    get_enumeration_call_count,
    has_boolean_oracle,
    list_boolean_oracles,
    register_boolean_oracle,
    reset_enumeration_counters,
    resolve_boolean_oracle,
)
from .boolean_oracle_spec import (
    BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION,
    BooleanOracleSpec,
    build_boolean_oracle_spec_from_app_input,
)
from .boolean_search import BooleanFeasibilitySearch, BooleanFeasibilitySearchAdapter
from .reversible_oracle import (
    synthesize_reversible_cnf,
    verify_bit_oracle_on_basis_qiskit,
)
from .classical_sat import classical_sat_baseline, compare_quantum_and_classical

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
    "BooleanFeasibilitySearchAdapter",
    "BooleanFeasibilitySearch",
    "BOOLEAN_ORACLE_REGISTRY",
    "BOOLEAN_ORACLE_SPEC_SCHEMA_VERSION",
    "BooleanOracleSpec",
    "EnumerationGuard",
    "build_boolean_oracle_spec_from_app_input",
    "register_boolean_oracle",
    "get_boolean_oracle",
    "get_enumeration_blocked_attempts",
    "get_enumeration_call_count",
    "has_boolean_oracle",
    "list_boolean_oracles",
    "resolve_boolean_oracle",
    "reset_enumeration_counters",
    "enumerate_marked_states",
    "assert_boolean_oracle_serializable_input",
    "synthesize_reversible_cnf",
    "verify_bit_oracle_on_basis_qiskit",
    "classical_sat_baseline",
    "compare_quantum_and_classical",
    "canonicalize_tour",
    "is_symmetric_distances",
    "tours_equivalent",
]
