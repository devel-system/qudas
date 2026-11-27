"""Qudas 共通 Metrics モジュール。

Example
-------
>>> from qudas import metrics
>>> selected = [
...     metrics.problem_objective,
...     metrics.total_time,
...     metrics.feasibility,
... ]
"""

from .spec import (
    MetricDirection,
    MetricSpec,
    infer_paradigm,
    validate_metric_comparison,
)
from .registry import (
    METRIC_REGISTRY,
    register_metric,
    unregister_metric,
    get_metric,
    list_metrics,
    resolve_metric,
)
from .builtins import (
    problem_objective,
    total_time,
    qpu_time,
    compile_time,
    classical_optimize_time,
    anneal_time,
    queue_wait_time,
    feasibility,
    minimized_energy,
    num_qubits,
    gate_count,
    circuit_depth,
    shots,
    num_variables,
    num_reads,
    compute_optimality_gap,
    evaluate_metrics,
)

__all__ = [
    "MetricDirection",
    "MetricSpec",
    "infer_paradigm",
    "validate_metric_comparison",
    "METRIC_REGISTRY",
    "register_metric",
    "unregister_metric",
    "get_metric",
    "list_metrics",
    "resolve_metric",
    "problem_objective",
    "total_time",
    "qpu_time",
    "compile_time",
    "classical_optimize_time",
    "anneal_time",
    "queue_wait_time",
    "feasibility",
    "minimized_energy",
    "num_qubits",
    "gate_count",
    "circuit_depth",
    "shots",
    "num_variables",
    "num_reads",
    "compute_optimality_gap",
    "evaluate_metrics",
]
