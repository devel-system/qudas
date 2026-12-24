"""Qudas 共通 Metrics モジュール。

意味の違う指標の比較は拒否する。欠損値は 0 埋めしない。

Examples
--------
>>> from qudas import metrics
>>> from qudas.api import solve
>>> from qudas.problem import MaxCutProblem
>>> from qudas.metrics.spec import validate_metric_comparison
>>> from qudas.result.common import QdExperimentResult
>>> result = solve(MaxCutProblem.from_edge_list([(0, 1), (1, 2)]), "classical.exact")
>>> metrics.evaluate_metrics(result, [metrics.problem_objective, metrics.feasibility])
{'problem_objective': 2.0, 'feasibility': True}
>>> metrics.get_metric("problem_objective").metric_id
'problem_objective'
>>> mixed = validate_metric_comparison(
...     [
...         QdExperimentResult(problem_objective=1.0, sense="maximize", status="ok"),
...         QdExperimentResult(problem_objective=2.0, sense="minimize", status="ok"),
...     ],
...     metrics.problem_objective,
... )
>>> mixed["valid"]
False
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
    vqe_exact_gap,
    estimation_error_bound,
    absolute_estimation_error,
    oracle_queries,
    kernel_alignment,
    kernel_min_eigenvalue,
    kernel_psd_delta,
    classification_accuracy,
    classification_f1,
    fm_qubo_mismatch,
    blackbox_evaluations,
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
    "vqe_exact_gap",
    "estimation_error_bound",
    "absolute_estimation_error",
    "oracle_queries",
    "kernel_alignment",
    "kernel_min_eigenvalue",
    "kernel_psd_delta",
    "classification_accuracy",
    "classification_f1",
    "fm_qubo_mismatch",
    "blackbox_evaluations",
    "compute_optimality_gap",
    "evaluate_metrics",
]
