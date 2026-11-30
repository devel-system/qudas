"""利用者向け高レベル API。

初心者: Problem → Algorithm クラス / 文字列 ID → 実行 → 比較 → 可視化
上級者: Pipeline / Pipeline Model / Algorithm Package を直接操作
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithm.registry import get_algorithm, list_algorithms
from qudas.algorithm.runners import _problem_provenance
from qudas.algorithms import QdAlgorithm, list_algorithm_classes
from qudas.metrics.builtins import (
    feasibility as _m_feasibility,
    problem_objective as _m_problem_objective,
    total_time as _m_total_time,
)
from qudas.metrics.registry import resolve_metric
from qudas.metrics.spec import MetricSpec
from qudas.problem.registry import list_problems
from qudas.result.benchmark import QdBenchmarkResult, run_benchmark
from qudas.result.common import QdExperimentResult
from qudas.result.compare import QdComparisonResult, compare_results

AlgorithmLike = Union[str, QdAlgorithm]


def solve(
    problem: Any,
    algorithm: AlgorithmLike = "classical.exact",
    **params: Any,
) -> QdExperimentResult:
    """問題を指定 Algorithm（クラスインスタンスまたは文字列 ID）で解く。"""
    if isinstance(algorithm, QdAlgorithm):
        return algorithm.run(problem, **params)
    if isinstance(algorithm, str):
        spec = get_algorithm(algorithm)
        pkg = AlgorithmPackage.from_spec(spec)
        return pkg.run(problem, **params)
    raise TypeError(
        f"algorithm must be a QdAlgorithm instance or str algorithm_id, "
        f"got {type(algorithm).__name__}"
    )


def solve_many(
    problem: Any,
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    **common_params: Any,
) -> List[QdExperimentResult]:
    """複数 Algorithm（クラスインスタンスまたは文字列 ID）で解き、Result リストを返す。"""
    if algorithms is None:
        algorithms = ["classical.exact", "annealing.dimod_exact"]
        # qaoa は MaxCut かつ qiskit があるときのみ
        if getattr(problem, "problem_id", None) == "maxcut":
            algorithms = list(algorithms) + ["qaoa.qiskit"]

    results: List[QdExperimentResult] = []
    for alg in algorithms:
        try:
            if isinstance(alg, QdAlgorithm):
                results.append(alg.run(problem, **common_params))
            else:
                results.append(solve(problem, alg, **common_params))
        except Exception as exc:  # noqa: BLE001
            from qudas.model.provenance import collect_execution_environment, sanitize_parameters

            alg_id = alg.algorithm_id if isinstance(alg, QdAlgorithm) else str(alg)
            alg_params = sanitize_parameters(
                alg.get_parameters()
                if isinstance(alg, QdAlgorithm)
                else dict(common_params)
            )
            results.append(
                QdExperimentResult(
                    status="error",
                    message=str(exc),
                    algorithm=alg_id,
                    parameters=alg_params,
                    sense=getattr(problem, "sense", "maximize"),
                    provenance={
                        **_problem_provenance(problem),
                        "environment": collect_execution_environment(),
                        "failure_info": {
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        },
                    },
                )
            )
    return results


def compare_experiments(
    problem: Any,
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    *,
    metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
    **common_params: Any,
) -> QdComparisonResult:
    """複数 Algorithm を同一 Problem 上で実行し、型付き `QdComparisonResult` を返す。"""
    results = solve_many(problem, algorithms=algorithms, **common_params)
    default_metrics = (
        [resolve_metric(m) for m in metrics]
        if metrics is not None
        else [_m_problem_objective, _m_total_time, _m_feasibility]
    )
    return QdComparisonResult(
        results=results,
        default_metrics=default_metrics,
        problem_id=getattr(problem, "problem_id", None),
        sense=getattr(problem, "sense", "maximize"),
    )


def compare(
    problem: Any,
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    **params: Any,
) -> Dict[str, Any]:
    """複数 Algorithm の比較結果を辞書で返す（v0.3.0 後方互換 API）。

    内部では `compare_experiments()` / `QdComparisonResult` と比較処理を共通化している。
    """
    comparison = compare_experiments(problem, algorithms=algorithms, **params)
    return {
        "results": [r.to_dict() for r in comparison.results],
        "comparison": comparison.to_legacy_comparison_dict(key="problem_objective"),
    }


def benchmark(
    problems: Union[Any, Sequence[Any]],
    algorithms: Optional[Sequence[AlgorithmLike]] = None,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    reference_algorithm: Optional[str] = "classical.exact",
    problem_sizes: Optional[Sequence[int]] = None,
    exact_single_trial: bool = False,
    **common_params: Any,
) -> QdBenchmarkResult:
    """複数 Problem / サイズ・複数 Algorithm・複数 seed で統計ベンチマークを実行する。"""
    algs = (
        list(algorithms)
        if algorithms is not None
        else ["classical.exact", "annealing.dimod_exact"]
    )
    return run_benchmark(
        problems,
        algs,
        seeds=seeds,
        reference_algorithm=reference_algorithm,
        problem_sizes=problem_sizes,
        exact_single_trial=exact_single_trial,
        **common_params,
    )


_ALGORITHM_CATALOG_META: Dict[str, Dict[str, Any]] = {
    "classical.exact": {
        "category": "classical_exact",
        "supported_frameworks": ["numpy"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time", "num_variables"],
        "sample_code": "from qudas.algorithms import ClassicalExact\nres = ClassicalExact().run(problem)",
    },
    "annealing.dimod_exact": {
        "category": "annealing_exact",
        "supported_frameworks": ["dimod"],
        "recommended_metrics": ["problem_objective", "minimized_energy", "feasibility", "total_time"],
        "sample_code": "from qudas.algorithms import DimodExact\nres = DimodExact().run(problem)",
    },
    "annealing.simulated_annealing": {
        "category": "annealing_heuristic",
        "supported_frameworks": ["dimod", "dwave-neal"],
        "recommended_metrics": ["problem_objective", "minimized_energy", "feasibility", "total_time", "num_reads"],
        "sample_code": "from qudas.algorithms import SimulatedAnnealing\nres = SimulatedAnnealing(num_reads=100, seed=42).run(problem)",
    },
    "qaoa.qiskit": {
        "category": "variational_gate",
        "supported_frameworks": ["qiskit", "qiskit-aer"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time", "num_qubits", "circuit_depth", "shots"],
        "sample_code": "from qudas.algorithms import QAOA\nres = QAOA(p=2, shots=1024, seed=42).run(maxcut_problem)",
    },
    "vqe.qiskit": {
        "category": "variational_gate",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "recommended_metrics": ["problem_objective", "vqe_exact_gap", "total_time", "num_qubits", "gate_count", "circuit_depth", "shots"],
        "sample_code": "from qudas.algorithms import VQE\nres = VQE(ansatz='two_local', reps=2, expectation_mode='exact', seed=42).run(hamiltonian_problem)",
    },
    "qae.iterative": {
        "category": "amplitude_estimation",
        "supported_frameworks": ["qiskit", "qiskit-aer"],
        "recommended_metrics": ["estimation_error_bound", "absolute_estimation_error", "oracle_queries", "total_time", "num_qubits", "circuit_depth", "shots"],
        "sample_code": "from qudas.algorithms import IterativeAmplitudeEstimation\nres = IterativeAmplitudeEstimation(epsilon=0.02, confidence=0.95, seed=42).run(ae_problem)",
    },
    "quantum_kernel.qiskit": {
        "category": "quantum_kernel",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "recommended_metrics": ["kernel_alignment", "kernel_min_eigenvalue", "total_time", "num_qubits", "gate_count", "circuit_depth", "shots"],
        "sample_code": "from qudas.algorithms import QuantumKernel\nres = QuantumKernel(feature_map='zz_feature_map', reps=2, execution_mode='exact').run(kernel_problem)",
    },
    "fmqa.hybrid": {
        "category": "hybrid_annealing",
        "supported_frameworks": ["numpy", "scipy", "dimod", "dwave-neal"],
        "recommended_metrics": ["problem_objective", "total_time", "num_variables", "num_reads"],
        "sample_code": "from qudas.algorithms import FMQA\nres = FMQA(latent_dim=4, max_iterations=15, seed=42).run(blackbox_problem)",
    },
}

_APPLICATION_CATALOG_META: Dict[str, Dict[str, Any]] = {
    "maxcut.network_partition": {
        "category": "combinatorial_optimization",
        "supported_algorithms": ["classical.exact", "annealing.dimod_exact", "annealing.simulated_annealing", "qaoa.qiskit"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time"],
        "sample_code": "from qudas.application import MaxCutNetworkPartitionAdapter\nout = MaxCutNetworkPartitionAdapter().execute(app_input, algorithm='classical.exact')",
    },
    "knapsack.resource_allocation": {
        "category": "combinatorial_optimization",
        "supported_algorithms": ["classical.exact", "annealing.dimod_exact", "annealing.simulated_annealing"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time"],
        "sample_code": "from qudas.application import KnapsackResourceAllocationAdapter\nout = KnapsackResourceAllocationAdapter().execute(app_input, algorithm='classical.exact')",
    },
    "tsp.route_optimization": {
        "category": "combinatorial_optimization",
        "supported_algorithms": ["classical.exact", "annealing.dimod_exact", "annealing.simulated_annealing"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time"],
        "sample_code": "from qudas.application import TSPRouteOptimizationAdapter\nout = TSPRouteOptimizationAdapter().execute(app_input, algorithm='classical.exact')",
    },
    "probability.risk_estimation": {
        "category": "probability_estimation",
        "supported_algorithms": ["qae.iterative"],
        "recommended_metrics": ["estimation_error_bound", "absolute_estimation_error", "oracle_queries", "total_time"],
        "sample_code": "from qudas.applications import ProbabilityEstimation\nout = ProbabilityEstimation(outcomes=..., domain='stockout_probability').solve(epsilon=0.02, seed=42)",
    },
    "clustering.quantum_kernel": {
        "category": "clustering",
        "supported_algorithms": ["quantum_kernel.qiskit"],
        "recommended_metrics": ["kernel_alignment", "kernel_min_eigenvalue", "total_time", "num_qubits"],
        "sample_code": "from qudas.applications import QuantumKernelClustering\nout = QuantumKernelClustering(features=..., n_clusters=2).solve()",
    },
    "classification.quantum_kernel": {
        "category": "classification",
        "supported_algorithms": ["quantum_kernel.qiskit"],
        "recommended_metrics": ["total_time", "num_qubits", "kernel_alignment", "kernel_min_eigenvalue"],
        "sample_code": "from qudas.applications import QuantumKernelClassification\nout = QuantumKernelClassification(X_train, y_train, X_test, y_test=y_test).solve()",
    },
    "vqe.ground_state": {
        "category": "variational_eigenvalue",
        "supported_algorithms": ["vqe.qiskit"],
        "recommended_metrics": ["problem_objective", "vqe_exact_gap", "total_time", "num_qubits"],
        "sample_code": "from qudas.applications import VQEGroundState\nout = VQEGroundState(pauli_terms={'Z': 0.5, 'X': 0.5}).solve()",
    },
    "fmqa.feature_selection": {
        "category": "feature_selection",
        "supported_algorithms": ["fmqa.hybrid"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time", "num_variables"],
        "sample_code": "from qudas.applications import FeatureSelection\nout = FeatureSelection(features=X, targets=y, constraints={'max_features': 3}).solve(seed=42)",
    },
    "fmqa.design_optimization": {
        "category": "design_optimization",
        "supported_algorithms": ["fmqa.hybrid"],
        "recommended_metrics": ["problem_objective", "feasibility", "total_time", "num_variables"],
        "sample_code": "from qudas.applications import BinaryDesignOptimization\nout = BinaryDesignOptimization(variables=['a','b','c'], evaluator_spec={'kind':'quadratic_binary','linear':[-1,2,-1]}).solve(seed=42)",
    },
}


def catalog() -> Dict[str, Any]:
    """登録済みの実装済み Problem / Algorithm / Application / Metrics の詳細カタログを返す。

    実 Runner が登録されていない未実装 Algorithm は利用可能として表示しない。
    """
    from qudas.algorithm.runners import has_runner
    from qudas.algorithms import ALGORITHM_CLASS_REGISTRY
    from qudas.application import APPLICATION_ADAPTER_REGISTRY, list_application_adapters
    from qudas.metrics.registry import list_metrics

    alg_entries: List[Dict[str, Any]] = []
    for aid in sorted(ALGORITHM_CLASS_REGISTRY):
        # 実装済み Runner が存在する Algorithm のみ公開カタログへ収録
        if not has_runner(aid):
            continue
        cls = ALGORITHM_CLASS_REGISTRY[aid]
        spec = cls.build_spec()
        meta = _ALGORITHM_CATALOG_META.get(aid, {})
        io_c = cls().io_contract
        alg_entries.append(
            {
                "algorithm_id": aid,
                "class_name": cls.__name__,
                "name": cls.name or cls.__name__,
                "version": cls.version,
                "category": meta.get("category", getattr(cls, "category", "optimization")),
                "description": cls.description,
                "compatible_problems": list(cls.compatible_problems),
                "supported_frameworks": list(meta.get("supported_frameworks", cls.backend_requirements)),
                "backend_requirements": list(cls.backend_requirements),
                "required_dependencies": list(cls.required_dependencies),
                "default_parameters": dict(spec.parameters),
                "io_contract": {
                    "input": {
                        "layer": io_c.input_contract.layer.value,
                        "data_kind": io_c.input_contract.data_kind,
                        "schema_version": io_c.input_contract.schema_version,
                    }
                    if io_c is not None and io_c.input_contract is not None
                    else None,
                    "output": {
                        "layer": io_c.output_contract.layer.value,
                        "data_kind": io_c.output_contract.data_kind,
                        "schema_version": io_c.output_contract.schema_version,
                    }
                    if io_c is not None and io_c.output_contract is not None
                    else None,
                },
                "recommended_metrics": list(meta.get("recommended_metrics", ["total_time"])),
                "implementation_status": "implemented",
                "sample_code": meta.get("sample_code", ""),
            }
        )

    app_entries: List[Dict[str, Any]] = []
    for app_id in sorted(APPLICATION_ADAPTER_REGISTRY):
        cls = APPLICATION_ADAPTER_REGISTRY[app_id]
        inst = cls()
        meta = _APPLICATION_CATALOG_META.get(app_id, {})
        app_entries.append(
            {
                "adapter_id": app_id,
                "class_name": cls.__name__,
                "name": app_id,
                "category": meta.get("category", getattr(cls, "category", "optimization")),
                "problem_id": getattr(cls, "problem_id", ""),
                "schema_version": getattr(cls, "schema_version", "1.0.0"),
                "default_algorithm": getattr(cls, "default_algorithm", "classical.exact"),
                "supported_algorithms": list(meta.get("supported_algorithms", [getattr(cls, "default_algorithm", "classical.exact")])),
                "io_contract": {
                    "input": {
                        "layer": inst.input_contract.layer.value,
                        "data_kind": inst.input_contract.data_kind,
                        "schema_version": inst.input_contract.schema_version,
                    },
                    "problem": {
                        "layer": inst.problem_contract.layer.value,
                        "data_kind": inst.problem_contract.data_kind,
                        "schema_version": inst.problem_contract.schema_version,
                    },
                    "output": {
                        "layer": inst.output_contract.layer.value,
                        "data_kind": inst.output_contract.data_kind,
                        "schema_version": inst.output_contract.schema_version,
                    },
                },
                "recommended_metrics": list(meta.get("recommended_metrics", ["total_time"])),
                "implementation_status": "implemented",
                "sample_code": meta.get("sample_code", ""),
            }
        )

    return {
        "problems": list_problems(),
        "algorithms": list_algorithms(),
        "algorithm_classes": list_algorithm_classes(),
        "application_adapters": list_application_adapters(),
        "algorithm_catalog": alg_entries,
        "application_catalog": app_entries,
        "metrics": list_metrics(),
    }


__all__ = [
    "solve",
    "solve_many",
    "compare",
    "compare_experiments",
    "benchmark",
    "catalog",
]
