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
    """問題を指定 Algorithm（クラスインスタンスまたは文字列 ID）で解く。

    Returns
    -------
    QdExperimentResult
        共通実験結果（``QdAlgorithm.run`` と同じ契約）。主に読む属性:

        - ``status`` / ``problem_objective`` / ``solution``
        - ``feasibility`` / ``timing`` / ``resources``
        - ``algorithm`` / ``backend``

        ``solution`` の形は Algorithm 依存（各 Algorithm クラス docstring 参照）。
        フィールドの正本は ``QdExperimentResult``。

    Examples
    --------
    >>> from qudas.api import solve
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> result = solve(problem, "classical.exact")
    >>> result.status, result.problem_objective
    ('ok', 2.0)
    """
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
    """複数 Algorithm（クラスインスタンスまたは文字列 ID）で解き、Result リストを返す。

    個別失敗は例外にせず ``status="error"`` の Result として残す。

    Returns
    -------
    list of QdExperimentResult
        各要素は ``solve`` / ``QdAlgorithm.run`` と同じ契約。
        失敗した要素もリストに残り、``status="error"`` になる。

    Examples
    --------
    >>> from qudas.algorithms import ClassicalExact
    >>> from qudas.api import solve_many
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> results = solve_many(
    ...     problem, algorithms=[ClassicalExact(), "classical.exact"]
    ... )
    >>> [r.status for r in results]
    ['ok', 'ok']
    """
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
            from qudas.model.provenance import (
                collect_execution_environment,
                sanitize_parameters,
            )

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
    """複数 Algorithm を同一 Problem 上で実行し、型付き ``QdComparisonResult`` を返す。

    ``algorithms`` にはクラスインスタンスと文字列 ID を混在できる。
    ``**common_params`` は各 Algorithm の ``run`` / Package 実行へ共通転送される。
    比較結果の操作は ``QdComparisonResult.best`` / ``summary_table`` を参照。

    Returns
    -------
    QdComparisonResult
        複数 Result の比較コンテナ。主に ``best`` / ``summary_table`` / ``visualize``。

    Examples
    --------
    >>> from qudas import metrics
    >>> from qudas.algorithms import ClassicalExact
    >>> from qudas.api import compare_experiments
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> comparison = compare_experiments(
    ...     problem,
    ...     algorithms=[ClassicalExact(), "classical.exact"],
    ...     metrics=[metrics.problem_objective, metrics.total_time],
    ... )
    >>> comparison.best("problem_objective").algorithm
    'classical.exact'
    >>> comparison.summary_table()[0]["problem_objective"]
    2.0
    """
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
    新規コードでは型付きの ``compare_experiments`` を推奨する。

    Examples
    --------
    >>> from qudas.api import compare
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> report = compare(problem, algorithms=["classical.exact"])
    >>> sorted(report.keys())
    ['comparison', 'results']
    >>> report["results"][0]["status"]
    'ok'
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
    """複数 Problem / サイズ・複数 Algorithm・複数 seed で統計ベンチマークを実行する。

    Examples
    --------
    >>> from qudas.api import benchmark
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> bench = benchmark(
    ...     problem,
    ...     algorithms=["classical.exact"],
    ...     seeds=(0,),
    ...     exact_single_trial=True,
    ... )
    >>> len(bench.comparisons) >= 1
    True
    """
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
        "supported_backends": ["numpy_exact"],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "total_time",
            "num_variables",
        ],
        "constraints_and_limitations": [
            "Exponential complexity O(2^n); capped at small binary problems."
        ],
        "recommended_uses": [
            "Exact baseline verification for small combinatorial optimization instances."
        ],
        "sample_code": "from qudas.algorithms import ClassicalExact\nres = ClassicalExact().run(problem)",
    },
    "annealing.dimod_exact": {
        "category": "annealing_exact",
        "supported_frameworks": ["dimod"],
        "supported_backends": ["dimod_exact"],
        "recommended_metrics": [
            "problem_objective",
            "minimized_energy",
            "feasibility",
            "total_time",
        ],
        "constraints_and_limitations": [
            "Exact BQM enumeration restricted to small variable counts (n <= 14)."
        ],
        "recommended_uses": [
            "Exact QUBO baseline and FM->QUBO formulation verification."
        ],
        "sample_code": "from qudas.algorithms import DimodExact\nres = DimodExact().run(problem)",
    },
    "annealing.simulated_annealing": {
        "category": "annealing_heuristic",
        "supported_frameworks": ["dimod", "dwave-neal"],
        "supported_backends": ["dwave_neal_sa"],
        "recommended_metrics": [
            "problem_objective",
            "minimized_energy",
            "feasibility",
            "total_time",
            "num_reads",
        ],
        "constraints_and_limitations": [
            "Stochastic heuristic sampler; global optimality is not guaranteed."
        ],
        "recommended_uses": [
            "Medium-scale QUBO sampling without requiring cloud QPU credentials."
        ],
        "sample_code": "from qudas.algorithms import SimulatedAnnealing\nres = SimulatedAnnealing(num_reads=100, seed=42).run(problem)",
    },
    "qaoa.qiskit": {
        "category": "variational_gate",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "total_time",
            "num_qubits",
            "gate_count",
            "circuit_depth",
            "shots",
        ],
        "constraints_and_limitations": [
            "Supports both Qiskit (qiskit_aer / Statevector) and PennyLane (default.qubit) via shared QUBO->Ising Hamiltonian and QdAlgorithmIR.",
            "Default problem_scope='maxcut' restricts inputs to MaxCut; set problem_scope='general_qubo' for small Knapsack (items + capacity slack <= max_qubits) or TSP (N<=3, 9 qubits) within max_qubits (default 12).",
            "Variational heuristic with standard X-mixer; constraint-preserving XY-mixer QAOA and N>=4 TSP QUBO simulation are unimplemented.",
        ],
        "recommended_uses": [
            "Gate-based QAOA benchmarking with Qiskit/PennyLane portability on MaxCut and small QUBO instances."
        ],
        "sample_code": "from qudas.algorithms import QAOA\nres = QAOA(p=2, shots=1024, backend='pennylane', seed=42).run(maxcut_problem)",
    },
    "vqe.qiskit": {
        "category": "variational_gate",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "problem_objective",
            "vqe_exact_gap",
            "total_time",
            "num_qubits",
            "gate_count",
            "circuit_depth",
            "shots",
        ],
        "constraints_and_limitations": [
            "Small-qubit simulator focus; variational parameters do not guarantee global ground state."
        ],
        "recommended_uses": [
            "Pauli Hamiltonian ground-state estimation with Qiskit/PennyLane backend portability."
        ],
        "sample_code": "from qudas.algorithms import VQE\nres = VQE(ansatz='two_local', reps=2, expectation_mode='exact', seed=42).run(hamiltonian_problem)",
    },
    "qae.iterative": {
        "category": "amplitude_estimation",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "estimation_error_bound",
            "absolute_estimation_error",
            "oracle_queries",
            "total_time",
            "num_qubits",
            "circuit_depth",
            "shots",
        ],
        "constraints_and_limitations": [
            "Discrete distributions up to 64 outcomes (num_state_qubits <= 6).",
            "Default ci_method='martingale_cs' guarantees finite-sample simultaneous >= confidence coverage across adaptive k pooling and stopping under noiseless ideal circuits; reaching half_width <= epsilon depends on total budget (shots * max_iterations).",
            "Legacy ci_method='clopper_pearson_bonferroni' does not guarantee overall coverage under adaptive pooling/stopping.",
            "VaR / CVaR not implemented.",
        ],
        "recommended_uses": [
            "Discrete event probability and normalized expected-loss estimation with SDK portability."
        ],
        "sample_code": "from qudas.algorithms import IterativeAmplitudeEstimation\nres = IterativeAmplitudeEstimation(backend='pennylane', epsilon=0.02, confidence=0.95, seed=42).run(ae_problem)",
    },
    "aa.grover": {
        "category": "amplitude_amplification",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "success_probability",
            "theoretical_success_probability",
            "oracle_applications",
            "total_time",
            "num_qubits",
            "circuit_depth",
            "shots",
        ],
        "constraints_and_limitations": [
            "Search over marked-state or structurally synthesized CNF oracles (up to 12 state qubits + clause ancillas + 1 flag).",
            "solution_count='known' (default) selects optimal k from M; solution_count='unknown' runs BBHT without using M for iteration choice.",
            "Oracle applications per circuit are 2k+1 (flag-qubit construction reusing the IQAE Grover operator).",
            "M=0 / BBHT budget exhaustion returns found=False without proving unsatisfiability; M=N is trivially satisfied.",
            "truth_table synthesis enumerates marked states classically; reversible_cnf synthesizes from CNF without 2^n enumeration. Query complexity ≠ gate complexity; no quantum advantage is claimed.",
        ],
        "recommended_uses": [
            "Small-scale Grover / BBHT verification across Qiskit and PennyLane."
        ],
        "sample_code": "from qudas.algorithms import AmplitudeAmplification\nres = AmplitudeAmplification(execution_mode='exact', backend='pennylane', solution_count='unknown', max_oracle_queries=64, seed=42).run(grover_problem)",
    },
    "quantum_kernel.qiskit": {
        "category": "quantum_kernel",
        "supported_frameworks": ["qiskit", "qiskit-aer", "pennylane"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "kernel_alignment",
            "kernel_min_eigenvalue",
            "kernel_psd_delta",
            "total_time",
            "num_qubits",
            "gate_count",
            "circuit_depth",
            "shots",
        ],
        "constraints_and_limitations": [
            "Pairwise circuit scaling O(N^2); recommended for small/medium tabular datasets.",
            "Shot noise may yield non-PSD K_train; enforce_psd projects square K_train only (never K_test).",
        ],
        "recommended_uses": [
            "Reusable quantum kernel estimation for clustering and supervised SVM classification."
        ],
        "sample_code": "from qudas.algorithms import QuantumKernel\nres = QuantumKernel(feature_map='zz_feature_map', reps=2, execution_mode='exact').run(kernel_problem)",
    },
    "fmqa.hybrid": {
        "category": "hybrid_annealing",
        "supported_frameworks": ["numpy", "scipy", "dimod", "dwave-neal"],
        "supported_backends": ["simulated_annealing", "dimod_exact", "random_search"],
        "recommended_metrics": [
            "problem_objective",
            "fm_qubo_mismatch",
            "blackbox_evaluations",
            "total_time",
            "num_variables",
            "num_reads",
        ],
        "constraints_and_limitations": [
            "Surrogate-assisted heuristic optimizer; does not guarantee global black-box optimality.",
            "dimod_exact sampler restricted to num_variables <= 14.",
        ],
        "recommended_uses": [
            "Black-box binary optimization (feature selection, discrete engineering design)."
        ],
        "sample_code": "from qudas.algorithms import FMQA\nres = FMQA(latent_dim=4, max_iterations=15, seed=42).run(blackbox_problem)",
    },
}

_APPLICATION_CATALOG_META: Dict[str, Dict[str, Any]] = {
    "maxcut.network_partition": {
        "category": "combinatorial_optimization",
        "supported_algorithms": [
            "classical.exact",
            "annealing.dimod_exact",
            "annealing.simulated_annealing",
            "qaoa.qiskit",
        ],
        "supported_backends": [
            "numpy_exact",
            "dimod_exact",
            "dwave_neal_sa",
            "qiskit",
            "pennylane",
        ],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "total_time",
            "num_qubits",
            "circuit_depth",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
        },
        "constraints_and_limitations": [
            "Graph partitioning over weighted undirected graphs.",
            "QAOA runs on Qiskit or PennyLane within max_qubits (default 12); business constraints use QUBO penalties in constraint_mode='constrained' and post-hoc evaluation/filtering.",
        ],
        "recommended_uses": [
            "Network partitioning and multi-paradigm solver / multi-SDK QAOA benchmarking."
        ],
        "sample_code": "from qudas.application import MaxCutNetworkPartitionAdapter\nout = MaxCutNetworkPartitionAdapter().execute(app_input, algorithm='qaoa.qiskit', backend='pennylane', p=2, seed=42)",
    },
    "knapsack.resource_allocation": {
        "category": "combinatorial_optimization",
        "supported_algorithms": [
            "classical.exact",
            "annealing.dimod_exact",
            "annealing.simulated_annealing",
        ],
        "opt_in_algorithms": [
            "qaoa.qiskit (problem_scope='general_qubo', total qubits <= 12)"
        ],
        "supported_backends": [
            "numpy_exact",
            "dimod_exact",
            "dwave_neal_sa",
            "qiskit",
            "pennylane",
        ],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "total_time",
            "num_qubits",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
        },
        "constraints_and_limitations": [
            "Integer capacity constraint encoded via slack variables in QUBO penalty or post-hoc filtering.",
            "Default supported_algorithms cover classical/annealing solvers for arbitrary small/medium capacity.",
            "QAOA (Qiskit/PennyLane) is opt-in only via explicit problem_scope='general_qubo' and requires total qubits (items + capacity slack bits) <= 12.",
        ],
        "recommended_uses": ["Budget/resource allocation under capacity constraints."],
        "sample_code": "from qudas.application import KnapsackResourceAllocationAdapter\nout = KnapsackResourceAllocationAdapter().execute(app_input, algorithm='classical.exact')",
    },
    "tsp.route_optimization": {
        "category": "combinatorial_optimization",
        "supported_algorithms": [
            "classical.exact",
            "annealing.dimod_exact",
            "annealing.simulated_annealing",
        ],
        "opt_in_algorithms": [
            "qaoa.qiskit (problem_scope='general_qubo', N <= 3 cities / 9 qubits)"
        ],
        "supported_backends": [
            "numpy_exact",
            "dimod_exact",
            "dwave_neal_sa",
            "qiskit",
            "pennylane",
        ],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "total_time",
            "num_qubits",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
        },
        "constraints_and_limitations": [
            "Tour constraints increase variables O(N^2); classical/annealing best suited to N <= 6 locally.",
            "Default supported_algorithms cover classical/annealing solvers (N >= 4 QAOA is unimplemented).",
            "QAOA (Qiskit/PennyLane) is opt-in only via explicit problem_scope='general_qubo' for N <= 3 (9 qubits <= 12); N >= 4 TSP is rejected cleanly.",
        ],
        "recommended_uses": [
            "Routing optimization with symmetric or asymmetric distance matrices."
        ],
        "sample_code": "from qudas.application import TSPRouteOptimizationAdapter\nout = TSPRouteOptimizationAdapter().execute(app_input, algorithm='classical.exact')",
    },
    "probability.risk_estimation": {
        "category": "probability_estimation",
        "supported_algorithms": ["qae.iterative"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "estimation_error_bound",
            "absolute_estimation_error",
            "oracle_queries",
            "total_time",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
            "notes": (
                "Single-threshold / event / expected-loss modes serialize as a 3-node Pipeline; "
                "multi_threshold serializes as Parallel Sub-Pipelines + Join + Aggregate "
                "with Bonferroni (or none) alpha allocation recorded in simultaneous_coverage."
            ),
        },
        "constraints_and_limitations": [
            "Supports event_probability, expected_loss, threshold_exceedance, multi_threshold, and var_cvar (discrete support, fixed-grid Bonferroni).",
            "Certified VaR/CVaR intervals require a pre-fixed finite loss support; adaptive threshold search is out of scope.",
            "CVaR uses Rockafellar–Uryasev min g(η); it is not E[L|L>VaR] in general.",
            "Bonferroni joint coverage applies only to a pre-fixed finite threshold/support set.",
        ],
        "recommended_uses": [
            "Failure/stockout/loss event probability, expected loss, threshold exceedance, multi-threshold screens, and discrete VaR/CVaR with classical exact comparison.",
        ],
        "sample_code": "from qudas.applications import ProbabilityEstimation\nout = ProbabilityEstimation(outcomes=..., mode='var_cvar', alpha=0.95, delta=0.05).solve(backend='pennylane', epsilon=0.02, seed=42)",
    },
    "search.boolean_feasibility": {
        "category": "search",
        "supported_algorithms": ["aa.grover"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "success_probability",
            "theoretical_success_probability",
            "oracle_applications",
            "total_time",
            "num_qubits",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
            "notes": "Supports declarative oracle_spec and registered oracle_id; runtime Python callables refused for JSON save.",
        },
        "constraints_and_limitations": [
            "Up to 12 Boolean variables. oracle_synthesis='truth_table' (default) enumerates 2^n classically; 'reversible_cnf' builds a structural reversible oracle (no synthesis-time enumeration). No quantum advantage is claimed.",
            "Declarative oracle kinds: cnf, truth_table, linear_threshold/cardinality, parity, expression (AST; no eval/exec). BooleanOracleSpec supports CNF + structural AMO/EO constraints.",
            "Grover/BBHT candidates are re-verified classically; budget exhaustion does not prove unsatisfiability.",
        ],
        "recommended_uses": [
            "Boolean feasibility / small SAT-style assignment search with optional structural CNF oracles."
        ],
        "sample_code": "from qudas.applications import BooleanFeasibilitySearch\nout = BooleanFeasibilitySearch(num_variables=3, oracle_spec={'kind': 'cnf', 'clauses': [[1, 2], [-1, 3]]}, oracle_synthesis='reversible_cnf').solve(solution_count='unknown', max_oracle_queries=64, backend='pennylane', seed=42)",
    },
    "clustering.quantum_kernel": {
        "category": "clustering",
        "supported_algorithms": ["quantum_kernel.qiskit"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "kernel_alignment",
            "kernel_min_eigenvalue",
            "kernel_psd_delta",
            "total_time",
            "num_qubits",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
        },
        "constraints_and_limitations": [
            "Includes classical RBF/k-means reference baseline; no assumed quantum speedup."
        ],
        "recommended_uses": [
            "Kernel spectral/agglomerative clustering on small tabular feature datasets."
        ],
        "sample_code": "from qudas.applications import QuantumKernelClustering\nout = QuantumKernelClustering(features=..., n_clusters=2).solve(backend='pennylane')",
    },
    "classification.quantum_kernel": {
        "category": "classification",
        "supported_algorithms": ["quantum_kernel.qiskit"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "classification_accuracy",
            "classification_f1",
            "kernel_alignment",
            "kernel_min_eigenvalue",
            "kernel_psd_delta",
            "total_time",
            "num_qubits",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
            "notes": "Re-trains precomputed SVC on pipeline re-run; no pickled scikit-learn weights.",
        },
        "constraints_and_limitations": [
            "Decision scores are uncalibrated margins unless probability=True (Platt CV calibration).",
            "PSD projection applies strictly to square K_train, never K_test.",
        ],
        "recommended_uses": [
            "Supervised tabular binary/multi-class classification comparing Qiskit, PennyLane, and RBF SVM."
        ],
        "sample_code": "from qudas.applications import QuantumKernelClassification\nout = QuantumKernelClassification(X_train, y_train, X_test, y_test=y_test).solve(backend='qiskit')",
    },
    "vqe.ground_state": {
        "category": "variational_eigenvalue",
        "supported_algorithms": ["vqe.qiskit"],
        "supported_backends": ["qiskit", "pennylane"],
        "recommended_metrics": [
            "problem_objective",
            "vqe_exact_gap",
            "total_time",
            "num_qubits",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
        },
        "constraints_and_limitations": [
            "Small Pauli Hamiltonians; exact classical diagonalization reference for small qubits."
        ],
        "recommended_uses": [
            "Variational ground-state estimation across Qiskit and PennyLane."
        ],
        "sample_code": "from qudas.applications import VQEGroundState\nout = VQEGroundState(pauli_terms={'Z': 0.5, 'X': 0.5}).solve(backend='pennylane')",
    },
    "fmqa.feature_selection": {
        "category": "feature_selection",
        "supported_algorithms": ["fmqa.hybrid"],
        "supported_backends": ["simulated_annealing", "dimod_exact", "random_search"],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "fm_qubo_mismatch",
            "blackbox_evaluations",
            "total_time",
            "num_variables",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
            "notes": "Supports declarative evaluator_spec and registered evaluator_id; runtime Python callables refused for JSON save.",
        },
        "constraints_and_limitations": [
            "Heuristic black-box surrogate search; exact brute-force baseline included for <=12 features."
        ],
        "recommended_uses": [
            "Feature subset selection under cardinality and domain constraints."
        ],
        "sample_code": "from qudas.applications import FeatureSelection\nout = FeatureSelection(features=X, targets=y, constraints={'max_features': 3}).solve(seed=42)",
    },
    "fmqa.design_optimization": {
        "category": "design_optimization",
        "supported_algorithms": ["fmqa.hybrid"],
        "supported_backends": ["simulated_annealing", "dimod_exact", "random_search"],
        "recommended_metrics": [
            "problem_objective",
            "feasibility",
            "fm_qubo_mismatch",
            "blackbox_evaluations",
            "total_time",
            "num_variables",
        ],
        "persistence": {
            "supports_pipeline_json": True,
            "supports_trained_state_persistence": False,
            "notes": "Supports declarative evaluator_spec and registered evaluator_id; runtime Python callables refused for JSON save.",
        },
        "constraints_and_limitations": [
            "Heuristic surrogate optimizer; linear/implication/mutual-exclusion constraints enforced via penalty + report."
        ],
        "recommended_uses": [
            "Binary discrete design configuration under business and engineering constraints."
        ],
        "sample_code": "from qudas.applications import BinaryDesignOptimization\nout = BinaryDesignOptimization(variables=['a','b','c'], evaluator_spec={'kind':'quadratic_binary','linear':[-1,2,-1]}).solve(seed=42)",
    },
}


def _extract_typed_parameters(
    cls: Any, default_params: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    import inspect

    out: Dict[str, Dict[str, Any]] = {}
    try:
        sig = inspect.signature(cls.__init__)
        for pname, param in sig.parameters.items():
            if pname in ("self", "args", "kwargs"):
                continue
            ann = param.annotation
            ann_str = (
                "Any"
                if ann is inspect.Parameter.empty
                else (
                    ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
                )
            )
            default_val = (
                default_params.get(pname)
                if pname in default_params
                else (
                    None if param.default is inspect.Parameter.empty else param.default
                )
            )
            out[pname] = {
                "type": str(ann_str),
                "default": default_val,
            }
    except Exception:  # noqa: BLE001
        for pname, val in default_params.items():
            out[pname] = {"type": type(val).__name__, "default": val}
    return out


_PARTIAL_OR_UNIMPLEMENTED_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "iqae.noisy_hardware_statistical_guarantee",
        "name": "IQAE Statistical Guarantee under Hardware Noise",
        "implementation_status": "unimplemented",
        "notes": (
            "Default ci_method='martingale_cs' (Beta-Binomial Jeffreys mixture supermartingale "
            "plus distinct-k epoch Bonferroni) strictly guarantees finite-sample simultaneous "
            "coverage under ideal noiseless Bernoulli circuits; hardware noise/readout bias "
            "mitigation for statistical guarantees is deferred beyond v0.3.x."
        ),
    },
    {
        "id": "classification.trained_svm_weight_persistence",
        "name": "Inference-Only Trained SVM Weight Persistence",
        "implementation_status": "unimplemented",
        "notes": (
            "Pipeline specifications save/restore safely in JSON and re-train precomputed SVM on re-run; "
            "pickling trained scikit-learn estimator weights is intentionally omitted for security."
        ),
    },
    {
        "id": "fmqa.arbitrary_callable_json_persistence",
        "name": "Arbitrary Python Callable JSON Serialization",
        "implementation_status": "unimplemented",
        "notes": (
            "Arbitrary runtime callables run in-memory only and are refused during JSON Pipeline export; "
            "declarative evaluator_spec or registered evaluator_id must be used for Model Exchange."
        ),
    },
    {
        "id": "probability.var_cvar.adaptive_threshold_search",
        "name": "Adaptive-threshold certified VaR/CVaR",
        "implementation_status": "unimplemented",
        "notes": (
            "Fixed discrete-support VaR/CVaR with Bonferroni simultaneous bands is available via "
            "mode='var_cvar'. Adaptive threshold selection / stopping rules remain out of scope."
        ),
    },
    {
        "id": "aa.grover.quantum_counting",
        "name": "Quantum Counting",
        "implementation_status": "unimplemented",
        "notes": (
            "BBHT unknown-M search is available via AmplitudeAmplification(solution_count='unknown'). "
            "Full quantum counting remains deferred. Structural reversible_cnf oracles avoid synthesis-time 2^n enumeration; "
            "truth_table path still enumerates marked states."
        ),
    },
    {
        "id": "gate.cudaq_backend",
        "name": "CUDA-Q Execution Backend",
        "implementation_status": "unimplemented",
        "notes": "Deferred; Qiskit and PennyLane are the supported local gate backends.",
    },
    {
        "id": "qaoa.large_and_constraint_preserving_mixers",
        "name": "QAOA Large-Qubit Combinatorial & Constraint-Preserving XY-Mixer",
        "implementation_status": "unimplemented",
        "notes": (
            "QAOA supports Qiskit and PennyLane via penalty QUBO/Ising and standard X-mixer "
            "up to max_qubits (default 12; e.g. TSP N<=3, small integer-capacity Knapsack). "
            "TSP N>=4, large Knapsack slack circuits, and constraint-preserving XY-mixers are unimplemented."
        ),
    },
    {
        "id": "cloud.qpu_live_execution",
        "name": "Live Cloud QPU Job Submission",
        "implementation_status": "unimplemented",
        "notes": "Prohibited in v0.3 local verification scope; local simulators and normalized metadata fixtures are used.",
    },
]


def catalog() -> Dict[str, Any]:
    """登録済みの実装済み Problem / Algorithm / Application / Metrics の詳細カタログを返す。

    実 Runner が登録されていない未実装 Algorithm は利用可能として表示しない。

    Examples
    --------
    >>> from qudas.api import catalog
    >>> cat = catalog()
    >>> "algorithm_catalog" in cat and "application_catalog" in cat
    True
    >>> any(a["algorithm_id"] == "classical.exact" for a in cat["algorithm_catalog"])
    True
    """
    from qudas.algorithm.runners import has_runner
    from qudas.algorithms import ALGORITHM_CLASS_REGISTRY
    from qudas.application import (
        APPLICATION_ADAPTER_REGISTRY,
        list_application_adapters,
    )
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
                "category": meta.get(
                    "category", getattr(cls, "category", "optimization")
                ),
                "description": cls.description,
                "compatible_problems": list(cls.compatible_problems),
                "conditional_problems": list(
                    getattr(cls, "conditional_problems", ()) or ()
                ),
                "support_conditions": dict(
                    getattr(cls, "support_conditions", {}) or {}
                ),
                "supported_frameworks": list(
                    meta.get("supported_frameworks", cls.backend_requirements)
                ),
                "supported_backends": list(
                    meta.get("supported_backends", cls.backend_requirements)
                ),
                "backend_requirements": list(cls.backend_requirements),
                # 既定 backend 向け（後方互換）。backend 別は required_dependencies_by_backend。
                "required_dependencies": list(cls.required_dependencies),
                "required_dependencies_by_backend": {
                    str(k): list(v)
                    for k, v in dict(
                        getattr(cls, "required_dependencies_by_backend", {}) or {}
                    ).items()
                },
                "default_parameters": dict(spec.parameters),
                "typed_parameters": _extract_typed_parameters(
                    cls, dict(spec.parameters)
                ),
                "io_contract": {
                    "input": (
                        {
                            "layer": io_c.input_contract.layer.value,
                            "data_kind": io_c.input_contract.data_kind,
                            "schema_version": io_c.input_contract.schema_version,
                        }
                        if io_c is not None and io_c.input_contract is not None
                        else None
                    ),
                    "output": (
                        {
                            "layer": io_c.output_contract.layer.value,
                            "data_kind": io_c.output_contract.data_kind,
                            "schema_version": io_c.output_contract.schema_version,
                        }
                        if io_c is not None and io_c.output_contract is not None
                        else None
                    ),
                },
                "available_metrics": list(
                    meta.get("recommended_metrics", ["total_time"])
                ),
                "recommended_metrics": list(
                    meta.get("recommended_metrics", ["total_time"])
                ),
                "persistence": {
                    "supports_algorithm_package_json": True,
                    "supports_pipeline_json": True,
                    "stores_trained_runtime_state": False,
                },
                "constraints_and_limitations": list(
                    meta.get("constraints_and_limitations", [])
                ),
                "recommended_uses": list(meta.get("recommended_uses", [])),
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
                "category": meta.get(
                    "category", getattr(cls, "category", "optimization")
                ),
                "problem_id": getattr(cls, "problem_id", ""),
                "schema_version": getattr(cls, "schema_version", "1.0.0"),
                "default_algorithm": getattr(
                    cls, "default_algorithm", "classical.exact"
                ),
                "supported_algorithms": list(
                    meta.get(
                        "supported_algorithms",
                        [getattr(cls, "default_algorithm", "classical.exact")],
                    )
                ),
                "opt_in_algorithms": list(meta.get("opt_in_algorithms", [])),
                "supported_backends": list(meta.get("supported_backends", [])),
                "io_schema": {
                    "input_schema": inst.input_schema,
                    "output_schema": inst.output_schema,
                },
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
                "available_metrics": list(
                    meta.get("recommended_metrics", ["total_time"])
                ),
                "recommended_metrics": list(
                    meta.get("recommended_metrics", ["total_time"])
                ),
                "persistence": dict(
                    meta.get(
                        "persistence",
                        {
                            "supports_pipeline_json": True,
                            "supports_trained_state_persistence": False,
                        },
                    )
                ),
                "constraints_and_limitations": list(
                    meta.get("constraints_and_limitations", [])
                ),
                "recommended_uses": list(meta.get("recommended_uses", [])),
                "implementation_status": "implemented",
                "sample_code": meta.get("sample_code", ""),
            }
        )

    from qudas.application.fmqa_evaluators import list_blackbox_evaluators

    return {
        "problems": list_problems(),
        "algorithms": list_algorithms(),
        "algorithm_classes": list_algorithm_classes(),
        "application_adapters": list_application_adapters(),
        "registered_blackbox_evaluators": list_blackbox_evaluators(),
        "algorithm_catalog": alg_entries,
        "application_catalog": app_entries,
        "metrics": list_metrics(),
        "partial_or_unimplemented": list(_PARTIAL_OR_UNIMPLEMENTED_CATALOG),
        "implementation_status_summary": {
            "implemented_algorithms": len(alg_entries),
            "implemented_applications": len(app_entries),
            "partial_items": [
                e["id"]
                for e in _PARTIAL_OR_UNIMPLEMENTED_CATALOG
                if e["implementation_status"] == "partial"
            ],
            "unimplemented_items": [
                e["id"]
                for e in _PARTIAL_OR_UNIMPLEMENTED_CATALOG
                if e["implementation_status"] == "unimplemented"
            ],
        },
    }


__all__ = [
    "solve",
    "solve_many",
    "compare",
    "compare_experiments",
    "benchmark",
    "catalog",
]
