"""統計 Benchmark 結果管理（QdBenchmarkResult）と複数問題サイズ・複数試行ランナー。

設計原則:
- `QdExperimentResult` / `QdComparisonResult` をデータの正本とし、結果を二重管理しない。
- 各問題サイズ（各 `QdComparisonResult`）内では `problem_fingerprint` の一致を厳格に検証する。
- ゲート資源（qubits / gate_count / circuit_depth / shots）とアニーリング資源（num_reads）を
  混同・無条件比較しない。
- QPU 時間（`qpu_s`）が未計測の場合は推測値を補完しない（`None` のまま保持）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.metrics.builtins import (
    circuit_depth as _m_circuit_depth,
    gate_count as _m_gate_count,
    num_qubits as _m_num_qubits,
    num_reads as _m_num_reads,
    problem_objective as _m_problem_objective,
    qpu_time as _m_qpu_time,
    shots as _m_shots,
    total_time as _m_total_time,
)
from qudas.metrics.registry import resolve_metric
from qudas.metrics.spec import MetricSpec

from .common import QdExperimentResult
from .compare import QdComparisonResult


def _infer_problem_size(problem: Any) -> int:
    if hasattr(problem, "nodes"):
        return len(problem.nodes)
    if hasattr(problem, "n"):
        return int(problem.n)
    if hasattr(problem, "values"):
        return len(problem.values)
    if hasattr(problem, "variables"):
        return len(problem.variables)
    if hasattr(problem, "num_qubits"):
        return int(problem.num_qubits)
    if hasattr(problem, "num_variables"):
        return int(problem.num_variables)
    if hasattr(problem, "num_features"):
        return int(problem.num_features)
    if hasattr(problem, "probabilities"):
        return len(problem.probabilities)
    raise ValueError(f"Cannot infer problem size for {type(problem).__name__}")


def _infer_result_size(comp: QdComparisonResult, fallback_idx: int) -> int:
    for r in comp.results:
        if r.resources.num_variables is not None:
            return int(r.resources.num_variables)
        if r.resources.num_qubits is not None:
            return int(r.resources.num_qubits)
    return fallback_idx


def _mean_or_none(vals: List[float]) -> Optional[float]:
    return float(statistics.mean(vals)) if vals else None


@dataclass
class QdBenchmarkResult:
    """問題サイズ・複数試行をまたぐ統計ベンチマーク結果コンテナ。

    `comparisons` に `QdComparisonResult` への参照を保持し、
    `QdExperimentResult` データを重複コピー・二重管理しない。
    通常は ``qudas.api.benchmark`` 経由で得る。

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
    >>> summary = bench.scaling_summary("problem_objective")
    >>> summary["sizes"], summary["series"]["classical.exact"][0]["metric_best"]
    ([3], 2.0)
    """

    comparisons: List[QdComparisonResult] = field(default_factory=list)
    problem_sizes: List[int] = field(default_factory=list)
    reference_algorithm: Optional[str] = "classical.exact"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.comparisons = list(self.comparisons)
        if not self.problem_sizes:
            self.problem_sizes = [
                _infer_result_size(c, idx) for idx, c in enumerate(self.comparisons)
            ]
        elif len(self.problem_sizes) != len(self.comparisons):
            raise ValueError("problem_sizes length must match comparisons length")

    @property
    def problem_id(self) -> Optional[str]:
        ids = {c.problem_id for c in self.comparisons if c.problem_id is not None}
        if len(ids) == 1:
            return next(iter(ids))
        if len(ids) > 1:
            return "mixed"
        return None

    @property
    def sense(self) -> str:
        senses = {c.sense for c in self.comparisons if c.sense}
        if len(senses) == 1:
            return next(iter(senses))
        if len(senses) > 1:
            return "mixed"
        return "maximize"

    def scaling_summary(
        self,
        metric: Union[str, MetricSpec] = "problem_objective",
        *,
        small_sample_threshold: int = 5,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """問題サイズごとの Algorithm 統計（解品質・最適値差・実行時間・計算資源）を返す。

        Examples
        --------
        >>> from qudas.api import benchmark
        >>> from qudas.problem import MaxCutProblem
        >>> bench = benchmark(
        ...     MaxCutProblem.from_edge_list([(0, 1), (1, 2)]),
        ...     algorithms=["classical.exact"],
        ...     seeds=(0,),
        ...     exact_single_trial=True,
        ... )
        >>> summary = bench.scaling_summary("problem_objective")
        >>> summary["metric"]["metric_id"], summary["sizes"]
        ('problem_objective', [3])
        >>> summary["series"]["classical.exact"][0]["metric_best"]
        2.0
        """
        spec = resolve_metric(metric)
        if strict:
            pids = {c.problem_id for c in self.comparisons if c.problem_id is not None}
            if len(pids) > 1:
                raise ValueError(
                    f"Cannot aggregate scaling across different problem_ids: {sorted(pids)}"
                )
            senses = {
                c.sense for c in self.comparisons if c.sense and c.sense != "mixed"
            }
            if len(senses) > 1 or any(c.sense == "mixed" for c in self.comparisons):
                raise ValueError(
                    "Cannot aggregate scaling across mixed optimization senses"
                )

        points_by_alg: Dict[str, List[Dict[str, Any]]] = {}
        size_reports: List[Dict[str, Any]] = []
        scaling_notes: List[str] = []
        seen_sizes: Dict[int, Optional[str]] = {}
        all_constraint_modes = set()
        all_env_sigs = set()

        for size, comp in zip(self.problem_sizes, self.comparisons):
            obj_sum = comp.summarize_by_algorithm(
                spec,
                reference_algorithm=self.reference_algorithm,
                small_sample_threshold=small_sample_threshold,
                strict=strict,
            )
            for n in obj_sum.get("notes") or []:
                if n not in scaling_notes:
                    scaling_notes.append(n)
            time_sum = comp.summarize_by_algorithm(
                _m_total_time,
                small_sample_threshold=small_sample_threshold,
                strict=strict,
            )
            qpu_sum = comp.summarize_by_algorithm(
                _m_qpu_time,
                small_sample_threshold=small_sample_threshold,
                strict=strict,
            )

            fps = sorted(
                {
                    str(r.provenance.get("problem_fingerprint"))
                    for r in comp.results
                    if isinstance(r.provenance, dict)
                    and r.provenance.get("problem_fingerprint")
                }
            )
            fp_val = fps[0] if len(fps) == 1 else None
            if int(size) in seen_sizes and seen_sizes[int(size)] != fp_val:
                msg = (
                    f"Duplicate problem_size={int(size)} with distinct problem instances; "
                    "interpret scaling curve carefully."
                )
                if msg not in scaling_notes:
                    scaling_notes.append(msg)
            seen_sizes[int(size)] = fp_val
            for r in comp.results:
                if isinstance(r.provenance, dict):
                    cm = r.provenance.get("constraints_enforced")
                    if cm is not None:
                        all_constraint_modes.add(bool(cm))
                    env = r.provenance.get("environment")
                    if isinstance(env, dict) and any(
                        env.get(k)
                        for k in ("python_version", "qudas_version", "platform")
                    ):
                        all_env_sigs.add(
                            (
                                str(env.get("python_version") or ""),
                                str(env.get("qudas_version") or ""),
                                str(env.get("platform") or ""),
                            )
                        )
            size_entry: Dict[str, Any] = {
                "problem_size": int(size),
                "problem_fingerprint": fp_val,
                "reference_objective": obj_sum.get("reference_objective"),
                "algorithms": {},
            }

            for alg_key, g_obj in obj_sum["groups"].items():
                g_time = time_sum["groups"].get(alg_key, {})
                g_qpu = qpu_sum["groups"].get(alg_key, {})
                alg_runs = [
                    r
                    for r in comp.results
                    if (r.algorithm or "unknown") == alg_key and r.status == "ok"
                ]

                paradigms = g_obj.get("paradigms") or []
                gate_res = None
                if "gate" in paradigms:
                    qubits = [_m_num_qubits.extract(r) for r in alg_runs]
                    gates = [_m_gate_count.extract(r) for r in alg_runs]
                    depths = [_m_circuit_depth.extract(r) for r in alg_runs]
                    shots_v = [_m_shots.extract(r) for r in alg_runs]
                    gate_res = {
                        "num_qubits_mean": _mean_or_none(
                            [float(x) for x in qubits if x is not None]
                        ),
                        "gate_count_mean": _mean_or_none(
                            [float(x) for x in gates if x is not None]
                        ),
                        "circuit_depth_mean": _mean_or_none(
                            [float(x) for x in depths if x is not None]
                        ),
                        "shots_mean": _mean_or_none(
                            [float(x) for x in shots_v if x is not None]
                        ),
                    }

                ann_res = None
                if "annealing" in paradigms:
                    reads = [_m_num_reads.extract(r) for r in alg_runs]
                    ann_res = {
                        "num_reads_mean": _mean_or_none(
                            [float(x) for x in reads if x is not None]
                        ),
                    }

                alg_point = {
                    "problem_size": int(size),
                    "problem_fingerprint": size_entry["problem_fingerprint"],
                    "convergence_guarantee": g_obj["convergence_guarantee"],
                    "paradigms": paradigms,
                    "num_trials": g_obj["num_trials"],
                    "execution_success_rate": g_obj["execution_success_rate"],
                    "feasible_rate": g_obj["feasible_rate"],
                    "metric_mean": g_obj["mean"],
                    "metric_std": g_obj["std"],
                    "metric_best": g_obj["best"],
                    "metric_worst": g_obj["worst"],
                    "metric_ci_95": g_obj["ci_95"],
                    "optimality_gap": g_obj["optimality_gap"],
                    "total_time_mean": g_time.get("mean"),
                    "total_time_std": g_time.get("std"),
                    "qpu_time_mean": g_qpu.get("mean"),
                    "gate_resources": gate_res,
                    "annealing_resources": ann_res,
                    "small_sample_warning": g_obj["small_sample_warning"],
                    "execution_conditions": g_obj["execution_conditions"],
                }
                size_entry["algorithms"][alg_key] = alg_point
                points_by_alg.setdefault(alg_key, []).append(alg_point)

            size_reports.append(size_entry)

        if len(all_constraint_modes) > 1:
            scaling_notes.append(
                "Scaling benchmark mixes constrained and unconstrained problem instances across sizes."
            )
        if len(all_env_sigs) > 1:
            scaling_notes.append(
                f"Scaling benchmark mixes execution environments {sorted(all_env_sigs)}."
            )

        return {
            "metric": spec.to_dict(),
            "problem_id": self.problem_id,
            "sense": self.sense,
            "reference_algorithm": self.reference_algorithm,
            "sizes": list(self.problem_sizes),
            "by_size": size_reports,
            "series": points_by_alg,
            "notes": scaling_notes,
            "metadata": dict(self.metadata),
        }

    def to_dict(
        self,
        *,
        metric: Union[str, MetricSpec] = "problem_objective",
    ) -> Dict[str, Any]:
        return {
            "scaling": self.scaling_summary(metric=metric),
            "comparisons": [c.to_dict() for c in self.comparisons],
        }

    def visualize_scaling(
        self,
        *,
        quality_metric: str = "problem_objective",
        show: bool = True,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Optional[Tuple[float, float]] = None,
    ) -> Any:
        """問題サイズ vs 実行時間 および 問題サイズ vs 解品質 を描画する。"""
        from .visualize import visualize_scaling

        return visualize_scaling(
            self,
            quality_metric=quality_metric,
            show=show,
            save_path=save_path,
            figsize=figsize,
        )


def _supports_seed(alg: Any) -> bool:
    from qudas.algorithm.registry import ALGORITHM_REGISTRY
    from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY, QdAlgorithm

    if isinstance(alg, QdAlgorithm):
        allowed = getattr(alg, "_ALLOWED_KEYS", None)
        if allowed is not None:
            return "seed" in allowed
        return "seed" in alg.get_parameters()
    if isinstance(alg, str) and alg in ALGORITHM_CLASS_REGISTRY:
        cls = ALGORITHM_CLASS_REGISTRY[alg]
        allowed = getattr(cls, "_ALLOWED_KEYS", None)
        return bool(allowed and "seed" in allowed)
    if isinstance(alg, str) and alg in ALGORITHM_REGISTRY:
        spec = ALGORITHM_REGISTRY[alg]
        props = (spec.parameter_schema or {}).get("properties", {})
        return "seed" in props
    return "qaoa" in str(alg).lower()


def _is_deterministic_exact(alg: Any) -> bool:
    from qudas.algorithms.base import QdAlgorithm

    alg_id = alg.algorithm_id if isinstance(alg, QdAlgorithm) else str(alg)
    return alg_id in ("classical.exact", "annealing.dimod_exact")


def run_benchmark(
    problems: Union[Any, Sequence[Any]],
    algorithms: Sequence[Any],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    reference_algorithm: Optional[str] = "classical.exact",
    problem_sizes: Optional[Sequence[int]] = None,
    exact_single_trial: bool = False,
    **common_params: Any,
) -> QdBenchmarkResult:
    """複数 Problem（または単一 Problem）・複数 Algorithm・複数 seed で統計ベンチマークを実行する。"""
    from qudas.api import solve
    from qudas.algorithms.base import QdAlgorithm
    from qudas.algorithm.runners import _problem_provenance

    prob_list = list(problems) if isinstance(problems, (list, tuple)) else [problems]
    if not prob_list:
        raise ValueError("problems must not be empty")
    if not algorithms:
        raise ValueError("algorithms must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")

    if problem_sizes is not None:
        if len(problem_sizes) != len(prob_list):
            raise ValueError("problem_sizes length must match problems length")
        sizes = [int(s) for s in problem_sizes]
    else:
        sizes = [_infer_problem_size(p) for p in prob_list]

    comparisons: List[QdComparisonResult] = []
    for prob in prob_list:
        results: List[QdExperimentResult] = []
        for alg in algorithms:
            trial_seeds = (
                [seeds[0]]
                if (exact_single_trial and _is_deterministic_exact(alg))
                else list(seeds)
            )
            for s in trial_seeds:
                run_params = dict(common_params)
                if _supports_seed(alg):
                    run_params["seed"] = int(s)
                try:
                    res = solve(prob, alg, **run_params)
                    if res.random_seed is None and _supports_seed(alg):
                        res.random_seed = int(s)
                    results.append(res)
                except Exception as exc:  # noqa: BLE001
                    from qudas.model.provenance import (
                        collect_execution_environment,
                        sanitize_parameters,
                    )

                    alg_id = (
                        alg.algorithm_id if isinstance(alg, QdAlgorithm) else str(alg)
                    )
                    results.append(
                        QdExperimentResult(
                            status="error",
                            message=str(exc),
                            algorithm=alg_id,
                            parameters=sanitize_parameters(run_params),
                            random_seed=int(s) if _supports_seed(alg) else None,
                            sense=getattr(prob, "sense", "maximize"),
                            provenance={
                                **_problem_provenance(prob),
                                "environment": collect_execution_environment(),
                                "failure_info": {
                                    "status": "error",
                                    "error_type": type(exc).__name__,
                                    "message": str(exc),
                                },
                            },
                        )
                    )
        comparisons.append(
            QdComparisonResult(
                results=results,
                problem_id=getattr(prob, "problem_id", None),
                sense=getattr(prob, "sense", "maximize"),
            )
        )

    return QdBenchmarkResult(
        comparisons=comparisons,
        problem_sizes=sizes,
        reference_algorithm=reference_algorithm,
        metadata={
            "seeds": list(seeds),
            "exact_single_trial": exact_single_trial,
        },
    )


__all__ = [
    "QdBenchmarkResult",
    "run_benchmark",
]
