"""複数 Result の型付き比較（QdComparisonResult）と互換関数 compare_results。

比較ロジックは `QdComparisonResult` へ一本化し、既存の `compare_results()` は
同一の内部処理を再利用して後方互換辞書を返す。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.metrics.builtins import (
    compute_optimality_gap,
    feasibility as _m_feasibility,
    problem_objective as _m_problem_objective,
    total_time as _m_total_time,
)
from qudas.metrics.registry import resolve_metric
from qudas.metrics.spec import (
    MetricSpec,
    infer_paradigm,
    validate_metric_comparison,
)

from .common import QdExperimentResult

_T_CRIT_95_TABLE: Dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    try:
        from scipy.stats import t as _scipy_t  # type: ignore

        return float(_scipy_t.ppf(0.975, df))
    except Exception:  # noqa: BLE001
        pass
    if df in _T_CRIT_95_TABLE:
        return _T_CRIT_95_TABLE[df]
    return 1.959963984540054 + (2.372 / df)


def infer_convergence_guarantee(result: QdExperimentResult) -> str:
    """Algorithm ID と方式から収束保証区分を明示的に分類する。

    QAOA / VQE / FMQA 等の発見的確率アルゴリズムを Classical Exact と同列に扱わない。
    """
    alg = (result.algorithm or "").lower()
    backend = (result.backend or "").lower()
    paradigm = infer_paradigm(result)
    if "classical.exact" in alg or ("exact" in alg and paradigm == "classical"):
        return "exact_deterministic"
    if "dimod_exact" in alg:
        return "exact_qubo_solver"
    if "fmqa" in alg:
        return "stochastic_surrogate_heuristic"
    if "qae" in alg:
        return (
            "exact_statevector"
            if "exact" in backend
            else "probabilistic_confidence_interval"
        )
    if "quantum_kernel" in alg:
        return (
            "exact_kernel_evaluation"
            if "exact" in backend
            else "statistical_shot_estimation"
        )
    if "qaoa" in alg or "vqe" in alg or (paradigm == "gate" and "exact" not in alg):
        return "stochastic_variational_heuristic"
    if paradigm == "annealing" and "exact" not in alg:
        return "stochastic_annealing_heuristic"
    if paradigm == "classical" and alg:
        return "classical_heuristic"
    return "unknown"


def _extract_problem_id(results: Sequence[QdExperimentResult]) -> Optional[str]:
    for r in results:
        if isinstance(r.provenance, dict) and r.provenance.get("problem_id"):
            return str(r.provenance["problem_id"])
    return None


def _extract_sense(results: Sequence[QdExperimentResult]) -> str:
    ok = [r for r in results if r.status == "ok"]
    pool = ok or list(results)
    senses = {r.sense for r in pool if r.sense}
    if len(senses) == 1:
        return next(iter(senses))
    if len(senses) > 1:
        return "mixed"
    return "maximize"


@dataclass
class QdComparisonResult:
    """複数アルゴリズムの実験結果を統一管理・比較・可視化する型付き結果クラス。

    通常は ``qudas.api.compare_experiments`` 経由で得る。
    代表操作は ``best`` / ``summary_table``。

    Attributes
    ----------
    results : list of QdExperimentResult
        比較対象の実験結果。
    default_metrics : list of MetricSpec
        ``summary_table`` / ``visualize`` で metrics 省略時に使う指標。
    problem_id : str or None
        問題 ID（推定または明示）。
    sense : str or None
        目的の向き（``maximize`` / ``minimize`` など）。
    metadata : dict
        付加メタデータ。

    Examples
    --------
    >>> from qudas import metrics
    >>> from qudas.algorithms import ClassicalExact
    >>> from qudas.api import compare_experiments
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> comparison = compare_experiments(problem, algorithms=[ClassicalExact()])
    >>> comparison.best("problem_objective").algorithm
    'classical.exact'
    >>> [
    ...     (row["algorithm"], row["problem_objective"])
    ...     for row in comparison.summary_table([metrics.problem_objective])
    ... ]
    [('classical.exact', 2.0)]
    """

    results: List[QdExperimentResult] = field(default_factory=list)
    default_metrics: List[MetricSpec] = field(
        default_factory=lambda: [_m_problem_objective, _m_total_time, _m_feasibility]
    )
    problem_id: Optional[str] = None
    sense: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.results = list(self.results)
        self.default_metrics = [resolve_metric(m) for m in self.default_metrics]
        if self.problem_id is None:
            self.problem_id = _extract_problem_id(self.results)
        if self.sense is None:
            self.sense = _extract_sense(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def metric_values(self, metric: Union[str, MetricSpec]) -> List[Dict[str, Any]]:
        """指定 Metric に対する各 Result の値・状態・適用可否一覧を返す。"""
        spec = resolve_metric(metric)
        validation = validate_metric_comparison(self.results, spec)
        entries: List[Dict[str, Any]] = []
        for idx, (res, paradigm, applicable) in enumerate(
            zip(self.results, validation["paradigms"], validation["applicable_mask"])
        ):
            val = spec.extract(res)
            entries.append(
                {
                    "index": idx,
                    "algorithm": res.algorithm,
                    "backend": res.backend,
                    "status": res.status,
                    "message": res.message,
                    "paradigm": paradigm,
                    "applicable": applicable,
                    "value": val,
                    "missing": val is None,
                    "sense": res.sense,
                }
            )
        return entries

    def compare_metric(self, metric: Union[str, MetricSpec]) -> Dict[str, Any]:
        """指定 Metric で Result 群を検証・比較し、順位付きレポートを返す。

        - 欠損値（None）やエラー結果（status != "ok"）は 0 に変換せず順位末尾に分離する。
        - 最大化問題と最小化問題で評価方向を自動切替する。

        Returns
        -------
        dict
            主に読むキー:

            - ``metric`` / ``validation``
            - ``entries`` … 全 Result の値一覧
            - ``ranked`` … 有効エントリ＋欠損/エラー（末尾）
            - ``best`` … 最良エントリ（比較不能時は ``None``）
            - ``valid_count`` / ``missing_or_error_count``
        """
        spec = resolve_metric(metric)
        validation = validate_metric_comparison(self.results, spec)
        entries = self.metric_values(spec)

        def _is_valid_entry(e: Dict[str, Any]) -> bool:
            if e["status"] != "ok" or not e["applicable"] or e["value"] is None:
                return False
            v = e["value"]
            if isinstance(v, float) and not math.isfinite(v):
                return False
            return True

        valid_entries = [e for e in entries if _is_valid_entry(e)]
        missing_or_error = [e for e in entries if not _is_valid_entry(e)]

        eff_dir = validation["effective_direction"]

        def _num_val(e: Dict[str, Any]) -> Any:
            v = e["value"]
            return int(v) if isinstance(v, bool) else v

        if validation["comparable"] and eff_dir == "maximize":
            ranked_valid = sorted(valid_entries, key=_num_val, reverse=True)
        elif validation["comparable"] and eff_dir == "minimize":
            ranked_valid = sorted(valid_entries, key=_num_val, reverse=False)
        else:
            ranked_valid = list(valid_entries)

        best_entry = (
            ranked_valid[0] if (ranked_valid and validation["comparable"]) else None
        )
        return {
            "metric": spec.to_dict(),
            "validation": validation,
            "entries": entries,
            "ranked": ranked_valid + missing_or_error,
            "valid_count": len(ranked_valid),
            "missing_or_error_count": len(missing_or_error),
            "best": best_entry,
        }

    def best(
        self, metric: Union[str, MetricSpec] = "problem_objective"
    ) -> Optional[QdExperimentResult]:
        """指定 Metric における最良 ``QdExperimentResult`` を返す。

        Returns
        -------
        QdExperimentResult or None
            最良結果。比較不能・全失敗時は ``None``。

        Examples
        --------
        >>> from qudas.algorithms import ClassicalExact
        >>> from qudas.api import compare_experiments
        >>> from qudas.problem import MaxCutProblem
        >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        >>> comparison = compare_experiments(problem, algorithms=[ClassicalExact()])
        >>> comparison.best("problem_objective").problem_objective
        2.0
        """
        report = self.compare_metric(metric)
        best_entry = report.get("best")
        if best_entry is None:
            return None
        return self.results[best_entry["index"]]

    def summary_table(
        self,
        metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
    ) -> List[Dict[str, Any]]:
        """各 Result の主要情報と指定 Metric 群をまとめた行リストを返す。

        metrics を省略した場合は default_metrics
        (problem_objective / total_time / feasibility など) を使う。

        Returns
        -------
        list of dict
            各行は少なくとも ``algorithm`` / ``backend`` / ``status`` / ``sense`` と、
            指定 Metric の ``metric_id`` 列を含む。

        Examples
        --------
        >>> from qudas import metrics
        >>> from qudas.algorithms import ClassicalExact
        >>> from qudas.api import compare_experiments
        >>> from qudas.problem import MaxCutProblem
        >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
        >>> comparison = compare_experiments(problem, algorithms=[ClassicalExact()])
        >>> row = comparison.summary_table([metrics.problem_objective])[0]
        >>> row["algorithm"], row["problem_objective"]
        ('classical.exact', 2.0)
        """
        specs = (
            [resolve_metric(m) for m in metrics]
            if metrics is not None
            else list(self.default_metrics)
        )
        rows: List[Dict[str, Any]] = []
        for r in self.results:
            row: Dict[str, Any] = {
                "algorithm": r.algorithm,
                "backend": r.backend,
                "paradigm": infer_paradigm(r),
                "status": r.status,
                "sense": r.sense,
            }
            for spec in specs:
                row[spec.metric_id] = spec.extract(r)
            rows.append(row)
        return rows

    def to_legacy_comparison_dict(
        self, *, key: str = "problem_objective"
    ) -> Dict[str, Any]:
        """v0.3.0 の `compare_results()` と完全互換な辞書構造を返す。"""
        rows: List[Dict[str, Any]] = []
        for r in self.results:
            rows.append(
                {
                    "algorithm": r.algorithm,
                    "backend": r.backend,
                    "status": r.status,
                    "objective_value": r.objective_value,
                    "problem_objective": r.problem_objective,
                    "minimized_energy": r.minimized_energy,
                    "feasibility": r.feasibility,
                    "sense": r.sense,
                    "timing_total_s": r.timing.total_s,
                    "resources": r.resources.to_dict(),
                    "parameters": r.parameters,
                    "random_seed": r.random_seed,
                }
            )

        sense = self.results[0].sense if self.results else "maximize"
        # key が登録済み Metric の場合は方向を Metric 仕様に従わせる
        direction = "maximize" if sense == "maximize" else "minimize"
        try:
            spec = resolve_metric(key)
            eff = spec.effective_direction(sense)
            if eff in ("maximize", "minimize"):
                direction = eff
        except KeyError:
            pass

        def _is_finite_row(row: Dict[str, Any]) -> bool:
            if row.get("status") != "ok":
                return False
            v = row.get(key)
            if v is None:
                return False
            if isinstance(v, float) and not math.isfinite(v):
                return False
            return True

        valid_rows = [row for row in rows if _is_finite_row(row)]
        other_rows = [row for row in rows if not _is_finite_row(row)]

        def _val(row: Dict[str, Any]) -> Any:
            v = row.get(key)
            return int(v) if isinstance(v, bool) else v

        ranked_valid = sorted(valid_rows, key=_val, reverse=(direction == "maximize"))
        ranked = ranked_valid + other_rows

        return {
            "count": len(rows),
            "sort_key": key,
            "sense": sense,
            "rows": ranked,
            "best": ranked[0] if ranked else None,
        }

    def to_dict(
        self,
        *,
        metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
    ) -> Dict[str, Any]:
        specs = (
            [resolve_metric(m) for m in metrics]
            if metrics is not None
            else list(self.default_metrics)
        )
        return {
            "problem_id": self.problem_id,
            "sense": self.sense,
            "count": len(self.results),
            "results": [r.to_dict() for r in self.results],
            "metrics": {spec.metric_id: self.compare_metric(spec) for spec in specs},
            "summary": self.summary_table(specs),
        }

    def visualize(
        self,
        metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
        *,
        show: bool = True,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Optional[Tuple[float, float]] = None,
    ) -> Any:
        """比較結果を Metric ごとに可視化する。

        Returns
        -------
        matplotlib.figure.Figure or list or None
            作成した Figure。``save_path`` 指定時は PNG も書き出す。
            欠損・エラーは 0 埋めせず注記表示する。

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from qudas import metrics
        >>> from qudas.algorithms import ClassicalExact
        >>> from qudas.api import compare_experiments
        >>> from qudas.problem import MaxCutProblem
        >>> comparison = compare_experiments(
        ...     MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)]),
        ...     algorithms=[ClassicalExact()],
        ... )
        >>> [
        ...     (row["algorithm"], row["problem_objective"])
        ...     for row in comparison.summary_table([metrics.problem_objective])
        ... ]
        [('classical.exact', 2.0)]
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = Path(tmp) / "result_compare_objective.png"
        ...     _ = comparison.visualize(
        ...         metrics=[metrics.problem_objective],
        ...         show=False,
        ...         save_path=path,
        ...     )
        ...     path.name, path.stat().st_size > 0
        ('result_compare_objective.png', True)
        """
        from .visualize import visualize_comparison

        return visualize_comparison(
            self,
            selected_metrics=metrics,
            show=show,
            save_path=save_path,
            figsize=figsize,
        )

    def summarize_by_algorithm(
        self,
        metric: Union[str, MetricSpec] = "problem_objective",
        *,
        reference_result: Optional[QdExperimentResult] = None,
        reference_objective: Optional[float] = None,
        reference_algorithm: Optional[str] = None,
        small_sample_threshold: int = 5,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """同一 Problem 上の複数試行結果を Algorithm ごとに統計集約する。

        制約:
        - ``strict=True`` のとき、``problem_fingerprint`` / ``problem_id`` / ``sense`` が
          不一致の結果同士を無条件に比較しない（``ValueError`` を送出）。
        - 実行失敗や欠損値（``None``）を ``0`` に変換せず、成功率と分離して集計する。
        - QAOA 等の発見的手法と Classical Exact の収束保証区分を明示分離する。
        - サンプル数が ``small_sample_threshold`` 未満の場合に警告フラグを付与する。
        """
        spec = resolve_metric(metric)
        validation = validate_metric_comparison(self.results, spec)
        if strict and not validation["valid"]:
            raise ValueError("; ".join(validation["errors"]))

        eff_dir = validation["effective_direction"]
        sense = validation["sense"]

        # 参照最適解の解決（同一 fingerprint を検証）
        resolved_ref_res = reference_result
        if resolved_ref_res is None and reference_algorithm is not None:
            for r in self.results:
                if (
                    r.algorithm == reference_algorithm
                    and r.status == "ok"
                    and r.problem_objective is not None
                ):
                    resolved_ref_res = r
                    break

        resolved_ref_obj = reference_objective
        if resolved_ref_res is not None:
            if (
                resolved_ref_res.status != "ok"
                or resolved_ref_res.problem_objective is None
            ):
                raise ValueError(
                    "reference_result must have status=='ok' and problem_objective"
                )
            ref_fp = (resolved_ref_res.provenance or {}).get("problem_fingerprint")
            for r in self.results:
                r_fp = (r.provenance or {}).get("problem_fingerprint")
                if ref_fp is not None and r_fp is not None and ref_fp != r_fp:
                    raise ValueError(
                        f"reference_result problem_fingerprint {ref_fp!r} does not match "
                        f"result problem_fingerprint {r_fp!r}"
                    )
            if resolved_ref_obj is None:
                resolved_ref_obj = float(resolved_ref_res.problem_objective)

        # Algorithm ごとにグループ化（順序保持）
        grouped: Dict[str, List[QdExperimentResult]] = {}
        for r in self.results:
            key = r.algorithm or "unknown"
            grouped.setdefault(key, []).append(r)

        groups_out: Dict[str, Dict[str, Any]] = {}
        guarantees_seen = set()
        any_small_sample = False
        duplicate_seed_algs: List[str] = []

        for alg_key, runs in grouped.items():
            num_trials = len(runs)
            ok_runs = [r for r in runs if r.status == "ok"]
            num_ok = len(ok_runs)
            num_failed = num_trials - num_ok
            exec_success_rate = float(num_ok / num_trials) if num_trials > 0 else 0.0

            feas_evaluated = [
                r.feasibility for r in ok_runs if r.feasibility is not None
            ]
            feas_true_cnt = sum(1 for v in feas_evaluated if v is True)
            feasible_rate = (
                float(feas_true_cnt / num_trials)
                if (num_trials > 0 and feas_evaluated)
                else None
            )
            feasible_rate_among_ok = (
                float(feas_true_cnt / len(feas_evaluated)) if feas_evaluated else None
            )

            vals: List[float] = []
            for r in ok_runs:
                p = infer_paradigm(r)
                if not spec.is_applicable_to_paradigm(p):
                    continue
                v = spec.extract(r)
                if v is None:
                    continue
                fval = float(int(v)) if isinstance(v, bool) else float(v)
                if not math.isfinite(fval):
                    continue
                vals.append(fval)

            valid_count = len(vals)
            missing_or_error_count = num_trials - valid_count
            small_sample = valid_count < small_sample_threshold
            if small_sample:
                any_small_sample = True

            if valid_count >= 1:
                mean_val = float(statistics.mean(vals))
                median_val = float(statistics.median(vals))
                min_val = float(min(vals))
                max_val = float(max(vals))
                if eff_dir == "maximize":
                    best_val: Optional[float] = max_val
                    worst_val: Optional[float] = min_val
                elif eff_dir == "minimize":
                    best_val = min_val
                    worst_val = max_val
                else:
                    best_val = None
                    worst_val = None

                if valid_count >= 2:
                    std_val: Optional[float] = float(statistics.stdev(vals))
                    se = std_val / math.sqrt(valid_count)
                    t_crit = _t_critical_95(valid_count - 1)
                    ci_95: Optional[List[float]] = [
                        float(mean_val - t_crit * se),
                        float(mean_val + t_crit * se),
                    ]
                    ci_method: Optional[str] = "student_t_95"
                else:
                    std_val = None
                    ci_95 = None
                    ci_method = None
            else:
                mean_val = median_val = min_val = max_val = best_val = worst_val = None
                std_val = ci_95 = ci_method = None

            # Optimality gap (problem_objective と参照最適値がある場合のみ)
            gap_stats: Optional[Dict[str, Any]] = None
            if spec.metric_id == "problem_objective" and resolved_ref_obj is not None:
                abs_gaps: List[float] = []
                rel_gaps: List[float] = []
                for r in ok_runs:
                    g = compute_optimality_gap(
                        r,
                        resolved_ref_obj,
                        sense=sense if sense != "mixed" else r.sense,
                        reference_result=resolved_ref_res,
                    )
                    if g["absolute_gap"] is not None:
                        abs_gaps.append(float(g["absolute_gap"]))
                    if g["relative_gap"] is not None:
                        rel_gaps.append(float(g["relative_gap"]))
                if abs_gaps:
                    gap_stats = {
                        "reference_objective": float(resolved_ref_obj),
                        "mean": float(statistics.mean(abs_gaps)),
                        "std": (
                            float(statistics.stdev(abs_gaps))
                            if len(abs_gaps) >= 2
                            else None
                        ),
                        "best": float(min(abs_gaps)),
                        "worst": float(max(abs_gaps)),
                        "relative_mean": (
                            float(statistics.mean(rel_gaps)) if rel_gaps else None
                        ),
                    }

            guarantee = infer_convergence_guarantee(runs[0])
            guarantees_seen.add(guarantee)

            backends = sorted({str(r.backend) for r in runs if r.backend})
            paradigms = sorted({infer_paradigm(r) for r in runs})
            seeds = [r.random_seed for r in runs if r.random_seed is not None]
            shots_list = sorted(
                {int(r.resources.shots) for r in runs if r.resources.shots is not None}
            )
            reads_list = sorted(
                {
                    int(r.resources.num_reads)
                    for r in runs
                    if r.resources.num_reads is not None
                }
            )
            envs = []
            env_sigs = set()
            for r in runs:
                env = (r.provenance or {}).get("environment")
                if isinstance(env, dict):
                    env_sigs.add(
                        (
                            str(env.get("python_version") or ""),
                            str(env.get("qudas_version") or ""),
                            str(env.get("platform") or ""),
                        )
                    )
                    if env not in envs:
                        envs.append(env)
            if guarantee.startswith("stochastic_") and len(seeds) > len(set(seeds)):
                duplicate_seed_algs.append(alg_key)

            groups_out[alg_key] = {
                "algorithm": alg_key,
                "backends": backends,
                "paradigms": paradigms,
                "convergence_guarantee": guarantee,
                "num_trials": num_trials,
                "num_ok": num_ok,
                "num_failed": num_failed,
                "execution_success_rate": exec_success_rate,
                "feasible_count": feas_true_cnt,
                "feasible_rate": feasible_rate,
                "feasible_rate_among_ok": feasible_rate_among_ok,
                "valid_count": valid_count,
                "missing_or_error_count": missing_or_error_count,
                "values": vals,
                "mean": mean_val,
                "std": std_val,
                "median": median_val,
                "min": min_val,
                "max": max_val,
                "best": best_val,
                "worst": worst_val,
                "ci_95": ci_95,
                "ci_method": ci_method,
                "small_sample_warning": small_sample,
                "small_sample_note": (
                    f"Small sample size (valid_count={valid_count} < {small_sample_threshold}): "
                    "do not claim general performance superiority."
                    if small_sample
                    else None
                ),
                "optimality_gap": gap_stats,
                "execution_conditions": {
                    "seeds": seeds,
                    "unique_seed_count": len(set(seeds)),
                    "environment_consistent": len(env_sigs) <= 1,
                    "shots": shots_list,
                    "num_reads": reads_list,
                    "environments": envs,
                    "sample_parameters": dict(runs[0].parameters or {}),
                },
            }

        notes: List[str] = list(validation["warnings"])
        if len(guarantees_seen - {"unknown"}) > 1:
            notes.append(
                "Compared algorithms have different convergence guarantees "
                f"({sorted(guarantees_seen)}); exact solvers and stochastic heuristics "
                "must not be treated as having identical convergence guarantees."
            )
        if any_small_sample:
            notes.append(
                f"At least one algorithm has fewer than {small_sample_threshold} valid trials; "
                "interpret statistical estimates cautiously without claiming general superiority."
            )
        if duplicate_seed_algs:
            notes.append(
                f"Stochastic algorithm(s) {sorted(duplicate_seed_algs)} have duplicate random_seed values "
                "across trials; verify trial independence."
            )

        return {
            "metric": spec.to_dict(),
            "problem_id": self.problem_id,
            "sense": sense,
            "effective_direction": eff_dir,
            "validation": validation,
            "reference_objective": resolved_ref_obj,
            "groups": groups_out,
            "notes": notes,
        }

    def statistical_summary(
        self,
        metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
        *,
        reference_result: Optional[QdExperimentResult] = None,
        reference_objective: Optional[float] = None,
        reference_algorithm: Optional[str] = "classical.exact",
        small_sample_threshold: int = 5,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """複数 Metric にわたる統計ベンチマーク要約を返す。"""
        specs = (
            [resolve_metric(m) for m in metrics]
            if metrics is not None
            else [_m_problem_objective, _m_total_time]
        )
        per_metric: Dict[str, Any] = {}
        for spec in specs:
            per_metric[spec.metric_id] = self.summarize_by_algorithm(
                spec,
                reference_result=reference_result,
                reference_objective=reference_objective,
                reference_algorithm=reference_algorithm,
                small_sample_threshold=small_sample_threshold,
                strict=strict,
            )
        return {
            "problem_id": self.problem_id,
            "sense": self.sense,
            "total_results": len(self.results),
            "metrics": per_metric,
        }

    def visualize_distribution(
        self,
        metric: Union[str, MetricSpec] = "problem_objective",
        *,
        reference_objective: Optional[float] = None,
        reference_algorithm: Optional[str] = "classical.exact",
        show: bool = True,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Optional[Tuple[float, float]] = None,
    ) -> Any:
        """複数試行の分布・平均・標準偏差・エラーバーを可視化する。"""
        from .visualize import visualize_benchmark_distribution

        return visualize_benchmark_distribution(
            self,
            metric=metric,
            reference_objective=reference_objective,
            reference_algorithm=reference_algorithm,
            show=show,
            save_path=save_path,
            figsize=figsize,
        )

    def visualize_benchmark(
        self,
        *,
        reference_objective: Optional[float] = None,
        reference_algorithm: Optional[str] = "classical.exact",
        show: bool = True,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Optional[Tuple[float, float]] = None,
    ) -> Any:
        """目的関数比較と実行時間比較を並べて描画する。"""
        from .visualize import visualize_algorithm_comparison

        return visualize_algorithm_comparison(
            self,
            reference_objective=reference_objective,
            reference_algorithm=reference_algorithm,
            show=show,
            save_path=save_path,
            figsize=figsize,
        )


def compare_results(
    results: Sequence[QdExperimentResult],
    *,
    key: str = "problem_objective",
) -> Dict[str, Any]:
    """同一問題上の Result を比較用テーブル辞書にまとめる（後方互換 API）。

    内部処理は `QdComparisonResult` に一本化している。
    """
    comparison = QdComparisonResult(results=list(results))
    return comparison.to_legacy_comparison_dict(key=key)


__all__ = [
    "QdComparisonResult",
    "compare_results",
    "infer_convergence_guarantee",
]
