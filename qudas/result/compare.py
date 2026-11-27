"""複数 Result の型付き比較（QdComparisonResult）と互換関数 compare_results。

比較ロジックは `QdComparisonResult` へ一本化し、既存の `compare_results()` は
同一の内部処理を再利用して後方互換辞書を返す。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.metrics.builtins import (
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
    """複数アルゴリズムの実験結果を統一管理・比較・可視化する型付き結果クラス。"""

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

    def metric_values(
        self, metric: Union[str, MetricSpec]
    ) -> List[Dict[str, Any]]:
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

    def compare_metric(
        self, metric: Union[str, MetricSpec]
    ) -> Dict[str, Any]:
        """指定 Metric で Result 群を検証・比較し、順位付きレポートを返す。

        - 欠損値（None）やエラー結果（status != "ok"）は 0 に変換せず順位末尾に分離する。
        - 最大化問題と最小化問題で評価方向を自動切替する。
        """
        spec = resolve_metric(metric)
        validation = validate_metric_comparison(self.results, spec)
        entries = self.metric_values(spec)

        valid_entries = [
            e
            for e in entries
            if e["status"] == "ok" and e["applicable"] and e["value"] is not None
        ]
        missing_or_error = [
            e
            for e in entries
            if not (e["status"] == "ok" and e["applicable"] and e["value"] is not None)
        ]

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

        best_entry = ranked_valid[0] if (ranked_valid and validation["comparable"]) else None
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
        """指定 Metric における最良 `QdExperimentResult` を返す（比較不能・全失敗時は None）。"""
        report = self.compare_metric(metric)
        best_entry = report.get("best")
        if best_entry is None:
            return None
        return self.results[best_entry["index"]]

    def summary_table(
        self,
        metrics: Optional[Sequence[Union[str, MetricSpec]]] = None,
    ) -> List[Dict[str, Any]]:
        """各 Result の主要情報と指定 Metric 群をまとめた行リストを返す。"""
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

        valid_rows = [row for row in rows if row.get(key) is not None and row.get("status") == "ok"]
        other_rows = [row for row in rows if not (row.get(key) is not None and row.get("status") == "ok")]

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
        """比較結果を Metric ごとに可視化する（Matplotlib Figure を返却）。"""
        from .visualize import visualize_comparison

        return visualize_comparison(
            self,
            selected_metrics=metrics,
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
]
