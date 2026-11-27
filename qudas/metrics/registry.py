"""Metric の登録・取得レジストリ（ユーザー独自 Metric 追加に対応）。"""

from __future__ import annotations

from typing import Dict, List, Union

from .spec import MetricSpec

METRIC_REGISTRY: Dict[str, MetricSpec] = {}


def register_metric(spec: MetricSpec, *, overwrite: bool = False) -> MetricSpec:
    """MetricSpec をレジストリへ登録する。"""
    if not isinstance(spec, MetricSpec):
        raise TypeError(f"Expected MetricSpec, got {type(spec).__name__}")
    if not spec.metric_id or not isinstance(spec.metric_id, str):
        raise ValueError("MetricSpec.metric_id must be a non-empty str")
    if spec.metric_id in METRIC_REGISTRY and not overwrite:
        raise ValueError(f"Metric already registered: {spec.metric_id!r}")
    METRIC_REGISTRY[spec.metric_id] = spec
    return spec


def unregister_metric(metric_id: str) -> None:
    """指定 ID の Metric をレジストリから削除する。"""
    METRIC_REGISTRY.pop(metric_id, None)


def get_metric(metric_id: str) -> MetricSpec:
    """ID から登録済み MetricSpec を取得する。"""
    if metric_id not in METRIC_REGISTRY:
        raise KeyError(
            f"Unknown metric_id={metric_id!r}. Available: {sorted(METRIC_REGISTRY)}"
        )
    return METRIC_REGISTRY[metric_id]


def list_metrics() -> List[MetricSpec]:
    """登録済み MetricSpec 一覧を ID 順で返す。"""
    return [METRIC_REGISTRY[k] for k in sorted(METRIC_REGISTRY)]


def resolve_metric(metric: Union[str, MetricSpec]) -> MetricSpec:
    """`MetricSpec` または `metric_id` 文字列を `MetricSpec` へ解決する。"""
    if isinstance(metric, MetricSpec):
        return metric
    if isinstance(metric, str):
        return get_metric(metric)
    raise TypeError(
        f"Metric must be MetricSpec or metric_id str, got {type(metric).__name__}"
    )


__all__ = [
    "METRIC_REGISTRY",
    "register_metric",
    "unregister_metric",
    "get_metric",
    "list_metrics",
    "resolve_metric",
]
