"""共通 Result / Comparison Result 向け可視化モジュール（Matplotlib ベース）。

設計原則:
- 既存の `QdGateOutput.visualize()` / `QdAnnealingOutput.visualize()` を再利用・委譲し、
  同じ描画処理を二重実装しない。
- 元データが存在しない場合に測定分布やエネルギー分布を推定・捏造しない。
- Metric の計算ロジック（`qudas.metrics`）と可視化処理を分離する。
- 欠損値（None）や実行失敗（status="error"）を 0 として描画しない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from qudas.metrics.spec import MetricSpec
    from qudas.result.common import QdExperimentResult
    from qudas.result.compare import QdComparisonResult


def _has_gate_counts(raw_gate: Any) -> bool:
    if not isinstance(raw_gate, dict) or not raw_gate:
        return False
    return any(
        isinstance(blk, dict) and bool(blk.get("counts"))
        for blk in raw_gate.values()
    )


def _has_annealing_data(raw_ann: Any) -> bool:
    if not isinstance(raw_ann, dict) or not raw_ann:
        return False
    return any(
        isinstance(blk, dict)
        and (
            (blk.get("energies") is not None and len(blk.get("energies")) > 0)
            or blk.get("energy") is not None
        )
        for blk in raw_ann.values()
    )


def visualize_experiment_result(
    result: "QdExperimentResult",
    *,
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """単一 `QdExperimentResult` を可視化する。

    委譲の優先順位:
    1. エラー結果（status != "ok"）→ エラー状態のみを明示表示（分布は描かない）
    2. `raw["gate_output"]` に測定カウントあり → `QdGateOutput.visualize()` へ委譲
    3. `sampling_distribution` あり → `QdGateOutput` へ包んで `QdGateOutput.visualize()` へ委譲
    4. `raw["annealing_output"]` にエネルギー情報あり → `QdAnnealingOutput.visualize()` へ委譲
    5. それ以外（古典解などスカラーのみ）→ 実在するスカラー指標のみを共通サマリー描画
    """
    import matplotlib.pyplot as plt

    # 1. エラー結果: 捏造禁止、状態のみ表示
    if result.status != "ok":
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")
        title = f"{result.algorithm or 'experiment'} — status: {result.status}"
        msg = result.message or "No result data available."
        ax.set_title(title)
        ax.text(
            0.5,
            0.5,
            f"Execution failed ({result.status})\n{msg}",
            ha="center",
            va="center",
            color="crimson",
            wrap=True,
            transform=ax.transAxes,
        )
        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    raw = result.raw or {}

    # 2. 既存 QdGateOutput への委譲
    raw_gate = raw.get("gate_output")
    if _has_gate_counts(raw_gate):
        from qudas.gate.output import QdGateOutput

        gate_out = QdGateOutput(
            {k: dict(v) for k, v in raw_gate.items() if isinstance(v, dict)}
        )
        return gate_out.visualize(show=show, save_path=save_path)

    # 3. sampling_distribution を持つ場合は QdGateOutput へ委譲
    if isinstance(result.sampling_distribution, dict) and result.sampling_distribution:
        from qudas.gate.output import QdGateOutput

        gate_out = QdGateOutput(
            {
                result.algorithm or "block0": {
                    "solution": result.solution if isinstance(result.solution, dict) else {},
                    "counts": dict(result.sampling_distribution),
                    "shots": result.resources.shots,
                    "device": result.backend or "unknown",
                }
            }
        )
        return gate_out.visualize(show=show, save_path=save_path)

    # 4. 既存 QdAnnealingOutput への委譲
    raw_ann = raw.get("annealing_output")
    if _has_annealing_data(raw_ann):
        from qudas.annealing.output import QdAnnealingOutput

        ann_out = QdAnnealingOutput(
            {k: dict(v) for k, v in raw_ann.items() if isinstance(v, dict)}
        )
        return ann_out.visualize(show=show, save_path=save_path)

    # 5. 分布が存在しない共通スカラー結果（ClassicalExact 等）
    scalar_items: List[Tuple[str, float]] = []
    if result.problem_objective is not None:
        scalar_items.append((f"problem_objective ({result.sense})", float(result.problem_objective)))
    if result.minimized_energy is not None:
        scalar_items.append(("minimized_energy", float(result.minimized_energy)))
    if result.timing.total_s is not None:
        scalar_items.append(("total_time (s)", float(result.timing.total_s)))

    fig, ax = plt.subplots(figsize=(6, 4))
    title = result.algorithm or "Experiment Result"
    if result.backend:
        title += f" [{result.backend}]"
    if result.feasibility is not None:
        title += f" (feasible={result.feasibility})"

    if not scalar_items:
        ax.axis("off")
        ax.set_title(title)
        ax.text(
            0.5,
            0.5,
            "No plottable distribution or scalar metrics available.",
            ha="center",
            va="center",
            color="dimgray",
            transform=ax.transAxes,
        )
    else:
        labels = [k for k, _ in scalar_items]
        values = [v for _, v in scalar_items]
        bars = ax.bar(labels, values)
        ax.set_title(title)
        ax.set_ylabel("value")
        for bar, val in zip(bars, values):
            ax.annotate(
                f"{val:.4g}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _unique_labels(results: Sequence["QdExperimentResult"]) -> List[str]:
    base = [r.algorithm or f"alg_{i}" for i, r in enumerate(results)]
    counts: Dict[str, int] = {}
    for b in base:
        counts[b] = counts.get(b, 0) + 1
    seen: Dict[str, int] = {}
    out: List[str] = []
    for b in base:
        if counts[b] > 1:
            seen[b] = seen.get(b, 0) + 1
            out.append(f"{b} #{seen[b]}")
        else:
            out.append(b)
    return out


def visualize_comparison(
    comparison: "QdComparisonResult",
    selected_metrics: Optional[Sequence[Union[str, "MetricSpec"]]] = None,
    *,
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """`QdComparisonResult` を Metric ごとに比較描画する。

    - 欠損値（None）やエラー（status != "ok"）は 0 として描かず、注記（N/A / ERROR）で示す。
    - 数値 Metric は棒グラフ、真偽 Metric は Feasible / Infeasible ステータスバーで描画する。
    """
    import matplotlib.pyplot as plt
    from qudas.metrics import builtins as builtin_metrics
    from qudas.metrics.registry import resolve_metric

    if selected_metrics is None:
        metric_specs = list(comparison.default_metrics) or [
            builtin_metrics.problem_objective,
            builtin_metrics.total_time,
        ]
    else:
        metric_specs = [resolve_metric(m) for m in selected_metrics]

    if not metric_specs:
        raise ValueError("At least one metric is required for comparison visualization")

    n_metrics = len(metric_specs)
    fig_size = figsize or (max(5.0, 5.2 * n_metrics), 4.5)
    fig, axes = plt.subplots(1, n_metrics, figsize=fig_size)
    if n_metrics == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes)

    labels = _unique_labels(comparison.results)
    x_positions = list(range(len(labels)))

    for ax, spec in zip(axes_list, metric_specs):
        report = comparison.compare_metric(spec)
        entries = report["entries"]
        validation = report["validation"]
        eff_dir = validation["effective_direction"]

        dir_hint = ""
        if eff_dir == "maximize":
            dir_hint = " (↑ higher is better)"
        elif eff_dir == "minimize":
            dir_hint = " (↓ lower is better)"

        title = f"{spec.display_name}{dir_hint}"
        if validation["warnings"]:
            title += "\n[warning: paradigm-specific]"
        elif not validation["valid"]:
            title += "\n[warning: incompatible comparison]"

        if not entries:
            ax.axis("off")
            ax.set_title(title)
            ax.text(
                0.5,
                0.5,
                "No experiment results to compare.",
                ha="center",
                va="center",
                color="dimgray",
                transform=ax.transAxes,
            )
            continue

        if spec.value_type == "bool":
            _plot_bool_metric(ax, x_positions, labels, entries, title)
        else:
            _plot_numeric_metric(ax, x_positions, labels, entries, spec, title)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _plot_numeric_metric(
    ax: Any,
    x_positions: List[int],
    labels: List[str],
    entries: List[Dict[str, Any]],
    spec: "MetricSpec",
    title: str,
) -> None:
    valid_x: List[int] = []
    valid_y: List[float] = []
    annotations: List[Tuple[int, str, str]] = []

    for x, entry in zip(x_positions, entries):
        val = entry["value"]
        status = entry["status"]
        applicable = entry["applicable"]
        if status != "ok":
            annotations.append((x, "ERROR", "crimson"))
        elif not applicable:
            annotations.append((x, "N/A\n(paradigm)", "dimgray"))
        elif val is None:
            annotations.append((x, "N/A", "dimgray"))
        else:
            valid_x.append(x)
            valid_y.append(float(val))

    if valid_x:
        bars = ax.bar(valid_x, valid_y)
        for bar, val in zip(bars, valid_y):
            y_pos = val if val >= 0 else 0.0
            ax.annotate(
                f"{val:.4g}",
                xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        ax.set_ylim(0, 1)

    # 欠損・エラーは 0 バーを描かず中央寄りのラベルで明示する
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax != ymin else 1.0
    label_y = ymin + 0.12 * span
    for x, text, color in annotations:
        ax.text(
            x,
            label_y,
            text,
            ha="center",
            va="bottom",
            color=color,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ylabel = f"{spec.display_name} ({spec.unit})" if spec.unit else spec.display_name
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)


def _plot_bool_metric(
    ax: Any,
    x_positions: List[int],
    labels: List[str],
    entries: List[Dict[str, Any]],
    title: str,
) -> None:
    for x, entry in zip(x_positions, entries):
        val = entry["value"]
        status = entry["status"]
        if status != "ok":
            ax.text(
                x,
                0.5,
                "ERROR",
                ha="center",
                va="center",
                color="crimson",
                fontsize=9,
                fontweight="bold",
            )
        elif val is None:
            ax.text(
                x,
                0.5,
                "N/A",
                ha="center",
                va="center",
                color="dimgray",
                fontsize=9,
                fontweight="bold",
            )
        else:
            height = 1.0 if bool(val) else 0.15
            color = "seagreen" if bool(val) else "darkorange"
            ax.bar([x], [height], color=color, width=0.5)
            ax.text(
                x,
                height + 0.05,
                "True" if bool(val) else "False",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_ylim(0, 1.25)
    ax.set_yticks([0.15, 1.0])
    ax.set_yticklabels(["False", "True"])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title(title, fontsize=10)


__all__ = [
    "visualize_experiment_result",
    "visualize_comparison",
]
