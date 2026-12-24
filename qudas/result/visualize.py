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
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    TYPE_CHECKING,
)  # noqa: F401 — Tuple used by oracle plots

if TYPE_CHECKING:
    from qudas.metrics.spec import MetricSpec
    from qudas.result.benchmark import QdBenchmarkResult
    from qudas.result.common import QdExperimentResult
    from qudas.result.compare import QdComparisonResult


def _has_gate_counts(raw_gate: Any) -> bool:
    if not isinstance(raw_gate, dict) or not raw_gate:
        return False
    return any(
        isinstance(blk, dict) and bool(blk.get("counts")) for blk in raw_gate.values()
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
    """単一 ``QdExperimentResult`` を可視化する。

    委譲の優先順位:
    1. エラー結果（status != "ok"）→ エラー状態のみを明示表示（分布は描かない）
    2. ``raw["gate_output"]`` に測定カウントあり → ``QdGateOutput.visualize()`` へ委譲
    3. ``sampling_distribution`` あり → ``QdGateOutput`` へ包んで可視化へ委譲
    4. ``raw["annealing_output"]`` にエネルギー情報あり → ``QdAnnealingOutput.visualize()`` へ委譲
    5. それ以外（古典解などスカラーのみ）→ 実在するスカラー指標のみを共通サマリー描画

    Returns
    -------
    matplotlib.figure.Figure or list or None
        作成した Figure。``save_path`` 指定時は PNG も書き出す。
        ``QdExperimentResult.visualize`` からも呼ばれる。

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from qudas.api import solve
    >>> from qudas.problem import MaxCutProblem
    >>> from qudas.result.visualize import visualize_experiment_result
    >>> result = solve(MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)]), "classical.exact")
    >>> result.problem_objective
    2.0
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "result_single.png"
    ...     _ = visualize_experiment_result(result, show=False, save_path=path)
    ...     path.name, path.stat().st_size > 0
    ('result_single.png', True)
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

    # 1.5. FMQA / VQE / QAOA(exact) 等の収束履歴可視化
    # QAOA shots モードで gate_output カウントが存在する場合は、既存の QdGateOutput.visualize() 委譲を優先する
    conv_history = raw.get("convergence_history")
    if (
        isinstance(conv_history, list)
        and conv_history
        and isinstance(conv_history[0], dict)
        and "energy" in conv_history[0]
        and not (
            (result.algorithm or "") == "qaoa.qiskit"
            and _has_gate_counts(raw.get("gate_output"))
        )
    ):
        iters = [int(item.get("iteration", i)) for i, item in enumerate(conv_history)]
        energies = [float(item["energy"]) for item in conv_history]
        is_fmqa = (
            result.algorithm or ""
        ) == "fmqa.hybrid" or "candidate_objective" in conv_history[0]
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        if is_fmqa:
            ax.plot(
                iters,
                energies,
                marker="o",
                markersize=4,
                linewidth=1.6,
                label="Best observed objective",
            )
            if all("candidate_objective" in item for item in conv_history):
                cands = [float(item["candidate_objective"]) for item in conv_history]
                ax.plot(
                    iters,
                    cands,
                    marker="x",
                    markersize=4,
                    linestyle="--",
                    alpha=0.75,
                    label="Sampled candidate objective",
                )
            if all("surrogate_prediction" in item for item in conv_history):
                surrs = [float(item["surrogate_prediction"]) for item in conv_history]
                ax.plot(
                    iters,
                    surrs,
                    linestyle=":",
                    linewidth=1.2,
                    alpha=0.85,
                    label="FM surrogate prediction",
                )
            ax.set_xlabel("FMQA Iteration")
            ax.set_ylabel("Objective Value")
            ax.set_title(f"FMQA Hybrid Convergence [{result.backend or 'unknown'}]")
        else:
            ax.plot(
                iters,
                energies,
                marker="o",
                markersize=3,
                linewidth=1.5,
                label="Variational energy",
            )
            exact_e = raw.get("exact_ground_energy")
            if exact_e is not None:
                ax.axhline(
                    float(exact_e),
                    color="darkgreen",
                    linestyle="--",
                    linewidth=1.3,
                    label=f"Exact ground energy ({float(exact_e):.4f})",
                )
            ax.set_xlabel("Evaluation")
            ax.set_ylabel("Energy")
            ax.set_title(
                f"{result.algorithm or 'VQE'} Convergence [{result.backend or 'unknown'}]"
            )
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    # 1.6. IQAE の信頼区間収縮可視化
    iter_history = raw.get("iteration_history")
    if (
        isinstance(iter_history, list)
        and iter_history
        and isinstance(iter_history[0], dict)
        and "probability_interval" in iter_history[0]
    ):
        xs = [int(item.get("iteration", i)) for i, item in enumerate(iter_history)]
        lows = [float(item["probability_interval"][0]) for item in iter_history]
        highs = [float(item["probability_interval"][1]) for item in iter_history]
        mids = [0.5 * (lo + hi) for lo, hi in zip(lows, highs)]
        stat_audit = (
            raw.get("statistical_audit")
            if isinstance(raw.get("statistical_audit"), dict)
            else {}
        )
        cov_guaranteed = stat_audit.get("overall_coverage_guaranteed")
        nom_conf = stat_audit.get("nominal_confidence")
        conf_pct = (
            f"{100.0 * float(nom_conf):.0f}%" if nom_conf is not None else "nominal"
        )
        if cov_guaranteed is False:
            ci_label = f"Unadjusted sequential CI ({conf_pct}, NOT strictly guaranteed)"
        elif cov_guaranteed is True:
            ci_label = f"Simultaneous confidence sequence (>={conf_pct})"
        else:
            ci_label = "Confidence interval"
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.fill_between(xs, lows, highs, alpha=0.28, label=ci_label)
        ax.plot(xs, mids, marker="o", linewidth=1.5, label="Estimate midpoint")
        if (
            isinstance(result.solution, dict)
            and result.solution.get("exact_probability") is not None
        ):
            exact_p = float(result.solution["exact_probability"])
            ax.axhline(
                exact_p,
                color="darkgreen",
                linestyle="--",
                linewidth=1.3,
                label=f"Exact probability ({exact_p:.4f})",
            )
        ax.set_xlabel("IQAE Iteration")
        ax.set_ylabel("Probability a")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{result.algorithm or 'IQAE'} Confidence Interval Convergence")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    # 1.7. Quantum Kernel 行列のヒートマップ可視化（Train / Test 対応）
    if isinstance(result.solution, dict) and isinstance(
        result.solution.get("kernel_matrix"), list
    ):
        import numpy as np

        K = np.asarray(result.solution["kernel_matrix"], dtype=float)
        K_test_raw = result.solution.get("test_kernel_matrix")
        has_test = isinstance(K_test_raw, list) and len(K_test_raw) > 0
        if has_test:
            K_test = np.asarray(K_test_raw, dtype=float)
            fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6))
            ax_tr, ax_te = axes
            im_tr = ax_tr.imshow(K, vmin=0.0, vmax=1.0, cmap="viridis")
            fig.colorbar(im_tr, ax=ax_tr, label="Kernel similarity")
            ax_tr.set_title(f"Train Kernel [{result.backend or 'unknown'}]")
            im_te = ax_te.imshow(
                K_test, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto"
            )
            fig.colorbar(im_te, ax=ax_te, label="Kernel similarity")
            ax_te.set_title("Test-Train Kernel")
            fig.suptitle(f"{result.algorithm or 'QuantumKernel'} Kernel Matrices")
        else:
            fig, ax = plt.subplots(figsize=(5.6, 4.8))
            im = ax.imshow(K, vmin=0.0, vmax=1.0, cmap="viridis")
            fig.colorbar(im, ax=ax, label="Kernel similarity")
            sample_ids = result.solution.get("train_sample_ids")
            if (
                isinstance(sample_ids, list)
                and len(sample_ids) == K.shape[0]
                and len(sample_ids) <= 16
            ):
                ax.set_xticks(range(len(sample_ids)))
                ax.set_xticklabels(sample_ids, rotation=45, ha="right", fontsize=8)
                ax.set_yticks(range(len(sample_ids)))
                ax.set_yticklabels(sample_ids, fontsize=8)
            ax.set_title(
                f"{result.algorithm or 'QuantumKernel'} Matrix [{result.backend or 'unknown'}]"
            )
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        return fig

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
                result.algorithm
                or "block0": {
                    "solution": (
                        result.solution if isinstance(result.solution, dict) else {}
                    ),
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
        scalar_items.append(
            (f"problem_objective ({result.sense})", float(result.problem_objective))
        )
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
    """``QdComparisonResult`` を Metric ごとに比較描画する。

    - 欠損値（None）やエラー（status != "ok"）は 0 として描かず、注記（N/A / ERROR）で示す。
    - 数値 Metric は棒グラフ、真偽 Metric は Feasible / Infeasible ステータスバーで描画する。

    Returns
    -------
    matplotlib.figure.Figure or list or None
        作成した Figure。``save_path`` 指定時は PNG も書き出す。
        ``QdComparisonResult.visualize`` からも呼ばれる。

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from qudas import metrics
    >>> from qudas.algorithms import ClassicalExact
    >>> from qudas.api import compare_experiments
    >>> from qudas.problem import MaxCutProblem
    >>> from qudas.result.visualize import visualize_comparison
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
    ...     _ = visualize_comparison(
    ...         comparison,
    ...         selected_metrics=[metrics.problem_objective],
    ...         show=False,
    ...         save_path=path,
    ...     )
    ...     path.name, path.stat().st_size > 0
    ('result_compare_objective.png', True)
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


def _short_guarantee_tag(guarantee: str) -> str:
    if guarantee.startswith("exact"):
        return "[exact]"
    if "heuristic" in guarantee:
        return "[heuristic]"
    return ""


def _draw_distribution_panel(
    ax: Any,
    summary: Dict[str, Any],
    *,
    title_override: Optional[str] = None,
) -> None:
    groups = summary.get("groups") or {}
    metric_info = summary.get("metric") or {}
    eff_dir = summary.get("effective_direction", "neutral")
    ref_obj = summary.get("reference_objective")

    if not groups:
        ax.axis("off")
        ax.set_title(title_override or metric_info.get("display_name", "Distribution"))
        ax.text(
            0.5, 0.5, "No results.", ha="center", va="center", transform=ax.transAxes
        )
        return

    alg_keys = list(groups.keys())
    x_pos = list(range(len(alg_keys)))
    labels = []
    valid_x = []
    means = []
    stds = []
    annotations: List[Tuple[int, str, str]] = []

    for x, k in zip(x_pos, alg_keys):
        g = groups[k]
        tag = _short_guarantee_tag(g.get("convergence_guarantee", ""))
        rate_pct = int(round(100.0 * float(g.get("execution_success_rate", 0.0))))
        lbl = f"{k}\n{tag} n={g['num_trials']} ok={rate_pct}%".strip()
        labels.append(lbl)

        if g["valid_count"] == 0:
            txt = "ERROR" if g["num_failed"] == g["num_trials"] else "N/A"
            col = "crimson" if txt == "ERROR" else "dimgray"
            annotations.append((x, txt, col))
        else:
            valid_x.append(x)
            means.append(float(g["mean"]))
            stds.append(float(g["std"]) if g["std"] is not None else 0.0)

    if valid_x:
        has_err = any(s > 0.0 for s in stds)
        bars = ax.bar(
            valid_x,
            means,
            yerr=stds if has_err else None,
            capsize=5 if has_err else 0,
            alpha=0.75,
            color="steelblue",
            ecolor="black",
        )
        # 個別試行の散布プロット（分布表示）
        for x, k in zip(x_pos, alg_keys):
            vals = groups[k].get("values") or []
            if len(vals) > 1:
                n_v = len(vals)
                offsets = [((idx / max(n_v - 1, 1)) - 0.5) * 0.18 for idx in range(n_v)]
                ax.scatter(
                    [x + dx for dx in offsets],
                    vals,
                    color="navy",
                    s=20,
                    zorder=4,
                    alpha=0.85,
                )
        for bar, mean_v in zip(bars, means):
            y_pos = mean_v if mean_v >= 0 else 0.0
            ax.annotate(
                f"{mean_v:.4g}",
                xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    else:
        ax.set_ylim(0, 1)

    if ref_obj is not None and metric_info.get("metric_id") == "problem_objective":
        ax.axhline(
            float(ref_obj),
            color="darkgreen",
            linestyle="--",
            linewidth=1.3,
            label=f"Exact ref ({float(ref_obj):.4g})",
        )
        ax.legend(loc="best", fontsize=8)

    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax != ymin else 1.0
    for x, txt, col in annotations:
        ax.text(
            x,
            ymin + 0.12 * span,
            txt,
            ha="center",
            va="bottom",
            color=col,
            fontsize=9,
            fontweight="bold",
        )

    dir_hint = ""
    if eff_dir == "maximize":
        dir_hint = " (↑ higher is better)"
    elif eff_dir == "minimize":
        dir_hint = " (↓ lower is better)"

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    unit = metric_info.get("unit")
    disp = metric_info.get("display_name", "Metric")
    ax.set_ylabel(f"{disp} ({unit})" if unit else disp)
    ax.set_title(title_override or f"{disp}{dir_hint}", fontsize=10)


def visualize_benchmark_distribution(
    comparison: "QdComparisonResult",
    metric: Union[str, "MetricSpec"] = "problem_objective",
    *,
    reference_objective: Optional[float] = None,
    reference_algorithm: Optional[str] = "classical.exact",
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """Algorithm 別の複数試行分布・平均±標準偏差エラーバーを描画する。"""
    import matplotlib.pyplot as plt

    summary = comparison.summarize_by_algorithm(
        metric,
        reference_objective=reference_objective,
        reference_algorithm=reference_algorithm,
    )
    fig, ax = plt.subplots(figsize=figsize or (6.8, 4.5))
    _draw_distribution_panel(ax, summary)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_algorithm_comparison(
    comparison: "QdComparisonResult",
    *,
    reference_objective: Optional[float] = None,
    reference_algorithm: Optional[str] = "classical.exact",
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """Algorithm 別の目的関数比較と実行時間比較を並べて描画する。"""
    import matplotlib.pyplot as plt

    obj_sum = comparison.summarize_by_algorithm(
        "problem_objective",
        reference_objective=reference_objective,
        reference_algorithm=reference_algorithm,
    )
    time_sum = comparison.summarize_by_algorithm("total_time")

    fig, (ax_obj, ax_time) = plt.subplots(1, 2, figsize=figsize or (11.5, 4.6))
    _draw_distribution_panel(
        ax_obj,
        obj_sum,
        title_override="Algorithm Objective Comparison (mean ± std)",
    )
    _draw_distribution_panel(
        ax_time,
        time_sum,
        title_override="Execution Time Comparison (total_s, mean ± std)",
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_scaling(
    benchmark: Union["QdBenchmarkResult", Dict[str, Any]],
    *,
    quality_metric: str = "problem_objective",
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """問題サイズ vs 実行時間 および 問題サイズ vs 解品質 を描画する。"""
    import matplotlib.pyplot as plt

    if isinstance(benchmark, dict):
        scaling = benchmark
    else:
        scaling = benchmark.scaling_summary(metric="problem_objective")

    series = scaling.get("series") or {}
    by_size = scaling.get("by_size") or []
    sense = scaling.get("sense", "maximize")

    fig, (ax_time, ax_qual) = plt.subplots(1, 2, figsize=figsize or (11.5, 4.6))

    if not series:
        for ax, t in (
            (ax_time, "Problem Size vs Runtime"),
            (ax_qual, "Problem Size vs Solution Quality"),
        ):
            ax.axis("off")
            ax.set_title(t)
            ax.text(
                0.5,
                0.5,
                "No scaling data.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
    else:
        for alg_key, points in series.items():
            tag = (
                _short_guarantee_tag(points[0].get("convergence_guarantee", ""))
                if points
                else ""
            )
            label = f"{alg_key} {tag}".strip()

            # Left: Runtime
            tx = [
                p["problem_size"]
                for p in points
                if p.get("total_time_mean") is not None
            ]
            ty = [
                float(p["total_time_mean"])
                for p in points
                if p.get("total_time_mean") is not None
            ]
            te = [
                (
                    float(p["total_time_std"])
                    if p.get("total_time_std") is not None
                    else 0.0
                )
                for p in points
                if p.get("total_time_mean") is not None
            ]
            if tx:
                ax_time.errorbar(
                    tx,
                    ty,
                    yerr=te if any(e > 0 for e in te) else None,
                    marker="o",
                    capsize=4,
                    label=label,
                )

            # Right: Quality or Optimality Gap
            if quality_metric == "optimality_gap":
                qx = [
                    p["problem_size"]
                    for p in points
                    if isinstance(p.get("optimality_gap"), dict)
                    and p["optimality_gap"].get("mean") is not None
                ]
                qy = [
                    float(p["optimality_gap"]["mean"])
                    for p in points
                    if isinstance(p.get("optimality_gap"), dict)
                    and p["optimality_gap"].get("mean") is not None
                ]
                qe = [
                    (
                        float(p["optimality_gap"]["std"])
                        if p["optimality_gap"].get("std") is not None
                        else 0.0
                    )
                    for p in points
                    if isinstance(p.get("optimality_gap"), dict)
                    and p["optimality_gap"].get("mean") is not None
                ]
            else:
                qx = [
                    p["problem_size"]
                    for p in points
                    if p.get("metric_mean") is not None
                ]
                qy = [
                    float(p["metric_mean"])
                    for p in points
                    if p.get("metric_mean") is not None
                ]
                qe = [
                    float(p["metric_std"]) if p.get("metric_std") is not None else 0.0
                    for p in points
                    if p.get("metric_mean") is not None
                ]
            if qx:
                ax_qual.errorbar(
                    qx,
                    qy,
                    yerr=qe if any(e > 0 for e in qe) else None,
                    marker="s",
                    capsize=4,
                    label=label,
                )

        if quality_metric != "optimality_gap":
            ref_pts = [
                (entry["problem_size"], float(entry["reference_objective"]))
                for entry in by_size
                if entry.get("reference_objective") is not None
            ]
            if ref_pts:
                ax_qual.plot(
                    [r[0] for r in ref_pts],
                    [r[1] for r in ref_pts],
                    linestyle="--",
                    color="black",
                    alpha=0.65,
                    label="Exact reference",
                )

        ax_time.set_xlabel("Problem Size (variables)")
        ax_time.set_ylabel("Total Time (s)")
        ax_time.set_title("Problem Size vs Runtime (mean ± std)")
        ax_time.grid(True, alpha=0.3)
        ax_time.legend(fontsize=8)

        ax_qual.set_xlabel("Problem Size (variables)")
        if quality_metric == "optimality_gap":
            ax_qual.set_ylabel("Optimality Gap (↓ 0 is optimal)")
            ax_qual.set_title("Problem Size vs Optimality Gap (mean ± std)")
        else:
            ax_qual.set_ylabel(f"Problem Objective ({sense})")
            ax_qual.set_title("Problem Size vs Solution Quality (mean ± std)")
        ax_qual.grid(True, alpha=0.3)
        ax_qual.legend(fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_oracle_resources(
    comparison: Dict[str, Any],
    *,
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Oracle 合成方式比較（Gate Count / Ancilla / Depth / 構築時間）を描画する。

    ``compare_synthesis_strategies`` の戻り値、または同型の dict を受け取る。
    SDK 間の分解後ゲート集合は異なるため、同一軸での無条件横断比較は行わない。

    Measured / Estimated / Upper Bound を凡例で区別し、未計測を 0 として描かない。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    results = list(comparison.get("results") or [])
    if not results:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")
        ax.set_title("Oracle resource comparison")
        ax.text(0.5, 0.5, "No strategy results to plot", ha="center", va="center")
        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    labels = []
    gates = []
    gates_est = []
    gates_ub = []
    depths = []
    ancillas = []
    build_t = []
    decomp_status = []
    budget_notes = []
    for r in results:
        if not r.get("ok"):
            continue
        res = r.get("resources") or {}
        labels.append(str(r.get("synthesis_strategy")))
        gates.append(res.get("oracle_decomposed_gate_count"))
        gates_est.append(res.get("oracle_decomposed_gate_count_estimated"))
        gates_ub.append(res.get("oracle_decomposed_gate_count_upper_bound"))
        depths.append(res.get("oracle_decomposed_depth"))
        ancillas.append(res.get("ancilla_qubits"))
        build_t.append(res.get("build_time_s"))
        rep = res.get("decomposition_report") or {}
        decomp_status.append(
            str(rep.get("status") or ("complete" if gates[-1] is not None else "n/a"))
        )
        bd = res.get("budget_decision") or {}
        if bd.get("verdict"):
            budget_notes.append(str(bd.get("verdict")))
        else:
            budget_notes.append("")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle(
        f"Oracle synthesis resources ({comparison.get('backend', 'sdk')})",
        fontsize=12,
    )
    x = np.arange(len(labels), dtype=float)

    def _bar_measured(ax, values, title, ylabel):
        vals = [float(v) if v is not None else float("nan") for v in values]
        bars = ax.bar(x, vals, color="#2f5d8a", label="measured", width=0.55)
        for i, v in enumerate(values):
            if v is None:
                ax.text(
                    x[i],
                    0.02,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#666666",
                    transform=ax.get_xaxis_transform(),
                )
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        return bars

    ax0 = axes[0, 0]
    _bar_measured(ax0, gates, "Decomposed Gate Count", "gates")
    # Overlay estimated / upper-bound markers (never as filled zero bars).
    for i, (e, u) in enumerate(zip(gates_est, gates_ub)):
        if e is not None:
            ax0.plot(
                x[i],
                float(e),
                marker="D",
                color="#c47a00",
                markersize=7,
                label="estimated" if i == 0 else None,
            )
        if u is not None:
            ax0.plot(
                x[i],
                float(u),
                marker="^",
                color="#8a2f2f",
                markersize=8,
                label="upper bound" if i == 0 else None,
            )
    # Status footnotes
    for i, st in enumerate(decomp_status):
        if st and st not in ("complete", "n/a"):
            ax0.annotate(
                st,
                (x[i], 0),
                xytext=(0, -28),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color="#555555",
            )
    handles, labs = ax0.get_legend_handles_labels()
    if handles:
        ax0.legend(handles, labs, fontsize=8, loc="best")

    _bar_measured(axes[0, 1], depths, "Decomposed Depth", "depth")
    _bar_measured(axes[1, 0], ancillas, "Ancilla Qubits", "ancilla")
    _bar_measured(axes[1, 1], build_t, "Oracle Build Time", "seconds")

    # Budget / acquisition rate footer
    n_ok = len(labels)
    n_measured_gates = sum(1 for g in gates if g is not None)
    footer = f"measured gate acquisition: {n_measured_gates}/{n_ok}"
    if any(budget_notes):
        footer += " | budget: " + ", ".join(
            f"{l}:{b}" for l, b in zip(labels, budget_notes) if b
        )
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8, color="#444444")

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_oracle_scaling(
    rows: Sequence[Dict[str, Any]],
    *,
    metric: str = "oracle_decomposed_gate_count",
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    x_key: str = "num_variables",
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
) -> Any:
    """問題サイズ（変数数など）と回路資源の関係を描画する。

    異なる Gate Basis / SDK の数値を無条件に同一系列へ混ぜないこと。
    ``series_key`` または ``synthesis_strategy`` / ``sdk`` で系列を分離する。
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    # rows: [{n, strategy, value}, ...] or audit rows
    series: Dict[str, List[Tuple[float, float]]] = {}
    for row in rows:
        if "comparison" in row:
            cmp = row["comparison"]
            n = float((cmp.get("spec_summary") or {}).get("num_variables") or 0)
            backend = str(cmp.get("backend") or "")
            for r in cmp.get("results") or []:
                if not r.get("ok"):
                    continue
                strat = str(r.get("synthesis_strategy"))
                label = f"{backend}:{strat}" if backend else strat
                val = (r.get("resources") or {}).get(metric)
                if val is None:
                    continue
                series.setdefault(label, []).append((n, float(val)))
        else:
            strat = str(
                row.get("series_key")
                or row.get("synthesis_strategy")
                or row.get("cardinality_synthesis")
                or row.get("sdk")
                or "unknown"
            )
            x_val = row.get(x_key, row.get("num_variables", row.get("n", 0)))
            y_val = row.get(metric, row.get("value"))
            if y_val is None:
                continue
            series.setdefault(strat, []).append((float(x_val), float(y_val)))

    for strat, pts in sorted(series.items()):
        pts = sorted(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=strat)
    ax.set_xlabel(x_key)
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or "Problem size vs oracle resources")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_resource_contract_comparison(
    comparison: Dict[str, Any],
    *,
    show: bool = True,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Resource Contract 付き比較（comparable フラグを注記）。

    ``compare_resource_snapshots`` または独自の rows/pairwise を受け取る。
    未計測は 0 棒にせず N/A 注記。measurement_status で色分けする。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    status_colors = {
        "measured": "#2f5d8a",
        "derived": "#3a7d5c",
        "derived_exact": "#3a7d5c",
        "proven_upper_bound": "#6b4c9a",
        "proven_lower_bound": "#6b4c9a",
        "upper_bound": "#c47a00",
        "estimated": "#c47a00",
        "not_available": "#bbbbbb",
        "unsupported": "#888888",
    }

    rows = list(comparison.get("rows") or [])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if not rows:
        ax.axis("off")
        ax.text(0.5, 0.5, "No resource rows", ha="center", va="center")
    else:
        labels = [f"{r.get('sdk_name')}:{r.get('synthesis_strategy')}" for r in rows]
        vals = [r.get("value") for r in rows]
        statuses = [str(r.get("measurement_status") or "not_available") for r in rows]
        colors = [status_colors.get(s, "#2f5d8a") for s in statuses]
        x = np.arange(len(labels), dtype=float)
        bar_vals = [float(v) if v is not None else float("nan") for v in vals]
        bars = ax.bar(x, bar_vals, color=colors, width=0.6)
        for i, (v, st) in enumerate(zip(vals, statuses)):
            if v is None:
                ax.text(
                    x[i],
                    0.05,
                    f"N/A\n({st})",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#555555",
                    transform=ax.get_xaxis_transform(),
                )
            else:
                ax.text(
                    x[i],
                    float(v),
                    st,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#333333",
                )
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(
            f"{comparison.get('metric_name')} ({comparison.get('resource_stage')})"
        )
        comparable = comparison.get("all_comparable")
        ax.set_title(
            "Resource contract comparison "
            + ("[comparable]" if comparable else "[NOT all comparable]")
        )
        ax.grid(True, axis="y", alpha=0.3)
        # Legend for statuses present
        seen = []
        for st, col in zip(statuses, colors):
            if st not in seen:
                seen.append(st)
                ax.bar([], [], color=col, label=st)
        ax.legend(fontsize=8, title="measurement_status", loc="best")
        if comparable is False:
            ax.text(
                0.02,
                0.98,
                "Different basis/SDK/opt — do not treat bars as equivalent",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color="#8a2f2f",
            )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


__all__ = [
    "visualize_experiment_result",
    "visualize_comparison",
    "visualize_benchmark_distribution",
    "visualize_algorithm_comparison",
    "visualize_scaling",
    "visualize_oracle_resources",
    "visualize_oracle_scaling",
    "visualize_resource_contract_comparison",
]
