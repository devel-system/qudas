"""Checkpoint 4: Visualization 統合と後方互換性の自動テスト（非対話 Agg Backend）。"""

from __future__ import annotations

from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pytest

from qudas import QdAnnealingOutput, QdGateOutput, metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import compare, compare_experiments, solve
from qudas.problem import MaxCutProblem
from qudas.result import QdComparisonResult, QdExperimentResult, TimingBreakdown


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_existing_gate_output_visualize_maintained_and_saveable(tmp_path):
    out = QdGateOutput(
        {
            "bell": {
                "solution": {"x0": 0, "x1": 0},
                "counts": {"00": 512, "11": 512},
                "shots": 1024,
                "device": "qiskit_aer",
            }
        }
    )
    # 従来の引数なし呼び出しがそのまま動く
    fig0 = out.visualize()
    assert isinstance(fig0, Figure)

    save_path = tmp_path / "gate.png"
    fig = out.visualize(show=False, save_path=save_path)
    assert isinstance(fig, Figure)
    assert save_path.exists() and save_path.stat().st_size > 0
    assert "bell" in fig.axes[0].get_title()


def test_existing_annealing_output_visualize_histogram_and_fallback(tmp_path):
    # エネルギー分布あり -> ヒストグラム + mean / ±1std
    out_hist = QdAnnealingOutput(
        {
            "block0": {
                "solution": {"x0": 1, "x1": 0},
                "energy": -2.0,
                "energies": [-2.0, -2.0, -1.0, 0.0],
                "statistics": {"energy": {"mean": -1.25, "std": 0.829}},
                "device": "dimod",
            }
        }
    )
    save_path = tmp_path / "ann_hist.png"
    fig = out_hist.visualize(show=False, save_path=save_path)
    assert isinstance(fig, Figure)
    assert save_path.exists() and save_path.stat().st_size > 0
    assert "histogram" in fig.axes[0].get_title()

    # 分布なし -> 従来の単一バー フォールバック表示
    out_fallback = QdAnnealingOutput(
        {
            "block0": {
                "solution": {"x0": 1},
                "energy": -1.5,
                "device": "pulp",
            }
        }
    )
    fig_fb = out_fallback.visualize(show=False)
    assert isinstance(fig_fb, Figure)
    assert len(fig_fb.axes[0].patches) == 1


def test_experiment_result_visualize_delegates_to_gate_and_annealing(tmp_path):
    problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

    # Dimod -> QdAnnealingOutput.visualize へ委譲されることを検証
    res_ann = solve(problem, DimodExact())
    orig_ann_viz = QdAnnealingOutput.visualize
    with patch.object(
        QdAnnealingOutput, "visualize", side_effect=orig_ann_viz, autospec=True
    ) as spy_ann:
        fig_ann = res_ann.visualize(show=False, save_path=tmp_path / "res_ann.png")
        assert spy_ann.called
        assert isinstance(fig_ann, Figure)
        assert (tmp_path / "res_ann.png").exists()

    # QAOA -> QdGateOutput.visualize へ委譲されることを検証
    pytest.importorskip("qiskit_aer")
    res_qaoa = solve(problem, QAOA(p=1, shots=64, opt_steps=2, seed=42))
    orig_gate_viz = QdGateOutput.visualize
    with patch.object(
        QdGateOutput, "visualize", side_effect=orig_gate_viz, autospec=True
    ) as spy_gate:
        fig_gate = res_qaoa.visualize(show=False, save_path=tmp_path / "res_gate.png")
        assert spy_gate.called
        assert isinstance(fig_gate, Figure)
        assert (tmp_path / "res_gate.png").exists()


def test_experiment_result_visualize_scalar_and_missing_data_never_fabricates(tmp_path):
    problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    res_cls = solve(problem, ClassicalExact())
    fig_cls = res_cls.visualize(show=False, save_path=tmp_path / "cls.png")
    assert isinstance(fig_cls, Figure)
    assert (tmp_path / "cls.png").exists()
    # 分布は描かれていない（スカラーバーのみ）
    assert "histogram" not in fig_cls.axes[0].get_title().lower()

    # エラー結果 -> エラー通知のみ、バーなし
    res_err = QdExperimentResult(
        status="error",
        message="solver failed",
        algorithm="qaoa.qiskit",
    )
    fig_err = res_err.visualize(show=False)
    assert isinstance(fig_err, Figure)
    assert len(fig_err.axes[0].patches) == 0

    # 空データ -> データ不足表示のみ、バーなし
    res_empty = QdExperimentResult(status="ok", algorithm="empty.alg")
    fig_empty = res_empty.visualize(show=False)
    assert isinstance(fig_empty, Figure)
    assert len(fig_empty.axes[0].patches) == 0


def test_comparison_visualize_handles_metrics_missing_and_errors(tmp_path):
    r_ok1 = QdExperimentResult(
        algorithm="classical.exact",
        backend="classical",
        problem_objective=2.0,
        feasibility=True,
        timing=TimingBreakdown(total_s=0.002),
        sense="maximize",
        provenance={"problem_id": "maxcut", "problem_fingerprint": "abc"},
    )
    r_ok2 = QdExperimentResult(
        algorithm="annealing.dimod_exact",
        backend="dimod.ExactSolver",
        problem_objective=2.0,
        feasibility=True,
        timing=TimingBreakdown(total_s=None),  # 欠損値
        sense="maximize",
        provenance={"problem_id": "maxcut", "problem_fingerprint": "abc"},
    )
    r_err = QdExperimentResult(
        status="error",
        message="boom",
        algorithm="qaoa.qiskit",
        backend="qiskit_aer",
        sense="maximize",
        provenance={"problem_id": "maxcut", "problem_fingerprint": "abc"},
    )
    comp = QdComparisonResult([r_ok1, r_ok2, r_err])

    save_path = tmp_path / "compare.png"
    fig = comp.visualize(
        metrics=[
            metrics.problem_objective,
            metrics.total_time,
            metrics.feasibility,
        ],
        show=False,
        save_path=save_path,
    )
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 3
    assert save_path.exists() and save_path.stat().st_size > 0

    # problem_objective: 2本だけバー（error は 0 バーにしない）
    assert len(fig.axes[0].patches) == 2
    # total_time: 1本だけバー（missing と error は 0 バーにしない）
    assert len(fig.axes[1].patches) == 1
    texts_time = [t.get_text() for t in fig.axes[1].texts]
    assert "N/A" in texts_time
    assert "ERROR" in texts_time


def test_legacy_compare_dict_compatibility_and_typed_compare_experiments():
    p = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

    legacy = compare(p, algorithms=["classical.exact", "annealing.dimod_exact"])
    assert isinstance(legacy, dict)
    assert "results" in legacy and "comparison" in legacy
    assert legacy["comparison"]["count"] == 2
    assert legacy["comparison"]["best"]["problem_objective"] == 2.0

    typed = compare_experiments(p, algorithms=[ClassicalExact(), DimodExact()])
    assert isinstance(typed, QdComparisonResult)
    assert len(typed) == 2
    assert typed.best(metrics.problem_objective).problem_objective == 2.0
