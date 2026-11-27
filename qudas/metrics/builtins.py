"""組み込み Metric 定義。

すべての抽出関数は正本 `QdExperimentResult` / `TimingBreakdown` / `ResourceInfo` から
直接値を読み出し、欠損を 0 として扱わない。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union

from qudas.result.common import QdExperimentResult

from .registry import register_metric, resolve_metric
from .spec import MetricDirection, MetricSpec


def _extract_problem_objective(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok":
        return None
    return result.problem_objective


def _extract_total_time(result: QdExperimentResult) -> Optional[float]:
    return result.timing.total_s


def _extract_qpu_time(result: QdExperimentResult) -> Optional[float]:
    return result.timing.qpu_s


def _extract_feasibility(result: QdExperimentResult) -> Optional[bool]:
    if result.status != "ok":
        return None
    return result.feasibility


def _extract_minimized_energy(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok":
        return None
    return result.minimized_energy


def _extract_num_qubits(result: QdExperimentResult) -> Optional[int]:
    return result.resources.num_qubits


def _extract_gate_count(result: QdExperimentResult) -> Optional[int]:
    return result.resources.gate_count


def _extract_circuit_depth(result: QdExperimentResult) -> Optional[int]:
    return result.resources.circuit_depth


def _extract_shots(result: QdExperimentResult) -> Optional[int]:
    return result.resources.shots


problem_objective = register_metric(
    MetricSpec(
        metric_id="problem_objective",
        display_name="Problem Objective",
        description=(
            "元問題の目的関数値（problem.evaluate で再評価した値）。"
            "QUBO 最小化エネルギーとは分離し、problem.sense に応じて最大化/最小化を区別する。"
        ),
        value_type="float",
        unit=None,
        direction=MetricDirection.PROBLEM_SENSE,
        paradigms=("classical", "annealing", "gate"),
        extractor=_extract_problem_objective,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

total_time = register_metric(
    MetricSpec(
        metric_id="total_time",
        display_name="Total Time",
        description=(
            "壁時計の総実行時間（TimingBreakdown.total_s）。"
            "QPU 純粋実行時間（qpu_s）とは区別する。"
        ),
        value_type="float",
        unit="s",
        direction=MetricDirection.MINIMIZE,
        paradigms=("classical", "annealing", "gate"),
        extractor=_extract_total_time,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

qpu_time = register_metric(
    MetricSpec(
        metric_id="qpu_time",
        display_name="QPU Time",
        description=(
            "量子デバイス実行時間（TimingBreakdown.qpu_s）。"
            "総実行時間（total_s）とは区別する。"
        ),
        value_type="float",
        unit="s",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_qpu_time,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

feasibility = register_metric(
    MetricSpec(
        metric_id="feasibility",
        display_name="Feasibility",
        description="元問題の制約充足可否（True / False）。未評価またはエラー時は None。",
        value_type="bool",
        unit=None,
        direction=MetricDirection.MAXIMIZE,
        paradigms=("classical", "annealing", "gate"),
        extractor=_extract_feasibility,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

minimized_energy = register_metric(
    MetricSpec(
        metric_id="minimized_energy",
        display_name="Minimized Energy",
        description=(
            "QUBO / Ising 等の最小化エネルギー（常に小さいほど良い）。"
            "元問題の目的関数値 problem_objective とは混同しない。"
        ),
        value_type="float",
        unit=None,
        direction=MetricDirection.MINIMIZE,
        paradigms=("annealing", "classical"),
        extractor=_extract_minimized_energy,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

num_qubits = register_metric(
    MetricSpec(
        metric_id="num_qubits",
        display_name="Num Qubits",
        description="ゲート方式回路の量子ビット数（ResourceInfo.num_qubits）。アニーリング資源とは無条件比較しない。",
        value_type="int",
        unit="qubits",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_num_qubits,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

gate_count = register_metric(
    MetricSpec(
        metric_id="gate_count",
        display_name="Gate Count",
        description="ゲート方式回路のゲート総数（ResourceInfo.gate_count）。",
        value_type="int",
        unit="gates",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_gate_count,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

circuit_depth = register_metric(
    MetricSpec(
        metric_id="circuit_depth",
        display_name="Circuit Depth",
        description="ゲート方式回路の深さ（ResourceInfo.circuit_depth）。",
        value_type="int",
        unit="layers",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_circuit_depth,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

shots = register_metric(
    MetricSpec(
        metric_id="shots",
        display_name="Shots",
        description="ゲート方式回路の測定ショット数（ResourceInfo.shots）。",
        value_type="int",
        unit="shots",
        direction=MetricDirection.NEUTRAL,
        paradigms=("gate",),
        extractor=_extract_shots,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)


def evaluate_metrics(
    result: QdExperimentResult,
    selected_metrics: Sequence[Union[str, MetricSpec]],
) -> Dict[str, Any]:
    """単一 Result に対して指定された Metric 群を評価する。"""
    out: Dict[str, Any] = {}
    for item in selected_metrics:
        spec = resolve_metric(item)
        out[spec.metric_id] = spec.extract(result)
    return out


__all__ = [
    "problem_objective",
    "total_time",
    "qpu_time",
    "feasibility",
    "minimized_energy",
    "num_qubits",
    "gate_count",
    "circuit_depth",
    "shots",
    "evaluate_metrics",
]
