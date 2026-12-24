"""組み込み Metric 定義。

すべての抽出関数は正本 `QdExperimentResult` / `TimingBreakdown` / `ResourceInfo` から
直接値を読み出し、欠損を 0 として扱わない。
"""

from __future__ import annotations

import math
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


def _extract_compile_time(result: QdExperimentResult) -> Optional[float]:
    return result.timing.compile_s


def _extract_classical_optimize_time(result: QdExperimentResult) -> Optional[float]:
    return result.timing.classical_optimize_s


def _extract_anneal_time(result: QdExperimentResult) -> Optional[float]:
    return result.timing.anneal_s


def _extract_queue_wait_time(result: QdExperimentResult) -> Optional[float]:
    return result.timing.queue_wait_s


def _extract_num_variables(result: QdExperimentResult) -> Optional[int]:
    return result.resources.num_variables


def _extract_num_reads(result: QdExperimentResult) -> Optional[int]:
    return result.resources.num_reads


def _extract_vqe_exact_gap(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok" or not isinstance(result.solution, dict):
        return None
    val = result.solution.get("gap_to_exact")
    return float(val) if val is not None else None


def _extract_estimation_error_bound(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok" or not isinstance(result.solution, dict):
        return None
    val = result.solution.get("estimation_error_bound")
    return float(val) if val is not None else None


def _extract_absolute_estimation_error(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok" or not isinstance(result.solution, dict):
        return None
    val = result.solution.get("absolute_error")
    return float(val) if val is not None else None


def _extract_oracle_queries(result: QdExperimentResult) -> Optional[int]:
    val = (result.resources.extra or {}).get("total_oracle_queries")
    return int(val) if val is not None else None


def _extract_kernel_alignment(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok" or not isinstance(result.solution, dict):
        return None
    comp = result.solution.get("classical_comparison")
    if isinstance(comp, dict) and comp.get("kernel_alignment") is not None:
        return float(comp["kernel_alignment"])
    return None


def _extract_kernel_min_eigenvalue(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok" or not isinstance(result.solution, dict):
        return None
    diag = result.solution.get("diagnostics")
    if isinstance(diag, dict) and diag.get("min_eigenvalue") is not None:
        return float(diag["min_eigenvalue"])
    return None


def _extract_kernel_psd_delta(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok" or not isinstance(result.solution, dict):
        return None
    diag = result.solution.get("diagnostics")
    if not isinstance(diag, dict):
        return None
    val = diag.get("raw_min_eigenvalue", diag.get("min_eigenvalue"))
    if val is None:
        return None
    return max(0.0, -float(val))


def _extract_classification_accuracy(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok":
        return None
    sol = result.solution if isinstance(result.solution, dict) else {}
    raw = result.raw if isinstance(result.raw, dict) else {}
    cm = sol.get("classification_metrics") or raw.get("classification_metrics")
    if isinstance(cm, dict) and cm.get("accuracy") is not None:
        return float(cm["accuracy"])
    if sol.get("accuracy") is not None:
        return float(sol["accuracy"])
    return None


def _extract_classification_f1(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok":
        return None
    sol = result.solution if isinstance(result.solution, dict) else {}
    raw = result.raw if isinstance(result.raw, dict) else {}
    cm = sol.get("classification_metrics") or raw.get("classification_metrics")
    if isinstance(cm, dict):
        val = cm.get("f1_macro", cm.get("f1"))
        if val is not None:
            return float(val)
    if sol.get("f1_macro") is not None:
        return float(sol["f1_macro"])
    return None


def _extract_fm_qubo_mismatch(result: QdExperimentResult) -> Optional[float]:
    if result.status != "ok":
        return None
    ver = (result.provenance or {}).get("verification_results") or {}
    if isinstance(ver, dict) and ver.get("fm_to_qubo_max_energy_mismatch") is not None:
        return float(ver["fm_to_qubo_max_energy_mismatch"])
    raw = result.raw or {}
    surr = raw.get("surrogate_summary") if isinstance(raw, dict) else None
    if isinstance(surr, dict) and surr.get("fm_to_qubo_max_mismatch") is not None:
        return float(surr["fm_to_qubo_max_mismatch"])
    return None


def _extract_blackbox_evaluations(result: QdExperimentResult) -> Optional[int]:
    val = (result.resources.extra or {}).get("num_blackbox_evaluations")
    return int(val) if val is not None else None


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

compile_time = register_metric(
    MetricSpec(
        metric_id="compile_time",
        display_name="Compile Time",
        description="量子回路コンパイル／トランスパイル時間（TimingBreakdown.compile_s）。",
        value_type="float",
        unit="s",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_compile_time,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

classical_optimize_time = register_metric(
    MetricSpec(
        metric_id="classical_optimize_time",
        display_name="Classical Optimize Time",
        description="古典最適化／パラメータ更新時間（TimingBreakdown.classical_optimize_s）。",
        value_type="float",
        unit="s",
        direction=MetricDirection.MINIMIZE,
        paradigms=("classical", "annealing", "gate"),
        extractor=_extract_classical_optimize_time,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

anneal_time = register_metric(
    MetricSpec(
        metric_id="anneal_time",
        display_name="Anneal Time",
        description="アニーリング実時間（TimingBreakdown.anneal_s）。ゲート QPU 時間と混同しない。",
        value_type="float",
        unit="s",
        direction=MetricDirection.MINIMIZE,
        paradigms=("annealing",),
        extractor=_extract_anneal_time,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

queue_wait_time = register_metric(
    MetricSpec(
        metric_id="queue_wait_time",
        display_name="Queue Wait Time",
        description="ジョブ待機時間（TimingBreakdown.queue_wait_s）。純粋 QPU 実行時間と分離。",
        value_type="float",
        unit="s",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate", "annealing"),
        extractor=_extract_queue_wait_time,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

num_variables = register_metric(
    MetricSpec(
        metric_id="num_variables",
        display_name="Num Variables",
        description="問題の決定変数数（ResourceInfo.num_variables）。",
        value_type="int",
        unit="variables",
        direction=MetricDirection.NEUTRAL,
        paradigms=("classical", "annealing", "gate"),
        extractor=_extract_num_variables,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

num_reads = register_metric(
    MetricSpec(
        metric_id="num_reads",
        display_name="Num Reads",
        description="アニーリング読取り回数（ResourceInfo.num_reads）。Gate の shots と無条件同一視しない。",
        value_type="int",
        unit="reads",
        direction=MetricDirection.NEUTRAL,
        paradigms=("annealing",),
        extractor=_extract_num_reads,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

vqe_exact_gap = register_metric(
    MetricSpec(
        metric_id="vqe_exact_gap",
        display_name="VQE Gap to Exact Ground Energy",
        description="VQE 推定基底エネルギーと独立厳密固有値計算の差（小さいほど良い）。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_vqe_exact_gap,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

estimation_error_bound = register_metric(
    MetricSpec(
        metric_id="estimation_error_bound",
        display_name="Estimation Error Bound (CI half-width)",
        description="量子振幅推定 (IQAE) 信頼区間の半幅。組合せ最適化の目的関数とは混同しない。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_estimation_error_bound,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

absolute_estimation_error = register_metric(
    MetricSpec(
        metric_id="absolute_estimation_error",
        display_name="Absolute Estimation Error",
        description="確率推定値と厳密確率値の絶対誤差 |a_hat - a_exact|。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate", "classical"),
        extractor=_extract_absolute_estimation_error,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

oracle_queries = register_metric(
    MetricSpec(
        metric_id="oracle_queries",
        display_name="Total Oracle Queries",
        description="振幅推定における Grover オラクル総呼び出し回数。",
        value_type="int",
        unit="queries",
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_oracle_queries,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

kernel_alignment = register_metric(
    MetricSpec(
        metric_id="kernel_alignment",
        display_name="Kernel Alignment vs Classical",
        description="量子カーネル行列と古典基準カーネル行列のコサイン類似度。",
        value_type="float",
        unit=None,
        direction=MetricDirection.NEUTRAL,
        paradigms=("gate",),
        extractor=_extract_kernel_alignment,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

kernel_min_eigenvalue = register_metric(
    MetricSpec(
        metric_id="kernel_min_eigenvalue",
        display_name="Kernel Min Eigenvalue (PSD check)",
        description="量子カーネル行列の最小固有値（PSD 性・ショットノイズ影響の診断）。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MAXIMIZE,
        paradigms=("gate",),
        extractor=_extract_kernel_min_eigenvalue,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

kernel_psd_delta = register_metric(
    MetricSpec(
        metric_id="kernel_psd_delta",
        display_name="Kernel PSD Violation Magnitude",
        description="射影前の量子カーネル行列における負固有値違反量 max(0, -lambda_min)。0 は PSD を意味する。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MINIMIZE,
        paradigms=("gate",),
        extractor=_extract_kernel_psd_delta,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

classification_accuracy = register_metric(
    MetricSpec(
        metric_id="classification_accuracy",
        display_name="Classification Accuracy",
        description="テストデータに対する教師あり分類正解率（[0, 1]）。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MAXIMIZE,
        paradigms=("classical", "gate"),
        extractor=_extract_classification_accuracy,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

classification_f1 = register_metric(
    MetricSpec(
        metric_id="classification_f1",
        display_name="Classification Macro F1",
        description="テストデータに対する教師あり分類 Macro F1 スコア（[0, 1]）。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MAXIMIZE,
        paradigms=("classical", "gate"),
        extractor=_extract_classification_f1,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)

fm_qubo_mismatch = register_metric(
    MetricSpec(
        metric_id="fm_qubo_mismatch",
        display_name="FM to QUBO Max Energy Mismatch",
        description="学習済み FM 代理モデル予測値と変換後 QUBO+offset エネルギーの最大誤差。",
        value_type="float",
        unit=None,
        direction=MetricDirection.MINIMIZE,
        paradigms=("annealing",),
        extractor=_extract_fm_qubo_mismatch,
        comparable=True,
        cross_paradigm_comparable=False,
        missing_policy="none",
    )
)

blackbox_evaluations = register_metric(
    MetricSpec(
        metric_id="blackbox_evaluations",
        display_name="Black-Box Evaluations",
        description="ブラックボックス評価関数の総呼び出し回数。",
        value_type="int",
        unit="evals",
        direction=MetricDirection.MINIMIZE,
        paradigms=("annealing", "classical"),
        extractor=_extract_blackbox_evaluations,
        comparable=True,
        cross_paradigm_comparable=True,
        missing_policy="none",
    )
)


def compute_optimality_gap(
    result: QdExperimentResult,
    reference_objective: Optional[float] = None,
    *,
    sense: Optional[str] = None,
    reference_result: Optional[QdExperimentResult] = None,
) -> Dict[str, Any]:
    """参照最適値との差 (optimality gap) を算出する。

    - エラー結果や目的値欠損時は 0 に丸めず ``None`` を返す。
    - ``reference_result`` 指定時は ``problem_fingerprint`` / ``problem_id`` / ``sense`` 一致を検証する。
    """
    if reference_result is not None:
        if (
            reference_result.status != "ok"
            or reference_result.problem_objective is None
        ):
            raise ValueError("reference_result must be ok and have problem_objective")
        r_fp = (result.provenance or {}).get("problem_fingerprint")
        ref_fp = (reference_result.provenance or {}).get("problem_fingerprint")
        if r_fp is not None and ref_fp is not None and r_fp != ref_fp:
            raise ValueError(
                f"Cannot compute optimality gap across different problem_fingerprint: "
                f"{r_fp!r} != {ref_fp!r}"
            )
        r_pid = (result.provenance or {}).get("problem_id")
        ref_pid = (reference_result.provenance or {}).get("problem_id")
        if r_pid is not None and ref_pid is not None and r_pid != ref_pid:
            raise ValueError(
                f"Cannot compute optimality gap across different problem_id: {r_pid!r} != {ref_pid!r}"
            )
        if reference_objective is None:
            reference_objective = float(reference_result.problem_objective)
        if sense is None:
            sense = reference_result.sense

    eff_sense = sense or result.sense or "maximize"
    if (
        result.status != "ok"
        or result.problem_objective is None
        or reference_objective is None
    ):
        return {"absolute_gap": None, "relative_gap": None, "sense": eff_sense}

    ref_val = float(reference_objective)
    obs_val = float(result.problem_objective)
    if not (math.isfinite(ref_val) and math.isfinite(obs_val)):
        return {"absolute_gap": None, "relative_gap": None, "sense": eff_sense}
    if eff_sense == "minimize":
        abs_gap = obs_val - ref_val
    else:
        abs_gap = ref_val - obs_val
    rel_gap = abs_gap / abs(ref_val) if abs(ref_val) > 1e-12 else None
    return {
        "absolute_gap": float(abs_gap),
        "relative_gap": float(rel_gap) if rel_gap is not None else None,
        "sense": eff_sense,
        "reference_objective": ref_val,
    }


def evaluate_metrics(
    result: QdExperimentResult,
    selected_metrics: Sequence[Union[str, MetricSpec]],
) -> Dict[str, Any]:
    """単一 Result に対して指定された Metric 群を評価する。

    Returns
    -------
    dict
        ``metric_id`` → 抽出値。未取得や非適用は ``None`` （0 埋めしない）。
        ``QdExperimentResult.evaluate_metrics`` と同じ契約。
    """
    out: Dict[str, Any] = {}
    for item in selected_metrics:
        spec = resolve_metric(item)
        out[spec.metric_id] = spec.extract(result)
    return out


__all__ = [
    "problem_objective",
    "total_time",
    "qpu_time",
    "compile_time",
    "classical_optimize_time",
    "anneal_time",
    "queue_wait_time",
    "feasibility",
    "minimized_energy",
    "num_qubits",
    "gate_count",
    "circuit_depth",
    "shots",
    "num_variables",
    "num_reads",
    "vqe_exact_gap",
    "estimation_error_bound",
    "absolute_estimation_error",
    "oracle_queries",
    "kernel_alignment",
    "kernel_min_eigenvalue",
    "kernel_psd_delta",
    "classification_accuracy",
    "classification_f1",
    "fm_qubo_mismatch",
    "blackbox_evaluations",
    "compute_optimality_gap",
    "evaluate_metrics",
]
