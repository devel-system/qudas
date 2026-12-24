"""Metrics の共通仕様（MetricSpec / MetricDirection / 比較可能性検証）。

責務:
- 各 Metric を意味を持つ型付きオブジェクトとして定義する（単なる文字列定数や固定 Enum にしない）。
- `QdExperimentResult` / `TimingBreakdown` / `ResourceInfo` をデータの正本とし、二重管理しない。
- Metric 計算と可視化処理を完全に分離する（matplotlib へ依存しない）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from qudas.result.common import QdExperimentResult


class MetricDirection(str, Enum):
    """Metric の評価方向。"""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    PROBLEM_SENSE = "problem_sense"  # 問題の sense (maximize/minimize) に従う
    NEUTRAL = "neutral"  # 大小による優劣を自動判定しない


def infer_paradigm(result: QdExperimentResult) -> str:
    """`QdExperimentResult` から計算方式（gate / annealing / classical / unknown）を推定する。"""
    backend = (result.backend or "").lower()
    alg = (result.algorithm or "").lower()
    raw = result.raw or {}

    if (
        "gate_output" in raw
        or "qiskit" in backend
        or "pennylane" in backend
        or "qaoa" in alg
        or "vqe" in alg
        or "qae" in alg
        or "kernel" in alg
        or "gate" in alg
        or result.resources.num_qubits is not None
        or result.resources.gate_count is not None
        or result.resources.circuit_depth is not None
    ):
        return "gate"

    if (
        "annealing_output" in raw
        or "dimod" in backend
        or "amplify" in backend
        or "anneal" in backend
        or "fmqa" in alg
        or "annealing" in alg
        or result.timing.anneal_s is not None
    ):
        return "annealing"

    if "classical" in backend or "classical" in alg:
        return "classical"

    return "unknown"


@dataclass(frozen=True)
class MetricSpec:
    """意味論を備えた型付き Metric 仕様。

    Attributes
    ----------
    metric_id : str
        安定した識別子（例: ``"problem_objective"``, ``"total_time"``）。
    display_name : str
        表示名称。
    description : str
        指標の意味と注意点。
    value_type : str
        値の型（``"float"`` | ``"int"`` | ``"bool"`` | ``"str"``）。
    unit : str | None
        単位（例: ``"s"``, ``"qubits"``, ``"gates"``, ``"shots"``）。
    direction : MetricDirection
        評価方向（最大化・最小化・問題 sense 連動・中立）。
    paradigms : tuple[str, ...]
        対応する計算方式（``"classical"``, ``"annealing"``, ``"gate"``）。
    extractor : Callable[[QdExperimentResult], Any]
        正本 `QdExperimentResult` から値を抽出する関数。未取得時は ``None`` を返す。
    comparable : bool
        アルゴリズム間の比較対象として妥当か。
    cross_paradigm_comparable : bool
        異なる計算方式間（例: Gate vs Annealing）で直接比較してよいか。
    missing_policy : str
        値が存在しない場合の扱い（既定 ``"none"``: 欠損を 0 に変換しない）。
    """

    metric_id: str
    display_name: str
    description: str
    value_type: str
    extractor: Callable[[QdExperimentResult], Any]
    unit: Optional[str] = None
    direction: MetricDirection = MetricDirection.NEUTRAL
    paradigms: Tuple[str, ...] = ("classical", "annealing", "gate")
    comparable: bool = True
    cross_paradigm_comparable: bool = True
    missing_policy: str = "none"

    def extract(self, result: QdExperimentResult) -> Any:
        """`QdExperimentResult` から指標値を取得する。

        未取得の指標やエラー結果の欠損値を ``0`` に変換しない（``None`` を返す）。
        """
        if not isinstance(result, QdExperimentResult):
            raise TypeError(
                f"Metric {self.metric_id!r} expects QdExperimentResult, "
                f"got {type(result).__name__}"
            )
        value = self.extractor(result)
        if value is None:
            return None
        return value

    def effective_direction(self, sense: Optional[str] = None) -> str:
        """問題の sense を考慮した実効評価方向（maximize / minimize / neutral）を返す。"""
        if self.direction == MetricDirection.PROBLEM_SENSE:
            if sense in ("maximize", "minimize"):
                return sense
            return "maximize"
        return self.direction.value

    def is_applicable_to_paradigm(self, paradigm: str) -> bool:
        """指定された計算方式に本指標が適用可能か判定する。"""
        if "*" in self.paradigms or paradigm == "unknown":
            return True
        return paradigm in self.paradigms

    def compare_values(
        self,
        a: Any,
        b: Any,
        *,
        sense: Optional[str] = None,
    ) -> Optional[int]:
        """2 つの非欠損値を比較する（a が優れれば +1, 劣れば -1, 同等 0, 比較不能 None）。"""
        if not self.comparable or a is None or b is None:
            return None
        eff = self.effective_direction(sense)
        if eff == "neutral":
            return None
        if isinstance(a, bool) and isinstance(b, bool):
            a_num, b_num = int(a), int(b)
        else:
            a_num, b_num = a, b
        if isinstance(a_num, float) and not math.isfinite(a_num):
            return None
        if isinstance(b_num, float) and not math.isfinite(b_num):
            return None
        if a_num == b_num:
            return 0
        if eff == "maximize":
            return 1 if a_num > b_num else -1
        if eff == "minimize":
            return 1 if a_num < b_num else -1
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "display_name": self.display_name,
            "description": self.description,
            "value_type": self.value_type,
            "unit": self.unit,
            "direction": self.direction.value,
            "paradigms": list(self.paradigms),
            "comparable": self.comparable,
            "cross_paradigm_comparable": self.cross_paradigm_comparable,
            "missing_policy": self.missing_policy,
        }


def validate_metric_comparison(
    results: Sequence[QdExperimentResult],
    metric: MetricSpec,
) -> Dict[str, Any]:
    """複数 Result 間で指定 Metric を比較する妥当性を検証する。

    検証項目:
    - 同一問題か（``provenance.problem_id`` / ``provenance.problem_fingerprint`` が矛盾しないか）
    - 評価方向（``sense``）が一致しているか
    - 計算方式（gate / annealing / classical）をまたぐ比較が指標定義上許可されているか
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not results:
        return {
            "valid": True,
            "comparable": metric.comparable,
            "errors": errors,
            "warnings": warnings,
            "sense": "maximize",
            "effective_direction": metric.effective_direction("maximize"),
            "paradigms": [],
            "applicable_mask": [],
        }

    # 1. sense 一致検査（問題目的など sense 依存指標では必須）
    ok_results = [r for r in results if r.status == "ok"]
    sense_candidates = {r.sense for r in (ok_results or results) if r.sense}
    if len(sense_candidates) > 1:
        errors.append(
            f"Mixed optimization senses across results: {sorted(sense_candidates)}. "
            "Cannot compare maximization and minimization results together."
        )
        sense = "mixed"
    else:
        sense = next(iter(sense_candidates), "maximize")

    # 2. 同一問題検査（provenance に problem_id / problem_fingerprint がある場合）
    problem_ids = {
        r.provenance.get("problem_id")
        for r in results
        if isinstance(r.provenance, dict) and r.provenance.get("problem_id") is not None
    }
    if len(problem_ids) > 1:
        errors.append(
            f"Results come from different problem types: {sorted(problem_ids)}. "
            "Algorithm comparison requires results on the same problem."
        )

    fingerprints = {
        r.provenance.get("problem_fingerprint")
        for r in results
        if isinstance(r.provenance, dict)
        and r.provenance.get("problem_fingerprint") is not None
    }
    if len(fingerprints) > 1:
        errors.append(
            "Results come from different problem instances (mismatched problem_fingerprint). "
            "Algorithm comparison requires results on the same problem instance."
        )

    # 2.5. 同一指標名でも数学的意味が異なる場合は比較不可
    if metric.metric_id == "problem_objective":
        meanings = {
            str(r.provenance["objective_meaning"])
            for r in results
            if isinstance(r.provenance, dict)
            and r.provenance.get("objective_meaning") is not None
        }
        if len(meanings) > 1:
            errors.append(
                f"Results define incompatible mathematical meanings for 'problem_objective': "
                f"{sorted(meanings)}. Do not compare metrics with different definitions just by name."
            )
    semantic_tags = {
        str((r.provenance.get("metric_semantics") or {}).get(metric.metric_id))
        for r in results
        if isinstance(r.provenance, dict)
        and isinstance(r.provenance.get("metric_semantics"), dict)
        and (r.provenance.get("metric_semantics") or {}).get(metric.metric_id)
        is not None
    }
    if len(semantic_tags) > 1:
        errors.append(
            f"Metric {metric.metric_id!r} has conflicting mathematical definitions across results: "
            f"{sorted(semantic_tags)}."
        )

    # 3. 計算方式（paradigm）整合検査
    paradigms = [infer_paradigm(r) for r in results]
    applicable_mask = [metric.is_applicable_to_paradigm(p) for p in paradigms]
    known_paradigms = {p for p in paradigms if p != "unknown"}
    if not metric.cross_paradigm_comparable and len(known_paradigms) > 1:
        warnings.append(
            f"Metric {metric.metric_id!r} is paradigm-specific (supported={list(metric.paradigms)}) "
            f"and should not be unconditionally compared across paradigms {sorted(known_paradigms)}."
        )
    elif not all(applicable_mask):
        inapplicable = sorted(
            {p for p, ok in zip(paradigms, applicable_mask) if not ok}
        )
        warnings.append(
            f"Metric {metric.metric_id!r} is not applicable to paradigm(s): {inapplicable}."
        )

    if not metric.comparable:
        warnings.append(f"Metric {metric.metric_id!r} is marked as non-comparable.")

    # 4. 実行環境・制約条件の混在検査（警告として明示）
    env_sigs = sorted(
        {
            (
                str(env.get("python_version") or ""),
                str(env.get("qudas_version") or ""),
                str(env.get("platform") or ""),
            )
            for r in results
            if isinstance(r.provenance, dict)
            for env in (r.provenance.get("environment"),)
            if isinstance(env, dict)
            and any(env.get(k) for k in ("python_version", "qudas_version", "platform"))
        }
    )
    if len(env_sigs) > 1:
        warnings.append(
            f"Results come from heterogeneous execution environments {env_sigs}; "
            "timing and statistical comparisons across environments may reflect runtime differences."
        )

    constraint_modes = {
        r.provenance.get("constraints_enforced")
        for r in results
        if isinstance(r.provenance, dict)
        and r.provenance.get("constraints_enforced") is not None
    }
    if len(constraint_modes) > 1:
        warnings.append(
            "Results mix constrained (constraints_enforced=True) and unconstrained "
            "(constraints_enforced=False) runs."
        )

    effective_dir = "neutral" if sense == "mixed" else metric.effective_direction(sense)
    return {
        "valid": len(errors) == 0,
        "comparable": metric.comparable and len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "sense": sense,
        "effective_direction": effective_dir,
        "paradigms": paradigms,
        "applicable_mask": applicable_mask,
    }


__all__ = [
    "MetricDirection",
    "MetricSpec",
    "infer_paradigm",
    "validate_metric_comparison",
]
