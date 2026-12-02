"""確率・リスク推定 Application Adapter (`probability.risk_estimation`) およびユーザー向けファサード。

対象例:
- 故障発生確率の推定 (`domain="failure_probability"`)
- 需要変動による欠品確率の推定 (`domain="stockout_probability"`)
- 損失発生確率の推定 (`domain="loss_probability"`)
- 離散確率分布上の期待損失推定 (`domain="expected_loss"`)
- 閾値超過確率 (`mode="threshold_exceedance"` / `domain="threshold_exceedance"`)
- 複数閾値のリスク評価 (`mode="multi_threshold"` / `domain="multi_threshold_risk"`)

設計上の注意:
- 内部では共通 `AmplitudeEstimationProblem` + `IterativeAmplitudeEstimation` + 共通 Pipeline を再利用する。
- VaR / CVaR は未実装であり、出力の `unsupported_metrics` に明示する。
  分位点逆探索を含む同時被覆保証が未解決なため、公開 API へ追加しない。
- 複数閾値では各 IQAE を独立実行し、同時被覆は Bonferroni 配分の記録に留める
  （単一 IQAE の 95% 保証を multi-threshold 全体の 95% として主張しない）。
- 状態準備・オラクルの構築コストを記録し、小規模シミュレータでの量子優位性は主張しない。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.algorithms.amplitude_estimation import IterativeAmplitudeEstimation
from qudas.algorithms.base import QdAlgorithm
from qudas.problem.amplitude import AmplitudeEstimationProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    COMMON_EVALUATION_REQUIRED,
    ApplicationAdapter,
    ApplicationValidationError,
    build_common_evaluation,
    register_application_adapter,
)

SUPPORTED_RISK_DOMAINS = (
    "failure_probability",
    "stockout_probability",
    "loss_probability",
    "expected_loss",
    "custom_discrete_event",
    "threshold_exceedance",
    "multi_threshold_risk",
)

SUPPORTED_RISK_MODES = (
    "event_probability",
    "expected_loss",
    "threshold_exceedance",
    "multi_threshold",
)

_UNSUPPORTED_METRICS = ["VaR", "CVaR"]


def _outcome_value(item: Dict[str, Any], value_field: str) -> float:
    if value_field in item:
        return float(item[value_field])
    if "loss" in item:
        return float(item["loss"])
    if "value" in item:
        return float(item["value"])
    raise KeyError(value_field)


def _resolve_value_field(app_input: Dict[str, Any], outcomes: Sequence[Dict[str, Any]]) -> str:
    explicit = app_input.get("value_field")
    if explicit is not None:
        return str(explicit)
    if any("loss" in o for o in outcomes):
        return "loss"
    return "value"


@register_application_adapter("probability.risk_estimation")
class ProbabilityEstimationAdapter(ApplicationAdapter):
    """離散確率分布上のイベント確率・期待損失・閾値超過確率推定を扱う Application Adapter。"""

    adapter_id: str = "probability.risk_estimation"
    problem_id: str = "amplitude_estimation"
    schema_version: str = "1.1.0"
    category: str = "probability_estimation"
    problem_data_kind: str = "amplitude_estimation_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "validate",
        "build_state_preparation_circuit",
        "exact_probability",
    )
    default_algorithm: str = "qae.iterative"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["outcomes"],
            "properties": {
                "domain": {"type": "string"},
                "name": {"type": "string"},
                "outcomes": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "required": ["label", "probability"],
                        "properties": {
                            "label": {"type": "string"},
                            "probability": {"type": "number"},
                            "is_event": {"type": "boolean"},
                            "loss": {"type": "number"},
                            "value": {"type": "number"},
                        },
                    },
                },
                "mode": {"type": "string"},
                "threshold": {"type": "number"},
                "thresholds": {"type": "array", "items": {"type": "number"}},
                "value_field": {"type": "string"},
                "alpha_allocation": {"type": "string"},
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "domain",
                "mode",
                "estimated_probability",
                "confidence_interval",
                "estimation_error_bound",
                "exact_probability",
                "absolute_error",
                "cost_breakdown",
                "unsupported_metrics",
                "evaluation",
            ],
            "properties": {
                "domain": {"type": "string"},
                "mode": {"type": "string"},
                "estimated_probability": {"type": "number"},
                "confidence_interval": {"type": "array"},
                "estimation_error_bound": {"type": "number"},
                "confidence_level": {"type": "number"},
                "exact_probability": {"type": "number"},
                "absolute_error": {"type": "number"},
                "exact_within_ci": {"type": "boolean"},
                "threshold": {"type": ["number", "null"]},
                "thresholds": {"type": ["array", "null"]},
                "threshold_results": {"type": ["array", "null"]},
                "simultaneous_coverage": {"type": ["object", "null"]},
                "estimated_expected_loss": {"type": ["number", "null"]},
                "expected_loss_ci": {"type": ["array", "null"]},
                "exact_expected_loss": {"type": ["number", "null"]},
                "payoff_normalization": {"type": ["object", "null"]},
                "classical_monte_carlo_comparison": {"type": ["object", "null"]},
                "classical_exact_probability": {"type": ["number", "null"]},
                "statistical_audit": {"type": ["object", "null"]},
                "cost_breakdown": {"type": "object"},
                "unsupported_metrics": {"type": "array"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    def _resolve_mode(self, app_input: Dict[str, Any]) -> str:
        explicit = app_input.get("mode")
        if explicit is not None:
            return str(explicit)
        domain = str(app_input.get("domain", "custom_discrete_event"))
        if domain == "multi_threshold_risk" or app_input.get("thresholds") is not None:
            return "multi_threshold"
        if domain == "threshold_exceedance" or app_input.get("threshold") is not None:
            return "threshold_exceedance"
        outcomes = app_input.get("outcomes") or []
        if domain == "expected_loss" or any("loss" in o for o in outcomes):
            if not any("is_event" in o for o in outcomes):
                return "expected_loss"
        return "event_probability"

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        outcomes = app_input.get("outcomes") or []
        mode = self._resolve_mode(app_input)
        if mode not in SUPPORTED_RISK_MODES:
            errors.append(
                f"Unsupported mode: {mode!r} (expected one of {SUPPORTED_RISK_MODES})"
            )

        probs: List[float] = []
        seen_labels = set()
        for idx, item in enumerate(outcomes):
            lbl = str(item.get("label", ""))
            if not lbl:
                errors.append(f"outcomes[{idx}].label must be non-empty")
            elif lbl in seen_labels:
                errors.append(f"Duplicate outcome label: {lbl!r}")
            seen_labels.add(lbl)
            p = item.get("probability")
            if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)):
                errors.append(f"outcomes[{idx}].probability must be finite number")
            elif float(p) < -1e-12 or float(p) > 1.0 + 1e-12:
                errors.append(f"outcomes[{idx}].probability must be in [0, 1], got {p}")
            else:
                probs.append(float(p))

        if probs and not math.isclose(sum(probs), 1.0, abs_tol=1e-6):
            errors.append(f"Sum of outcome probabilities must be 1.0 (got {sum(probs):.6f})")

        if mode == "expected_loss":
            for idx, item in enumerate(outcomes):
                if "loss" not in item:
                    errors.append(f"outcomes[{idx}] missing 'loss' for expected_loss mode")
                else:
                    lv = item["loss"]
                    if isinstance(lv, bool) or not isinstance(lv, (int, float)) or not math.isfinite(float(lv)):
                        errors.append(f"outcomes[{idx}].loss must be finite number")
        elif mode in ("threshold_exceedance", "multi_threshold"):
            value_field = _resolve_value_field(app_input, outcomes)
            for idx, item in enumerate(outcomes):
                try:
                    val = _outcome_value(item, value_field)
                except KeyError:
                    errors.append(
                        f"outcomes[{idx}] missing '{value_field}' (or loss/value) for {mode}"
                    )
                    continue
                if not math.isfinite(val):
                    errors.append(f"outcomes[{idx}].{value_field} must be finite number")
            if mode == "threshold_exceedance":
                thr = app_input.get("threshold")
                if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(float(thr)):
                    errors.append("threshold_exceedance mode requires finite numeric 'threshold'")
            else:
                thresholds = app_input.get("thresholds")
                if not isinstance(thresholds, (list, tuple)) or len(thresholds) < 1:
                    errors.append("multi_threshold mode requires non-empty 'thresholds' list")
                else:
                    for i, thr in enumerate(thresholds):
                        if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(float(thr)):
                            errors.append(f"thresholds[{i}] must be a finite number")
                alloc = str(app_input.get("alpha_allocation", "bonferroni"))
                if alloc not in ("bonferroni", "none"):
                    errors.append(
                        f"alpha_allocation must be 'bonferroni' or 'none', got {alloc!r}"
                    )
        else:
            if not any("is_event" in item for item in outcomes):
                errors.append("event_probability mode requires 'is_event' boolean on outcomes")

        return errors

    def _build_threshold_problem(
        self,
        app_input: Dict[str, Any],
        threshold: float,
        *,
        name_suffix: str = "",
    ) -> AmplitudeEstimationProblem:
        outcomes = app_input["outcomes"]
        value_field = _resolve_value_field(app_input, outcomes)
        probs = [float(o["probability"]) for o in outcomes]
        labels = [str(o["label"]) for o in outcomes]
        domain = str(app_input.get("domain", "threshold_exceedance"))
        name = str(app_input.get("name", domain)) + str(name_suffix)
        good_states = [
            idx
            for idx, o in enumerate(outcomes)
            if _outcome_value(o, value_field) >= float(threshold)
        ]
        return AmplitudeEstimationProblem(
            probabilities=probs,
            good_states=good_states,
            labels=labels,
            name=name,
            metadata={
                "domain": domain,
                "mode": "threshold_exceedance",
                "threshold": float(threshold),
                "value_field": value_field,
            },
        )

    def _build_problem(self, app_input: Dict[str, Any]) -> AmplitudeEstimationProblem:  # type: ignore[override]
        outcomes = app_input["outcomes"]
        mode = self._resolve_mode(app_input)
        probs = [float(o["probability"]) for o in outcomes]
        labels = [str(o["label"]) for o in outcomes]
        domain = str(app_input.get("domain", "custom_discrete_event"))
        name = str(app_input.get("name", domain))

        if mode == "multi_threshold":
            raise ApplicationValidationError(
                "multi_threshold mode cannot build a single AmplitudeEstimationProblem; "
                "use ProbabilityEstimation.solve_multi_threshold() / execute_multi_threshold()"
            )

        if mode == "expected_loss":
            payoffs = [float(o["loss"]) for o in outcomes]
            return AmplitudeEstimationProblem(
                probabilities=probs,
                payoffs=payoffs,
                labels=labels,
                name=name,
                metadata={"domain": domain, "mode": mode},
            )

        if mode == "threshold_exceedance":
            return self._build_threshold_problem(app_input, float(app_input["threshold"]))

        good_states = [idx for idx, o in enumerate(outcomes) if bool(o.get("is_event", False))]
        return AmplitudeEstimationProblem(
            probabilities=probs,
            good_states=good_states,
            labels=labels,
            name=name,
            metadata={"domain": domain, "mode": mode},
        )

    def _cost_breakdown(self, result: QdExperimentResult) -> Dict[str, Any]:
        raw = result.raw or {}
        extra_res = result.resources.extra or {}
        cost_info = dict(raw.get("cost_info") or {})
        return {
            "num_qubits": result.resources.num_qubits,
            "total_shots": result.resources.shots,
            "num_circuits_executed": extra_res.get("num_circuits_executed"),
            "total_oracle_queries": extra_res.get("total_oracle_queries"),
            "max_grover_power": extra_res.get("max_grover_power"),
            "max_circuit_depth": result.resources.circuit_depth,
            "max_gate_count": result.resources.gate_count,
            "state_prep_gate_count": cost_info.get("state_prep_gate_count", extra_res.get("state_prep_gate_count")),
            "state_prep_depth": cost_info.get("state_prep_depth", extra_res.get("state_prep_depth")),
            "oracle_gate_count": cost_info.get("oracle_gate_count", extra_res.get("oracle_gate_count")),
            "oracle_depth": cost_info.get("oracle_depth", extra_res.get("oracle_depth")),
            "grover_operator_gate_count": extra_res.get("grover_operator_gate_count"),
            "grover_operator_depth": extra_res.get("grover_operator_depth"),
            "decomposition_sdk": cost_info.get("decomposition_sdk"),
            "gate_basis": cost_info.get("gate_basis"),
        }

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: AmplitudeEstimationProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        raw = result.raw or {}
        domain = (
            str(app_input.get("domain", problem.metadata.get("domain", "custom_discrete_event")))
            if app_input is not None
            else str(problem.metadata.get("domain", "custom_discrete_event"))
        )
        mode_meta = str(problem.metadata.get("mode", ""))
        if problem.mode == "expected_value":
            mode = "expected_loss"
        elif mode_meta == "threshold_exceedance":
            mode = "threshold_exceedance"
        else:
            mode = "event_probability"

        threshold = problem.metadata.get("threshold")
        exact_p = float(sol["exact_probability"])
        out = {
            "domain": domain,
            "mode": mode,
            "estimated_probability": float(sol["estimated_probability"]),
            "confidence_interval": [float(v) for v in sol["confidence_interval"]],
            "estimation_error_bound": float(sol["estimation_error_bound"]),
            "confidence_level": float(sol.get("confidence_level", 0.95)),
            "exact_probability": exact_p,
            "classical_exact_probability": exact_p,
            "absolute_error": float(sol["absolute_error"]),
            "exact_within_ci": bool(sol.get("exact_within_ci", False)),
            "threshold": float(threshold) if threshold is not None else None,
            "thresholds": None,
            "threshold_results": None,
            "simultaneous_coverage": None,
            "estimated_expected_loss": (
                float(sol["estimated_expected_value"])
                if sol.get("estimated_expected_value") is not None
                else None
            ),
            "expected_loss_ci": (
                [float(v) for v in sol["expected_value_ci"]]
                if sol.get("expected_value_ci") is not None
                else None
            ),
            "exact_expected_loss": (
                float(sol["exact_expected_value"])
                if sol.get("exact_expected_value") is not None
                else None
            ),
            "payoff_normalization": sol.get("payoff_normalization"),
            "classical_monte_carlo_comparison": raw.get("classical_monte_carlo"),
            "statistical_audit": raw.get("statistical_audit"),
            "cost_breakdown": self._cost_breakdown(result),
            "unsupported_metrics": list(_UNSUPPORTED_METRICS),
            "evaluation": build_common_evaluation(result),
        }
        return out

    def execute(
        self,
        app_input: Dict[str, Any],
        algorithm: Union[str, Any, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        self.assert_valid_input(app_input)
        if self._resolve_mode(app_input) == "multi_threshold":
            return self.execute_multi_threshold(app_input, algorithm=algorithm, **params)
        return super().execute(app_input, algorithm=algorithm, **params)

    def execute_multi_threshold(
        self,
        app_input: Dict[str, Any],
        algorithm: Union[str, Any, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """複数閾値それぞれに独立な IQAE を実行し、同時被覆方針を明示記録する。"""
        from qudas.api import solve

        self.assert_valid_input(app_input)
        thresholds = [float(t) for t in app_input["thresholds"]]
        alloc = str(app_input.get("alpha_allocation", "bonferroni"))
        nominal_confidence = float(params.get("confidence", 0.95))
        if isinstance(algorithm, QdAlgorithm):
            nominal_confidence = float(algorithm.get_parameters().get("confidence", nominal_confidence))

        n_thr = len(thresholds)
        if alloc == "bonferroni":
            effective_confidence = 1.0 - ((1.0 - nominal_confidence) / float(n_thr))
            per_conf = effective_confidence
            policy_note = (
                "Bonferroni split of the nominal alpha across thresholds. "
                "This yields a conservative simultaneous coverage target for the "
                "vector of threshold-exceedance CIs, but does NOT certify VaR/CVaR."
            )
        else:
            per_conf = nominal_confidence
            policy_note = (
                "No multiplicity correction: each threshold CI is reported at the "
                "nominal single-estimation confidence. Do NOT interpret the collection "
                "as jointly covering at the same nominal level."
            )

        eff_alg = self.default_algorithm if algorithm is None else algorithm
        threshold_results: List[Dict[str, Any]] = []
        total_queries = 0
        last_result: Optional[QdExperimentResult] = None

        for thr in thresholds:
            problem = self._build_threshold_problem(
                app_input, thr, name_suffix=f"_tau{thr:g}"
            )
            run_params = dict(params)
            run_params["confidence"] = float(per_conf)
            if isinstance(eff_alg, QdAlgorithm):
                alg_run = eff_alg.with_parameters(confidence=float(per_conf))
                result = solve(problem, alg_run)
            else:
                result = solve(problem, eff_alg, **run_params)
            last_result = result
            single = self._build_output(result, problem, app_input=app_input)
            row = {
                "threshold": float(thr),
                "exact_probability": single["exact_probability"],
                "classical_exact_probability": single["exact_probability"],
                "estimated_probability": single["estimated_probability"],
                "confidence_interval": single["confidence_interval"],
                "estimation_error_bound": single["estimation_error_bound"],
                "confidence_level": single["confidence_level"],
                "absolute_error": single["absolute_error"],
                "exact_within_ci": single["exact_within_ci"],
                "classical_monte_carlo_comparison": single["classical_monte_carlo_comparison"],
                "statistical_audit_per_threshold": single["statistical_audit"],
                "cost_breakdown": single["cost_breakdown"],
            }
            threshold_results.append(row)
            q = (result.resources.extra or {}).get("total_oracle_queries") or 0
            total_queries += int(q)

        # Aggregate top-level fields from the first threshold for schema compatibility
        first = threshold_results[0]
        domain = str(app_input.get("domain", "multi_threshold_risk"))
        evaluation = (
            build_common_evaluation(last_result)
            if last_result is not None
            else {}
        )
        return {
            "domain": domain,
            "mode": "multi_threshold",
            "estimated_probability": first["estimated_probability"],
            "confidence_interval": first["confidence_interval"],
            "estimation_error_bound": first["estimation_error_bound"],
            "confidence_level": float(per_conf),
            "exact_probability": first["exact_probability"],
            "classical_exact_probability": first["exact_probability"],
            "absolute_error": first["absolute_error"],
            "exact_within_ci": all(bool(r["exact_within_ci"]) for r in threshold_results),
            "threshold": None,
            "thresholds": thresholds,
            "threshold_results": threshold_results,
            "simultaneous_coverage": {
                "policy": alloc,
                "nominal_confidence": nominal_confidence,
                "effective_per_threshold_confidence": float(per_conf),
                "num_thresholds": n_thr,
                "note": policy_note,
            },
            "estimated_expected_loss": None,
            "expected_loss_ci": None,
            "exact_expected_loss": None,
            "payoff_normalization": None,
            "classical_monte_carlo_comparison": first["classical_monte_carlo_comparison"],
            "statistical_audit": {
                "scope": "per_threshold_independent_iqae",
                "simultaneous_policy": alloc,
                "note": (
                    "Each threshold uses an independent IQAE run. "
                    "Single-amplitude martingale guarantees do not automatically "
                    "transfer to VaR/CVaR quantile inversion."
                ),
            },
            "cost_breakdown": {
                "num_thresholds": n_thr,
                "total_oracle_queries_sum": total_queries,
                "per_threshold": [r["cost_breakdown"] for r in threshold_results],
            },
            "unsupported_metrics": list(_UNSUPPORTED_METRICS),
            "evaluation": evaluation,
        }


class ProbabilityEstimation:
    """実問題（故障確率・欠品確率・損失確率・期待損失・閾値超過）から開始できる高レベル Application。

    内部では ``ProbabilityEstimationAdapter`` と共通 ``IterativeAmplitudeEstimation`` /
    ``QdPipelineModel`` を再利用し、独立した実行基盤を持たない。
    """

    def __init__(
        self,
        outcomes: Sequence[Dict[str, Any]],
        *,
        domain: str = "custom_discrete_event",
        mode: Optional[str] = None,
        name: Optional[str] = None,
        threshold: Optional[float] = None,
        thresholds: Optional[Sequence[float]] = None,
        value_field: Optional[str] = None,
        alpha_allocation: str = "bonferroni",
    ) -> None:
        self.adapter = ProbabilityEstimationAdapter()
        self.app_input: Dict[str, Any] = {
            "domain": str(domain),
            "name": str(name or domain),
            "outcomes": [dict(o) for o in outcomes],
            "alpha_allocation": str(alpha_allocation),
        }
        if mode is not None:
            self.app_input["mode"] = str(mode)
        if threshold is not None:
            self.app_input["threshold"] = float(threshold)
        if thresholds is not None:
            self.app_input["thresholds"] = [float(t) for t in thresholds]
        if value_field is not None:
            self.app_input["value_field"] = str(value_field)
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> AmplitudeEstimationProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        if self.adapter._resolve_mode(self.app_input) == "multi_threshold":
            raise ApplicationValidationError(
                "multi_threshold mode is not representable as a single QdPipelineModel node; "
                "serialize each threshold run separately or use solve_multi_threshold()"
            )
        eff_alg = (
            algorithm
            if algorithm is not None
            else IterativeAmplitudeEstimation(**algorithm_params)
            if algorithm_params
            else "qae.iterative"
        )
        return self.adapter.build_pipeline_model(eff_alg)

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """共通 3 階層 Pipeline (Application -> Problem -> Algorithm -> Application Output) で実行する。"""
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = (
                IterativeAmplitudeEstimation(**params) if params else IterativeAmplitudeEstimation()
            )
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)

    def solve_multi_threshold(
        self,
        thresholds: Optional[Sequence[float]] = None,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        app_input = dict(self.app_input)
        if thresholds is not None:
            app_input["thresholds"] = [float(t) for t in thresholds]
            app_input["mode"] = "multi_threshold"
            app_input["domain"] = app_input.get("domain") or "multi_threshold_risk"
        return self.adapter.execute_multi_threshold(app_input, algorithm=algorithm, **params)


__all__ = [
    "SUPPORTED_RISK_DOMAINS",
    "SUPPORTED_RISK_MODES",
    "ProbabilityEstimationAdapter",
    "ProbabilityEstimation",
]
