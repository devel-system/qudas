"""確率・リスク推定 Application Adapter (`probability.risk_estimation`) およびユーザー向けファサード。

対象例:
- 故障発生確率の推定 (`domain="failure_probability"`)
- 需要変動による欠品確率の推定 (`domain="stockout_probability"`)
- 損失発生確率の推定 (`domain="loss_probability"`)
- 離散確率分布上の期待損失推定 (`domain="expected_loss"`)

設計上の注意:
- 内部では共通 `AmplitudeEstimationProblem` + `IterativeAmplitudeEstimation` + 共通 Pipeline を再利用する。
- VaR / CVaR は未実装であり、出力の `unsupported_metrics` に明示する。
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
    build_common_evaluation,
    register_application_adapter,
)

SUPPORTED_RISK_DOMAINS = (
    "failure_probability",
    "stockout_probability",
    "loss_probability",
    "expected_loss",
    "custom_discrete_event",
)


@register_application_adapter("probability.risk_estimation")
class ProbabilityEstimationAdapter(ApplicationAdapter):
    """離散確率分布上のイベント確率・期待損失推定を扱う Application Adapter。"""

    adapter_id: str = "probability.risk_estimation"
    problem_id: str = "amplitude_estimation"
    schema_version: str = "1.0.0"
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
                        },
                    },
                },
                "mode": {"type": "string"},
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
                "estimated_expected_loss": {"type": ["number", "null"]},
                "expected_loss_ci": {"type": ["array", "null"]},
                "exact_expected_loss": {"type": ["number", "null"]},
                "payoff_normalization": {"type": ["object", "null"]},
                "classical_monte_carlo_comparison": {"type": ["object", "null"]},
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
        outcomes = app_input.get("outcomes") or []
        if domain == "expected_loss" or any("loss" in o for o in outcomes):
            if not any("is_event" in o for o in outcomes):
                return "expected_loss"
        return "event_probability"

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        outcomes = app_input.get("outcomes") or []
        mode = self._resolve_mode(app_input)
        if mode not in ("event_probability", "expected_loss"):
            errors.append(f"Unsupported mode: {mode!r} (expected 'event_probability' or 'expected_loss')")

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
        else:
            if not any("is_event" in item for item in outcomes):
                errors.append("event_probability mode requires 'is_event' boolean on outcomes")

        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> AmplitudeEstimationProblem:  # type: ignore[override]
        outcomes = app_input["outcomes"]
        mode = self._resolve_mode(app_input)
        probs = [float(o["probability"]) for o in outcomes]
        labels = [str(o["label"]) for o in outcomes]
        domain = str(app_input.get("domain", "custom_discrete_event"))
        name = str(app_input.get("name", domain))

        if mode == "expected_loss":
            payoffs = [float(o["loss"]) for o in outcomes]
            return AmplitudeEstimationProblem(
                probabilities=probs,
                payoffs=payoffs,
                labels=labels,
                name=name,
                metadata={"domain": domain, "mode": mode},
            )

        good_states = [idx for idx, o in enumerate(outcomes) if bool(o.get("is_event", False))]
        return AmplitudeEstimationProblem(
            probabilities=probs,
            good_states=good_states,
            labels=labels,
            name=name,
            metadata={"domain": domain, "mode": mode},
        )

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: AmplitudeEstimationProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        raw = result.raw or {}
        extra_res = result.resources.extra or {}
        domain = (
            str(app_input.get("domain", problem.metadata.get("domain", "custom_discrete_event")))
            if app_input is not None
            else str(problem.metadata.get("domain", "custom_discrete_event"))
        )
        mode = "expected_loss" if problem.mode == "expected_value" else "event_probability"

        cost_info = dict(raw.get("cost_info") or {})
        cost_breakdown = {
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

        return {
            "domain": domain,
            "mode": mode,
            "estimated_probability": float(sol["estimated_probability"]),
            "confidence_interval": [float(v) for v in sol["confidence_interval"]],
            "estimation_error_bound": float(sol["estimation_error_bound"]),
            "confidence_level": float(sol.get("confidence_level", 0.95)),
            "exact_probability": float(sol["exact_probability"]),
            "absolute_error": float(sol["absolute_error"]),
            "exact_within_ci": bool(sol.get("exact_within_ci", False)),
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
            "cost_breakdown": cost_breakdown,
            "unsupported_metrics": ["VaR", "CVaR"],
            "evaluation": build_common_evaluation(result),
        }


class ProbabilityEstimation:
    """実問題（故障確率・欠品確率・損失確率・期待損失）から開始できる高レベル Application クラス。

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
    ) -> None:
        self.adapter = ProbabilityEstimationAdapter()
        self.app_input: Dict[str, Any] = {
            "domain": str(domain),
            "name": str(name or domain),
            "outcomes": [dict(o) for o in outcomes],
        }
        if mode is not None:
            self.app_input["mode"] = str(mode)
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> AmplitudeEstimationProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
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
            alg_obj: Union[QdAlgorithm, str] = IterativeAmplitudeEstimation(**params) if params else IterativeAmplitudeEstimation()
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)


__all__ = [
    "SUPPORTED_RISK_DOMAINS",
    "ProbabilityEstimationAdapter",
    "ProbabilityEstimation",
]
