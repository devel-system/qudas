"""確率・リスク推定 Application Adapter (`probability.risk_estimation`) およびユーザー向けファサード。

対象例:
- 故障発生確率の推定 (`domain="failure_probability"`)
- 需要変動による欠品確率の推定 (`domain="stockout_probability"`)
- 損失発生確率の推定 (`domain="loss_probability"`)
- 離散確率分布上の期待損失推定 (`domain="expected_loss"`)
- 閾値超過確率 (`mode="threshold_exceedance"` / `domain="threshold_exceedance"`)
- 複数閾値のリスク評価 (`mode="multi_threshold"` / `domain="multi_threshold_risk"`)
- 離散支持上の VaR / CVaR (`mode="var_cvar"` / `domain="var_cvar_risk"`)

設計上の注意:
- 内部では共通 `AmplitudeEstimationProblem` + `IterativeAmplitudeEstimation` + 共通 Pipeline を再利用する。
- VaR / CVaR は離散有限支持・事前固定格子上の Bonferroni 同時被覆が導ける範囲でのみ
  保証付き区間を返す（詳細: ``docs/architecture/var-cvar-certified-estimation.md``）。
  適応的閾値選択は保証外。CVaR は Rockafellar–Uryasev の min g であり
  ``E[L|L>VaR]`` とは一般に一致しない。
- 複数閾値は Parallel Sub-Pipeline + Join + Aggregate として `QdPipelineModel` に保存可能。
  同時被覆は事前確定の有限閾値集合への Bonferroni 配分を基本とし、
  単一 IQAE の 95% 保証を multi-threshold 全体の 95% として主張しない。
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
from .risk_multi_threshold import (
    aggregate_multi_threshold_results,
    allocate_simultaneous_confidence,
    build_multi_threshold_pipeline_model,
    failed_threshold_row,
    threshold_row_from_single_output,
)
from .risk_var_cvar import execute_var_cvar

SUPPORTED_RISK_DOMAINS = (
    "failure_probability",
    "stockout_probability",
    "loss_probability",
    "expected_loss",
    "custom_discrete_event",
    "threshold_exceedance",
    "multi_threshold_risk",
    "var_cvar_risk",
)

SUPPORTED_RISK_MODES = (
    "event_probability",
    "expected_loss",
    "threshold_exceedance",
    "multi_threshold",
    "var_cvar",
)

# multi_threshold / 単一振幅モードでは VaR/CVaR を未対応として明示。
# var_cvar モードでは保証範囲内で返すため空リストにする。
_UNSUPPORTED_METRICS = ["VaR", "CVaR"]


def _outcome_value(item: Dict[str, Any], value_field: str) -> float:
    if value_field in item:
        return float(item[value_field])
    if "loss" in item:
        return float(item["loss"])
    if "value" in item:
        return float(item["value"])
    raise KeyError(value_field)


def _resolve_value_field(
    app_input: Dict[str, Any], outcomes: Sequence[Dict[str, Any]]
) -> str:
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
    schema_version: str = "1.2.0"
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
                "alpha": {"type": "number"},
                "delta": {"type": "number"},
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
                "overall_status": {"type": "string"},
                "estimated_probability": {"type": ["number", "null"]},
                "confidence_interval": {"type": ["array", "null"]},
                "estimation_error_bound": {"type": ["number", "null"]},
                "confidence_level": {"type": ["number", "null"]},
                "exact_probability": {"type": ["number", "null"]},
                "absolute_error": {"type": ["number", "null"]},
                "exact_within_ci": {"type": "boolean"},
                "threshold": {"type": ["number", "null"]},
                "thresholds": {"type": ["array", "null"]},
                "threshold_results": {"type": ["array", "null"]},
                "simultaneous_coverage": {"type": ["object", "null"]},
                "var": {"type": ["object", "null"]},
                "cvar": {"type": ["object", "null"]},
                "classical_exact": {"type": ["object", "null"]},
                "alpha": {"type": ["number", "null"]},
                "delta": {"type": ["number", "null"]},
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
        if domain == "var_cvar_risk":
            return "var_cvar"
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
            if (
                isinstance(p, bool)
                or not isinstance(p, (int, float))
                or not math.isfinite(float(p))
            ):
                errors.append(f"outcomes[{idx}].probability must be finite number")
            elif float(p) < -1e-12 or float(p) > 1.0 + 1e-12:
                errors.append(f"outcomes[{idx}].probability must be in [0, 1], got {p}")
            else:
                probs.append(float(p))

        if probs and not math.isclose(sum(probs), 1.0, abs_tol=1e-6):
            errors.append(
                f"Sum of outcome probabilities must be 1.0 (got {sum(probs):.6f})"
            )

        if mode == "expected_loss":
            for idx, item in enumerate(outcomes):
                if "loss" not in item:
                    errors.append(
                        f"outcomes[{idx}] missing 'loss' for expected_loss mode"
                    )
                else:
                    lv = item["loss"]
                    if (
                        isinstance(lv, bool)
                        or not isinstance(lv, (int, float))
                        or not math.isfinite(float(lv))
                    ):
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
                    errors.append(
                        f"outcomes[{idx}].{value_field} must be finite number"
                    )
            if mode == "threshold_exceedance":
                thr = app_input.get("threshold")
                if (
                    isinstance(thr, bool)
                    or not isinstance(thr, (int, float))
                    or not math.isfinite(float(thr))
                ):
                    errors.append(
                        "threshold_exceedance mode requires finite numeric 'threshold'"
                    )
            else:
                thresholds = app_input.get("thresholds")
                if not isinstance(thresholds, (list, tuple)) or len(thresholds) < 1:
                    errors.append(
                        "multi_threshold mode requires non-empty 'thresholds' list"
                    )
                else:
                    for i, thr in enumerate(thresholds):
                        if (
                            isinstance(thr, bool)
                            or not isinstance(thr, (int, float))
                            or not math.isfinite(float(thr))
                        ):
                            errors.append(f"thresholds[{i}] must be a finite number")
                alloc = str(app_input.get("alpha_allocation", "bonferroni"))
                if alloc not in ("bonferroni", "none"):
                    errors.append(
                        f"alpha_allocation must be 'bonferroni' or 'none', got {alloc!r}"
                    )
        elif mode == "var_cvar":
            value_field = _resolve_value_field(app_input, outcomes)
            for idx, item in enumerate(outcomes):
                try:
                    val = _outcome_value(item, value_field)
                except KeyError:
                    errors.append(
                        f"outcomes[{idx}] missing '{value_field}' (or loss/value) for var_cvar"
                    )
                    continue
                if not math.isfinite(val):
                    errors.append(
                        f"outcomes[{idx}].{value_field} must be finite number"
                    )
            alpha = app_input.get("alpha", 0.95)
            if (
                isinstance(alpha, bool)
                or not isinstance(alpha, (int, float))
                or not (0.0 < float(alpha) < 1.0)
            ):
                errors.append("var_cvar mode requires alpha in (0, 1)")
            if "delta" in app_input:
                delta = app_input.get("delta")
                if (
                    isinstance(delta, bool)
                    or not isinstance(delta, (int, float))
                    or not (0.0 < float(delta) < 1.0)
                ):
                    errors.append(
                        "var_cvar mode requires delta in (0, 1) when provided"
                    )
        else:
            if not any("is_event" in item for item in outcomes):
                errors.append(
                    "event_probability mode requires 'is_event' boolean on outcomes"
                )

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
                "use build_pipeline_model() (Parallel Sub-Pipelines) or "
                "solve_multi_threshold() / execute_multi_threshold()"
            )
        if mode == "var_cvar":
            raise ApplicationValidationError(
                "var_cvar mode cannot build a single AmplitudeEstimationProblem; "
                "use ProbabilityEstimation.solve() which runs the certified VaR/CVaR procedure"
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
            return self._build_threshold_problem(
                app_input, float(app_input["threshold"])
            )

        good_states = [
            idx for idx, o in enumerate(outcomes) if bool(o.get("is_event", False))
        ]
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
            "state_prep_gate_count": cost_info.get(
                "state_prep_gate_count", extra_res.get("state_prep_gate_count")
            ),
            "state_prep_depth": cost_info.get(
                "state_prep_depth", extra_res.get("state_prep_depth")
            ),
            "oracle_gate_count": cost_info.get(
                "oracle_gate_count", extra_res.get("oracle_gate_count")
            ),
            "oracle_depth": cost_info.get(
                "oracle_depth", extra_res.get("oracle_depth")
            ),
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
            str(
                app_input.get(
                    "domain", problem.metadata.get("domain", "custom_discrete_event")
                )
            )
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
            "var": None,
            "cvar": None,
            "classical_exact": None,
            "alpha": None,
            "delta": None,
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
        """確率・リスク推定を実行し Application Output を返す。

        ``mode`` に応じて単一推定 / 複数閾値 / VaR・CVaR 経路へ振り分ける。

        Returns
        -------
        dict
            ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``estimated_probability`` / ``confidence_interval``
            - ``estimation_error_bound`` / ``exact_probability`` （参照可能な場合）
            - ``threshold_results`` / ``var`` / ``cvar`` （該当 mode）
            - ``cost_breakdown`` / ``evaluation``

            完全な必須キー一覧は ``self.output_schema``。高レベル
            ``ProbabilityEstimation.solve`` も同じ契約を返す。
        """
        self.assert_valid_input(app_input)
        mode = self._resolve_mode(app_input)
        if mode == "multi_threshold":
            return self.execute_multi_threshold(
                app_input, algorithm=algorithm, **params
            )
        if mode == "var_cvar":
            return execute_var_cvar(self, app_input, algorithm=algorithm, **params)
        return super().execute(app_input, algorithm=algorithm, **params)

    def build_pipeline_model(
        self,
        algorithm: Union[str, Any, None] = None,
        *,
        name: Optional[str] = None,
        algorithm_params: Optional[Dict[str, Any]] = None,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """3階層 Pipeline を生成する。

        ``multi_threshold`` の場合は Parallel Sub-Pipeline + Join + Aggregate の
        宣言的 ``QdPipelineModel`` を返す（任意コードは保存しない）。
        """
        if app_input is not None and self._resolve_mode(app_input) == "multi_threshold":
            return build_multi_threshold_pipeline_model(
                self,
                app_input,
                algorithm,
                name=name,
                algorithm_params=algorithm_params,
            )
        return super().build_pipeline_model(
            algorithm, name=name, algorithm_params=algorithm_params
        )

    def execute_multi_threshold(
        self,
        app_input: Dict[str, Any],
        algorithm: Union[str, Any, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """複数閾値それぞれに独立な IQAE を実行し、同時被覆方針を明示記録する。

        Pipeline 経路（``build_pipeline_model``）と同じ集約ヘルパを再利用する。
        失敗した閾値は ``status="error"`` として残し、全体成功を偽装しない。

        Returns
        -------
        dict
            ``output_schema`` 準拠の Application Output。複数閾値では特に
            ``threshold_results`` / ``simultaneous_coverage`` を参照する。
            必須キーの正本は ``self.output_schema``。
        """
        from qudas.api import solve

        self.assert_valid_input(app_input)
        thresholds = [float(t) for t in app_input["thresholds"]]
        alloc = str(app_input.get("alpha_allocation", "bonferroni"))
        nominal_confidence = float(params.get("confidence", 0.95))
        if isinstance(algorithm, QdAlgorithm):
            nominal_confidence = float(
                algorithm.get_parameters().get("confidence", nominal_confidence)
            )

        coverage = allocate_simultaneous_confidence(
            nominal_confidence, len(thresholds), alloc
        )
        per_conf = float(coverage["effective_per_threshold_confidence"])

        eff_alg = self.default_algorithm if algorithm is None else algorithm
        threshold_results: List[Dict[str, Any]] = []
        last_ok: Optional[QdExperimentResult] = None

        for thr in thresholds:
            problem = self._build_threshold_problem(
                app_input, thr, name_suffix=f"_tau{thr:g}"
            )
            run_params = dict(params)
            run_params["confidence"] = float(per_conf)
            try:
                if isinstance(eff_alg, QdAlgorithm):
                    alg_run = eff_alg.with_parameters(confidence=float(per_conf))
                    result = solve(problem, alg_run)
                else:
                    result = solve(problem, eff_alg, **run_params)
                if getattr(result, "status", "ok") != "ok":
                    threshold_results.append(
                        failed_threshold_row(
                            thr,
                            message=str(
                                getattr(result, "message", None)
                                or f"status={result.status!r}"
                            ),
                            confidence_level=per_conf,
                        )
                    )
                    continue
                single = self._build_output(result, problem, app_input=app_input)
                single["evaluation"] = build_common_evaluation(result)
                threshold_results.append(
                    threshold_row_from_single_output(
                        single, threshold=float(thr), status="ok"
                    )
                )
                last_ok = result
            except Exception as exc:  # noqa: BLE001
                threshold_results.append(
                    failed_threshold_row(
                        thr,
                        message=str(exc),
                        confidence_level=per_conf,
                    )
                )

        domain = str(app_input.get("domain", "multi_threshold_risk"))
        return aggregate_multi_threshold_results(
            threshold_results,
            domain=domain,
            simultaneous_coverage=coverage,
            last_ok_result=last_ok,
        )


class ProbabilityEstimation:
    """実問題（故障確率・欠品確率・損失確率・期待損失・閾値超過）から開始できる高レベル Application。

    内部では ``ProbabilityEstimationAdapter`` と共通 ``IterativeAmplitudeEstimation`` /
    ``QdPipelineModel`` を再利用し、独立した実行基盤を持たない。

    Examples
    --------
    >>> from qudas.applications import ProbabilityEstimation  # doctest: +SKIP
    >>> app = ProbabilityEstimation(  # doctest: +SKIP
    ...     outcomes=[
    ...         {"label": "ok", "probability": 0.8, "is_event": False},
    ...         {"label": "fault", "probability": 0.2, "is_event": True},
    ...     ],
    ...     domain="failure_probability",
    ... )
    >>> out = app.solve(backend="pennylane", epsilon=0.05, shots=100, seed=42)  # doctest: +SKIP
    >>> out["estimated_probability"]  # doctest: +SKIP
    0.2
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
        alpha: Optional[float] = None,
        delta: Optional[float] = None,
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
        if alpha is not None:
            self.app_input["alpha"] = float(alpha)
        if delta is not None:
            self.app_input["delta"] = float(delta)
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> AmplitudeEstimationProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        """単一閾値は 3 ノード Pipeline、複数閾値は Parallel Sub-Pipeline を返す。"""
        mode = self.adapter._resolve_mode(self.app_input)
        if mode == "multi_threshold":
            eff_alg: Union[QdAlgorithm, str, None]
            if algorithm is not None:
                eff_alg = algorithm
            elif algorithm_params:
                eff_alg = IterativeAmplitudeEstimation(**algorithm_params)
            else:
                eff_alg = "qae.iterative"
            return self.adapter.build_pipeline_model(eff_alg, app_input=self.app_input)
        if mode == "var_cvar":
            return self._build_var_cvar_pipeline_model(algorithm, **algorithm_params)
        eff_alg = (
            algorithm
            if algorithm is not None
            else (
                IterativeAmplitudeEstimation(**algorithm_params)
                if algorithm_params
                else "qae.iterative"
            )
        )
        return self.adapter.build_pipeline_model(eff_alg)

    def _build_var_cvar_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        """宣言的 ``qudas.application.var_cvar`` 単一ノード Pipeline を構築する。"""
        import sys

        import qudas
        from qudas.core.contract import IOLayer
        from qudas.model.provenance import collect_execution_environment
        from qudas.model.schema import SCHEMA_VERSION
        from qudas.pipeline.model import ControlFlowSpec, QdPipelineModel

        if isinstance(algorithm, QdAlgorithm):
            alg_id = algorithm.algorithm_id
            merged = algorithm.get_parameters()
            deps = ["qudas", "scipy"] + list(algorithm.required_dependencies)
        else:
            alg_id = str(algorithm or "qae.iterative")
            merged = dict(algorithm_params)
            deps = ["qudas", "scipy"]
            if merged.get("backend") == "pennylane":
                deps.append("pennylane")
            else:
                deps.extend(["qiskit", "qiskit-aer"])

        alpha = float(self.app_input.get("alpha", 0.95))
        delta = float(self.app_input.get("delta", 0.05))
        env_info = collect_execution_environment(deps)
        model = QdPipelineModel(
            name=f"probability_var_cvar_{alg_id}",
            control_flow=ControlFlowSpec(kind="graph"),
            input_schema=self.adapter.input_contract.to_schema_dict(),
            output_schema=self.adapter.output_contract.to_schema_dict(),
            dependencies=deps,
            execution_requirements={
                "python": ">=3.8",
                "saved_with_python": (
                    f"{sys.version_info.major}.{sys.version_info.minor}."
                    f"{sys.version_info.micro}"
                ),
                "qudas_version": qudas.__version__,
                "schema_version": self.adapter.schema_version,
                "model_schema_version": SCHEMA_VERSION,
                "mode": "var_cvar",
                "alpha": alpha,
                "delta": delta,
                "dependency_versions": env_info["packages"],
            },
            metadata={
                "adapter_id": self.adapter.adapter_id,
                "mode": "var_cvar",
                "three_layer_io": True,
            },
            parameters={"alpha": alpha, "delta": delta},
        )
        model.add_node(
            "var_cvar",
            "qudas.application.var_cvar",
            parameters={
                "algorithm_id": alg_id,
                "algorithm_params": merged,
                "alpha": alpha,
                "delta": delta,
                "adapter_id": self.adapter.adapter_id,
            },
            input_contract=self.adapter.input_contract,
            output_contract=self.adapter.output_contract,
            metadata={"layer": IOLayer.APPLICATION.value, "mode": "var_cvar"},
        )
        return model

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """共通 3 階層 Pipeline (Application -> Problem -> Algorithm -> Application Output) で実行する。

        ``algorithm is None`` のとき ``**params`` は ``IterativeAmplitudeEstimation(**params)``
        に渡る（例: ``backend`` / ``epsilon`` / ``shots`` / ``seed``）。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``estimated_probability`` / ``confidence_interval``
            - ``estimation_error_bound`` / ``exact_probability`` （参照可能な場合）
            - ``threshold_results`` / ``var`` / ``cvar`` （該当 mode）
            - ``cost_breakdown`` / ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> from qudas.applications import ProbabilityEstimation  # doctest: +SKIP
        >>> app = ProbabilityEstimation(  # doctest: +SKIP
        ...     outcomes=[
        ...         {"label": "ok", "probability": 0.8, "is_event": False},
        ...         {"label": "fault", "probability": 0.2, "is_event": True},
        ...     ],
        ...     domain="failure_probability",
        ... )
        >>> out = app.solve(  # doctest: +SKIP
        ...     backend="pennylane", epsilon=0.05, shots=100, seed=42
        ... )
        >>> out["estimated_probability"]  # doctest: +SKIP
        0.2
        """
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = (
                IterativeAmplitudeEstimation(**params)
                if params
                else IterativeAmplitudeEstimation()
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
        return self.adapter.execute_multi_threshold(
            app_input, algorithm=algorithm, **params
        )


__all__ = [
    "SUPPORTED_RISK_DOMAINS",
    "SUPPORTED_RISK_MODES",
    "ProbabilityEstimationAdapter",
    "ProbabilityEstimation",
]
