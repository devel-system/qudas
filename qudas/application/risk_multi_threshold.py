"""複数閾値リスク評価の共通集約・Pipeline 構築（複製 Runtime なし）。

設計:
- 各閾値は既存の ``threshold_exceedance`` 3 階層 Sub-Pipeline で評価する。
- Parallel / Join で束ね、集約 Step で同時被覆方針と資源を統合する。
- Bonferroni 配分は「事前に確定した有限個の閾値」に対する同時被覆候補であり、
  VaR / CVaR の分位点保証には自動ではならない。
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from qudas.algorithms.base import QdAlgorithm
from qudas.core.contract import DataContract, IOLayer
from qudas.result.common import QdExperimentResult

from .base import (
    ApplicationValidationError,
    build_common_evaluation,
)

_UNSUPPORTED_METRICS = ["VaR", "CVaR"]


def allocate_simultaneous_confidence(
    nominal_confidence: float,
    num_thresholds: int,
    policy: str = "bonferroni",
) -> Dict[str, Any]:
    """全体失敗確率を有限閾値集合へ配分する。

    Bonferroni: ``alpha_i = alpha / n`` → 各閾値の名目信頼度
    ``1 - (1 - nominal) / n``。これにより各単一 IQAE が
    ``alpha_i`` を守れば、和事象で全体失敗確率 ≤ α が従う
    （独立でも従属でも成立する保守的上界）。
    """
    if num_thresholds < 1:
        raise ApplicationValidationError(
            "num_thresholds must be >= 1 for simultaneous confidence allocation"
        )
    if not (0.0 < float(nominal_confidence) < 1.0):
        raise ApplicationValidationError(
            f"nominal_confidence must be in (0, 1), got {nominal_confidence!r}"
        )
    alloc = str(policy or "bonferroni")
    n = int(num_thresholds)
    nominal = float(nominal_confidence)
    alpha = 1.0 - nominal
    if alloc == "bonferroni":
        per_conf = 1.0 - (alpha / float(n))
        note = (
            "Bonferroni split of the nominal alpha across a pre-fixed finite "
            "threshold set. Joint coverage of the vector of threshold-exceedance "
            "CIs is targeted at the nominal level under independent IQAE runs, "
            "but this does NOT certify VaR/CVaR quantile inversion."
        )
    elif alloc == "none":
        per_conf = nominal
        note = (
            "No multiplicity correction: each threshold CI is reported at the "
            "nominal single-estimation confidence. Do NOT interpret the collection "
            "as jointly covering at the same nominal level."
        )
    else:
        raise ApplicationValidationError(
            f"alpha_allocation must be 'bonferroni' or 'none', got {alloc!r}"
        )
    return {
        "policy": alloc,
        "nominal_confidence": nominal,
        "effective_per_threshold_confidence": float(per_conf),
        "num_thresholds": n,
        "note": note,
    }


def _sum_optional_ints(values: Sequence[Any]) -> Optional[int]:
    present = [int(v) for v in values if v is not None]
    if not present:
        return None
    return int(sum(present))


def _max_optional_ints(values: Sequence[Any]) -> Optional[int]:
    present = [int(v) for v in values if v is not None]
    if not present:
        return None
    return int(max(present))


def _sum_optional_floats(values: Sequence[Any]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(sum(present))


def threshold_row_from_single_output(
    single: Dict[str, Any],
    *,
    threshold: float,
    status: str = "ok",
    message: Optional[str] = None,
) -> Dict[str, Any]:
    """単一閾値 Application Output から multi_threshold 行を構築する。"""
    return {
        "threshold": float(threshold),
        "status": str(status),
        "message": message,
        "exact_probability": single.get("exact_probability"),
        "classical_exact_probability": single.get(
            "classical_exact_probability", single.get("exact_probability")
        ),
        "estimated_probability": single.get("estimated_probability"),
        "confidence_interval": single.get("confidence_interval"),
        "estimation_error_bound": single.get("estimation_error_bound"),
        "confidence_level": single.get("confidence_level"),
        "absolute_error": single.get("absolute_error"),
        "exact_within_ci": single.get("exact_within_ci"),
        "classical_monte_carlo_comparison": single.get(
            "classical_monte_carlo_comparison"
        ),
        "statistical_audit_per_threshold": single.get("statistical_audit"),
        "cost_breakdown": single.get("cost_breakdown"),
        "evaluation": single.get("evaluation"),
    }


def failed_threshold_row(
    threshold: float,
    *,
    message: str,
    confidence_level: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "threshold": float(threshold),
        "status": "error",
        "message": str(message),
        "exact_probability": None,
        "classical_exact_probability": None,
        "estimated_probability": None,
        "confidence_interval": None,
        "estimation_error_bound": None,
        "confidence_level": confidence_level,
        "absolute_error": None,
        "exact_within_ci": False,
        "classical_monte_carlo_comparison": None,
        "statistical_audit_per_threshold": None,
        "cost_breakdown": None,
        "evaluation": None,
    }


def aggregate_cost_breakdowns(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """閾値ごとの cost を集計する。

    注意: State Preparation の回路生成コスト（gate count / depth）は各閾値で
    同じ分布を再利用しても「生成回数」としては閾値数分記録され得るが、
    これは実行ショット数・Oracle Queries とは別軸である。混同しない。
    """
    costs = [
        r.get("cost_breakdown")
        for r in rows
        if isinstance(r.get("cost_breakdown"), dict)
    ]
    evals = [r.get("evaluation") for r in rows if isinstance(r.get("evaluation"), dict)]
    timings = [
        (e.get("timing") or {}) for e in evals if isinstance(e.get("timing"), dict)
    ]
    return {
        "num_thresholds": len(rows),
        "num_successful_thresholds": sum(1 for r in rows if r.get("status") == "ok"),
        "num_failed_thresholds": sum(1 for r in rows if r.get("status") != "ok"),
        "total_oracle_queries_sum": _sum_optional_ints(
            [(c or {}).get("total_oracle_queries") for c in costs]
        ),
        "total_shots_sum": _sum_optional_ints(
            [(c or {}).get("total_shots") for c in costs]
        ),
        "num_circuits_executed_sum": _sum_optional_ints(
            [(c or {}).get("num_circuits_executed") for c in costs]
        ),
        "max_circuit_depth_across_thresholds": _max_optional_ints(
            [(c or {}).get("max_circuit_depth") for c in costs]
        ),
        "max_gate_count_across_thresholds": _max_optional_ints(
            [(c or {}).get("max_gate_count") for c in costs]
        ),
        "state_prep_gate_count_reported_per_threshold": [
            (c or {}).get("state_prep_gate_count") for c in costs
        ],
        "state_prep_note": (
            "state_prep_gate_count is a circuit-construction metric reported per "
            "threshold run; summing it does not mean the state was prepared that "
            "many extra times beyond circuit executions / shots."
        ),
        "wall_time_sum": _sum_optional_floats([t.get("wall_time") for t in timings]),
        "per_threshold": [r.get("cost_breakdown") for r in rows],
    }


def aggregate_multi_threshold_results(
    threshold_results: Sequence[Dict[str, Any]],
    *,
    domain: str,
    simultaneous_coverage: Dict[str, Any],
    last_ok_result: Optional[QdExperimentResult] = None,
) -> Dict[str, Any]:
    """閾値ごとの結果を共通 Application Output に集約する。

    失敗・欠損がある場合は成功結果として偽装しない:
    - ``overall_status`` が ``partial_failure`` / ``error``
    - ``exact_within_ci`` は全成功かつ全て CI 内のときのみ True
    """
    rows = [dict(r) for r in threshold_results]
    if not rows:
        raise ApplicationValidationError("threshold_results must be non-empty")

    ok_rows = [r for r in rows if r.get("status", "ok") == "ok"]
    failed_rows = [r for r in rows if r.get("status", "ok") != "ok"]
    if not failed_rows:
        overall_status = "ok"
    elif ok_rows:
        overall_status = "partial_failure"
    else:
        overall_status = "error"

    first_ok = ok_rows[0] if ok_rows else rows[0]
    thresholds = [float(r["threshold"]) for r in rows]
    exact_within = (
        bool(ok_rows)
        and all(bool(r.get("exact_within_ci")) for r in ok_rows)
        and not failed_rows
    )

    evaluation: Dict[str, Any]
    if last_ok_result is not None:
        evaluation = build_common_evaluation(last_ok_result)
    elif ok_rows and isinstance(ok_rows[-1].get("evaluation"), dict):
        evaluation = dict(ok_rows[-1]["evaluation"])
    else:
        evaluation = {
            "algorithm": None,
            "backend": None,
            "timing": {},
            "resources": {},
        }
    evaluation = dict(evaluation)
    evaluation["overall_status"] = overall_status
    evaluation["num_successful_thresholds"] = len(ok_rows)
    evaluation["num_failed_thresholds"] = len(failed_rows)

    return {
        "domain": str(domain),
        "mode": "multi_threshold",
        "overall_status": overall_status,
        "estimated_probability": first_ok.get("estimated_probability"),
        "confidence_interval": first_ok.get("confidence_interval"),
        "estimation_error_bound": first_ok.get("estimation_error_bound"),
        "confidence_level": simultaneous_coverage.get(
            "effective_per_threshold_confidence"
        ),
        "exact_probability": first_ok.get("exact_probability"),
        "classical_exact_probability": first_ok.get("classical_exact_probability"),
        "absolute_error": first_ok.get("absolute_error"),
        "exact_within_ci": exact_within,
        "threshold": None,
        "thresholds": thresholds,
        "threshold_results": rows,
        "simultaneous_coverage": dict(simultaneous_coverage),
        "estimated_expected_loss": None,
        "expected_loss_ci": None,
        "exact_expected_loss": None,
        "payoff_normalization": None,
        "classical_monte_carlo_comparison": first_ok.get(
            "classical_monte_carlo_comparison"
        ),
        "statistical_audit": {
            "scope": "per_threshold_independent_iqae",
            "simultaneous_policy": simultaneous_coverage.get("policy"),
            "overall_status": overall_status,
            "note": (
                "Each threshold uses an independent IQAE run. "
                "Single-amplitude martingale guarantees transfer to the joint "
                "threshold-exceedance vector only under the recorded alpha "
                "allocation (e.g. Bonferroni on a pre-fixed finite set). "
                "They do not automatically transfer to VaR/CVaR quantile inversion."
            ),
        },
        "cost_breakdown": aggregate_cost_breakdowns(rows),
        "unsupported_metrics": list(_UNSUPPORTED_METRICS),
        "evaluation": evaluation,
    }


def _resolve_algorithm_for_pipeline(
    algorithm: Union[QdAlgorithm, str, None],
    algorithm_params: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any], Any, Any, List[str], Dict[str, Any]]:
    """Pipeline ノード用に algorithm_id / params / contracts を解決する。"""
    from qudas.algorithms.amplitude_estimation import IterativeAmplitudeEstimation
    from qudas.core.contract import make_experiment_result_contract

    alg_params = dict(algorithm_params or {})
    deps: List[str] = ["qudas", "scipy"]

    if algorithm is None:
        algorithm = (
            IterativeAmplitudeEstimation(**alg_params)
            if alg_params
            else IterativeAmplitudeEstimation()
        )

    if isinstance(algorithm, QdAlgorithm):
        if alg_params:
            algorithm = algorithm.with_parameters(**alg_params)
        alg_id = algorithm.algorithm_id
        merged = algorithm.get_parameters()
        alg_in = algorithm.io_contract.input_contract
        alg_out = algorithm.io_contract.output_contract
        for d in algorithm.required_dependencies:
            if d not in deps:
                deps.append(d)
        backend_cap = {
            "algorithm_id": alg_id,
            "supported_problems": list(algorithm.compatible_problems),
            "required_dependencies": list(algorithm.required_dependencies),
        }
        backend_val = getattr(algorithm, "backend", None)
        if isinstance(backend_val, str) and backend_val:
            backend_cap["required_backend"] = backend_val
        return alg_id, merged, alg_in, alg_out, deps, backend_cap

    if isinstance(algorithm, str):
        from qudas.algorithm.registry import get_algorithm
        from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY
        from qudas.core.contract import make_problem_input_contract

        spec = get_algorithm(algorithm)
        alg_id = spec.algorithm_id
        merged = dict(spec.parameters)
        merged.update(alg_params)
        alg_cls = ALGORITHM_CLASS_REGISTRY.get(alg_id)
        alg_inst = None
        if alg_cls is not None:
            try:
                alg_inst = alg_cls(**merged)
            except Exception:  # noqa: BLE001
                alg_inst = alg_cls()
        if alg_inst is not None:
            alg_in = alg_inst.io_contract.input_contract
            alg_out = alg_inst.io_contract.output_contract
            for d in alg_inst.required_dependencies:
                if d not in deps:
                    deps.append(d)
            compat = list(alg_inst.compatible_problems)
            req_deps = list(alg_inst.required_dependencies)
            backend_val = getattr(alg_inst, "backend", None)
        else:
            alg_in = make_problem_input_contract(spec.compatible_problems or ["*"])
            alg_out = make_experiment_result_contract()
            for d in spec.required_dependencies:
                if d not in deps:
                    deps.append(d)
            compat = list(spec.compatible_problems)
            req_deps = list(spec.required_dependencies)
            backend_val = None
        backend_cap = {
            "algorithm_id": alg_id,
            "supported_problems": compat,
            "required_dependencies": req_deps,
        }
        if isinstance(backend_val, str) and backend_val:
            backend_cap["required_backend"] = backend_val
        return alg_id, merged, alg_in, alg_out, deps, backend_cap

    raise TypeError(
        f"algorithm must be QdAlgorithm or str, got {type(algorithm).__name__}"
    )


def build_multi_threshold_pipeline_model(
    adapter: Any,
    app_input: Dict[str, Any],
    algorithm: Union[QdAlgorithm, str, None] = None,
    *,
    name: Optional[str] = None,
    algorithm_params: Optional[Dict[str, Any]] = None,
) -> Any:
    """複数閾値を Parallel Sub-Pipeline + Join + Aggregate の宣言的 Pipeline にする。"""
    import qudas
    from qudas.model.provenance import collect_execution_environment
    from qudas.model.schema import SCHEMA_VERSION
    from qudas.pipeline.model import ControlFlowSpec, QdPipelineModel
    from qudas.pipeline.typed import TypedPipeline

    adapter.assert_valid_input(app_input)
    thresholds = [float(t) for t in app_input["thresholds"]]
    alloc = str(app_input.get("alpha_allocation", "bonferroni"))

    alg_id, merged_params, alg_in, alg_out, deps, backend_cap = (
        _resolve_algorithm_for_pipeline(algorithm, algorithm_params)
    )
    nominal = float(merged_params.get("confidence", 0.95))
    coverage = allocate_simultaneous_confidence(nominal, len(thresholds), alloc)
    per_conf = float(coverage["effective_per_threshold_confidence"])
    solve_params_base = dict(merged_params)
    solve_params_base["confidence"] = per_conf

    env_info = collect_execution_environment(deps)
    app_c = adapter.input_contract
    out_c = adapter.output_contract
    problem_c = adapter.problem_contract
    result_c = adapter.result_contract

    # 単一閾値 Sub-Pipeline は Adapter 契約をそのまま再利用
    single_in = adapter.input_contract
    single_out = adapter.output_contract
    joined_c = DataContract(
        layer=IOLayer.APPLICATION,
        data_kind="joined_list",
        python_types=(list,),
        role="joined_outputs",
    )

    model = QdPipelineModel(
        name=name or f"{adapter.adapter_id}_multi_threshold_{alg_id}",
        control_flow=ControlFlowSpec(kind="parallel", details={}),
        input_schema=adapter.input_contract.to_schema_dict(),
        output_schema=adapter.output_contract.to_schema_dict(),
        dependencies=deps,
        execution_requirements={
            "python": ">=3.8",
            "saved_with_python": (
                f"{sys.version_info.major}.{sys.version_info.minor}."
                f"{sys.version_info.micro}"
            ),
            "qudas_version": qudas.__version__,
            "schema_version": adapter.schema_version,
            "model_schema_version": SCHEMA_VERSION,
            "contract_schema_version": "1.0.0",
            "dependency_versions": env_info["packages"],
            "adapter_id": adapter.adapter_id,
            "mode": "multi_threshold",
            "alpha_allocation": alloc,
            "nominal_confidence": nominal,
            "effective_per_threshold_confidence": per_conf,
            "thresholds": thresholds,
        },
        backend_capabilities=backend_cap,
        metadata={
            "adapter_id": adapter.adapter_id,
            "problem_id": adapter.problem_id,
            "three_layer_io": True,
            "mode": "multi_threshold",
            "simultaneous_coverage": coverage,
        },
        parameters={
            "thresholds": thresholds,
            "alpha_allocation": alloc,
            "nominal_confidence": nominal,
            "domain": str(app_input.get("domain", "multi_threshold_risk")),
        },
    )

    branch_ids: List[List[str]] = []
    for idx, thr in enumerate(thresholds):
        branch_name = f"thr_{idx}"
        inner = TypedPipeline(
            f"threshold_{idx}",
            input_contract=single_in,
            output_contract=single_out,
        )
        inner.add_step(
            "project",
            "qudas.application.threshold_project",
            parameters={
                "threshold": float(thr),
                "confidence": per_conf,
                "index": idx,
            },
            input_contract=single_in,
            output_contract=single_in,
        )
        encode_params: Dict[str, Any] = {"adapter_id": adapter.adapter_id}
        decode_params: Dict[str, Any] = {"adapter_id": adapter.adapter_id}
        adapter_params = adapter.get_adapter_parameters()
        if adapter_params:
            encode_params["adapter_params"] = dict(adapter_params)
            decode_params["adapter_params"] = dict(adapter_params)
        inner.add_step(
            "encode",
            "qudas.application.encode",
            parameters=encode_params,
            input_contract=adapter.input_contract,
            output_contract=problem_c,
            metadata={"layer": IOLayer.APPLICATION.value},
        )
        inner.add_step(
            "solve",
            "qudas.algorithm.runner",
            parameters={
                "algorithm_id": alg_id,
                "algorithm_params": dict(solve_params_base),
            },
            metadata={"algorithm_id": alg_id, "threshold": float(thr), "index": idx},
            input_contract=alg_in,
            output_contract=alg_out if alg_out is not None else result_c,
        )
        inner.add_step(
            "decode",
            "qudas.application.decode",
            parameters=decode_params,
            input_contract=result_c,
            output_contract=single_out,
            metadata={"layer": IOLayer.APPLICATION.value},
        )
        inner.connect("project", "encode")
        inner.connect("encode", "solve")
        inner.connect("solve", "decode")

        model.add_node(
            branch_name,
            "qudas.subpipeline",
            parameters={"model": inner.model.to_dict()},
            input_contract=single_in,
            output_contract=single_out,
            metadata={"role": "subpipeline", "threshold": float(thr), "index": idx},
        )
        branch_ids.append([branch_name])

    # Parallel runtime は join ノードで終了するため、集約 Step を join 自体に載せる
    model.add_node(
        "aggregate",
        "qudas.application.multi_threshold_aggregate",
        parameters={
            "domain": str(app_input.get("domain", "multi_threshold_risk")),
            "thresholds": thresholds,
            "alpha_allocation": alloc,
            "nominal_confidence": nominal,
            "effective_per_threshold_confidence": per_conf,
            "simultaneous_coverage": coverage,
        },
        input_contract=joined_c,
        output_contract=out_c,
        metadata={
            "role": "join",
            "join": "list",
            "layer": IOLayer.APPLICATION.value,
            "mode": "multi_threshold",
        },
    )
    model.control_flow = ControlFlowSpec(
        kind="parallel",
        details={"branches": branch_ids, "join": "aggregate"},
    )
    # 契約上の入力は adapter の multi_threshold schema
    model.input_schema = adapter.input_contract.to_schema_dict()
    model.output_schema = adapter.output_contract.to_schema_dict()
    _ = app_c  # reserved for future tighter binding
    return model


__all__ = [
    "allocate_simultaneous_confidence",
    "threshold_row_from_single_output",
    "failed_threshold_row",
    "aggregate_cost_breakdowns",
    "aggregate_multi_threshold_results",
    "build_multi_threshold_pipeline_model",
]
