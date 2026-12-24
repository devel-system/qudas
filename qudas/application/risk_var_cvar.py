"""離散有限支持上の古典厳密 / 保証付き VaR・CVaR。

数学仕様は ``docs/architecture/var-cvar-certified-estimation.md`` を正本とする。
保証付き区間は、事前固定支持点格子上の Bonferroni 同時被覆が成立する場合のみ返す。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qudas.algorithms.amplitude_estimation import IterativeAmplitudeEstimation
from qudas.algorithms.base import QdAlgorithm
from qudas.problem.amplitude import AmplitudeEstimationProblem
from qudas.result.common import QdExperimentResult

from .base import ApplicationValidationError, build_common_evaluation
from .risk_multi_threshold import allocate_simultaneous_confidence


def _sorted_support(
    outcomes: Sequence[Dict[str, Any]], value_field: str
) -> Tuple[List[float], List[float]]:
    buckets: Dict[float, float] = {}
    for o in outcomes:
        if value_field in o:
            v = float(o[value_field])
        elif "loss" in o:
            v = float(o["loss"])
        elif "value" in o:
            v = float(o["value"])
        else:
            raise ApplicationValidationError(
                f"outcome missing value field {value_field!r}"
            )
        p = float(o["probability"])
        buckets[v] = buckets.get(v, 0.0) + p
    losses = sorted(buckets.keys())
    probs = [buckets[v] for v in losses]
    return losses, probs


def classical_var(
    losses: Sequence[float], probs: Sequence[float], alpha: float
) -> float:
    """VaR_α = inf{ℓ : F(ℓ) ≥ α} on a finite discrete support."""
    if not (0.0 < float(alpha) < 1.0):
        raise ApplicationValidationError(f"alpha must be in (0,1), got {alpha!r}")
    cdf = 0.0
    for loss, p in zip(losses, probs):
        cdf += float(p)
        if cdf + 1e-15 >= float(alpha):
            return float(loss)
    return float(losses[-1])


def classical_g(
    losses: Sequence[float], probs: Sequence[float], eta: float, alpha: float
) -> float:
    """g(η) = η + 1/(1-α) E[(L-η)_+]."""
    tail = 0.0
    for loss, p in zip(losses, probs):
        excess = max(float(loss) - float(eta), 0.0)
        tail += float(p) * excess
    return float(eta) + tail / (1.0 - float(alpha))


def classical_cvar(
    losses: Sequence[float], probs: Sequence[float], alpha: float
) -> Dict[str, Any]:
    """離散支持上で g を最小化（最適 η は VaR）。"""
    var = classical_var(losses, probs, alpha)
    values = [classical_g(losses, probs, float(eta), alpha) for eta in losses]
    best_idx = min(range(len(values)), key=lambda i: values[i])
    return {
        "var": float(var),
        "cvar": float(values[best_idx]),
        "optimal_eta": float(losses[best_idx]),
        "g_at_support": [
            {"eta": float(losses[i]), "g": float(values[i])} for i in range(len(losses))
        ],
        "note": (
            "Discrete Rockafellar–Uryasev minimization over the loss support. "
            "Not equal to E[L | L > VaR] in general."
        ),
    }


def invert_var_from_cdf_band(
    thresholds: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    alpha: float,
) -> Dict[str, Any]:
    """同時 CDF 帯 [L(t),U(t)] を VaR 区間へ反転する。"""
    t = [float(x) for x in thresholds]
    lo = [float(x) for x in lower]
    hi = [float(x) for x in upper]
    var_lo = None
    var_hi = None
    tol = 1e-9
    for thr, u in zip(t, hi):
        if u + tol >= float(alpha):
            var_lo = thr
            break
    for thr, l in zip(t, lo):
        if l + tol >= float(alpha):
            var_hi = thr
            break
    certified = var_lo is not None and var_hi is not None and var_lo <= var_hi + 1e-15
    return {
        "var_interval": [var_lo, var_hi] if certified else None,
        "var_lower": var_lo,
        "var_upper": var_hi,
        "certified": bool(certified),
        "status": "ok" if certified else "precision_insufficient",
        "note": (
            "Inversion of a simultaneous CDF confidence band on a pre-fixed "
            "finite grid: VaR_lo=inf{t:U(t)>=alpha}, VaR_hi=inf{t:L(t)>=alpha}."
            if certified
            else "CDF band did not uniquely invert to a finite VaR interval."
        ),
    }


def cvar_interval_from_g_bands(
    etas: Sequence[float],
    g_lower: Sequence[float],
    g_upper: Sequence[float],
) -> Dict[str, Any]:
    """同時 g 帯から CVaR 上下界を導出する。"""
    if not etas:
        return {
            "cvar_interval": None,
            "certified": False,
            "status": "precision_insufficient",
        }
    cvar_lo = min(float(x) for x in g_lower)
    cvar_hi = min(float(x) for x in g_upper)
    certified = (
        math.isfinite(cvar_lo) and math.isfinite(cvar_hi) and cvar_lo <= cvar_hi + 1e-9
    )
    return {
        "cvar_interval": [cvar_lo, cvar_hi] if certified else None,
        "cvar_lower": cvar_lo if certified else None,
        "cvar_upper": cvar_hi if certified else None,
        "certified": bool(certified),
        "status": "ok" if certified else "precision_insufficient",
        "argmin_upper_eta": float(
            etas[min(range(len(g_upper)), key=lambda i: g_upper[i])]
        ),
        "note": (
            "For a finite candidate set containing an RU minimizer, "
            "min g_lo <= CVaR <= min g_hi under simultaneous coverage."
        ),
    }


def _estimate_amplitude(
    problem: AmplitudeEstimationProblem,
    algorithm: Any,
    params: Dict[str, Any],
) -> Tuple[QdExperimentResult, Dict[str, Any]]:
    from qudas.api import solve

    if isinstance(algorithm, QdAlgorithm):
        result = solve(problem, algorithm)
    else:
        result = solve(problem, algorithm, **params)
    sol = result.solution if isinstance(result.solution, dict) else {}
    return result, sol


def execute_var_cvar(
    adapter: Any,
    app_input: Dict[str, Any],
    algorithm: Any = None,
    **params: Any,
) -> Dict[str, Any]:
    """離散支持上の古典厳密値 + 保証付き VaR/CVaR（固定格子 Bonferroni）。"""
    adapter.assert_valid_input(app_input)
    outcomes = app_input["outcomes"]
    value_field = str(
        app_input.get("value_field")
        or ("loss" if any("loss" in o for o in outcomes) else "value")
    )
    alpha = float(app_input.get("alpha", params.pop("alpha", 0.95)))
    delta = float(
        app_input.get(
            "delta", params.pop("delta", 1.0 - float(params.get("confidence", 0.95)))
        )
    )
    if "confidence" in params and "delta" not in app_input:
        # confidence = 1 - delta for the joint procedure
        delta = 1.0 - float(params.get("confidence", 1.0 - delta))
    if not (0.0 < alpha < 1.0):
        raise ApplicationValidationError(f"alpha must be in (0,1), got {alpha!r}")
    if not (0.0 < delta < 1.0):
        raise ApplicationValidationError(f"delta must be in (0,1), got {delta!r}")

    losses, probs = _sorted_support(outcomes, value_field)
    classical = classical_cvar(losses, probs, alpha)
    domain = str(app_input.get("domain", "var_cvar_risk"))

    nominal_conf = 1.0 - delta
    # VaR: |T| CDF estimates; CVaR: |T| expectation estimates → total 2|T| tests
    n_tests = 2 * len(losses)
    coverage = allocate_simultaneous_confidence(nominal_conf, n_tests, "bonferroni")
    per_conf = float(coverage["effective_per_threshold_confidence"])

    eff_alg = adapter.default_algorithm if algorithm is None else algorithm
    if isinstance(eff_alg, QdAlgorithm):
        base_params = eff_alg.get_parameters()
        run_alg_factory = lambda: eff_alg.with_parameters(confidence=per_conf)
        run_params: Dict[str, Any] = {}
    else:
        base_params = dict(params)
        run_alg_factory = None
        run_params = dict(params)
        run_params["confidence"] = per_conf

    labels = [
        str(o.get("label", f"loss_{i}"))
        for i, o in enumerate([{"label": f"L={v:g}"} for v in losses])
    ]
    # Rebuild labels from outcomes for state prep: use original outcome order
    # AmplitudeEstimationProblem needs probabilities aligned with payoffs/good_states.
    # Use original outcomes list for state preparation.
    orig_probs = [float(o["probability"]) for o in outcomes]
    orig_values = []
    for o in outcomes:
        if value_field in o:
            orig_values.append(float(o[value_field]))
        elif "loss" in o:
            orig_values.append(float(o["loss"]))
        else:
            orig_values.append(float(o["value"]))
    orig_labels = [str(o.get("label", f"s{i}")) for i, o in enumerate(outcomes)]

    cdf_rows: List[Dict[str, Any]] = []
    g_rows: List[Dict[str, Any]] = []
    last_ok: Optional[QdExperimentResult] = None
    total_queries = 0
    failures = 0

    # --- CDF estimates F(t)=P(L<=t) on support ---
    for thr in losses:
        good = [i for i, v in enumerate(orig_values) if v <= thr + 1e-15]
        problem = AmplitudeEstimationProblem(
            probabilities=orig_probs,
            good_states=good,
            labels=orig_labels,
            name=f"cdf_le_{thr:g}",
            metadata={"mode": "cdf", "threshold": float(thr)},
        )
        try:
            alg = run_alg_factory() if run_alg_factory else eff_alg
            result, sol = _estimate_amplitude(problem, alg, run_params)
            if getattr(result, "status", "ok") != "ok":
                failures += 1
                cdf_rows.append(
                    {
                        "threshold": float(thr),
                        "status": "error",
                        "message": str(getattr(result, "message", "")),
                        "exact_cdf": sum(
                            p
                            for v, p in zip(orig_values, orig_probs)
                            if v <= thr + 1e-15
                        ),
                    }
                )
                continue
            last_ok = result
            q = (result.resources.extra or {}).get("total_oracle_queries") or 0
            total_queries += int(q)
            exact = float(sol.get("exact_probability", 0.0))
            ci = [float(x) for x in sol["confidence_interval"]]
            cdf_rows.append(
                {
                    "threshold": float(thr),
                    "status": "ok",
                    "exact_cdf": exact,
                    "estimated_cdf": float(sol["estimated_probability"]),
                    "confidence_interval": ci,
                    "confidence_level": float(sol.get("confidence_level", per_conf)),
                    "exact_within_ci": bool(sol.get("exact_within_ci", False)),
                    "cost_breakdown": {
                        "total_oracle_queries": int(q),
                        "total_shots": result.resources.shots,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            cdf_rows.append(
                {
                    "threshold": float(thr),
                    "status": "error",
                    "message": str(exc),
                    "exact_cdf": sum(
                        p for v, p in zip(orig_values, orig_probs) if v <= thr + 1e-15
                    ),
                }
            )

    # --- g(η) via E[(L-η)_+] ---
    for eta in losses:
        payoffs = [max(v - float(eta), 0.0) for v in orig_values]
        problem = AmplitudeEstimationProblem(
            probabilities=orig_probs,
            payoffs=payoffs,
            labels=orig_labels,
            name=f"cvar_g_{eta:g}",
            metadata={"mode": "cvar_g", "eta": float(eta), "alpha": alpha},
        )
        try:
            alg = run_alg_factory() if run_alg_factory else eff_alg
            result, sol = _estimate_amplitude(problem, alg, run_params)
            if getattr(result, "status", "ok") != "ok":
                failures += 1
                g_rows.append(
                    {
                        "eta": float(eta),
                        "status": "error",
                        "message": str(getattr(result, "message", "")),
                        "exact_g": classical_g(losses, probs, float(eta), alpha),
                    }
                )
                continue
            last_ok = result
            q = (result.resources.extra or {}).get("total_oracle_queries") or 0
            total_queries += int(q)
            # expected value CI from IQAE solution
            est_ev = sol.get("estimated_expected_value")
            ev_ci = sol.get("expected_value_ci")
            if est_ev is None or ev_ci is None:
                # fallback via normalization
                norm = sol.get("payoff_normalization") or {}
                lo_p, hi_p = [float(x) for x in sol["confidence_interval"]]
                pmin = float(norm.get("payoff_min", 0.0))
                pmax = float(norm.get("payoff_max", 1.0))
                scale = pmax - pmin
                est_ev = pmin + scale * float(sol["estimated_probability"])
                ev_ci = [pmin + scale * lo_p, pmin + scale * hi_p]
            g_hat = float(eta) + float(est_ev) / (1.0 - alpha)
            g_lo = float(eta) + float(ev_ci[0]) / (1.0 - alpha)
            g_hi = float(eta) + float(ev_ci[1]) / (1.0 - alpha)
            g_rows.append(
                {
                    "eta": float(eta),
                    "status": "ok",
                    "exact_g": classical_g(losses, probs, float(eta), alpha),
                    "estimated_g": g_hat,
                    "g_confidence_interval": [g_lo, g_hi],
                    "estimated_excess": float(est_ev),
                    "excess_ci": [float(ev_ci[0]), float(ev_ci[1])],
                    "confidence_level": float(sol.get("confidence_level", per_conf)),
                    "payoff_normalization": sol.get("payoff_normalization"),
                    "cost_breakdown": {
                        "total_oracle_queries": int(q),
                        "total_shots": result.resources.shots,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            g_rows.append(
                {
                    "eta": float(eta),
                    "status": "error",
                    "message": str(exc),
                    "exact_g": classical_g(losses, probs, float(eta), alpha),
                }
            )

    ok_cdf = [r for r in cdf_rows if r.get("status") == "ok"]
    ok_g = [r for r in g_rows if r.get("status") == "ok"]

    var_cert: Dict[str, Any]
    if len(ok_cdf) == len(losses):
        var_cert = invert_var_from_cdf_band(
            [r["threshold"] for r in ok_cdf],
            [r["confidence_interval"][0] for r in ok_cdf],
            [r["confidence_interval"][1] for r in ok_cdf],
            alpha,
        )
        # point estimate via estimated CDF inversion
        point = invert_var_from_cdf_band(
            [r["threshold"] for r in ok_cdf],
            [r["estimated_cdf"] for r in ok_cdf],
            [r["estimated_cdf"] for r in ok_cdf],
            alpha,
        )
        var_point = point.get("var_lower")
    else:
        var_cert = {
            "var_interval": None,
            "certified": False,
            "status": "partial_failure",
            "note": "Missing CDF estimates; certified VaR withheld.",
        }
        var_point = None

    cvar_cert: Dict[str, Any]
    if len(ok_g) == len(losses):
        cvar_cert = cvar_interval_from_g_bands(
            [r["eta"] for r in ok_g],
            [r["g_confidence_interval"][0] for r in ok_g],
            [r["g_confidence_interval"][1] for r in ok_g],
        )
        cvar_point = min(float(r["estimated_g"]) for r in ok_g)
        eta_hat = float(min(ok_g, key=lambda r: float(r["estimated_g"]))["eta"])
    else:
        cvar_cert = {
            "cvar_interval": None,
            "certified": False,
            "status": "partial_failure",
            "note": "Missing g(η) estimates; certified CVaR withheld.",
        }
        cvar_point = None
        eta_hat = None

    if failures == 0:
        overall = "ok"
    elif ok_cdf or ok_g:
        overall = "partial_failure"
    else:
        overall = "error"

    evaluation = (
        build_common_evaluation(last_ok)
        if last_ok is not None
        else {"algorithm": None, "backend": None, "timing": {}, "resources": {}}
    )
    evaluation = dict(evaluation)
    evaluation["overall_status"] = overall

    # Top-level schema-compatible fields (probability-like)
    first_cdf = ok_cdf[0] if ok_cdf else {}
    return {
        "domain": domain,
        "mode": "var_cvar",
        "overall_status": overall,
        "alpha": alpha,
        "delta": delta,
        "risk_level_alpha": alpha,
        "statistical_failure_probability_delta": delta,
        "estimated_probability": first_cdf.get("estimated_cdf"),
        "confidence_interval": first_cdf.get("confidence_interval"),
        "estimation_error_bound": None,
        "confidence_level": per_conf,
        "exact_probability": first_cdf.get("exact_cdf"),
        "classical_exact_probability": first_cdf.get("exact_cdf"),
        "absolute_error": None,
        "exact_within_ci": all(bool(r.get("exact_within_ci")) for r in ok_cdf)
        and failures == 0,
        "threshold": classical["var"],
        "thresholds": list(losses),
        "threshold_results": None,
        "simultaneous_coverage": {
            **coverage,
            "num_tests": n_tests,
            "components": ["cdf_on_support", "g_on_support"],
            "note": (
                coverage["note"]
                + " Applied to the union of CDF and g(η) IQAE calls on the "
                "pre-fixed loss support. Adaptive threshold search is out of scope."
            ),
        },
        "var": {
            "exact": classical["var"],
            "estimate": var_point,
            "certified_interval": var_cert.get("var_interval"),
            "certified": bool(var_cert.get("certified")),
            "status": var_cert.get("status"),
            "inversion": var_cert,
            "cdf_rows": cdf_rows,
        },
        "cvar": {
            "exact": classical["cvar"],
            "estimate": cvar_point,
            "optimal_eta_exact": classical["optimal_eta"],
            "optimal_eta_estimate": eta_hat,
            "certified_interval": cvar_cert.get("cvar_interval"),
            "certified": bool(cvar_cert.get("certified")),
            "status": cvar_cert.get("status"),
            "band": cvar_cert,
            "g_rows": g_rows,
            "definition": "rockafellar_uryasev_min_g",
            "not_conditional_tail_expectation": True,
        },
        "classical_exact": classical,
        "estimated_expected_loss": None,
        "expected_loss_ci": None,
        "exact_expected_loss": None,
        "payoff_normalization": None,
        "classical_monte_carlo_comparison": None,
        "statistical_audit": {
            "scope": "fixed_support_bonferroni_var_cvar",
            "alpha_risk_level": alpha,
            "delta_failure_probability": delta,
            "per_test_confidence": per_conf,
            "num_iqae_calls_planned": n_tests,
            "guarantee_doc": "docs/architecture/var-cvar-certified-estimation.md",
            "overall_status": overall,
        },
        "cost_breakdown": {
            "num_support_points": len(losses),
            "total_oracle_queries_sum": total_queries,
            "num_failed_iqae_calls": failures,
            "state_prep_note": (
                "State-preparation circuit metrics are per IQAE call; "
                "do not equate construction cost with execution shots."
            ),
        },
        "unsupported_metrics": [],
        "evaluation": evaluation,
    }


__all__ = [
    "classical_var",
    "classical_cvar",
    "classical_g",
    "invert_var_from_cdf_band",
    "cvar_interval_from_g_bands",
    "execute_var_cvar",
]
