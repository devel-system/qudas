"""Provenance・実行環境メタデータ収集と再現性検証（Checkpoint 5）。

再現性の4区分:
- ``exact``: 同一入力・決定的な計算で解・目的値・制約充足が厳密一致。
- ``numerical``: 解または評価値が浮動小数点誤差許容範囲（atol/rtol）内で一致。
- ``statistical``: 確率的アルゴリズムの結果が統計的許容範囲（標準誤差・信頼区間等）に収まる。
- ``unreproducible`` / ``unverified``: 必要条件不足・実行失敗・環境不整合・非再現。
"""

from __future__ import annotations

from enum import Enum
import importlib.metadata
import math
import platform
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schema import SCHEMA_VERSION

_DEFAULT_TRACKED_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "scipy",
    "dimod",
    "qiskit",
    "qiskit-aer",
    "networkx",
    "PuLP",
    "matplotlib",
    "pyqubo",
    "amplify",
)

_SECRET_KEYS = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "password",
        "secret",
        "access_token",
        "private_key",
        "amplify_token",
        "ibm_token",
        "openai_api_key",
        "auth_token",
        "bearer_token",
        "client_secret",
    }
)

_SECRET_KEY_SUFFIXES = (
    "_token",
    "_api_key",
    "_apikey",
    "_password",
    "_secret",
    "_private_key",
)


def _is_secret_key(key: str) -> bool:
    k = str(key).strip().lower()
    if k in _SECRET_KEYS:
        return True
    return any(k.endswith(suf) for suf in _SECRET_KEY_SUFFIXES)


class ReproducibilityStatus(str, Enum):
    EXACT = "exact"
    NUMERICAL = "numerical"
    STATISTICAL = "statistical"
    UNREPRODUCIBLE = "unreproducible"
    UNVERIFIED = "unverified"


def find_secret_paths(obj: Any, prefix: str = "") -> List[str]:
    """辞書・リスト構造から秘密情報キーを再帰的に検出する。"""
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if _is_secret_key(key_str):
                found.append(path)
            else:
                found.extend(find_secret_paths(v, path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            found.extend(find_secret_paths(item, f"{prefix}[{idx}]"))
    return found


def sanitize_parameters(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """パラメータ辞書から秘密情報キーを除外・拒否検査用に正規化する。"""
    if not params:
        return {}
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if _is_secret_key(str(k)):
            clean[str(k)] = "[REDACTED]"
        elif isinstance(v, dict):
            clean[str(k)] = sanitize_parameters(v)
        else:
            clean[str(k)] = v
    return clean


_PKG_VERSION_CACHE: Dict[str, Optional[str]] = {}


def _get_pkg_version(dist_name: str) -> Optional[str]:
    if dist_name in _PKG_VERSION_CACHE:
        return _PKG_VERSION_CACHE[dist_name]
    aliases = {
        "pulp": ("PuLP", "pulp"),
        "PuLP": ("PuLP", "pulp"),
        "qiskit_aer": ("qiskit-aer", "qiskit_aer"),
        "qiskit-aer": ("qiskit-aer", "qiskit_aer"),
        "dwave-neal": ("dwave-neal", "neal"),
        "neal": ("dwave-neal", "neal"),
    }
    candidates = aliases.get(dist_name, (dist_name, dist_name.replace("_", "-")))
    found: Optional[str] = None
    for name in candidates:
        try:
            found = importlib.metadata.version(name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001
            continue
    _PKG_VERSION_CACHE[dist_name] = found
    return found


def collect_execution_environment(
    dependencies: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """現在の Python / Qudas / SDK バージョン等の実行環境情報を収集する（秘密情報は含めない）。"""
    import qudas

    pkg_names: List[str] = list(_DEFAULT_TRACKED_PACKAGES)
    for dep in dependencies or ():
        if dep and dep not in pkg_names and dep != "qudas":
            pkg_names.append(str(dep))

    packages: Dict[str, Optional[str]] = {}
    for name in pkg_names:
        ver = _get_pkg_version(name)
        if ver is not None or (dependencies and name in dependencies):
            packages[name] = ver

    return {
        "qudas_version": getattr(qudas, "__version__", "unknown"),
        "schema_version": SCHEMA_VERSION,
        "contract_schema_version": "1.0.0",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "python_implementation": platform.python_implementation(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
    }


def _close_values(
    a: Optional[float], b: Optional[float], *, atol: float, rtol: float
) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)


def _exact_values(a: Optional[float], b: Optional[float]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return float(a) == float(b)


def _solutions_equal(sol_a: Any, sol_b: Any) -> bool:
    if type(sol_a) is not type(sol_b) and not (
        isinstance(sol_a, (int, float)) and isinstance(sol_b, (int, float))
    ):
        return sol_a == sol_b
    if isinstance(sol_a, dict):
        if set(sol_a.keys()) != set(sol_b.keys()):
            return False
        return all(_solutions_equal(sol_a[k], sol_b[k]) for k in sol_a)
    if isinstance(sol_a, list):
        if len(sol_a) != len(sol_b):
            return False
        return all(_solutions_equal(x, y) for x, y in zip(sol_a, sol_b))
    if isinstance(sol_a, float) or isinstance(sol_b, float):
        return float(sol_a) == float(sol_b)
    return sol_a == sol_b


def _solutions_close(sol_a: Any, sol_b: Any, *, atol: float, rtol: float) -> bool:
    if isinstance(sol_a, dict) and isinstance(sol_b, dict):
        if set(sol_a.keys()) != set(sol_b.keys()):
            return False
        return all(
            _solutions_close(sol_a[k], sol_b[k], atol=atol, rtol=rtol) for k in sol_a
        )
    if isinstance(sol_a, list) and isinstance(sol_b, list):
        if len(sol_a) != len(sol_b):
            return False
        return all(
            _solutions_close(x, y, atol=atol, rtol=rtol) for x, y in zip(sol_a, sol_b)
        )
    if (
        isinstance(sol_a, (int, float))
        and isinstance(sol_b, (int, float))
        and not (isinstance(sol_a, bool) or isinstance(sol_b, bool))
    ):
        return math.isclose(float(sol_a), float(sol_b), rel_tol=rtol, abs_tol=atol)
    return sol_a == sol_b


def verify_result_reproducibility(
    reference: Any,
    candidate: Any,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
    statistical_trials: Optional[Sequence[Any]] = None,
    statistical_z: float = 3.0,
    require_same_problem: bool = True,
) -> Dict[str, Any]:
    """2 つの ``QdExperimentResult`` （および任意で統計試行群）の再現性を検証・分類する。

    注意:

    - ``seed`` が一致していても、実測結果（解・目的値・エネルギー・制約充足）が
      一致しなければ再現されたとは判定しない。
    - ``reference`` または ``candidate`` がエラー終了（ ``status != "ok"`` ）の場合は
      ``unreproducible`` と判定し失敗情報を返す。
    """
    ref_prov = dict(getattr(reference, "provenance", None) or {})
    cand_prov = dict(getattr(candidate, "provenance", None) or {})

    ref_fp = ref_prov.get("problem_fingerprint")
    cand_fp = cand_prov.get("problem_fingerprint")
    ref_pid = ref_prov.get("problem_id")
    cand_pid = cand_prov.get("problem_id")

    condition_checks: Dict[str, Any] = {
        "algorithm_match": getattr(reference, "algorithm", None)
        == getattr(candidate, "algorithm", None),
        "backend_match": getattr(reference, "backend", None)
        == getattr(candidate, "backend", None),
        "problem_id_match": (
            (ref_pid == cand_pid)
            if (ref_pid is not None and cand_pid is not None)
            else None
        ),
        "problem_fingerprint_match": (
            (ref_fp == cand_fp)
            if (ref_fp is not None and cand_fp is not None)
            else None
        ),
        "seed_match": (
            getattr(reference, "random_seed", None)
            == getattr(candidate, "random_seed", None)
            if (
                getattr(reference, "random_seed", None) is not None
                or getattr(candidate, "random_seed", None) is not None
            )
            else None
        ),
        "shots_match": (
            reference.resources.shots == candidate.resources.shots
            if (
                reference.resources.shots is not None
                or candidate.resources.shots is not None
            )
            else None
        ),
        "qudas_version_ref": (ref_prov.get("environment") or {}).get("qudas_version"),
        "qudas_version_cand": (cand_prov.get("environment") or {}).get("qudas_version"),
    }

    if (
        getattr(reference, "status", "ok") != "ok"
        or getattr(candidate, "status", "ok") != "ok"
    ):
        return {
            "reproducibility": ReproducibilityStatus.UNREPRODUCIBLE.value,
            "reproduced": False,
            "reason": "execution_failed",
            "condition_checks": condition_checks,
            "failure": {
                "reference_status": getattr(reference, "status", None),
                "reference_message": getattr(reference, "message", ""),
                "candidate_status": getattr(candidate, "status", None),
                "candidate_message": getattr(candidate, "message", ""),
            },
        }

    if require_same_problem:
        if condition_checks["problem_id_match"] is False:
            return {
                "reproducibility": ReproducibilityStatus.UNREPRODUCIBLE.value,
                "reproduced": False,
                "reason": f"problem_id_mismatch ({ref_pid!r} != {cand_pid!r})",
                "condition_checks": condition_checks,
            }
        if condition_checks["problem_fingerprint_match"] is False:
            return {
                "reproducibility": ReproducibilityStatus.UNREPRODUCIBLE.value,
                "reproduced": False,
                "reason": f"problem_fingerprint_mismatch ({ref_fp!r} != {cand_fp!r})",
                "condition_checks": condition_checks,
            }

    obj_exact = _exact_values(reference.problem_objective, candidate.problem_objective)
    obj_close = _close_values(
        reference.problem_objective, candidate.problem_objective, atol=atol, rtol=rtol
    )
    eng_exact = _exact_values(reference.minimized_energy, candidate.minimized_energy)
    eng_close = _close_values(
        reference.minimized_energy, candidate.minimized_energy, atol=atol, rtol=rtol
    )
    feas_match = reference.feasibility == candidate.feasibility
    sol_exact = _solutions_equal(reference.solution, candidate.solution)
    sol_close = _solutions_close(
        reference.solution, candidate.solution, atol=atol, rtol=rtol
    )

    differences = {
        "solution_exact": sol_exact,
        "solution_close": sol_close,
        "objective_exact": obj_exact,
        "objective_close": obj_close,
        "objective_diff": (
            abs(float(reference.problem_objective) - float(candidate.problem_objective))
            if (
                reference.problem_objective is not None
                and candidate.problem_objective is not None
            )
            else None
        ),
        "energy_exact": eng_exact,
        "energy_close": eng_close,
        "feasibility_match": feas_match,
    }

    if sol_exact and obj_exact and eng_exact and feas_match:
        return {
            "reproducibility": ReproducibilityStatus.EXACT.value,
            "reproduced": True,
            "reason": "exact_match",
            "condition_checks": condition_checks,
            "differences": differences,
        }

    if obj_close and eng_close and feas_match and (sol_close or sol_exact):
        return {
            "reproducibility": ReproducibilityStatus.NUMERICAL.value,
            "reproduced": True,
            "reason": "numerical_within_tolerance",
            "atol": atol,
            "rtol": rtol,
            "condition_checks": condition_checks,
            "differences": differences,
        }

    # 統計的再現検査（複数試行群が提供された場合）
    if statistical_trials is not None:
        valid_objs = [
            float(t.problem_objective)
            for t in statistical_trials
            if getattr(t, "status", "ok") == "ok" and t.problem_objective is not None
        ]
        if len(valid_objs) < 2 or reference.problem_objective is None:
            return {
                "reproducibility": ReproducibilityStatus.UNVERIFIED.value,
                "reproduced": False,
                "reason": "insufficient_statistical_trials",
                "condition_checks": condition_checks,
                "differences": differences,
            }
        mean_val = float(statistics.mean(valid_objs))
        std_val = float(statistics.stdev(valid_objs))
        se = std_val / math.sqrt(len(valid_objs))
        ref_val = float(reference.problem_objective)
        tol_band = max(statistical_z * se, atol)
        within_band = abs(ref_val - mean_val) <= tol_band
        within_range = min(valid_objs) - atol <= ref_val <= max(valid_objs) + atol
        stat_ok = bool(within_band or within_range)
        return {
            "reproducibility": (
                ReproducibilityStatus.STATISTICAL.value
                if stat_ok
                else ReproducibilityStatus.UNREPRODUCIBLE.value
            ),
            "reproduced": stat_ok,
            "reason": (
                "within_statistical_tolerance"
                if stat_ok
                else "outside_statistical_tolerance"
            ),
            "statistical": {
                "n_trials": len(valid_objs),
                "mean": mean_val,
                "std": std_val,
                "se": se,
                "min": min(valid_objs),
                "max": max(valid_objs),
                "reference_objective": ref_val,
                "z_threshold": statistical_z,
                "tolerance_band": tol_band,
            },
            "condition_checks": condition_checks,
            "differences": differences,
        }

    return {
        "reproducibility": ReproducibilityStatus.UNREPRODUCIBLE.value,
        "reproduced": False,
        "reason": "result_mismatch",
        "condition_checks": condition_checks,
        "differences": differences,
    }


__all__ = [
    "ReproducibilityStatus",
    "collect_execution_environment",
    "find_secret_paths",
    "sanitize_parameters",
    "verify_result_reproducibility",
]
