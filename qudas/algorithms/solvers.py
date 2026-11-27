"""組み込み Algorithm クラス群（ClassicalExact / DimodExact / QAOA）。

既存の `qudas.algorithm` の Spec / Package / Registry / Runner を再利用し、
型注釈・IDE 補完・厳格なパラメータ検証・状態分離を提供する。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from qudas.algorithm import solvers as _builtin_specs  # noqa: F401 — Spec / Runner 登録を保証

from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_float,
    _check_positive_int,
    register_algorithm_class,
)


@register_algorithm_class
class ClassicalExact(QdAlgorithm):
    """小規模バイナリ問題向けの古典全探索アルゴリズム（`classical.exact`）。"""

    algorithm_id = "classical.exact"
    name = "Classical Exact Enumeration"
    version = "0.1.0"
    description = "Brute-force enumeration for small binary problems (n<=20)."
    compatible_problems = ("maxcut", "knapsack", "tsp", "binary_optimization")
    required_dependencies = ()
    backend_requirements = ("classical",)
    required_problem_attrs = ("evaluate", "classical_brute_force")
    pipeline_step_type_id = "qudas.algorithm.classical_exact"

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        if params:
            unknown = sorted(params.keys())
            raise ValueError(
                f"ClassicalExact accepts no parameters, got unexpected: {unknown}"
            )
        return {}


@register_algorithm_class
class DimodExact(QdAlgorithm):
    """dimod ExactSolver を用いた QUBO 厳密アニーリングアルゴリズム（`annealing.dimod_exact`）。"""

    algorithm_id = "annealing.dimod_exact"
    name = "Annealing via dimod ExactSolver"
    version = "0.1.0"
    description = "QUBO solve using dimod.ExactSolver through QdAnnealingExecutor."
    compatible_problems = ("maxcut", "knapsack", "tsp", "binary_optimization")
    required_dependencies = ("dimod",)
    backend_requirements = ("annealing", "dimod")
    required_problem_attrs = ("evaluate", "to_model", "reevaluate")
    pipeline_step_type_id = "qudas.algorithm.annealing_dimod"

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        if params:
            unknown = sorted(params.keys())
            raise ValueError(
                f"DimodExact accepts no parameters, got unexpected: {unknown}"
            )
        return {}


@register_algorithm_class
class QAOA(QdAlgorithm):
    """MaxCut 向けサンプル QAOA（`qaoa.qiskit` ラッパー）。

    既存の Qiskit Aer サンプル runner をラップした実装であり、
    Farhi et al. (arXiv:1411.4028) の完全な論文再現ではありません。

    Parameters
    ----------
    p : int, default=1
        QAOA 回路のレイヤー数（1 以上の整数）。
    shots : int, default=512
        測定ショット数（1 以上の整数）。
    opt_steps : int, default=20
        古典パラメータ更新ステップ数（1 以上の整数）。
    lr : float, default=0.4
        数値勾配ステップ幅（正の有限実数）。
    seed : int | None, default=None
        乱数シード（0 以上の整数または None）。
    """

    algorithm_id = "qaoa.qiskit"
    name = "QAOA (Qiskit sample)"
    version = "0.1.0"
    description = (
        "Sample QAOA for MaxCut using Qiskit Aer. "
        "This wraps the sample runner and is NOT a faithful paper reproduction."
    )
    compatible_problems = ("maxcut",)
    required_dependencies = ("qiskit", "qiskit-aer")
    backend_requirements = ("gate", "qiskit")
    required_problem_attrs = ("evaluate", "nodes", "edges", "cut_value")
    io_semantics = {"bit_order": "little_endian"}
    pipeline_step_type_id = "qudas.algorithm.qaoa_qiskit"

    _ALLOWED_KEYS = frozenset({"p", "shots", "opt_steps", "lr", "seed"})

    def __init__(
        self,
        p: int = 1,
        shots: int = 512,
        opt_steps: int = 20,
        lr: float = 0.4,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            p=p,
            shots=shots,
            opt_steps=opt_steps,
            lr=lr,
            seed=seed,
        )

    @property
    def p(self) -> int:
        return int(self._parameters["p"])

    @property
    def shots(self) -> int:
        return int(self._parameters["shots"])

    @property
    def opt_steps(self) -> int:
        return int(self._parameters["opt_steps"])

    @property
    def lr(self) -> float:
        return float(self._parameters["lr"])

    @property
    def seed(self) -> Optional[int]:
        return self._parameters["seed"]

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"QAOA received unknown parameters: {unknown} "
                f"(allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        p = _check_positive_int("p", params.get("p", 1))
        shots = _check_positive_int("shots", params.get("shots", 512))
        opt_steps = _check_positive_int("opt_steps", params.get("opt_steps", 20))
        lr = _check_positive_float("lr", params.get("lr", 0.4))
        seed = _check_optional_seed(params.get("seed", None))
        return {
            "p": p,
            "shots": shots,
            "opt_steps": opt_steps,
            "lr": lr,
            "seed": seed,
        }


__all__ = [
    "ClassicalExact",
    "DimodExact",
    "QAOA",
]
