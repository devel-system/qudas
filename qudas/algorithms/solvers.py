"""組み込み Algorithm クラス群（ClassicalExact / DimodExact / QAOA）。

既存の `qudas.algorithm` の Spec / Package / Registry / Runner を再利用し、
型注釈・IDE 補完・厳格なパラメータ検証・状態分離を提供する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

from qudas.algorithm import (
    solvers as _builtin_specs,
)  # noqa: F401 — Spec / Runner 登録を保証

from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_float,
    _check_positive_int,
    register_algorithm_class,
)


@register_algorithm_class
class ClassicalExact(QdAlgorithm):
    """小規模バイナリ問題向けの古典全探索アルゴリズム（`classical.exact`）。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` は変数名 → 0/1 の割当 dict
    （例: ``{'x0': 1, 'x1': 0, ...}``）。目的値は ``problem_objective``。

    Examples
    --------
    >>> from qudas.algorithms import ClassicalExact
    >>> from qudas.problem import MaxCutProblem
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> result = ClassicalExact().run(problem)
    >>> result.status, result.problem_objective, result.solution
    ('ok', 2.0, {'x0': 1, 'x1': 0, 'x2': 0})
    """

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
    """dimod ExactSolver を用いた QUBO 厳密アニーリングアルゴリズム（`annealing.dimod_exact`）。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` は変数名 → 0/1 の割当 dict。
    目的値は ``problem_objective`` （QUBO エネルギーは ``minimized_energy``）。

    Examples
    --------
    >>> from qudas.algorithms import DimodExact  # doctest: +SKIP
    >>> from qudas.problem import MaxCutProblem  # doctest: +SKIP
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])  # doctest: +SKIP
    >>> result = DimodExact().run(problem)  # doctest: +SKIP
    >>> result.status, result.problem_objective, result.solution  # doctest: +SKIP
    ('ok', 2.0, {'x0': 1, 'x1': 0, 'x2': 0})
    """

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
    """Qiskit / PennyLane 両対応の QAOA (``qaoa.qiskit``)。

    ``QdAlgorithmIR`` を介して Qiskit と PennyLane で同一の Ising ハミルトニアン・
    回路構造（初期 ``|+>^n`` 状態、各層 ``exp(-i gamma H_C)`` と ``exp(-i beta H_M)``）を
    共有し、有限ショット測定（``expectation_mode="shots"``）または厳密期待値
    （``expectation_mode="exact"``）により最適化する。

    Parameters
    ----------
    p : int, default=1
        QAOA 回路のレイヤー数（1 以上の整数）。
    shots : int, default=512
        測定ショット数（1 以上の整数）。
    opt_steps : int, default=20
        古典パラメータ更新ステップ数（1 以上の整数）。
    lr : float, default=0.4
        ``optimizer="finite_diff"`` 時の学習率（正の有限実数）。
    seed : int | None, default=None
        乱数シード（0 以上の整数または None）。
    backend : str, default="qiskit"
        実行 Gate SDK（``"qiskit"`` または ``"pennylane"``）。
    expectation_mode : str, default="shots"
        期待値評価モード（``"shots"`` または ``"exact"``）。
    optimizer : str, default="finite_diff"
        古典最適化器（``"finite_diff"``, ``"cobyla"``, ``"powell"``, ``"nelder-mead"``, ``"spsa"``）。
    init_params : Sequence[float] | None, default=None
        初期パラメータ ``[gamma_0..gamma_{p-1}, beta_0..beta_{p-1}]`` （長さ ``2*p``）。
    problem_scope : str, default="maxcut"
        対象問題の互換範囲（``"maxcut"`` 既定、または ``"general_qubo"`` で
        小規模 Knapsack / TSP / BinaryOptimization も許可）。
    max_qubits : int, default=12
        シミュレーションを許可する最大量子ビット数（既定 12）。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` は変数名 → 0/1 の割当 dict。
    収束履歴などは ``raw``。目的値は ``problem_objective``。

    Examples
    --------
    >>> from qudas.algorithms import QAOA  # doctest: +SKIP
    >>> from qudas.problem import MaxCutProblem  # doctest: +SKIP
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])  # doctest: +SKIP
    >>> result = QAOA(  # doctest: +SKIP
    ...     p=1, shots=256, opt_steps=5, seed=42, backend="qiskit", expectation_mode="exact"
    ... ).run(problem)
    >>> result.status, result.problem_objective, result.solution  # doctest: +SKIP
    ('ok', 2.0, {'x0': 1, 'x1': 0, 'x2': 0})
    """

    algorithm_id = "qaoa.qiskit"
    name = "QAOA (Qiskit / PennyLane)"
    version = "0.2.0"
    description = (
        "Gate-based QAOA supporting Qiskit and PennyLane backends via shared "
        "QUBO->Ising Hamiltonian and QdAlgorithmIR circuit representation."
    )
    compatible_problems = ("maxcut",)
    conditional_problems = ("knapsack", "tsp", "binary_optimization")
    support_conditions = {
        "knapsack": (
            "problem_scope='general_qubo'; total qubits (items + capacity slack) "
            "<= max_qubits (default 12)"
        ),
        "tsp": (
            "problem_scope='general_qubo'; N <= 3 cities (9 qubits) and "
            "<= max_qubits (default 12); N >= 4 is rejected"
        ),
        "binary_optimization": (
            "problem_scope='general_qubo'; number of qubits <= max_qubits (default 12)"
        ),
    }
    required_dependencies = ("qiskit", "qiskit-aer", "numpy")
    required_dependencies_by_backend = {
        "qiskit": ("qiskit", "qiskit-aer", "numpy"),
        "pennylane": ("pennylane", "numpy"),
    }
    backend_requirements = ("gate", "qiskit")
    required_problem_attrs = ("evaluate", "nodes", "edges", "cut_value")
    io_semantics = {"bit_order": "little_endian"}
    pipeline_step_type_id = "qudas.algorithm.qaoa_qiskit"

    _ALLOWED_KEYS = frozenset(
        {
            "p",
            "shots",
            "opt_steps",
            "lr",
            "seed",
            "backend",
            "expectation_mode",
            "optimizer",
            "init_params",
            "problem_scope",
            "max_qubits",
        }
    )

    def __init__(
        self,
        p: int = 1,
        shots: int = 512,
        opt_steps: int = 20,
        lr: float = 0.4,
        seed: Optional[int] = None,
        backend: str = "qiskit",
        expectation_mode: str = "shots",
        optimizer: str = "finite_diff",
        init_params: Optional[Sequence[float]] = None,
        problem_scope: str = "maxcut",
        max_qubits: Optional[int] = None,
    ) -> None:
        super().__init__(
            p=p,
            shots=shots,
            opt_steps=opt_steps,
            lr=lr,
            seed=seed,
            backend=backend,
            expectation_mode=expectation_mode,
            optimizer=optimizer,
            init_params=(list(init_params) if init_params is not None else None),
            problem_scope=problem_scope,
            max_qubits=max_qubits,
        )
        deps = []
        if self.backend == "pennylane":
            deps = ["pennylane", "numpy"]
            self.backend_requirements = ("gate", "pennylane")
        else:
            deps = (
                ["qiskit", "qiskit-aer", "numpy"]
                if self.expectation_mode == "shots"
                else ["qiskit", "numpy"]
            )
            self.backend_requirements = ("gate", "qiskit")
        if self.optimizer in ("cobyla", "powell", "nelder-mead"):
            deps.append("scipy")
        self.required_dependencies = tuple(deps)
        if self.problem_scope == "general_qubo":
            self.compatible_problems = (
                "maxcut",
                "knapsack",
                "tsp",
                "binary_optimization",
            )
            self.required_problem_attrs = ("evaluate", "to_model", "reevaluate")
        else:
            self.compatible_problems = ("maxcut",)
            self.required_problem_attrs = ("evaluate", "nodes", "edges", "cut_value")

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

    @property
    def backend(self) -> str:
        return str(self._parameters["backend"])

    @property
    def expectation_mode(self) -> str:
        return str(self._parameters["expectation_mode"])

    @property
    def optimizer(self) -> str:
        return str(self._parameters["optimizer"])

    @property
    def init_params(self) -> Optional[Tuple[float, ...]]:
        val = self._parameters.get("init_params")
        return tuple(float(x) for x in val) if val is not None else None

    @property
    def problem_scope(self) -> str:
        return str(self._parameters["problem_scope"])

    @property
    def max_qubits(self) -> Optional[int]:
        val = self._parameters["max_qubits"]
        return int(val) if val is not None else None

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
        backend = str(params.get("backend", "qiskit")).lower()
        if backend not in ("qiskit", "pennylane"):
            raise ValueError(
                f"backend must be 'qiskit' or 'pennylane', got {backend!r}"
            )
        expectation_mode = str(params.get("expectation_mode", "shots")).lower()
        if expectation_mode not in ("shots", "exact"):
            raise ValueError(
                f"expectation_mode must be 'shots' or 'exact', got {expectation_mode!r}"
            )
        optimizer = str(params.get("optimizer", "finite_diff")).lower()
        if optimizer not in ("finite_diff", "cobyla", "powell", "nelder-mead", "spsa"):
            raise ValueError(
                "optimizer must be one of ('finite_diff', 'cobyla', 'powell', 'nelder-mead', 'spsa'), "
                f"got {optimizer!r}"
            )
        raw_init = params.get("init_params", None)
        norm_init: Optional[list] = None
        if raw_init is not None:
            if not isinstance(raw_init, (list, tuple)):
                raise TypeError("init_params must be a sequence of floats or None")
            norm_init = []
            for v in raw_init:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise TypeError("init_params elements must be numeric")
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError("init_params elements must be finite")
                norm_init.append(fv)
            if len(norm_init) != 2 * p:
                raise ValueError(
                    f"init_params must have length 2*p={2 * p}, got {len(norm_init)}"
                )
        problem_scope = str(params.get("problem_scope", "maxcut")).lower()
        if problem_scope not in ("maxcut", "general_qubo"):
            raise ValueError(
                f"problem_scope must be 'maxcut' or 'general_qubo', got {problem_scope!r}"
            )
        raw_mq = params.get("max_qubits", None)
        max_qubits = (
            None if raw_mq is None else _check_positive_int("max_qubits", raw_mq)
        )
        return {
            "p": p,
            "shots": shots,
            "opt_steps": opt_steps,
            "lr": lr,
            "seed": seed,
            "backend": backend,
            "expectation_mode": expectation_mode,
            "optimizer": optimizer,
            "init_params": norm_init,
            "problem_scope": problem_scope,
            "max_qubits": max_qubits,
        }


@register_algorithm_class
class SimulatedAnnealing(QdAlgorithm):
    """dwave-neal を用いたシミュレーテッド・アニーリング（`annealing.simulated_annealing`）。

    Parameters
    ----------
    num_reads : int, default=100
        サンプル取得回数（1 以上の整数）。
    num_sweeps : int, default=1000
        1 サンプルあたりのスイープ回数（1 以上の整数）。
    beta_range : Sequence[float] | None, default=None
        逆温度範囲 ``(beta_min, beta_max)``。未指定時は neal の自動スケジュールを使用。
    seed : int | None, default=None
        乱数シード（0 以上の整数または None）。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` は変数名 → 0/1 の割当 dict。
    目的値は ``problem_objective`` （QUBO エネルギーは ``minimized_energy``）。

    Examples
    --------
    >>> from qudas.algorithms import SimulatedAnnealing  # doctest: +SKIP
    >>> from qudas.problem import MaxCutProblem  # doctest: +SKIP
    >>> problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])  # doctest: +SKIP
    >>> result = SimulatedAnnealing(num_reads=50, seed=0).run(problem)  # doctest: +SKIP
    >>> result.status, result.problem_objective, result.solution  # doctest: +SKIP
    ('ok', 2.0, {'x0': 0, 'x1': 0, 'x2': 1})
    """

    algorithm_id = "annealing.simulated_annealing"
    name = "Simulated Annealing (dwave-neal)"
    version = "0.1.0"
    description = (
        "Heuristic simulated annealing for QUBO using neal.SimulatedAnnealingSampler."
    )
    compatible_problems = ("maxcut", "knapsack", "tsp", "binary_optimization")
    required_dependencies = ("dimod", "dwave-neal")
    backend_requirements = ("annealing", "dimod", "neal")
    required_problem_attrs = ("evaluate", "to_model", "reevaluate")
    pipeline_step_type_id = "qudas.algorithm.runner"

    _ALLOWED_KEYS = frozenset({"num_reads", "num_sweeps", "beta_range", "seed"})

    def __init__(
        self,
        num_reads: int = 100,
        num_sweeps: int = 1000,
        beta_range: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            num_reads=num_reads,
            num_sweeps=num_sweeps,
            beta_range=list(beta_range) if beta_range is not None else None,
            seed=seed,
        )

    @property
    def num_reads(self) -> int:
        return int(self._parameters["num_reads"])

    @property
    def num_sweeps(self) -> int:
        return int(self._parameters["num_sweeps"])

    @property
    def beta_range(self) -> Optional[Tuple[float, float]]:
        br = self._parameters.get("beta_range")
        if br is None:
            return None
        return (float(br[0]), float(br[1]))

    @property
    def seed(self) -> Optional[int]:
        return self._parameters["seed"]

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"SimulatedAnnealing received unknown parameters: {unknown} "
                f"(allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        num_reads = _check_positive_int("num_reads", params.get("num_reads", 100))
        num_sweeps = _check_positive_int("num_sweeps", params.get("num_sweeps", 1000))
        seed = _check_optional_seed(params.get("seed", None))
        raw_beta = params.get("beta_range", None)
        norm_beta = None
        if raw_beta is not None:
            if not isinstance(raw_beta, (list, tuple)) or len(raw_beta) != 2:
                raise ValueError(
                    "beta_range must be a 2-element sequence (beta_min, beta_max)"
                )
            b0, b1 = raw_beta
            if (
                isinstance(b0, bool)
                or isinstance(b1, bool)
                or not isinstance(b0, (int, float))
                or not isinstance(b1, (int, float))
            ):
                raise TypeError("beta_range elements must be numeric")
            f0, f1 = float(b0), float(b1)
            if not (math.isfinite(f0) and math.isfinite(f1)) or f0 <= 0.0 or f0 > f1:
                raise ValueError(
                    f"beta_range must satisfy 0 < beta_min <= beta_max < inf, got {raw_beta!r}"
                )
            norm_beta = [f0, f1]
        return {
            "num_reads": num_reads,
            "num_sweeps": num_sweeps,
            "beta_range": norm_beta,
            "seed": seed,
        }


__all__ = [
    "ClassicalExact",
    "DimodExact",
    "QAOA",
    "SimulatedAnnealing",
]
