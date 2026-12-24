"""FMQA (Factorization Machine with Quantum Annealing) ハイブリッド最適化アルゴリズム (`fmqa.hybrid`)。

処理フロー（共通 3 階層 I/O + 既存 Annealing IR / Sampler / Pipeline を再利用）:
    Initial Dataset (X, y)
      -> Factorization Machine Training (L2 正則化付き 2 次 FM、NumPy/SciPy 完結)
      -> QUBO Construction (`QdAnnealingIR` へ厳密変換、定数項 w_0 を厳密保存)
      -> Annealing / Sampling (`simulated_annealing` / `dimod_exact` / `random_search`)
      -> Black-Box Candidate Evaluation (`BlackBoxBinaryProblem.evaluate_binary`)
      -> Dataset Update
      -> Iteration & Stopping Criteria (`max_iterations`, `patience`, `target_value`)
      -> `QdExperimentResult` (収束履歴・代理モデル係数・QUBO 定数項検証・資源)

設計原則:
- 既存の `QdAlgorithm` / `QdAnnealingIR` / `QdExperimentResult` / `QdPipelineModel` を再利用する。
- 実行状態（学習済み FM 係数や更新データセット）はインスタンスへ残さず、設定と状態を分離する。
- Sampler 単体の性能と FMQA ハイブリッド全体の価値を混同しない。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from qudas.algorithm.registry import register_algorithm
from qudas.algorithm.runners import _build_runner_provenance, register_runner
from qudas.annealing.ir import QdAnnealingIR
from qudas.problem.blackbox import BlackBoxBinaryProblem
from qudas.result.common import QdExperimentResult, ResourceInfo, Timer, TimingBreakdown

from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_float,
    _check_positive_int,
    register_algorithm_class,
)

SUPPORTED_FMQA_SAMPLERS = ("simulated_annealing", "dimod_exact", "random_search")


class FactorizationMachineSurrogate:
    """2 次 Factorization Machine 代理モデル（バイナリ変数 ``x in {0, 1}^d`` 向け）。

    数式::

        y_hat(x) = w0 + sum_i w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j
                 = w0 + x @ w + 0.5 * sum_f ((x @ V)^2 - (x^2 @ V^2))

    ``x_i in {0, 1}`` のため QUBO ``(Q, offset)`` への変換は::

        offset = w0
        Q[(i, i)] = w_i
        Q[(i, j)] = <v_i, v_j>   (i < j)

    であり、全割当て ``x in {0, 1}^d`` で ``y_hat(x) == E_QUBO(x) + offset`` が厳密成立する。
    """

    def __init__(
        self,
        num_features: int,
        *,
        latent_dim: int = 4,
        l2_reg: float = 1e-2,
        seed: Optional[int] = None,
    ) -> None:
        self.d = int(num_features)
        self.k = int(latent_dim)
        self.l2_reg = float(l2_reg)
        rng = np.random.default_rng(seed)
        self.w0: float = 0.0
        self.w: np.ndarray = np.zeros(self.d, dtype=float)
        self.V: np.ndarray = rng.normal(0.0, 0.1, size=(self.d, self.k))

    def _unpack(self, theta: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        w0 = float(theta[0])
        w = theta[1 : 1 + self.d]
        V = theta[1 + self.d :].reshape(self.d, self.k)
        return w0, w, V

    def _pack(self, w0: float, w: np.ndarray, V: np.ndarray) -> np.ndarray:
        return np.concatenate([[float(w0)], w.ravel(), V.ravel()])

    @staticmethod
    def _predict_with_params(
        X: np.ndarray, w0: float, w: np.ndarray, V: np.ndarray
    ) -> np.ndarray:
        linear = w0 + X @ w
        xv = X @ V
        x2v2 = (X * X) @ (V * V)
        quad = 0.5 * np.sum(xv * xv - x2v2, axis=1)
        return linear + quad

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            return self._predict_with_params(X_arr[None, :], self.w0, self.w, self.V)[
                0:1
            ]
        return self._predict_with_params(X_arr, self.w0, self.w, self.V)

    def fit(
        self, X: np.ndarray, y: np.ndarray, *, max_opt_iter: int = 120
    ) -> Dict[str, float]:
        """L2 正則化付き MSE を L-BFGS-B の解析勾配で最小化して FM パラメータを学習する。"""
        from scipy.optimize import minimize

        X_f = np.asarray(X, dtype=float)
        y_f = np.asarray(y, dtype=float)
        n = float(X_f.shape[0])
        self.w0 = float(np.mean(y_f))
        theta0 = self._pack(self.w0, self.w, self.V)
        reg = self.l2_reg
        d, k = self.d, self.k

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w0, w, V = self._unpack(theta)
            xv = X_f @ V  # (n, k)
            x2 = X_f * X_f
            preds = w0 + X_f @ w + 0.5 * np.sum(xv * xv - x2 @ (V * V), axis=1)
            err = preds - y_f  # (n,)
            mse = float(np.mean(err * err))
            loss = mse + reg * (float(np.sum(w * w)) + float(np.sum(V * V)))

            scale = 2.0 / n
            g_w0 = scale * float(np.sum(err))
            g_w = scale * (X_f.T @ err) + 2.0 * reg * w
            # d/dV_{i,f} [0.5 * ((X@V)_{s,f}^2 - sum_j X_{s,j}^2 V_{j,f}^2)]
            # = X_{s,i} * (X@V)_{s,f} - X_{s,i}^2 * V_{i,f}
            # 乗算 err_s を足し合わせると:
            # X^T @ (err[:, None] * xv) - ((err @ x2)[:, None] * V)
            g_V = (
                scale * (X_f.T @ (err[:, None] * xv) - ((err @ x2)[:, None] * V))
                + 2.0 * reg * V
            )
            return loss, self._pack(g_w0, g_w, g_V)

        res = minimize(
            loss_and_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(max_opt_iter)},
        )
        self.w0, self.w, self.V = self._unpack(res.x)
        final_preds = self.predict(X_f)
        final_mse = float(np.mean((final_preds - y_f) ** 2))
        return {"train_mse": final_mse, "train_loss": float(res.fun)}

    def to_annealing_ir(
        self, variable_names: Optional[Sequence[str]] = None
    ) -> QdAnnealingIR:
        """学習済み FM 代理モデルを定数項 w0 を厳密保存した ``QdAnnealingIR`` へ変換する。"""
        names = (
            list(variable_names)
            if variable_names is not None
            else [f"x_{i}" for i in range(self.d)]
        )
        qubo: Dict[Tuple[str, str], float] = {}
        for i in range(self.d):
            wi = float(self.w[i])
            if abs(wi) > 1e-15:
                qubo[(names[i], names[i])] = wi
        gram = self.V @ self.V.T
        for i in range(self.d):
            for j in range(i + 1, self.d):
                qij = float(gram[i, j])
                if abs(qij) > 1e-15:
                    qubo[(names[i], names[j])] = qij
        return QdAnnealingIR(qubo=qubo, offset=float(self.w0))


def _evaluate_ir_energy(
    ir: QdAnnealingIR, bits: Sequence[int], names: Sequence[str]
) -> float:
    """QdAnnealingIR の QUBO + offset エネルギーを独立評価する。"""
    assign = {name: int(b) for name, b in zip(names, bits)}
    total = float(ir.offset)
    for (u, v), coeff in ir.qubo.items():
        total += float(coeff) * assign[u] * assign[v]
    return total


def _sample_qubo_candidates(
    ir: QdAnnealingIR,
    variable_names: Sequence[str],
    *,
    sampler: str,
    num_reads: int,
    seed: Optional[int],
) -> Tuple[List[Tuple[int, ...]], str]:
    """QdAnnealingIR から最小エネルギー順のユニーク候補リストを生成する。"""
    d = len(variable_names)
    if sampler in ("simulated_annealing", "dimod_exact"):
        import dimod

        bqm = ir.to_dimod_bqm()
        # 係数が 0 で BQM に含まれない変数も明示登録して次元を保持
        for name in variable_names:
            if name not in bqm.variables:
                bqm.add_variable(name, 0.0)

        if sampler == "dimod_exact":
            if d > 14:
                raise ValueError(
                    f"dimod_exact sampler supports num_variables <= 14, got {d}"
                )
            ss = dimod.ExactSolver().sample(bqm)
            backend_name = "dimod_exact"
        else:
            import neal

            sa = neal.SimulatedAnnealingSampler()
            kwargs: Dict[str, Any] = {"num_reads": int(num_reads)}
            if seed is not None:
                kwargs["seed"] = int(seed)
            ss = sa.sample(bqm, **kwargs)
            backend_name = "dwave_neal_sa"

        ranked: List[Tuple[float, Tuple[int, ...]]] = []
        seen: Set[Tuple[int, ...]] = set()
        for sample, energy in ss.data(["sample", "energy"]):
            vec = tuple(int(sample.get(name, 0)) for name in variable_names)
            if vec not in seen:
                seen.add(vec)
                ranked.append((float(energy), vec))
        ranked.sort(key=lambda t: t[0])
        return [vec for _, vec in ranked], backend_name

    if sampler == "random_search":
        rng = np.random.default_rng(seed)
        ranked = []
        seen = set()
        for _ in range(max(num_reads, 32)):
            vec = tuple(int(v) for v in rng.integers(0, 2, size=d))
            if vec not in seen:
                seen.add(vec)
                ranked.append((_evaluate_ir_energy(ir, vec, variable_names), vec))
        ranked.sort(key=lambda t: t[0])
        return [vec for _, vec in ranked], "classical_random_search"

    raise ValueError(
        f"Unsupported FMQA sampler: {sampler!r} (expected one of {SUPPORTED_FMQA_SAMPLERS})"
    )


@register_runner("fmqa.hybrid")
def run_fmqa(
    problem: Any, params: Dict[str, Any], package: Any = None
) -> QdExperimentResult:
    """FMQA ハイブリッドパイプライン Runner。"""
    if (
        not isinstance(problem, BlackBoxBinaryProblem)
        or getattr(problem, "problem_id", None) != "blackbox_binary"
    ):
        raise ValueError(
            "fmqa.hybrid requires BlackBoxBinaryProblem "
            f"(problem_id='blackbox_binary'), got {type(problem).__name__}"
        )
    prob_errors = problem.validate()
    if prob_errors:
        raise ValueError("Invalid BlackBoxBinaryProblem: " + "; ".join(prob_errors))

    timer = Timer()
    latent_dim = int(params.get("latent_dim", 4))
    l2_reg = float(params.get("l2_reg", 1e-2))
    initial_samples = int(params.get("initial_samples", 8))
    max_iterations = int(params.get("max_iterations", 15))
    patience = int(params.get("patience", 6))
    target_value = params.get("target_value", None)
    sampler = str(params.get("sampler", "simulated_annealing")).lower()
    num_reads = int(params.get("num_reads", 50))
    seed = params.get("seed", None)

    rng = np.random.default_rng(seed)
    d = problem.num_variables
    names = list(problem.variable_names)

    # 1. 初期データセット構築（状態はローカルに分離）
    evaluated: Dict[Tuple[int, ...], float] = {}
    X_list: List[List[int]] = []
    y_min_list: List[float] = []
    y_orig_list: List[float] = []

    def record_candidate(bits: Sequence[int]) -> Tuple[float, float]:
        key = tuple(int(b) for b in bits)
        orig_y = problem.evaluate_binary(key)
        min_y = orig_y if problem.sense == "minimize" else -orig_y
        evaluated[key] = orig_y
        X_list.append(list(key))
        y_min_list.append(min_y)
        y_orig_list.append(orig_y)
        return orig_y, min_y

    if problem.initial_X is not None:
        for idx, row in enumerate(problem.initial_X):
            key = tuple(int(v) for v in row)
            if key in evaluated:
                continue
            if problem.initial_y is not None:
                orig_y = float(problem.initial_y[idx])
                min_y = orig_y if problem.sense == "minimize" else -orig_y
                evaluated[key] = orig_y
                X_list.append(list(key))
                y_min_list.append(min_y)
                y_orig_list.append(orig_y)
            else:
                record_candidate(key)

    max_unique = 1 << min(d, 20)
    target_init = min(max(initial_samples, len(X_list)), max_unique)
    attempts = 0
    while len(X_list) < target_init and attempts < target_init * 20:
        attempts += 1
        cand = tuple(int(v) for v in rng.integers(0, 2, size=d))
        if cand not in evaluated:
            record_candidate(cand)

    best_idx = int(np.argmin(y_min_list))
    best_x = list(X_list[best_idx])
    best_y_orig = float(y_orig_list[best_idx])
    best_y_min = float(y_min_list[best_idx])

    history: List[Dict[str, Any]] = []
    no_improve = 0
    stop_reason = "max_iterations_reached"
    backend_used = sampler
    last_fm: Optional[FactorizationMachineSurrogate] = None
    last_ir: Optional[QdAnnealingIR] = None
    max_fm_qubo_mismatch = 0.0

    # 2. FMQA 反復ループ
    for it in range(max_iterations):
        X_arr = np.asarray(X_list, dtype=float)
        y_arr = np.asarray(y_min_list, dtype=float)

        fm_seed = (int(seed) + it * 997) if seed is not None else None
        fm = FactorizationMachineSurrogate(
            num_features=d,
            latent_dim=min(latent_dim, d),
            l2_reg=l2_reg,
            seed=fm_seed,
        )
        fit_info = fm.fit(X_arr, y_arr)
        ir = fm.to_annealing_ir(variable_names=names)
        last_fm = fm
        last_ir = ir

        # FM 代理モデル予測値と QUBO+offset の厳密一致チェック（データセット全体で確認）
        fm_preds_chk = fm.predict(X_arr)
        for sample_vec, fm_pred_chk in zip(X_list, fm_preds_chk):
            ir_energy_chk = _evaluate_ir_energy(ir, sample_vec, names)
            max_fm_qubo_mismatch = max(
                max_fm_qubo_mismatch, abs(float(fm_pred_chk) - ir_energy_chk)
            )

        # Annealing / Sampler による候補生成
        samp_seed = (int(seed) + it * 3571) if seed is not None else None
        candidates, backend_used = _sample_qubo_candidates(
            ir,
            names,
            sampler=sampler,
            num_reads=num_reads,
            seed=samp_seed,
        )

        # 未評価候補を選択（全候補既出の場合は最良候補から 1-bit 反転で探索）
        chosen: Optional[Tuple[int, ...]] = None
        for c in candidates:
            if c not in evaluated:
                chosen = c
                break
        if chosen is None:
            base = candidates[0] if candidates else tuple(best_x)
            for flip_i in rng.permutation(d):
                mut = list(base)
                mut[int(flip_i)] ^= 1
                t_mut = tuple(mut)
                if t_mut not in evaluated:
                    chosen = t_mut
                    break
        if chosen is None:
            stop_reason = "search_space_exhausted"
            break

        surrogate_pred_min = float(fm.predict(np.asarray(chosen, dtype=float))[0])
        cand_orig_y, cand_min_y = record_candidate(chosen)

        improved = cand_min_y < best_y_min - 1e-12
        if improved:
            best_y_min = cand_min_y
            best_y_orig = cand_orig_y
            best_x = list(chosen)
            no_improve = 0
        else:
            no_improve += 1

        history.append(
            {
                "iteration": it,
                "energy": best_y_orig,
                "candidate_objective": cand_orig_y,
                "surrogate_prediction": (
                    surrogate_pred_min
                    if problem.sense == "minimize"
                    else -surrogate_pred_min
                ),
                "surrogate_train_mse": fit_info["train_mse"],
                "qubo_offset": float(ir.offset),
                "dataset_size": len(X_list),
                "improved": improved,
            }
        )

        if target_value is not None:
            if (problem.sense == "minimize" and best_y_orig <= float(target_value)) or (
                problem.sense == "maximize" and best_y_orig >= float(target_value)
            ):
                stop_reason = "target_value_reached"
                break
        if no_improve >= patience:
            stop_reason = "patience_exhausted"
            break

    elapsed = timer.elapsed()
    eff_params = {
        "latent_dim": latent_dim,
        "l2_reg": l2_reg,
        "initial_samples": initial_samples,
        "max_iterations": max_iterations,
        "patience": patience,
        "target_value": target_value,
        "sampler": sampler,
        "num_reads": num_reads,
        "seed": seed,
    }
    selected_vars = [name for name, b in zip(names, best_x) if b == 1]

    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="fmqa.hybrid",
        params=eff_params,
        backend=backend_used,
        backend_capabilities={
            "paradigm": "annealing",
            "hybrid_surrogate": True,
            "requires_qpu": False,
            "sampler": backend_used,
        },
        conversion_path=[
            "blackbox_binary",
            "factorization_machine",
            "annealing_ir(offset_preserved)",
            backend_used,
        ],
        conversion_kind="problem_level",
        dependencies=(
            ("numpy", "scipy", "dimod")
            if sampler != "random_search"
            else ("numpy", "scipy")
        ),
        verification_results={
            "fm_to_qubo_max_energy_mismatch": max_fm_qubo_mismatch,
            "qubo_offset_preserved": True,
            "stop_reason": stop_reason,
        },
        extra={
            "convergence_guarantee": "heuristic_surrogate_blackbox",
            "domain": problem.domain,
            "sampler_role_note": (
                "FMQA combines classical Factorization Machine surrogate learning with "
                "QUBO sampling; overall performance reflects the full hybrid loop, not the sampler alone."
            ),
        },
    )

    solution_payload = {
        "best_binary": best_x,
        "best_assignment": {name: int(b) for name, b in zip(names, best_x)},
        "selected_variables": selected_vars,
        "best_objective": best_y_orig,
        "num_evaluations": len(X_list),
        "num_iterations": len(history),
        "stop_reason": stop_reason,
        "final_qubo_offset": float(last_ir.offset) if last_ir is not None else 0.0,
    }

    return QdExperimentResult(
        solution=solution_payload,
        objective_value=best_y_orig,
        problem_objective=best_y_orig,
        minimized_energy=best_y_min,
        feasibility=True,
        timing=TimingBreakdown(total_s=elapsed, classical_optimize_s=elapsed),
        backend=backend_used,
        algorithm="fmqa.hybrid",
        parameters=eff_params,
        random_seed=seed,
        resources=ResourceInfo(
            num_variables=d,
            num_reads=(num_reads * len(history) if sampler != "dimod_exact" else None),
            extra={
                "num_blackbox_evaluations": len(X_list),
                "num_iterations": len(history),
                "sampler": sampler,
                "latent_dim": min(latent_dim, d),
            },
        ),
        sense=problem.sense,
        message=(
            f"FMQA finished ({stop_reason}, iters={len(history)}, evals={len(X_list)}, "
            f"best={best_y_orig:.4f}, sampler={backend_used})."
        ),
        provenance=prov,
        raw={
            "convergence_history": history,
            "dataset_size_initial": target_init,
            "dataset_size_final": len(X_list),
            "surrogate_summary": (
                {
                    "w0": float(last_fm.w0),
                    "w": [float(v) for v in last_fm.w],
                    "latent_dim": last_fm.k,
                    "qubo_num_terms": len(last_ir.qubo) if last_ir is not None else 0,
                    "qubo_offset": (
                        float(last_ir.offset) if last_ir is not None else 0.0
                    ),
                    "fm_to_qubo_max_mismatch": max_fm_qubo_mismatch,
                }
                if last_fm is not None
                else None
            ),
        },
    )


@register_algorithm_class
class FMQA(QdAlgorithm):
    """Factorization Machine with Quantum Annealing ハイブリッドアルゴリズム (`fmqa.hybrid`)。

    初期データセット → FM 学習 → QUBO (定数項保存) 構築 → アニーリング/サンプリング →
    ブラックボックス評価 → データセット更新 を反復実行する。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` で主に読むキー:

    - ``best_binary`` / ``best_assignment`` / ``selected_variables``
    - ``best_objective`` / ``num_evaluations`` / ``stop_reason``

    目的値は ``problem_objective``。

    Examples
    --------
    ``sampler="random_search"`` はコア依存だけで動く。アニーリング sampler は dimod/neal が必要。

    >>> from qudas.algorithms import FMQA
    >>> from qudas.problem import BlackBoxBinaryProblem
    >>> problem = BlackBoxBinaryProblem(
    ...     num_variables=4,
    ...     evaluator=lambda x: -sum(x),
    ... )
    >>> result = FMQA(
    ...     latent_dim=2, max_iterations=3, sampler="random_search", seed=0
    ... ).run(problem)
    >>> result.status, result.problem_objective, result.solution["best_binary"]
    ('ok', -4.0, [1, 1, 1, 1])
    """

    algorithm_id = "fmqa.hybrid"
    name = "Factorization Machine with Quantum Annealing (FMQA)"
    version = "0.1.0"
    description = (
        "Quantum-classical hybrid black-box binary optimizer combining Factorization Machine "
        "surrogate training, constant-preserving QUBO conversion, and annealing sampling."
    )
    category = "hybrid_annealing"
    compatible_problems = ("blackbox_binary",)
    required_dependencies = ("numpy", "scipy", "dimod", "neal")
    required_dependencies_by_backend = {
        "simulated_annealing": ("numpy", "scipy", "dimod", "neal"),
        "dimod_exact": ("numpy", "scipy", "dimod"),
        "random_search": ("numpy", "scipy"),
    }
    backend_requirements = ("annealing", "classical")
    required_problem_attrs = ("validate", "evaluate_binary", "num_variables")
    problem_data_kind = "blackbox_binary_problem"
    io_semantics = {
        "task": "blackbox_binary_optimization",
        "qubo_offset_preserved": True,
    }
    pipeline_step_type_id = "qudas.algorithm.runner"

    _ALLOWED_KEYS = frozenset(
        {
            "latent_dim",
            "l2_reg",
            "initial_samples",
            "max_iterations",
            "patience",
            "target_value",
            "sampler",
            "num_reads",
            "seed",
        }
    )

    def __init__(
        self,
        latent_dim: int = 4,
        l2_reg: float = 1e-2,
        initial_samples: int = 8,
        max_iterations: int = 15,
        patience: int = 6,
        target_value: Optional[float] = None,
        sampler: str = "simulated_annealing",
        num_reads: int = 50,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            l2_reg=l2_reg,
            initial_samples=initial_samples,
            max_iterations=max_iterations,
            patience=patience,
            target_value=target_value,
            sampler=sampler,
            num_reads=num_reads,
            seed=seed,
        )
        self.required_dependencies = self.dependencies_for_backend(
            str(self._parameters.get("sampler", "simulated_annealing"))
        )

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"FMQA received unknown parameters: {unknown} (allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        latent_dim = _check_positive_int("latent_dim", params.get("latent_dim", 4))
        l2_reg = _check_positive_float("l2_reg", params.get("l2_reg", 1e-2))
        initial_samples = _check_positive_int(
            "initial_samples", params.get("initial_samples", 8)
        )
        max_iterations = _check_positive_int(
            "max_iterations", params.get("max_iterations", 15)
        )
        patience = _check_positive_int("patience", params.get("patience", 6))
        tv = params.get("target_value", None)
        if tv is not None:
            if (
                isinstance(tv, bool)
                or not isinstance(tv, (int, float))
                or not math.isfinite(float(tv))
            ):
                raise ValueError(
                    f"target_value must be finite float or None, got {tv!r}"
                )
            tv = float(tv)
        sampler = str(params.get("sampler", "simulated_annealing")).lower()
        if sampler not in SUPPORTED_FMQA_SAMPLERS:
            raise ValueError(
                f"sampler must be one of {SUPPORTED_FMQA_SAMPLERS}, got {sampler!r}"
            )
        num_reads = _check_positive_int("num_reads", params.get("num_reads", 50))
        seed = _check_optional_seed(params.get("seed", None))
        return {
            "latent_dim": latent_dim,
            "l2_reg": l2_reg,
            "initial_samples": initial_samples,
            "max_iterations": max_iterations,
            "patience": patience,
            "target_value": tv,
            "sampler": sampler,
            "num_reads": num_reads,
            "seed": seed,
        }


FMQA_SPEC = register_algorithm(
    FMQA.build_spec(
        default_parameters={
            "latent_dim": 4,
            "l2_reg": 1e-2,
            "initial_samples": 8,
            "max_iterations": 15,
            "patience": 6,
            "target_value": None,
            "sampler": "simulated_annealing",
            "num_reads": 50,
            "seed": None,
        }
    )
)

__all__ = [
    "FMQA",
    "FMQA_SPEC",
    "SUPPORTED_FMQA_SAMPLERS",
    "FactorizationMachineSurrogate",
    "run_fmqa",
]
