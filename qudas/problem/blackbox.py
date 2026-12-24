"""ブラックボックスバイナリ最適化問題 (`BlackBoxBinaryProblem`)。

FMQA (Factorization Machine with Quantum Annealing) 等の代理モデルベース
量子・古典ハイブリッド最適化アルゴリズムで再利用可能な共通 Problem 定義。

特徴量選択・設計変数最適化・任意シミュレーション評価など、異なるドメインの
ブラックボックス評価関数を同一 Contract 上で扱うことができる。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import QdProblem
from .registry import register_problem


@register_problem("blackbox_binary")
class BlackBoxBinaryProblem(QdProblem):
    """バイナリ変数 x in {0, 1}^d に対するブラックボックス評価問題。"""

    problem_id: str = "blackbox_binary"
    problem_kind: str = "blackbox_binary"

    def __init__(
        self,
        num_variables: int,
        evaluator: Callable[[Sequence[int]], float],
        *,
        sense: str = "minimize",
        initial_X: Optional[Sequence[Sequence[int]]] = None,
        initial_y: Optional[Sequence[float]] = None,
        variable_names: Optional[Sequence[str]] = None,
        name: str = "blackbox_binary",
        domain: str = "generic_blackbox",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.num_variables = int(num_variables)
        self.evaluator = evaluator
        self.sense = str(sense).lower()
        self.initial_X: Optional[np.ndarray] = (
            np.asarray(initial_X, dtype=int) if initial_X is not None else None
        )
        self.initial_y: Optional[np.ndarray] = (
            np.asarray(initial_y, dtype=float) if initial_y is not None else None
        )
        self.variable_names: List[str] = (
            [str(v) for v in variable_names]
            if variable_names is not None
            else [f"x_{i}" for i in range(self.num_variables)]
        )
        self.name = str(name)
        self.domain = str(domain)
        self.metadata: Dict[str, Any] = dict(metadata or {})

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.num_variables < 2:
            errors.append(f"num_variables must be >= 2, got {self.num_variables}")
        if not callable(self.evaluator):
            errors.append("evaluator must be callable")
        if self.sense not in ("minimize", "maximize"):
            errors.append(f"sense must be 'minimize' or 'maximize', got {self.sense!r}")
        if len(self.variable_names) != self.num_variables:
            errors.append(
                f"variable_names length ({len(self.variable_names)}) != num_variables ({self.num_variables})"
            )
        if self.initial_X is not None:
            if (
                self.initial_X.ndim != 2
                or self.initial_X.shape[1] != self.num_variables
            ):
                errors.append(
                    f"initial_X must have shape (n_samples, {self.num_variables}), got {self.initial_X.shape}"
                )
            elif not np.all((self.initial_X == 0) | (self.initial_X == 1)):
                errors.append("initial_X must contain only binary values {0, 1}")
        if self.initial_y is not None:
            if self.initial_X is None:
                errors.append("initial_y provided without initial_X")
            elif (
                self.initial_y.ndim != 1
                or self.initial_y.shape[0] != self.initial_X.shape[0]
            ):
                errors.append("initial_y length must match initial_X rows")
            elif not np.all(np.isfinite(self.initial_y)):
                errors.append("initial_y must contain only finite floats")
        return errors

    def evaluate_binary(self, x: Sequence[int]) -> float:
        """バイナリベクトル x in {0, 1}^d を元問題の符号規約で評価する。"""
        bits = [int(b) for b in x]
        if len(bits) != self.num_variables or any(b not in (0, 1) for b in bits):
            raise ValueError(
                f"Expected binary vector of length {self.num_variables}, got {bits!r}"
            )
        val = float(self.evaluator(bits))
        if not math.isfinite(val):
            raise ValueError(f"BlackBox evaluator returned non-finite value: {val!r}")
        return val

    def evaluate_for_minimization(self, x: Sequence[int]) -> float:
        """内部代理モデル（最小化）用の評価値を返す（maximize 時は符号反転）。"""
        val = self.evaluate_binary(x)
        return val if self.sense == "minimize" else -val

    def evaluate(self, solution: Any) -> Dict[str, Any]:
        """共通 Problem 評価インターフェース。"""
        if isinstance(solution, dict):
            vec = [int(solution.get(name, 0)) for name in self.variable_names]
        else:
            vec = [int(v) for v in solution]
        val = self.evaluate_binary(vec)
        return {
            "objective": val,
            "feasible": True,
            "selected_variables": [
                name for name, b in zip(self.variable_names, vec) if b == 1
            ],
        }

    def exact_brute_force(self) -> Dict[str, Any]:
        """小規模検証用（num_variables <= 14）の全探索厳密解。"""
        if self.num_variables > 14:
            raise ValueError("exact_brute_force is restricted to num_variables <= 14")
        best_x: Optional[List[int]] = None
        best_val: Optional[float] = None
        for mask in range(1 << self.num_variables):
            bits = [(mask >> i) & 1 for i in range(self.num_variables)]
            val = self.evaluate_binary(bits)
            if best_val is None or (
                (self.sense == "minimize" and val < best_val)
                or (self.sense == "maximize" and val > best_val)
            ):
                best_val = val
                best_x = bits
        return {
            "best_binary": best_x,
            "best_objective": float(best_val) if best_val is not None else 0.0,
            "sense": self.sense,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "name": self.name,
            "domain": self.domain,
            "num_variables": self.num_variables,
            "sense": self.sense,
            "variable_names": list(self.variable_names),
            "has_initial_dataset": self.initial_X is not None,
            "num_initial_samples": (
                int(self.initial_X.shape[0]) if self.initial_X is not None else 0
            ),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_feature_selection(
        cls,
        X_data: Sequence[Sequence[float]],
        y_target: Sequence[float],
        *,
        feature_names: Optional[Sequence[str]] = None,
        sparsity_penalty: float = 0.05,
        name: str = "feature_selection_blackbox",
    ) -> "BlackBoxBinaryProblem":
        """特徴量選択ブラックボックス問題（リッジ回帰交差予測誤差 + スパース性ペナルティ最小化）を構築する。"""
        X_mat = np.asarray(X_data, dtype=float)
        y_vec = np.asarray(y_target, dtype=float)
        if X_mat.ndim != 2 or X_mat.shape[0] < 4:
            raise ValueError("X_data must be 2D with at least 4 samples")
        n_samples, d = X_mat.shape
        split = max(2, int(round(0.7 * n_samples)))
        X_tr, X_va = X_mat[:split], X_mat[split:]
        y_tr, y_va = y_vec[:split], y_vec[split:]
        y_var = float(np.var(y_va)) + 1e-8

        def _eval_subset(bits: Sequence[int]) -> float:
            idx = [i for i, b in enumerate(bits) if b == 1]
            if not idx:
                return 10.0
            A = X_tr[:, idx]
            # Ridge regression (閉形式、外部依存なし・決定的)
            gram = A.T @ A + 1e-3 * np.eye(len(idx))
            coef = np.linalg.solve(gram, A.T @ y_tr)
            pred = X_va[:, idx] @ coef
            mse = float(np.mean((y_va - pred) ** 2)) / y_var
            return mse + float(sparsity_penalty) * (len(idx) / float(d))

        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feat_{i}" for i in range(d)]
        )
        return cls(
            num_variables=d,
            evaluator=_eval_subset,
            sense="minimize",
            variable_names=names,
            name=name,
            domain="feature_selection",
            metadata={
                "sparsity_penalty": float(sparsity_penalty),
                "num_samples": n_samples,
            },
        )


__all__ = ["BlackBoxBinaryProblem"]
