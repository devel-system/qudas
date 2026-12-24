"""量子カーネル計算問題 (`QuantumKernelProblem`)。

組合せ最適化 (`OptimizationProblem`) とは数学的意味が異なるため、
`QdProblem` を継承し、学習データ `X_train` と任意推論データ `X_test`、
およびサンプル順序 (`sample_ids`) を明示的に分離して保持する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .base import QdProblem
from .registry import register_problem


@register_problem("quantum_kernel")
class QuantumKernelProblem(QdProblem):
    """特徴量データに対する量子カーネル行列計算問題。"""

    problem_id: str = "quantum_kernel"
    problem_kind: str = "kernel"
    sense: str = "none"

    def __init__(
        self,
        X_train: Any,
        *,
        X_test: Optional[Any] = None,
        train_sample_ids: Optional[Sequence[str]] = None,
        test_sample_ids: Optional[Sequence[str]] = None,
        feature_names: Optional[Sequence[str]] = None,
        name: str = "quantum_kernel",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._raw_train = X_train
        self._raw_test = X_test
        self.X_train: np.ndarray = np.asarray(X_train, dtype=float)
        self.X_test: Optional[np.ndarray] = (
            np.asarray(X_test, dtype=float) if X_test is not None else None
        )
        n_train = self.X_train.shape[0] if self.X_train.ndim == 2 else 0
        n_test = (
            self.X_test.shape[0]
            if (self.X_test is not None and self.X_test.ndim == 2)
            else 0
        )
        n_feat = self.X_train.shape[1] if self.X_train.ndim == 2 else 0

        self.train_sample_ids: List[str] = (
            [str(s) for s in train_sample_ids]
            if train_sample_ids is not None
            else [f"train_{i}" for i in range(n_train)]
        )
        self.test_sample_ids: Optional[List[str]] = (
            [str(s) for s in test_sample_ids]
            if test_sample_ids is not None
            else (
                [f"test_{i}" for i in range(n_test)]
                if self.X_test is not None
                else None
            )
        )
        self.feature_names: List[str] = (
            [str(f) for f in feature_names]
            if feature_names is not None
            else [f"f{i}" for i in range(n_feat)]
        )
        self.name = str(name)
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @property
    def num_features(self) -> int:
        return int(self.X_train.shape[1]) if self.X_train.ndim == 2 else 0

    @property
    def num_train(self) -> int:
        return int(self.X_train.shape[0]) if self.X_train.ndim == 2 else 0

    @property
    def num_test(self) -> int:
        return (
            int(self.X_test.shape[0])
            if (self.X_test is not None and self.X_test.ndim == 2)
            else 0
        )

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.X_train.ndim != 2:
            return [f"X_train must be 2D, got ndim={self.X_train.ndim}"]
        if self.X_train.shape[0] < 1 or self.X_train.shape[1] < 1:
            errors.append(
                f"X_train must be non-empty 2D array, got shape={self.X_train.shape}"
            )
        if not bool(np.all(np.isfinite(self.X_train))):
            errors.append("X_train contains NaN or Inf values")
        if len(self.train_sample_ids) != self.X_train.shape[0]:
            errors.append(
                f"train_sample_ids length ({len(self.train_sample_ids)}) != X_train rows ({self.X_train.shape[0]})"
            )
        if len(set(self.train_sample_ids)) != len(self.train_sample_ids):
            errors.append("train_sample_ids must be unique")
        if len(self.feature_names) != self.X_train.shape[1]:
            errors.append(
                f"feature_names length ({len(self.feature_names)}) != X_train cols ({self.X_train.shape[1]})"
            )

        if self.X_test is not None:
            if self.X_test.ndim != 2:
                errors.append(f"X_test must be 2D, got ndim={self.X_test.ndim}")
            else:
                if self.X_test.shape[0] < 1:
                    errors.append("X_test must have at least 1 row when provided")
                if self.X_test.shape[1] != self.X_train.shape[1]:
                    errors.append(
                        f"X_test feature dim ({self.X_test.shape[1]}) != X_train feature dim ({self.X_train.shape[1]})"
                    )
                if not bool(np.all(np.isfinite(self.X_test))):
                    errors.append("X_test contains NaN or Inf values")
                if self.test_sample_ids is not None:
                    if len(self.test_sample_ids) != self.X_test.shape[0]:
                        errors.append(
                            f"test_sample_ids length ({len(self.test_sample_ids)}) != X_test rows ({self.X_test.shape[0]})"
                        )
                    elif len(set(self.test_sample_ids)) != len(self.test_sample_ids):
                        errors.append("test_sample_ids must be unique")
        return errors

    def classical_kernel_matrix(
        self,
        *,
        kernel: str = "rbf",
        gamma: Optional[float] = None,
    ) -> Dict[str, Any]:
        """古典カーネル行列（RBF / Linear）を計算し、量子カーネル比較の基準を提供する。"""
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))

        X = self.X_train
        if kernel == "rbf":
            eff_gamma = (
                float(gamma) if gamma is not None else (1.0 / max(self.num_features, 1))
            )
            if not math.isfinite(eff_gamma) or eff_gamma <= 0:
                raise ValueError(f"gamma must be finite > 0, got {gamma!r}")
            sq_dists = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
            k_train = np.exp(-eff_gamma * sq_dists)
            k_test = None
            if self.X_test is not None:
                sq_dists_t = np.sum(
                    (self.X_test[:, None, :] - X[None, :, :]) ** 2, axis=-1
                )
                k_test = np.exp(-eff_gamma * sq_dists_t)
            return {
                "kernel": "rbf",
                "gamma": eff_gamma,
                "train_kernel": k_train,
                "test_kernel": k_test,
            }
        if kernel == "linear":
            k_train = X @ X.T
            k_test = (self.X_test @ X.T) if self.X_test is not None else None
            return {
                "kernel": "linear",
                "train_kernel": k_train,
                "test_kernel": k_test,
            }
        raise ValueError(
            f"Unsupported classical kernel: {kernel!r} (expected 'rbf' or 'linear')"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "sense": self.sense,
            "name": self.name,
            "X_train": self.X_train.tolist(),
            "X_test": self.X_test.tolist() if self.X_test is not None else None,
            "train_sample_ids": list(self.train_sample_ids),
            "test_sample_ids": (
                list(self.test_sample_ids) if self.test_sample_ids is not None else None
            ),
            "feature_names": list(self.feature_names),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuantumKernelProblem":
        return cls(
            X_train=data["X_train"],
            X_test=data.get("X_test"),
            train_sample_ids=data.get("train_sample_ids"),
            test_sample_ids=data.get("test_sample_ids"),
            feature_names=data.get("feature_names"),
            name=str(data.get("name", "quantum_kernel")),
            metadata=dict(data.get("metadata") or {}),
        )


__all__ = ["QuantumKernelProblem"]
