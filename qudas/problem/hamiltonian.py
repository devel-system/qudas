"""VQE 等に向けたハミルトニアン固有値問題 (`HamiltonianProblem`)。

組合せ最適化 (`OptimizationProblem`) とは数学的意味が異なるため、
`QdProblem` を継承し、Pauli 文字列の線形結合 H = sum_k c_k P_k として表現する。

量子ビット順の規約 (qubit_order="q0_left"):
- Pauli 文字列 ``"ZI"`` は index 0 が qubit 0 (``Z_0 ⊗ I_1``) を表す。
- Qiskit の ``SparsePauliOp`` (little-endian: ``q_{n-1}...q_0``) へ変換する際は
  文字列を反転し、``to_matrix()`` と同一の固有値・期待値を与えることを保証する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .base import QdProblem
from .registry import register_problem

_PAULI_MATRICES: Dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}


def _normalize_terms(
    terms: Union[Mapping[str, float], Sequence[Tuple[str, float]]],
) -> List[Tuple[str, float]]:
    if isinstance(terms, Mapping):
        raw = [(str(k), v) for k, v in terms.items()]
    elif isinstance(terms, (list, tuple)):
        raw = []
        for idx, item in enumerate(terms):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(
                    f"terms[{idx}] must be (pauli_str, coeff), got {item!r}"
                )
            raw.append((str(item[0]), item[1]))
    else:
        raise TypeError(
            f"terms must be mapping or sequence of (pauli, coeff), got {type(terms).__name__}"
        )

    merged: Dict[str, float] = {}
    order: List[str] = []
    for pstr, coeff in raw:
        p = str(pstr).upper().strip()
        if isinstance(coeff, bool) or not isinstance(coeff, (int, float)):
            raise TypeError(
                f"Coefficient for {p!r} must be a real number, got {coeff!r}"
            )
        c = float(coeff)
        if not math.isfinite(c):
            raise ValueError(f"Coefficient for {p!r} must be finite, got {coeff!r}")
        if p not in merged:
            order.append(p)
            merged[p] = c
        else:
            merged[p] += c
    return [(p, merged[p]) for p in order]


@register_problem("hamiltonian")
class HamiltonianProblem(QdProblem):
    """エルミート Pauli ハミルトニアン H = sum_k c_k P_k の基底状態エネルギー問題。"""

    problem_id: str = "hamiltonian"
    problem_kind: str = "hamiltonian"
    sense: str = "minimize"

    def __init__(
        self,
        terms: Union[Mapping[str, float], Sequence[Tuple[str, float]]],
        *,
        name: str = "hamiltonian",
        qubit_order: str = "q0_left",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if qubit_order not in ("q0_left", "qiskit_little_endian"):
            raise ValueError(
                f"qubit_order must be 'q0_left' or 'qiskit_little_endian', got {qubit_order!r}"
            )
        self.terms: List[Tuple[str, float]] = _normalize_terms(terms)
        self.name = str(name)
        self.qubit_order = qubit_order
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.num_qubits: int = len(self.terms[0][0]) if self.terms else 0

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.terms:
            return ["HamiltonianProblem requires at least one Pauli term"]
        n = len(self.terms[0][0])
        if n < 1:
            errors.append("Pauli strings must have length >= 1")
        for idx, (pstr, coeff) in enumerate(self.terms):
            if len(pstr) != n:
                errors.append(
                    f"terms[{idx}] Pauli string {pstr!r} has length {len(pstr)} != {n}"
                )
            if any(ch not in _PAULI_MATRICES for ch in pstr):
                errors.append(
                    f"terms[{idx}] contains invalid Pauli character in {pstr!r}"
                )
            if not math.isfinite(float(coeff)):
                errors.append(f"terms[{idx}] coefficient must be finite")
        return errors

    def qiskit_pauli_terms(self) -> List[Tuple[str, float]]:
        """Qiskit little-endian (``q_{n-1}...q_0``) 表現の (pauli, coeff) リストを返す。"""
        if self.qubit_order == "q0_left":
            return [(p[::-1], float(c)) for p, c in self.terms]
        return [(p, float(c)) for p, c in self.terms]

    def q0_left_terms(self) -> List[Tuple[str, float]]:
        """``q0_left`` (index 0 が qubit 0) 表現の (pauli, coeff) リストを返す。"""
        if self.qubit_order == "q0_left":
            return [(p, float(c)) for p, c in self.terms]
        return [(p[::-1], float(c)) for p, c in self.terms]

    def to_matrix(self) -> np.ndarray:
        """2^n x 2^n エルミート行列（Qiskit 状態ベクトル順序 |q_{n-1}...q_0> と一致）を構築する。"""
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        if self.num_qubits > 12:
            raise ValueError(
                f"Dense matrix construction supports num_qubits <= 12, got {self.num_qubits}"
            )
        dim = 1 << self.num_qubits
        mat = np.zeros((dim, dim), dtype=complex)
        # Qiskit little-endian |q_{n-1}...q_0> のテンソル積順序: P_{q_{n-1}} ⊗ ... ⊗ P_{q_0}
        for qiskit_pstr, coeff in self.qiskit_pauli_terms():
            term_mat = _PAULI_MATRICES[qiskit_pstr[0]]
            for ch in qiskit_pstr[1:]:
                term_mat = np.kron(term_mat, _PAULI_MATRICES[ch])
            mat += float(coeff) * term_mat
        return mat

    def to_qiskit_op(self) -> Any:
        """``qiskit.quantum_info.SparsePauliOp`` へ変換する。"""
        from qiskit.quantum_info import SparsePauliOp

        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        return SparsePauliOp.from_list(self.qiskit_pauli_terms())

    def exact_ground_state(self) -> Dict[str, Any]:
        """``numpy.linalg.eigh`` による独立な最小固有値・固有状態の厳密計算。"""
        mat = self.to_matrix()
        eigvals, eigvecs = np.linalg.eigh(mat)
        min_idx = int(np.argmin(eigvals))
        return {
            "ground_energy": float(np.real(eigvals[min_idx])),
            "eigenvalues": [float(np.real(v)) for v in eigvals],
            "ground_state_vector": eigvecs[:, min_idx],
            "num_qubits": self.num_qubits,
        }

    def evaluate_statevector(self, statevector: np.ndarray) -> float:
        """任意の状態ベクトルに対する期待値 <psi|H|psi> を直接計算する。"""
        psi = np.asarray(statevector, dtype=complex).reshape(-1)
        mat = self.to_matrix()
        val = np.vdot(psi, mat @ psi)
        return float(np.real(val))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "sense": self.sense,
            "name": self.name,
            "num_qubits": self.num_qubits,
            "qubit_order": self.qubit_order,
            "terms": [[p, float(c)] for p, c in self.terms],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HamiltonianProblem":
        return cls(
            terms=[(str(p), float(c)) for p, c in data["terms"]],
            name=str(data.get("name", "hamiltonian")),
            qubit_order=str(data.get("qubit_order", "q0_left")),
            metadata=dict(data.get("metadata") or {}),
        )


__all__ = ["HamiltonianProblem"]
