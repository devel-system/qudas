"""Grover 探索・振幅増幅問題 (`GroverSearchProblem`)。

数学的モデル:
    N = 2^n 個の計算基底状態のうち、``marked_states`` (M 個) を「解」とする探索問題。

    状態準備 A |0> = H^{⊗n}|0> に oracle を適用し、目的 (objective) 量子ビットへ解フラグを書き込む::

        A |0> = sqrt(1 - a) |unmarked_uniform>|0> + sqrt(a) |marked_uniform>|1>,   a = M / N = sin^2(theta)

    Grover 演算子 Q = A S_0 A^dagger S_chi (``qudas.algorithms.amplitude_estimation`` の既存実装を再利用) の
    ``k`` 回適用後の成功確率は次式で与えられる::

        P_k = sin^2((2k + 1) * theta)

ビット順序:
    状態インデックス ``i`` の ``q`` 番目のビット ``(i >> q) & 1`` が量子ビット ``q`` に対応する
    （Qiskit little-endian、``AmplitudeEstimationProblem.good_states`` と同一規約）。

注意点:
- ``marked_states`` は呼び出し側が (多くの場合古典的全探索で) 明示列挙したものであり、
  この Problem 自体は量子優位性を主張しない。oracle 構築コスト (ゲート数・深さ) を ``cost_info`` に記録する。
- M = 0 (解なし) と M = N (全状態が解) は有効な入力として受理し、``theta`` は 0 / pi/2 となる。
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .amplitude import _compute_ir_depth
from .base import QdProblem
from .registry import register_problem

MAX_GROVER_STATE_QUBITS = 12


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


@register_problem("grover_search")
class GroverSearchProblem(QdProblem):
    """明示的な解集合 (marked states) を持つ Grover 探索 / 振幅増幅問題。"""

    problem_id: str = "grover_search"
    problem_kind: str = "search"
    sense: str = "none"

    def __init__(
        self,
        num_state_qubits: int,
        marked_states: Sequence[int],
        *,
        variable_names: Optional[Sequence[str]] = None,
        name: str = "grover_search",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._raw_num_state_qubits = num_state_qubits
        self._raw_marked_states = marked_states
        self.num_state_qubits: int = (
            int(num_state_qubits) if _is_int(num_state_qubits) else 0
        )
        self.marked_states: List[int] = (
            [int(s) for s in marked_states if _is_int(s)]
            if isinstance(marked_states, (list, tuple, set, frozenset))
            else []
        )
        self.variable_names: List[str] = (
            [str(v) for v in variable_names]
            if variable_names is not None
            else [f"x{i}" for i in range(self.num_state_qubits)]
        )
        self.name = str(name)
        self.metadata: Dict[str, Any] = dict(metadata or {})

    # ---- 基本量 -----------------------------------------------------------
    @property
    def num_states(self) -> int:
        return 1 << max(self.num_state_qubits, 0)

    @property
    def num_marked(self) -> int:
        return len(set(self.marked_states))

    @property
    def num_qubits(self) -> int:
        """状態レジスタ + 目的 (objective) フラグ量子ビット 1 つ。"""
        return self.num_state_qubits + 1

    @property
    def objective_qubit(self) -> int:
        return self.num_state_qubits

    @property
    def marked_fraction(self) -> float:
        """a = M / N = sin^2(theta)。"""
        return float(self.num_marked) / float(self.num_states)

    @property
    def theta(self) -> float:
        return math.asin(math.sqrt(max(0.0, min(1.0, self.marked_fraction))))

    def is_marked(self, state: int) -> bool:
        return int(state) in set(self.marked_states)

    def index_to_bits(self, state: int) -> List[int]:
        """状態インデックスを ``[x_0, ..., x_{n-1}]`` (x_q = bit q) へ展開する。"""
        return [(int(state) >> q) & 1 for q in range(self.num_state_qubits)]

    def bits_to_index(self, bits: Sequence[int]) -> int:
        return sum((int(b) & 1) << q for q, b in enumerate(bits))

    def theoretical_success_probability(self, k: int) -> float:
        """P_k = sin^2((2k + 1) * theta)。"""
        if int(k) < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        return float(math.sin((2 * int(k) + 1) * self.theta) ** 2)

    def optimal_iterations(self) -> int:
        """``(2k + 1) * theta`` が pi/2 に最も近い非負整数 k。M = 0 / M = N では 0。"""
        m, n_total = self.num_marked, self.num_states
        if m == 0 or m >= n_total:
            return 0
        return max(0, int(round(math.pi / (4.0 * self.theta) - 0.5)))

    def classical_expected_queries(self) -> Optional[float]:
        """一様ランダム推測（復元あり）で 1 つ解を得る期待 oracle 評価回数 N / M。M = 0 では None。"""
        if self.num_marked == 0:
            return None
        return float(self.num_states) / float(self.num_marked)

    # ---- 検証 -------------------------------------------------------------
    def validate(self) -> List[str]:
        errors: List[str] = []
        n = self._raw_num_state_qubits
        if not _is_int(n):
            return [f"num_state_qubits must be int, got {type(n).__name__}"]
        n = int(n)
        if n < 1 or n > MAX_GROVER_STATE_QUBITS:
            errors.append(
                f"num_state_qubits must be in [1, {MAX_GROVER_STATE_QUBITS}], got {n}"
            )
            return errors
        if not isinstance(self._raw_marked_states, (list, tuple, set, frozenset)):
            return ["marked_states must be a sequence of int state indices"]
        seen = set()
        for idx, s in enumerate(self._raw_marked_states):
            if not _is_int(s):
                errors.append(f"marked_states[{idx}] must be int, got {s!r}")
                continue
            s = int(s)
            if s < 0 or s >= (1 << n):
                errors.append(f"marked_states[{idx}]={s} out of range [0, {(1 << n) - 1}]")
            if s in seen:
                errors.append(f"Duplicate state {s} in marked_states")
            seen.add(s)
        if len(self.variable_names) != n:
            errors.append(
                f"variable_names length ({len(self.variable_names)}) must match num_state_qubits ({n})"
            )
        elif len(set(self.variable_names)) != len(self.variable_names):
            errors.append("variable_names must be unique")
        return errors

    # ---- 回路構築 ---------------------------------------------------------
    def _assert_valid(self) -> None:
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))

    def _cost_info(
        self,
        *,
        oracle_gate_count: int,
        oracle_depth: int,
        total_a_gate_count: int,
        total_a_depth: int,
        gate_basis: List[str],
        sdk: str,
    ) -> Dict[str, Any]:
        n = self.num_state_qubits
        return {
            "num_state_qubits": n,
            "num_total_qubits": n + 1,
            "objective_qubit": self.objective_qubit,
            "state_prep_gate_count": n,
            "state_prep_depth": 1,
            "oracle_gate_count": int(oracle_gate_count),
            "oracle_depth": int(oracle_depth),
            "total_a_gate_count": int(total_a_gate_count),
            "total_a_depth": int(total_a_depth),
            "num_states": self.num_states,
            "num_marked": self.num_marked,
            "mode": "grover_search",
            "payoff_normalization": None,
            "oracle_construction": "explicit_marked_state_enumeration",
            "oracle_construction_note": (
                "Oracle is compiled from an explicit marked-state list; building that list "
                "classically costs up to N oracle evaluations, so no quantum speedup is implied."
            ),
            "decomposition_sdk": sdk,
            "gate_basis": list(gate_basis),
        }

    def build_state_preparation_circuit(self) -> Tuple[Any, Dict[str, Any]]:
        """A = (marked-state oracle) · H^{⊗n} を Qiskit ``QuantumCircuit`` として構築する。"""
        self._assert_valid()
        from qiskit import QuantumCircuit

        n = self.num_state_qubits
        obj_q = self.objective_qubit

        sp_qc = QuantumCircuit(n + 1, name="uniform_state_prep")
        for q in range(n):
            sp_qc.h(q)

        oracle_qc = QuantumCircuit(n + 1, name="marked_state_oracle")
        for idx in sorted(set(self.marked_states)):
            for q in range(n):
                if ((idx >> q) & 1) == 0:
                    oracle_qc.x(q)
            if n == 1:
                oracle_qc.cx(0, obj_q)
            else:
                oracle_qc.mcx(list(range(n)), obj_q)
            for q in range(n):
                if ((idx >> q) & 1) == 0:
                    oracle_qc.x(q)
        oracle_dec = oracle_qc.decompose(reps=4)

        a_qc = QuantumCircuit(n + 1, name="A")
        a_qc.compose(sp_qc, inplace=True)
        a_qc.compose(oracle_qc, inplace=True)

        cost = self._cost_info(
            oracle_gate_count=int(oracle_dec.size()),
            oracle_depth=int(oracle_dec.depth()),
            total_a_gate_count=int(a_qc.size()),
            total_a_depth=int(a_qc.depth()),
            gate_basis=sorted({inst.operation.name for inst in a_qc.data}),
            sdk="qiskit",
        )
        return a_qc, cost

    def build_state_preparation_ir(self, *, backend: str = "qiskit") -> Tuple[Any, Dict[str, Any]]:
        """A を SDK 非依存の ``QdAlgorithmIR`` として構築する（PennyLane は Qiskit を経由しない）。"""
        from qudas.gate.ir import QdAlgorithmIR, QdGateIR

        backend_norm = str(backend).lower()
        if backend_norm == "qiskit":
            a_qc, cost = self.build_state_preparation_circuit()
            return QdAlgorithmIR.from_qasm(a_qc), cost
        if backend_norm != "pennylane":
            raise ValueError(
                f"Unsupported backend for build_state_preparation_ir: {backend!r} "
                "(expected 'qiskit' or 'pennylane')"
            )
        self._assert_valid()

        import pennylane as qml  # type: ignore
        from pennylane.transforms import decompose  # type: ignore
        from qudas.exchange.pennylane_io import pennylane_tape_to_ir

        supported_ops = {
            "Identity", "PauliX", "PauliY", "PauliZ", "Hadamard", "S", "T", "SX",
            "RX", "RY", "RZ", "PhaseShift", "U3", "CNOT", "CY", "CZ", "SWAP",
            "Adjoint(S)", "Adjoint(T)",
        }
        n = self.num_state_qubits
        obj_q = self.objective_qubit

        sp_ir = QdAlgorithmIR(
            gates=[QdGateIR(gate="h", targets=[q]) for q in range(n)], num_qubits=n + 1
        )
        with qml.tape.QuantumTape() as oracle_tape:
            for idx in sorted(set(self.marked_states)):
                ctrl_vals = [(idx >> q) & 1 for q in range(n)]
                if n == 1:
                    if ctrl_vals[0] == 0:
                        qml.PauliX(wires=0)
                    qml.CNOT(wires=[0, obj_q])
                    if ctrl_vals[0] == 0:
                        qml.PauliX(wires=0)
                else:
                    qml.MultiControlledX(
                        wires=list(range(n)) + [obj_q],
                        control_values=ctrl_vals,
                    )
        if oracle_tape.operations:
            [oracle_dec], _ = decompose(oracle_tape, gate_set=supported_ops, max_expansion=12)
            oracle_ir = pennylane_tape_to_ir(oracle_dec)
        else:
            oracle_ir = QdAlgorithmIR(gates=[], num_qubits=n + 1)

        a_ir = QdAlgorithmIR(
            gates=list(sp_ir.gates) + list(oracle_ir.gates), num_qubits=n + 1
        )
        cost = self._cost_info(
            oracle_gate_count=len(oracle_ir.gates),
            oracle_depth=_compute_ir_depth(oracle_ir),
            total_a_gate_count=len(a_ir.gates),
            total_a_depth=_compute_ir_depth(a_ir),
            gate_basis=sorted({g.gate for g in a_ir.gates}),
            sdk="pennylane",
        )
        return a_ir, cost

    # ---- シリアライズ -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "sense": self.sense,
            "name": self.name,
            "num_state_qubits": self.num_state_qubits,
            "marked_states": sorted(set(self.marked_states)),
            "variable_names": list(self.variable_names),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroverSearchProblem":
        return cls(
            num_state_qubits=data["num_state_qubits"],
            marked_states=data["marked_states"],
            variable_names=data.get("variable_names"),
            name=str(data.get("name", "grover_search")),
            metadata=dict(data.get("metadata") or {}),
        )


__all__ = ["GroverSearchProblem", "MAX_GROVER_STATE_QUBITS"]
