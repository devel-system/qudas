"""PennyLane Gate SDK Adapter (``qudas.exchange.pennylane_io``)。

Qudas の SDK 非依存中間表現 ``QdAlgorithmIR`` と PennyLane の ``QuantumTape`` /
``default.qubit`` 実行器を相互変換・実行する。

意味保存ポリシー:

- 対応ゲート集合 (18 種 + measure) を明示定義し、非対応ゲートや意味を保持できない
  命令は暗黙無視せず ``ValueError`` で明示拒否する。
- PennyLane (big-endian: ``|q_0 q_1 ... q_{n-1}>``) と Qudas / Qiskit 標準
  (little-endian: ``|q_{n-1} ... q_1 q_0>``) のビット順規約の差を明示的に変換し、
  状態ベクトル・測定カウントともに Qiskit と同一の規約へ正規化する。

高レベル利用では Algorithm / Application の ``backend="pennylane"`` を優先する。

Examples
--------
>>> from qudas.exchange.pennylane_io import ir_to_pennylane_tape  # doctest: +SKIP
>>> from qudas.gate import QdGateIR  # doctest: +SKIP
>>> from qudas.gate.ir import QdAlgorithmIR  # doctest: +SKIP
>>> ir = QdAlgorithmIR(gates=[QdGateIR("h", targets=[0])])  # doctest: +SKIP
>>> tape = ir_to_pennylane_tape(ir)  # doctest: +SKIP
>>> type(tape).__name__, len(tape.operations)  # doctest: +SKIP
('QuantumTape', 1)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qudas.gate.gate_ir import QdGateIR
from qudas.gate.ir import QdAlgorithmIR

SUPPORTED_PENNYLANE_GATES: Tuple[str, ...] = (
    "id",
    "x",
    "y",
    "z",
    "h",
    "s",
    "sdg",
    "t",
    "tdg",
    "sx",
    "rx",
    "ry",
    "rz",
    "p",
    "u",
    "cx",
    "cy",
    "cz",
    "swap",
)


def _require_pennylane():
    try:
        import pennylane as qml  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PennyLane is required for provider/backend='pennylane'. "
            "Install optional dependency: pip install 'qudas[pennylane]' or pip install pennylane"
        ) from exc
    return qml


def _infer_num_qubits(ir: QdAlgorithmIR) -> int:
    max_idx = max(
        (
            max(g.targets + g.controls) if (g.targets or g.controls) else -1
            for g in ir.gates
        ),
        default=-1,
    )
    return max(max_idx + 1, int(ir.num_qubits or 0))


def _apply_gate_ir_to_pennylane(qml: Any, gate_ir: QdGateIR) -> None:
    """単一 ``QdGateIR`` を現在の PennyLane テープ／QNode コンテキストへ適用する。"""
    name = gate_ir.gate.lower()
    wires = list(gate_ir.controls) + list(gate_ir.targets)
    params = [float(p) for p in (gate_ir.params or [])]

    if name == "id":
        qml.Identity(wires=wires[0])
    elif name == "x":
        qml.PauliX(wires=wires[0])
    elif name == "y":
        qml.PauliY(wires=wires[0])
    elif name == "z":
        qml.PauliZ(wires=wires[0])
    elif name == "h":
        qml.Hadamard(wires=wires[0])
    elif name == "s":
        qml.S(wires=wires[0])
    elif name == "sdg":
        qml.adjoint(qml.S(wires=wires[0]))
    elif name == "t":
        qml.T(wires=wires[0])
    elif name == "tdg":
        qml.adjoint(qml.T(wires=wires[0]))
    elif name == "sx":
        qml.SX(wires=wires[0])
    elif name == "rx":
        qml.RX(params[0], wires=wires[0])
    elif name == "ry":
        qml.RY(params[0], wires=wires[0])
    elif name == "rz":
        qml.RZ(params[0], wires=wires[0])
    elif name == "p":
        qml.PhaseShift(params[0], wires=wires[0])
    elif name == "u":
        if len(params) != 3:
            raise ValueError(
                f"Gate 'u' requires 3 params (theta, phi, lam), got {len(params)}"
            )
        qml.U3(params[0], params[1], params[2], wires=wires[0])
    elif name == "cx":
        qml.CNOT(wires=[wires[0], wires[1]])
    elif name == "cy":
        qml.CY(wires=[wires[0], wires[1]])
    elif name == "cz":
        qml.CZ(wires=[wires[0], wires[1]])
    elif name == "swap":
        qml.SWAP(wires=[wires[0], wires[1]])
    else:
        raise ValueError(
            f"Unsupported gate for PennyLane adapter: {gate_ir.gate!r}. "
            f"Supported gates: {SUPPORTED_PENNYLANE_GATES}"
        )


def _extract_measurements(
    ir: QdAlgorithmIR, num_qubits: int
) -> Tuple[List[QdGateIR], List[Tuple[int, int]], int]:
    """IR をユニタリゲート列と末尾測定 (qubit, clbit) 列へ分離する（中間測定は拒否）。"""
    unitary_gates: List[QdGateIR] = []
    measurements: List[Tuple[int, int]] = []
    seen_measure = False

    for g in ir.gates:
        gname = g.gate.lower()
        if gname == "measure":
            seen_measure = True
            qargs = list(g.controls) + list(g.targets)
            clbits = list(g.clbits) if getattr(g, "clbits", None) else list(qargs)
            for q_idx, c_idx in zip(qargs, clbits):
                measurements.append((int(q_idx), int(c_idx)))
        elif gname == "barrier":
            raise ValueError(
                "Gate 'barrier' has no semantic equivalent in PennyLane QuantumTape; "
                "refusing silent drop."
            )
        else:
            if seen_measure:
                raise ValueError(
                    f"Mid-circuit measurement followed by gate {g.gate!r} is not supported "
                    "by the PennyLane static-circuit adapter."
                )
            unitary_gates.append(g)

    if measurements:
        max_c = max(c for _, c in measurements)
        num_clbits = max(max_c + 1, int(ir.num_clbits or 0))
    else:
        num_clbits = int(ir.num_clbits or 0)
    return unitary_gates, measurements, num_clbits


def ir_to_pennylane_tape(ir: QdAlgorithmIR) -> Any:
    """``QdAlgorithmIR`` を PennyLane ``QuantumTape`` へ変換する。"""
    qml = _require_pennylane()
    num_qubits = _infer_num_qubits(ir)
    unitary_gates, measurements, _ = _extract_measurements(ir, num_qubits)

    with qml.tape.QuantumTape() as tape:
        for g in unitary_gates:
            _apply_gate_ir_to_pennylane(qml, g)
        if measurements:
            meas_wires = [q for q, _ in measurements]
            qml.counts(wires=meas_wires)
        elif num_qubits > 0:
            qml.state()

    return tape


def pennylane_tape_to_ir(tape: Any) -> QdAlgorithmIR:
    """PennyLane ``QuantumTape`` を ``QdAlgorithmIR`` へ変換する。"""
    _require_pennylane()
    gates: List[QdGateIR] = []
    wire_list = list(getattr(tape, "wires", []))
    wire_to_idx: Dict[Any, int] = {}
    for w in wire_list:
        if isinstance(w, (int, np.integer)):
            wire_to_idx[w] = int(w)
        else:
            wire_to_idx[w] = len(wire_to_idx)

    def resolve_wire(w: Any) -> int:
        if w in wire_to_idx:
            return wire_to_idx[w]
        if isinstance(w, (int, np.integer)):
            return int(w)
        raise ValueError(f"Non-integer PennyLane wire cannot be mapped: {w!r}")

    op_map_1q = {
        "Identity": "id",
        "PauliX": "x",
        "PauliY": "y",
        "PauliZ": "z",
        "Hadamard": "h",
        "S": "s",
        "T": "t",
        "SX": "sx",
        "RX": "rx",
        "RY": "ry",
        "RZ": "rz",
        "PhaseShift": "p",
        "U3": "u",
    }
    op_map_2q_ctrl = {
        "CNOT": "cx",
        "CY": "cy",
        "CZ": "cz",
    }

    for op in tape.operations:
        op_name = op.name
        wires = [resolve_wire(w) for w in op.wires]
        params = [float(p) for p in getattr(op, "data", [])]

        if op_name in op_map_1q:
            gates.append(
                QdGateIR(op_map_1q[op_name], targets=[wires[0]], params=params)
            )
        elif op_name == "Adjoint(S)":
            gates.append(QdGateIR("sdg", targets=[wires[0]]))
        elif op_name == "Adjoint(T)":
            gates.append(QdGateIR("tdg", targets=[wires[0]]))
        elif op_name in op_map_2q_ctrl:
            gates.append(
                QdGateIR(
                    op_map_2q_ctrl[op_name], controls=[wires[0]], targets=[wires[1]]
                )
            )
        elif op_name == "SWAP":
            gates.append(QdGateIR("swap", targets=[wires[0], wires[1]]))
        else:
            raise ValueError(
                f"Unsupported PennyLane operation in pennylane_tape_to_ir: {op_name!r}"
            )

    num_qubits = max((max(wire_to_idx.values()) + 1 if wire_to_idx else 0), 0)
    num_clbits: Optional[int] = None
    meas_list = list(getattr(tape, "measurements", []))
    for mp in meas_list:
        mp_name = type(mp).__name__
        if mp_name in ("CountsMP", "SampleMP"):
            mwires = (
                [resolve_wire(w) for w in mp.wires]
                if mp.wires
                else list(range(num_qubits))
            )
            for idx, q in enumerate(mwires):
                gates.append(QdGateIR("measure", targets=[q], clbits=[idx]))
            num_clbits = max(num_clbits or 0, len(mwires))

    return QdAlgorithmIR(gates=gates, num_qubits=num_qubits, num_clbits=num_clbits)


def _big_endian_to_little_endian_statevector(
    sv_be: np.ndarray, num_qubits: int
) -> np.ndarray:
    """PennyLane (big-endian |q0..q_{n-1}>) 状態ベクトルを Qiskit/Qudas 標準 (little-endian |q_{n-1}..q0>) へ変換。"""
    if num_qubits <= 1:
        return np.asarray(sv_be, dtype=complex).copy()
    tensor = np.asarray(sv_be, dtype=complex).reshape([2] * num_qubits)
    axes = tuple(reversed(range(num_qubits)))
    return np.ascontiguousarray(tensor.transpose(axes)).reshape(-1)


def simulate_ir_statevector_pennylane(ir: QdAlgorithmIR) -> np.ndarray:
    """``QdAlgorithmIR`` を PennyLane ``default.qubit`` で実行し、Qudas 標準 little-endian 状態ベクトルを返す。"""
    qml = _require_pennylane()
    num_qubits = _infer_num_qubits(ir)
    if num_qubits == 0:
        return np.array([1.0 + 0.0j], dtype=complex)
    unitary_gates, _, _ = _extract_measurements(ir, num_qubits)

    dev = qml.device("default.qubit", wires=num_qubits)

    @qml.qnode(dev)
    def circuit():
        for g in unitary_gates:
            _apply_gate_ir_to_pennylane(qml, g)
        return qml.state()

    sv_be = np.asarray(circuit(), dtype=complex)
    return _big_endian_to_little_endian_statevector(sv_be, num_qubits)


def run_ir_counts_pennylane(
    ir: QdAlgorithmIR,
    *,
    shots: int = 1024,
    seed: Optional[int] = None,
) -> Dict[str, int]:
    """``QdAlgorithmIR`` を PennyLane ``default.qubit`` でショット実行し、little-endian カウント辞書を返す。"""
    qml = _require_pennylane()
    num_qubits = _infer_num_qubits(ir)
    if num_qubits == 0:
        return {"": int(shots)}

    unitary_gates, measurements, num_clbits = _extract_measurements(ir, num_qubits)
    if not measurements:
        measurements = [(q, q) for q in range(num_qubits)]
        num_clbits = num_qubits

    # 重複測定する量子ビットは最後の測定を採用しつつ、順序付きユニークワイヤを取得
    unique_wires: List[int] = []
    for q, _ in measurements:
        if q not in unique_wires:
            unique_wires.append(q)
    wire_pos = {q: idx for idx, q in enumerate(unique_wires)}

    dev_kwargs: Dict[str, Any] = {"wires": num_qubits}
    if seed is not None:
        dev_kwargs["seed"] = int(seed)
    dev = qml.device("default.qubit", **dev_kwargs)

    @qml.qnode(dev)
    def circuit():
        for g in unitary_gates:
            _apply_gate_ir_to_pennylane(qml, g)
        return qml.counts(wires=unique_wires)

    raw_counts = qml.set_shots(circuit, shots=int(shots))()

    # PennyLane の big-endian (unique_wires 順) ビット列を Qudas 標準 little-endian (c_{m-1}...c_0) へ変換
    out_counts: Dict[str, int] = {}
    for raw_bits, cnt in raw_counts.items():
        bstr = str(raw_bits)
        cl_chars = ["0"] * num_clbits
        for q, c in measurements:
            cl_chars[num_clbits - 1 - c] = bstr[wire_pos[q]]
        key = "".join(cl_chars)
        out_counts[key] = out_counts.get(key, 0) + int(cnt)
    return out_counts


def compute_fidelity_shots_pennylane(
    ir_left: QdAlgorithmIR,
    ir_right: QdAlgorithmIR,
    *,
    shots: int = 1024,
    seed: Optional[int] = None,
) -> float:
    """Compute-Uncompute 回路 ``U_left^dagger U_right |0>`` の ``|0...0>`` 頻度を PennyLane で推定する。"""
    qml = _require_pennylane()
    num_qubits = max(_infer_num_qubits(ir_left), _infer_num_qubits(ir_right))
    left_gates, _, _ = _extract_measurements(ir_left, num_qubits)
    right_gates, _, _ = _extract_measurements(ir_right, num_qubits)

    dev_kwargs: Dict[str, Any] = {"wires": num_qubits}
    if seed is not None:
        dev_kwargs["seed"] = int(seed)
    dev = qml.device("default.qubit", **dev_kwargs)

    def _apply_list(gates: Sequence[QdGateIR]) -> None:
        for g in gates:
            _apply_gate_ir_to_pennylane(qml, g)

    @qml.qnode(dev)
    def circuit():
        _apply_list(right_gates)
        qml.adjoint(_apply_list)(left_gates)
        return qml.counts(wires=list(range(num_qubits)))

    raw_counts = qml.set_shots(circuit, shots=int(shots))()
    zero_key = "0" * num_qubits
    hits = int(raw_counts.get(zero_key, 0))
    return float(hits) / float(shots)


__all__ = [
    "SUPPORTED_PENNYLANE_GATES",
    "ir_to_pennylane_tape",
    "pennylane_tape_to_ir",
    "simulate_ir_statevector_pennylane",
    "run_ir_counts_pennylane",
    "compute_fidelity_shots_pennylane",
]
