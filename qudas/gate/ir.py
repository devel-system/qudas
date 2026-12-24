from qudas.gate.gate_ir import QdGateIR
from typing import List, Iterable, Optional


class QdAlgorithmIR:
    def __init__(
        self,
        gates: List[QdGateIR],
        num_qubits: Optional[int] = None,
        num_clbits: Optional[int] = None,
    ):
        self.gates = gates
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits

    @classmethod
    def from_blocks(cls, blocks: Iterable[Iterable[QdGateIR]]):
        """量子回路ブロックの集合から ``QdAlgorithmIR`` を生成する。

        Parameters
        ----------
        blocks : Iterable[Iterable[QdGateIR]]
            各ブロックが ``QdGateIR`` を要素にもつ反復可能オブジェクト。
            典型的には :class:`qudas.gate.block.QdGateBlock` のリストを想定。
        """

        gates: List[QdGateIR] = []
        max_qubits: Optional[int] = None
        for block in blocks:
            nq = getattr(block, "num_qubits", None)
            if isinstance(nq, int):
                max_qubits = nq if max_qubits is None else max(max_qubits, nq)
            for gate in block:
                if isinstance(gate, QdGateIR):
                    gates.append(gate)
                else:
                    # 型が異なる場合はスキップ／将来拡張時に警告など
                    continue

        return cls(gates=gates, num_qubits=max_qubits)

    @classmethod
    def from_qasm(cls, qasm):
        """OpenQASM 文字列 / ファイルパス / QuantumCircuit から ``QdAlgorithmIR`` を生成する。
        (QdGateIR ベース)"""
        from qiskit import QuantumCircuit  # type: ignore
        import os

        if isinstance(qasm, QuantumCircuit):
            qc = qasm
        elif isinstance(qasm, str):
            if os.path.exists(qasm):
                qc = QuantumCircuit.from_qasm_file(qasm)
            else:
                qc = QuantumCircuit.from_qasm_str(qasm)
        else:
            raise TypeError(f"{type(qasm)} は対応していない型です。")

        gates: List[QdGateIR] = []
        for item in qc.data:
            if isinstance(item, tuple):
                inst, qargs, cargs = item[0], item[1], item[2]
            else:
                inst, qargs, cargs = item.operation, item.qubits, item.clbits
            targets = [qc.qubits.index(q) for q in qargs]
            clbits = [qc.clbits.index(c) for c in cargs] if cargs else None
            raw_params = getattr(inst, "params", None)
            if raw_params is None:
                raw_params = getattr(inst, "parameters", None)
            params = [
                float(p) if isinstance(p, (int, float)) else p
                for p in (raw_params or [])
            ]
            gate_ir = QdGateIR(
                gate=inst.name,
                targets=targets,
                controls=[],
                params=params,
                clbits=clbits,
            )
            gates.append(gate_ir)

        return cls(
            gates=gates,
            num_qubits=qc.num_qubits,
            num_clbits=qc.num_clbits if qc.num_clbits else None,
        )

    def to_qiskit(self):
        """保持している ``QdGateIR`` 一覧から ``qiskit.circuit.QuantumCircuit`` を生成する。"""
        from qiskit import QuantumCircuit  # type: ignore
        from qiskit.circuit import Barrier  # type: ignore
        from qiskit.circuit.library import (
            CXGate,
            CYGate,
            CZGate,
            HGate,
            IGate,
            PhaseGate,
            RXGate,
            RYGate,
            RZGate,
            SGate,
            SXGate,
            SdgGate,
            SwapGate,
            TGate,
            TdgGate,
            UGate,
            XGate,
            YGate,
            ZGate,
        )

        if not self.gates and not self.num_qubits:
            return QuantumCircuit(0)

        # 回路に必要な量子ビット数を取得
        max_index = max(
            (
                max(g.targets + g.controls) if (g.targets or g.controls) else -1
                for g in self.gates
            ),
            default=-1,
        )
        num_qubits = max(max_index + 1, self.num_qubits or 0)

        # 測定ゲート・古典ビット数を確認
        has_measure = any(g.gate == "measure" for g in self.gates)
        max_clbit = max(
            (max(g.clbits) for g in self.gates if getattr(g, "clbits", None)),
            default=-1,
        )
        if has_measure or (self.num_clbits and self.num_clbits > 0) or max_clbit >= 0:
            num_clbits = max(
                num_qubits if has_measure else 0, max_clbit + 1, self.num_clbits or 0
            )
            qc = QuantumCircuit(num_qubits, num_clbits)
        else:
            qc = QuantumCircuit(num_qubits)

        # 名前→ゲートオブジェクトの対応表
        gate_map = {
            "id": IGate,
            "x": XGate,
            "y": YGate,
            "z": ZGate,
            "h": HGate,
            "s": SGate,
            "sdg": SdgGate,
            "t": TGate,
            "tdg": TdgGate,
            "sx": SXGate,
            "cx": CXGate,
            "cy": CYGate,
            "cz": CZGate,
            "swap": SwapGate,
            "rx": RXGate,
            "ry": RYGate,
            "rz": RZGate,
            "p": PhaseGate,
            "u": UGate,
        }

        for g in self.gates:
            # 制御 -> ターゲット の順で並べる
            qubit_indices = g.controls + g.targets

            if g.gate == "measure":
                clbits = getattr(g, "clbits", None)
                if clbits:
                    for q_idx, c_idx in zip(qubit_indices, clbits):
                        qc.measure(q_idx, c_idx)
                else:
                    for t in g.targets:
                        qc.measure(t, t)
            elif g.gate == "barrier":
                if qubit_indices:
                    qc.append(
                        Barrier(len(qubit_indices)),
                        [qc.qubits[i] for i in qubit_indices],
                    )
                else:
                    qc.barrier()
            else:
                if g.gate in gate_map:
                    gate = (
                        gate_map[g.gate](*g.params) if g.params else gate_map[g.gate]()
                    )
                    qc.append(gate, [qc.qubits[i] for i in qubit_indices])
                else:
                    raise ValueError(f"Unsupported gate: {g.gate}")

        return qc
