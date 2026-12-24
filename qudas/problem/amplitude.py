"""量子振幅推定・確率推定問題 (`AmplitudeEstimationProblem`)。

数学的モデル:
    A |0> = sqrt(1 - a) |psi_0>|0> + sqrt(a) |psi_1>|1>

ここで a ∈ [0, 1] は目的の確率（イベント発生確率、または正規化期待値）である。
- 離散確率分布 `probabilities` とイベント集合 `good_states`、または
  離散確率分布 `probabilities` と値関数 `payoffs` から有効な状態準備回路 A と
  オラクルを構築する。
- 期待値を扱う場合は、値域 [payoff_min, payoff_max] から [0, 1] への正規化規則を
  明示的に記録し、復元式 E[f] = payoff_min + (payoff_max - payoff_min) * a を保持する。
- 不正な確率分布・評価関数は明示的に拒否する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import QdProblem
from .registry import register_problem


def _compute_ir_depth(ir: Any) -> int:
    """``QdAlgorithmIR`` の厳密 DAG 回路深さ（SDK 非依存・ピュア Python）を算出する。"""
    q_depth: Dict[int, int] = {}
    for g in getattr(ir, "gates", ()) or ():
        name = str(getattr(g, "gate", "")).lower()
        if name in ("barrier",):
            continue
        qs = list(getattr(g, "controls", ()) or ()) + list(
            getattr(g, "targets", ()) or ()
        )
        if not qs:
            continue
        layer = max((q_depth.get(q, 0) for q in qs), default=0) + 1
        for q in qs:
            q_depth[q] = layer
    return max(q_depth.values(), default=0)


@register_problem("amplitude_estimation")
class AmplitudeEstimationProblem(QdProblem):
    """離散確率分布上のイベント確率または期待値を量子振幅推定で推定する問題。"""

    problem_id: str = "amplitude_estimation"
    problem_kind: str = "probability_estimation"
    sense: str = "estimate"

    def __init__(
        self,
        probabilities: Sequence[float],
        *,
        good_states: Optional[Sequence[int]] = None,
        payoffs: Optional[Sequence[float]] = None,
        labels: Optional[Sequence[str]] = None,
        name: str = "amplitude_estimation",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.probabilities: List[float] = (
            [float(p) for p in probabilities]
            if isinstance(probabilities, (list, tuple, np.ndarray))
            else []
        )
        self._raw_probabilities = probabilities
        self.good_states: Optional[List[int]] = (
            [int(i) for i in good_states] if good_states is not None else None
        )
        self.payoffs: Optional[List[float]] = (
            [float(v) for v in payoffs] if payoffs is not None else None
        )
        self.labels: List[str] = (
            [str(lb) for lb in labels]
            if labels is not None
            else [f"state_{i}" for i in range(len(self.probabilities))]
        )
        self.name = str(name)
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @property
    def num_outcomes(self) -> int:
        return len(self.probabilities)

    @property
    def num_state_qubits(self) -> int:
        n = len(self.probabilities)
        if n <= 1:
            return 1
        return max(1, int(math.ceil(math.log2(n))))

    @property
    def num_qubits(self) -> int:
        # 状態レジスタ + 目的 (objective) 量子ビット 1 つ
        return self.num_state_qubits + 1

    @property
    def objective_qubit(self) -> int:
        return self.num_state_qubits

    @property
    def mode(self) -> str:
        if self.payoffs is not None:
            return "expected_value"
        return "event_probability"

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not isinstance(self._raw_probabilities, (list, tuple, np.ndarray)):
            return ["probabilities must be a sequence of floats"]
        if len(self.probabilities) == 0:
            return ["probabilities must be non-empty"]
        if len(self.probabilities) > 64:
            errors.append(
                f"Discrete state preparation supports at most 64 outcomes (6 state qubits), got {len(self.probabilities)}"
            )

        for idx, p in enumerate(self.probabilities):
            if not math.isfinite(p):
                errors.append(f"probabilities[{idx}] must be finite, got {p!r}")
            elif p < -1e-12:
                errors.append(f"probabilities[{idx}] must be >= 0, got {p}")
        if not errors:
            total = sum(self.probabilities)
            if abs(total - 1.0) > 1e-6:
                errors.append(f"probabilities must sum to 1.0 (got {total:.8f})")

        if self.good_states is None and self.payoffs is None:
            errors.append("Either 'good_states' or 'payoffs' must be specified")
        if self.good_states is not None and self.payoffs is not None:
            errors.append("Specify either 'good_states' or 'payoffs', not both")

        if self.good_states is not None:
            seen = set()
            for idx in self.good_states:
                if idx < 0 or idx >= len(self.probabilities):
                    errors.append(
                        f"good_states index {idx} out of range [0, {len(self.probabilities) - 1}]"
                    )
                if idx in seen:
                    errors.append(f"Duplicate index {idx} in good_states")
                seen.add(idx)

        if self.payoffs is not None:
            if len(self.payoffs) != len(self.probabilities):
                errors.append(
                    f"payoffs length ({len(self.payoffs)}) must match probabilities length ({len(self.probabilities)})"
                )
            for idx, v in enumerate(self.payoffs):
                if not math.isfinite(v):
                    errors.append(f"payoffs[{idx}] must be finite, got {v!r}")

        if len(self.labels) != len(self.probabilities):
            errors.append(
                f"labels length ({len(self.labels)}) must match probabilities length ({len(self.probabilities)})"
            )
        return errors

    def payoff_normalization(self) -> Optional[Dict[str, Any]]:
        """payoffs 指定時の [0, 1] 振幅正規化規則を返す。"""
        if self.payoffs is None:
            return None
        p_min = float(min(self.payoffs))
        p_max = float(max(self.payoffs))
        span = p_max - p_min
        if span <= 1e-15:
            norm = [0.0 for _ in self.payoffs]
        else:
            norm = [max(0.0, min(1.0, (float(v) - p_min) / span)) for v in self.payoffs]
        return {
            "payoff_min": p_min,
            "payoff_max": p_max,
            "span": span,
            "normalized_payoffs": norm,
            "rule": "g(i) = (payoff[i] - payoff_min) / (payoff_max - payoff_min); E[payoff] = payoff_min + span * a",
        }

    def exact_probability(self) -> float:
        """解析的な真の目的確率 a ∈ [0, 1] を返す。"""
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        probs = [max(0.0, p) for p in self.probabilities]
        total = sum(probs)
        probs = [p / total for p in probs]
        if self.payoffs is not None:
            norm_info = self.payoff_normalization()
            assert norm_info is not None
            norm_payoffs = norm_info["normalized_payoffs"]
            return float(sum(p * g for p, g in zip(probs, norm_payoffs)))
        good_set = set(self.good_states or [])
        return float(sum(probs[i] for i in good_set))

    def exact_expected_value(self) -> Optional[float]:
        """payoffs 指定時の解析的期待値 E[payoff] を返す。"""
        if self.payoffs is None:
            return None
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        probs = [max(0.0, p) for p in self.probabilities]
        total = sum(probs)
        probs = [p / total for p in probs]
        return float(sum(p * float(v) for p, v in zip(probs, self.payoffs)))

    def denormalize_amplitude(self, a: float) -> Optional[float]:
        """推定振幅確率 a から期待値 E[payoff] を復元する。"""
        norm = self.payoff_normalization()
        if norm is None:
            return None
        return float(norm["payoff_min"] + norm["span"] * float(a))

    def build_state_preparation_circuit(self) -> Tuple[Any, Dict[str, Any]]:
        """状態準備演算子 A（確率分布エンコード + オラクル）を Qiskit QuantumCircuit で構築する。

        Returns
        -------
        (circuit, cost_info)
            ``circuit`` は (num_state_qubits + 1) 量子ビットのユニタリ回路 A。
            ``cost_info`` には state_prep と oracle のゲート数・深さ・正規化情報を記録する。
        """
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))

        from qiskit import QuantumCircuit
        from qiskit.circuit.library import RYGate, StatePreparation

        n_s = self.num_state_qubits
        obj_q = self.objective_qubit
        dim = 1 << n_s

        probs = [max(0.0, float(p)) for p in self.probabilities]
        total = sum(probs)
        amplitudes = np.zeros(dim, dtype=float)
        for i, p in enumerate(probs):
            amplitudes[i] = math.sqrt(p / total)

        # 1. 状態準備ユニタリ (StatePreparation は reset を含まない純粋ユニタリ)
        sp_qc = QuantumCircuit(n_s + 1, name="state_prep")
        sp_gate = StatePreparation(amplitudes)
        sp_qc.append(sp_gate, list(range(n_s)))
        sp_decomposed = sp_qc.decompose(reps=4)
        sp_gate_count = int(sp_decomposed.size())
        sp_depth = int(sp_decomposed.depth())

        # 2. オラクル / ペイオフ振幅エンコード回路
        oracle_qc = QuantumCircuit(n_s + 1, name="oracle")
        if self.payoffs is not None:
            norm = self.payoff_normalization()
            assert norm is not None
            norm_vals = norm["normalized_payoffs"]
            for idx, g in enumerate(norm_vals):
                if g <= 1e-15:
                    continue
                theta = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, float(g)))))
                ctrl_state = format(idx, f"0{n_s}b")
                cry = RYGate(theta).control(
                    num_ctrl_qubits=n_s, ctrl_state=ctrl_state, annotated=False
                )
                oracle_qc.append(cry, list(range(n_s)) + [obj_q])
        else:
            for idx in sorted(self.good_states or []):
                # idx を n_s ビットの制御状態として objective qubit を反転
                for q in range(n_s):
                    if ((idx >> q) & 1) == 0:
                        oracle_qc.x(q)
                if n_s == 1:
                    oracle_qc.cx(0, obj_q)
                else:
                    oracle_qc.mcx(list(range(n_s)), obj_q)
                for q in range(n_s):
                    if ((idx >> q) & 1) == 0:
                        oracle_qc.x(q)

        oracle_decomposed = oracle_qc.decompose(reps=4)
        oracle_gate_count = int(oracle_decomposed.size())
        oracle_depth = int(oracle_decomposed.depth())

        # 合成演算子 A = Oracle * StatePrep
        a_qc = QuantumCircuit(n_s + 1, name="A")
        a_qc.compose(sp_decomposed, inplace=True)
        a_qc.compose(oracle_decomposed, inplace=True)

        cost_info = {
            "num_state_qubits": n_s,
            "num_total_qubits": n_s + 1,
            "objective_qubit": obj_q,
            "state_prep_gate_count": sp_gate_count,
            "state_prep_depth": sp_depth,
            "oracle_gate_count": oracle_gate_count,
            "oracle_depth": oracle_depth,
            "total_a_gate_count": int(a_qc.size()),
            "total_a_depth": int(a_qc.depth()),
            "mode": self.mode,
            "payoff_normalization": self.payoff_normalization(),
            "decomposition_sdk": "qiskit",
            "gate_basis": sorted({inst.operation.name for inst in a_qc.data}),
        }
        return a_qc, cost_info

    def build_state_preparation_ir(
        self, *, backend: str = "qiskit"
    ) -> Tuple[Any, Dict[str, Any]]:
        """状態準備演算子 A を SDK 非依存の ``QdAlgorithmIR`` として構築する。

        ``backend="pennylane"`` 時は Qiskit を一切経由せず、PennyLane の
        ``StatePrep`` / ``ctrl`` / ``MultiControlledX`` を既存 Gate IR サブセットへ
        厳密分解して ``QdAlgorithmIR`` を生成する（暗黙の近似・省略は行わない）。
        """
        from qudas.gate.ir import QdAlgorithmIR

        backend_norm = str(backend).lower()
        if backend_norm == "qiskit":
            a_qc, cost_info = self.build_state_preparation_circuit()
            a_ir = QdAlgorithmIR.from_qasm(a_qc)
            return a_ir, cost_info

        if backend_norm != "pennylane":
            raise ValueError(
                f"Unsupported backend for build_state_preparation_ir: {backend!r} "
                "(expected 'qiskit' or 'pennylane')"
            )

        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))

        import pennylane as qml  # type: ignore
        from pennylane.transforms import decompose  # type: ignore
        from qudas.exchange.pennylane_io import pennylane_tape_to_ir

        supported_ops = {
            "Identity",
            "PauliX",
            "PauliY",
            "PauliZ",
            "Hadamard",
            "S",
            "T",
            "SX",
            "RX",
            "RY",
            "RZ",
            "PhaseShift",
            "U3",
            "CNOT",
            "CY",
            "CZ",
            "SWAP",
            "Adjoint(S)",
            "Adjoint(T)",
        }

        n_s = self.num_state_qubits
        obj_q = self.objective_qubit
        dim = 1 << n_s

        probs = [max(0.0, float(p)) for p in self.probabilities]
        total = sum(probs)
        amplitudes = np.zeros(dim, dtype=float)
        for i, p in enumerate(probs):
            amplitudes[i] = math.sqrt(p / total)

        # 1. State Preparation (little-endian index -> big-endian PennyLane wires reversed)
        with qml.tape.QuantumTape() as sp_tape:
            qml.StatePrep(amplitudes, wires=list(reversed(range(n_s))))
        [sp_dec], _ = decompose(sp_tape, gate_set=supported_ops, max_expansion=12)
        sp_ir = pennylane_tape_to_ir(sp_dec)
        sp_gate_count = len(sp_ir.gates)
        sp_depth = _compute_ir_depth(sp_ir)

        # 2. Oracle / Payoff amplitude encoding
        with qml.tape.QuantumTape() as oracle_tape:
            if self.payoffs is not None:
                norm = self.payoff_normalization()
                assert norm is not None
                for idx, g in enumerate(norm["normalized_payoffs"]):
                    if g <= 1e-15:
                        continue
                    theta = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, float(g)))))
                    ctrl_vals = [(idx >> q) & 1 for q in range(n_s)]
                    qml.ctrl(
                        qml.RY(theta, wires=obj_q),
                        control=list(range(n_s)),
                        control_values=ctrl_vals,
                    )
            else:
                for idx in sorted(self.good_states or []):
                    ctrl_vals = [(idx >> q) & 1 for q in range(n_s)]
                    if n_s == 1:
                        if ctrl_vals[0] == 0:
                            qml.PauliX(wires=0)
                        qml.CNOT(wires=[0, obj_q])
                        if ctrl_vals[0] == 0:
                            qml.PauliX(wires=0)
                    else:
                        qml.MultiControlledX(
                            wires=list(range(n_s)) + [obj_q],
                            control_values=ctrl_vals,
                        )
        if oracle_tape.operations:
            [oracle_dec], _ = decompose(
                oracle_tape, gate_set=supported_ops, max_expansion=12
            )
            oracle_ir = pennylane_tape_to_ir(oracle_dec)
        else:
            oracle_ir = QdAlgorithmIR(gates=[], num_qubits=n_s + 1)

        oracle_gate_count = len(oracle_ir.gates)
        oracle_depth = _compute_ir_depth(oracle_ir)

        a_gates = list(sp_ir.gates) + list(oracle_ir.gates)
        a_ir = QdAlgorithmIR(gates=a_gates, num_qubits=n_s + 1)
        cost_info = {
            "num_state_qubits": n_s,
            "num_total_qubits": n_s + 1,
            "objective_qubit": obj_q,
            "state_prep_gate_count": sp_gate_count,
            "state_prep_depth": sp_depth,
            "oracle_gate_count": oracle_gate_count,
            "oracle_depth": oracle_depth,
            "total_a_gate_count": len(a_ir.gates),
            "total_a_depth": _compute_ir_depth(a_ir),
            "mode": self.mode,
            "payoff_normalization": self.payoff_normalization(),
            "decomposition_sdk": "pennylane",
            "gate_basis": sorted({g.gate for g in a_ir.gates}),
        }
        return a_ir, cost_info

    def classical_monte_carlo(
        self,
        num_samples: int = 1000,
        *,
        seed: Optional[int] = None,
        confidence: float = 0.95,
    ) -> Dict[str, Any]:
        """比較用の古典モンテカルロ推定（明確に古典乱数サンプリングとしてラベル付け）。"""
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples < 1
        ):
            raise ValueError(f"num_samples must be int >= 1, got {num_samples!r}")
        if not (0.0 < float(confidence) < 1.0):
            raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")

        from scipy.stats import norm as scipy_norm

        rng = np.random.default_rng(seed)
        probs = np.asarray(self.probabilities, dtype=float)
        probs = probs / probs.sum()
        draws = rng.choice(len(probs), size=num_samples, p=probs)

        z = float(scipy_norm.ppf(0.5 + 0.5 * float(confidence)))
        if self.payoffs is not None:
            norm_info = self.payoff_normalization()
            assert norm_info is not None
            payoff_arr = np.asarray(self.payoffs, dtype=float)
            norm_arr = np.asarray(norm_info["normalized_payoffs"], dtype=float)
            obs_payoffs = payoff_arr[draws]
            obs_norm = norm_arr[draws]
            est_a = float(np.mean(obs_norm))
            se_a = (
                float(np.std(obs_norm, ddof=1) / math.sqrt(num_samples))
                if num_samples > 1
                else 0.0
            )
            ci_a = [max(0.0, est_a - z * se_a), min(1.0, est_a + z * se_a)]
            est_val = float(np.mean(obs_payoffs))
            se_val = (
                float(np.std(obs_payoffs, ddof=1) / math.sqrt(num_samples))
                if num_samples > 1
                else 0.0
            )
            ci_val = [est_val - z * se_val, est_val + z * se_val]
            exact_a = self.exact_probability()
            exact_val = self.exact_expected_value()
            return {
                "method": "classical_monte_carlo",
                "num_samples": num_samples,
                "seed": seed,
                "confidence": float(confidence),
                "estimated_probability": est_a,
                "confidence_interval": ci_a,
                "exact_probability": exact_a,
                "absolute_error_probability": abs(est_a - exact_a),
                "estimated_expected_value": est_val,
                "expected_value_ci": ci_val,
                "exact_expected_value": exact_val,
                "absolute_error_expected_value": (
                    abs(est_val - float(exact_val)) if exact_val is not None else None
                ),
            }

        good_set = set(self.good_states or [])
        hits = np.array(
            [1.0 if int(d) in good_set else 0.0 for d in draws], dtype=float
        )
        est_a = float(np.mean(hits))
        se_a = math.sqrt(est_a * (1.0 - est_a) / num_samples)
        ci_a = [max(0.0, est_a - z * se_a), min(1.0, est_a + z * se_a)]
        exact_a = self.exact_probability()
        return {
            "method": "classical_monte_carlo",
            "num_samples": num_samples,
            "seed": seed,
            "confidence": float(confidence),
            "estimated_probability": est_a,
            "confidence_interval": ci_a,
            "exact_probability": exact_a,
            "absolute_error_probability": abs(est_a - exact_a),
            "estimated_expected_value": None,
            "expected_value_ci": None,
            "exact_expected_value": None,
            "absolute_error_expected_value": None,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "sense": self.sense,
            "name": self.name,
            "probabilities": list(self.probabilities),
            "good_states": (
                list(self.good_states) if self.good_states is not None else None
            ),
            "payoffs": list(self.payoffs) if self.payoffs is not None else None,
            "labels": list(self.labels),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AmplitudeEstimationProblem":
        return cls(
            probabilities=data["probabilities"],
            good_states=data.get("good_states"),
            payoffs=data.get("payoffs"),
            labels=data.get("labels"),
            name=str(data.get("name", "amplitude_estimation")),
            metadata=dict(data.get("metadata") or {}),
        )


__all__ = ["AmplitudeEstimationProblem"]
