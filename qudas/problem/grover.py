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
- ``oracle_synthesis="truth_table"`` (既定): ``marked_states`` を明示列挙して回路を組む。
  列挙コストを払う場合、量子優位性は主張しない。
- ``oracle_synthesis="reversible_cnf"``: ``BooleanOracleSpec`` から構造的に可逆 Oracle を合成する。
  合成時に 2^n 全列挙は行わない。未知 M (BBHT) では marked リストを保持しない。
- M = 0 (解なし) と M = N (全状態が解) は truth-table 経路で有効。構造化経路では M 未知を許す。
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .amplitude import _compute_ir_depth
from .base import QdProblem
from .registry import register_problem

MAX_GROVER_STATE_QUBITS = 12
ORACLE_SYNTHESIS_TRUTH_TABLE = "truth_table"
ORACLE_SYNTHESIS_REVERSIBLE_CNF = "reversible_cnf"
SUPPORTED_ORACLE_SYNTHESIS = (
    ORACLE_SYNTHESIS_TRUTH_TABLE,
    ORACLE_SYNTHESIS_REVERSIBLE_CNF,
)


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


@register_problem("grover_search")
class GroverSearchProblem(QdProblem):
    """Grover 探索 / 振幅増幅問題（明示 marked states または構造化 CNF Oracle）。"""

    problem_id: str = "grover_search"
    problem_kind: str = "search"
    sense: str = "none"

    def __init__(
        self,
        num_state_qubits: int,
        marked_states: Optional[Sequence[int]] = None,
        *,
        variable_names: Optional[Sequence[str]] = None,
        name: str = "grover_search",
        metadata: Optional[Dict[str, Any]] = None,
        oracle_synthesis: str = ORACLE_SYNTHESIS_TRUTH_TABLE,
        boolean_oracle_spec: Optional[Any] = None,
        feasibility_predicate: Optional[Callable[[Sequence[int]], bool]] = None,
        marked_count: Optional[int] = None,
        synthesis_strategy: Optional[str] = None,
        resource_budget: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._raw_num_state_qubits = num_state_qubits
        synth = str(oracle_synthesis or ORACLE_SYNTHESIS_TRUTH_TABLE).strip().lower()
        if synth not in SUPPORTED_ORACLE_SYNTHESIS:
            raise ValueError(
                f"oracle_synthesis must be one of {SUPPORTED_ORACLE_SYNTHESIS}, got {synth!r}"
            )
        self.oracle_synthesis: str = synth

        if marked_states is None:
            if synth == ORACLE_SYNTHESIS_TRUTH_TABLE:
                raise TypeError(
                    "marked_states is required when oracle_synthesis='truth_table'"
                )
            marked_states = []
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
        self.boolean_oracle_spec = boolean_oracle_spec
        self._feasibility_predicate = feasibility_predicate
        self._marked_count_override: Optional[int] = (
            int(marked_count) if marked_count is not None else None
        )
        if self._marked_count_override is None and "marked_count" in self.metadata:
            raw_mc = self.metadata.get("marked_count")
            if _is_int(raw_mc):
                self._marked_count_override = int(raw_mc)
        # 合成方式・資源予算（reversible_cnf 向け。未指定時は standard）
        if synthesis_strategy is None and "synthesis_strategy" in self.metadata:
            synthesis_strategy = self.metadata.get("synthesis_strategy")
        if resource_budget is None and "resource_budget" in self.metadata:
            raw_budget = self.metadata.get("resource_budget")
            resource_budget = dict(raw_budget) if isinstance(raw_budget, dict) else None
        self.synthesis_strategy: str = (
            str(synthesis_strategy).strip().lower()
            if synthesis_strategy
            else "standard"
        )
        self.resource_budget: Optional[Dict[str, Any]] = (
            dict(resource_budget) if isinstance(resource_budget, dict) else None
        )
        self._structural_layout: Optional[Dict[str, int]] = None
        if synth == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
            if boolean_oracle_spec is None:
                raise ValueError(
                    "oracle_synthesis='reversible_cnf' requires boolean_oracle_spec"
                )
            # predicate 未指定なら spec.evaluate を用いる
            if self._feasibility_predicate is None:
                self._feasibility_predicate = boolean_oracle_spec.evaluate
            from qudas.application.oracle_resource import estimate_layout_for_strategy

            layout = estimate_layout_for_strategy(
                boolean_oracle_spec, self.synthesis_strategy
            )
            self._structural_layout = {
                "num_ancilla": int(layout["num_ancilla"]),
                "objective_qubit": int(layout["objective_qubit"]),
                "total_qubits": int(layout["total_qubits"]),
            }

    # ---- 基本量 -----------------------------------------------------------
    @property
    def num_states(self) -> int:
        return 1 << max(self.num_state_qubits, 0)

    @property
    def marked_count_known(self) -> bool:
        """解個数 M が既知か。構造化 Oracle では明示 marked_count / metadata / marked_states が必要。"""
        if self._marked_count_override is not None:
            return True
        if self.oracle_synthesis == ORACLE_SYNTHESIS_TRUTH_TABLE:
            return True
        if self.metadata.get("marked_count_known") is True:
            return True
        return bool(self.marked_states)

    @property
    def num_marked(self) -> int:
        if self._marked_count_override is not None:
            return int(self._marked_count_override)
        if (
            self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF
            and not self.marked_states
        ):
            if self.metadata.get("marked_count_known") is True:
                return 0
            # 未知 M: 最適反復計算には使わない。互換のため 0 を返し marked_count_known=False
            return 0
        return len(set(self.marked_states))

    @property
    def num_ancilla(self) -> int:
        if self._structural_layout is not None:
            return int(self._structural_layout["num_ancilla"])
        return 0

    @property
    def num_qubits(self) -> int:
        """状態レジスタ + (構造化時) clause ancilla + 目的フラグ 1。"""
        if self._structural_layout is not None:
            return int(self._structural_layout["total_qubits"])
        return self.num_state_qubits + 1

    @property
    def objective_qubit(self) -> int:
        if self._structural_layout is not None:
            return int(self._structural_layout["objective_qubit"])
        return self.num_state_qubits

    @property
    def marked_fraction(self) -> float:
        """a = M / N = sin^2(theta)。M 未知のときは 0.0（theta=0）を返し、known-M 経路では使わない。"""
        if (
            not self.marked_count_known
            and self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF
        ):
            return 0.0
        return float(self.num_marked) / float(self.num_states)

    @property
    def theta(self) -> float:
        return math.asin(math.sqrt(max(0.0, min(1.0, self.marked_fraction))))

    def is_marked(self, state: int) -> bool:
        if self._feasibility_predicate is not None:
            bits = self.index_to_bits(int(state))
            return bool(self._feasibility_predicate(bits))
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
        """``(2k + 1) * theta`` が pi/2 に最も近い非負整数 k。M = 0 / M = N / M 未知では 0。"""
        if (
            self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF
            and not self.marked_count_known
        ):
            return 0
        m, n_total = self.num_marked, self.num_states
        if m == 0 or m >= n_total:
            return 0
        return max(0, int(round(math.pi / (4.0 * self.theta) - 0.5)))

    def classical_expected_queries(self) -> Optional[float]:
        """一様ランダム推測（復元あり）で 1 つ解を得る期待 oracle 評価回数 N / M。M = 0 / 未知では None。"""
        if not self.marked_count_known:
            return None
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
        if self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
            if self.boolean_oracle_spec is None:
                errors.append("reversible_cnf synthesis requires boolean_oracle_spec")
            else:
                spec_errs = list(
                    getattr(self.boolean_oracle_spec, "validate", lambda: [])()
                )
                errors.extend(spec_errs)
                if int(getattr(self.boolean_oracle_spec, "num_variables", -1)) != n:
                    errors.append(
                        "boolean_oracle_spec.num_variables must match num_state_qubits"
                    )
        if not isinstance(self._raw_marked_states, (list, tuple, set, frozenset)):
            return ["marked_states must be a sequence of int state indices"]
        seen = set()
        for idx, s in enumerate(self._raw_marked_states):
            if not _is_int(s):
                errors.append(f"marked_states[{idx}] must be int, got {s!r}")
                continue
            s = int(s)
            if s < 0 or s >= (1 << n):
                errors.append(
                    f"marked_states[{idx}]={s} out of range [0, {(1 << n) - 1}]"
                )
            if s in seen:
                errors.append(f"Duplicate state {s} in marked_states")
            seen.add(s)
        if len(self.variable_names) != n:
            errors.append(
                f"variable_names length ({len(self.variable_names)}) must match num_state_qubits ({n})"
            )
        elif len(set(self.variable_names)) != len(self.variable_names):
            errors.append("variable_names must be unique")
        if self._marked_count_override is not None:
            mc = self._marked_count_override
            if mc < 0 or mc > (1 << n):
                errors.append(f"marked_count out of range [0, {1 << n}], got {mc}")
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
        oracle_construction: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        n = self.num_state_qubits
        construction = oracle_construction or (
            "reversible_cnf_structural"
            if self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF
            else "explicit_marked_state_enumeration"
        )
        if construction == "reversible_cnf_structural":
            note = (
                "Oracle was synthesized structurally from a CNF BooleanOracleSpec without "
                "classically enumerating all 2^n assignments during circuit construction."
            )
        else:
            note = (
                "Oracle is compiled from an explicit marked-state list; building that list "
                "classically costs up to N oracle evaluations, so no quantum speedup is implied."
            )
        payload = {
            "num_state_qubits": n,
            "num_ancilla_qubits": self.num_ancilla,
            "num_total_qubits": self.num_qubits,
            "objective_qubit": self.objective_qubit,
            "state_prep_gate_count": n,
            "state_prep_depth": 1,
            "oracle_gate_count": int(oracle_gate_count),
            "oracle_depth": int(oracle_depth),
            "total_a_gate_count": int(total_a_gate_count),
            "total_a_depth": int(total_a_depth),
            "num_states": self.num_states,
            "num_marked": self.num_marked if self.marked_count_known else None,
            "marked_count_known": self.marked_count_known,
            "mode": "grover_search",
            "payoff_normalization": None,
            "oracle_synthesis": self.oracle_synthesis,
            "oracle_construction": construction,
            "oracle_construction_note": note,
            "decomposition_sdk": sdk,
            "gate_basis": list(gate_basis),
        }
        if extra:
            payload.update(extra)
        return payload

    def build_state_preparation_circuit(self) -> Tuple[Any, Dict[str, Any]]:
        """A = (oracle) · H^{⊗n} を Qiskit ``QuantumCircuit`` として構築する。"""
        self._assert_valid()
        if self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
            from qudas.application.reversible_oracle import (
                synthesize_reversible_cnf_qiskit,
            )

            syn = synthesize_reversible_cnf_qiskit(
                self.boolean_oracle_spec,
                include_state_prep=True,
                synthesis_strategy=self.synthesis_strategy,
                resource_budget=self.resource_budget,
            )
            # 合成結果でレイアウトを確定（戦略により ancilla 数が変わる）
            self._structural_layout = {
                "num_ancilla": int(syn.num_ancilla),
                "objective_qubit": int(syn.objective_qubit),
                "total_qubits": int(syn.total_qubits),
            }
            res = syn.resources

            def _int_or(primary: Any, fallback: Any, default: int = 0) -> int:
                """decomposed が None（skip/partial）のとき logical へ落ち、int(None) を避ける。"""
                val = res.get(primary, res.get(fallback, default))
                if val is None:
                    val = res.get(fallback, default)
                if val is None:
                    return int(default)
                return int(val)

            cost = self._cost_info(
                oracle_gate_count=_int_or(
                    "oracle_decomposed_gate_count", "oracle_logical_gate_count", 0
                ),
                oracle_depth=_int_or(
                    "oracle_decomposed_depth", "oracle_logical_depth", 0
                ),
                total_a_gate_count=int(res.get("total_a_gate_count", 0) or 0),
                total_a_depth=int(res.get("total_a_depth", 0) or 0),
                gate_basis=list(res.get("gate_basis") or []),
                sdk="qiskit",
                oracle_construction=str(
                    res.get("oracle_construction", "reversible_cnf_structural")
                ),
                extra={
                    "ancilla_qubits": syn.num_ancilla,
                    "multi_controlled_gate_count": res.get(
                        "multi_controlled_gate_count"
                    ),
                    "oracle_build_time_s": syn.build_time_s,
                    "classical_enumerations_during_synthesis": 0,
                    "num_clauses": res.get("num_clauses"),
                    "num_literals": res.get("num_literals"),
                    "synthesis_strategy": syn.synthesis_strategy,
                    "oracle_logical_gate_count": res.get("oracle_logical_gate_count"),
                    "oracle_logical_depth": res.get("oracle_logical_depth"),
                    "oracle_decomposed_gate_count": res.get(
                        "oracle_decomposed_gate_count"
                    ),
                    "oracle_decomposed_depth": res.get("oracle_decomposed_depth"),
                    "decomposed_1q_gate_count": res.get("decomposed_1q_gate_count"),
                    "decomposed_2q_gate_count": res.get("decomposed_2q_gate_count"),
                    "peak_memory_bytes": res.get("peak_memory_bytes"),
                    "resource_budget": self.resource_budget,
                },
            )
            return syn.circuit, cost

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

    def build_state_preparation_ir(
        self, *, backend: str = "qiskit"
    ) -> Tuple[Any, Dict[str, Any]]:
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

        if self.oracle_synthesis == ORACLE_SYNTHESIS_REVERSIBLE_CNF:
            from qudas.application.reversible_oracle import (
                synthesize_reversible_cnf_pennylane,
            )

            syn = synthesize_reversible_cnf_pennylane(
                self.boolean_oracle_spec,
                include_state_prep=True,
                synthesis_strategy=self.synthesis_strategy,
                resource_budget=self.resource_budget,
            )
            self._structural_layout = {
                "num_ancilla": int(syn.num_ancilla),
                "objective_qubit": int(syn.objective_qubit),
                "total_qubits": int(syn.total_qubits),
            }
            res = syn.resources

            def _int_or_pl(primary: str, fallback: str, default: int = 0) -> int:
                val = res.get(primary, res.get(fallback, default))
                if val is None:
                    val = res.get(fallback, default)
                if val is None:
                    return int(default)
                return int(val)

            cost = self._cost_info(
                oracle_gate_count=_int_or_pl(
                    "oracle_decomposed_gate_count", "oracle_logical_gate_count", 0
                ),
                oracle_depth=_int_or_pl(
                    "oracle_decomposed_depth", "oracle_logical_depth", 0
                ),
                total_a_gate_count=int(res.get("total_a_gate_count", 0) or 0),
                total_a_depth=int(res.get("total_a_depth", 0) or 0),
                gate_basis=list(res.get("gate_basis") or []),
                sdk="pennylane",
                oracle_construction=str(
                    res.get("oracle_construction", "reversible_cnf_structural")
                ),
                extra={
                    "ancilla_qubits": syn.num_ancilla,
                    "multi_controlled_gate_count": res.get(
                        "multi_controlled_gate_count"
                    ),
                    "oracle_build_time_s": syn.build_time_s,
                    "classical_enumerations_during_synthesis": 0,
                    "num_clauses": res.get("num_clauses"),
                    "num_literals": res.get("num_literals"),
                    "synthesis_strategy": syn.synthesis_strategy,
                    "oracle_logical_gate_count": res.get("oracle_logical_gate_count"),
                    "oracle_decomposed_gate_count": res.get(
                        "oracle_decomposed_gate_count"
                    ),
                    "oracle_decomposed_depth": res.get("oracle_decomposed_depth"),
                    "resource_budget": self.resource_budget,
                },
            )
            return syn.circuit, cost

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
            [oracle_dec], _ = decompose(
                oracle_tape, gate_set=supported_ops, max_expansion=12
            )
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
        payload: Dict[str, Any] = {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "sense": self.sense,
            "name": self.name,
            "num_state_qubits": self.num_state_qubits,
            "marked_states": sorted(set(self.marked_states)),
            "variable_names": list(self.variable_names),
            "oracle_synthesis": self.oracle_synthesis,
            "synthesis_strategy": self.synthesis_strategy,
            "metadata": dict(self.metadata),
        }
        if self.resource_budget is not None:
            payload["resource_budget"] = dict(self.resource_budget)
        if self._marked_count_override is not None:
            payload["marked_count"] = self._marked_count_override
        if self.boolean_oracle_spec is not None:
            to_dict = getattr(self.boolean_oracle_spec, "to_dict", None)
            if callable(to_dict):
                payload["boolean_oracle_spec"] = to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroverSearchProblem":
        spec = None
        raw_spec = data.get("boolean_oracle_spec")
        if raw_spec is not None:
            from qudas.application.boolean_oracle_spec import BooleanOracleSpec

            spec = BooleanOracleSpec.from_dict(raw_spec)
        return cls(
            num_state_qubits=data["num_state_qubits"],
            marked_states=data.get("marked_states", []),
            variable_names=data.get("variable_names"),
            name=str(data.get("name", "grover_search")),
            metadata=dict(data.get("metadata") or {}),
            oracle_synthesis=str(
                data.get("oracle_synthesis", ORACLE_SYNTHESIS_TRUTH_TABLE)
            ),
            boolean_oracle_spec=spec,
            marked_count=data.get("marked_count"),
            synthesis_strategy=data.get("synthesis_strategy"),
            resource_budget=data.get("resource_budget"),
        )


__all__ = [
    "GroverSearchProblem",
    "MAX_GROVER_STATE_QUBITS",
    "ORACLE_SYNTHESIS_TRUTH_TABLE",
    "ORACLE_SYNTHESIS_REVERSIBLE_CNF",
    "SUPPORTED_ORACLE_SYNTHESIS",
]
