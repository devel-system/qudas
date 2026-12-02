"""可逆 Cardinality（Hamming Weight 比較）の構造的合成。

組合せ二項係数 CNF 展開に依存せず、clean ancilla 上の可逆 Binary Counter
（population count）と比較回路で

    f(x) = [w(x) ⋈ k]   (⋈ ∈ {≤, ≥, =})

を実現する。Oracle は

    U_f |x⟩|0…0⟩|b⟩ = |x⟩|0…0⟩|b ⊕ f(x)⟩

を満たす（作業 ancilla は終了時に |0⟩ へ戻す）。

重要:
- カウンタ ancilla は探索変数に追加しない（探索空間は常に 2^n）。
- 合成時の 2^n 全列挙は禁止（独立検証のみ許可）。
- 同一制約内の重複変数は 1 回だけ計数する。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .boolean_oracles import EnumerationGuard

CARDINALITY_SYNTHESIS_BINOMIAL = "binomial"
CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER = "reversible_counter"
SUPPORTED_CARDINALITY_SYNTHESIS = (
    CARDINALITY_SYNTHESIS_BINOMIAL,
    CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
)

CARDINALITY_KINDS = ("at_most_k", "at_least_k", "exactly_k", "at_most_one", "exactly_one")

# 合成・資源計測の安全上限（状態ベクトル・フルシミュは別制限）
MAX_REVERSIBLE_CARDINALITY_N = 64
MAX_REVERSIBLE_COUNTER_WIDTH = 8  # ceil(log2(n+1)) <= 8 → n <= 255


class InvalidCardinalityConstraint(ValueError):
    """Cardinality 制約が無効。"""


@dataclass(frozen=True)
class StructuredCardinalityConstraint:
    """探索変数インデックス上の構造化 Cardinality 制約。"""

    kind: str  # at_most_k | at_least_k | exactly_k
    qubit_indices: Tuple[int, ...]
    k: int
    variable_names: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "qubit_indices": list(self.qubit_indices),
            "k": self.k,
            "variable_names": list(self.variable_names),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructuredCardinalityConstraint":
        kind = str(data["kind"]).strip().lower()
        if kind == "at_most_one":
            kind = "at_most_k"
            k = 1
        elif kind == "exactly_one":
            kind = "exactly_k"
            k = 1
        else:
            k = int(data["k"])
        if kind not in ("at_most_k", "at_least_k", "exactly_k"):
            raise InvalidCardinalityConstraint(f"Unsupported cardinality kind {kind!r}")
        idxs = tuple(int(i) for i in data["qubit_indices"])
        names = tuple(str(n) for n in (data.get("variable_names") or []))
        return cls(kind=kind, qubit_indices=idxs, k=k, variable_names=names)


def normalize_cardinality_synthesis(value: Optional[str]) -> str:
    if value is None or str(value).strip() == "":
        return CARDINALITY_SYNTHESIS_BINOMIAL
    s = str(value).strip().lower()
    aliases = {
        "binomial": CARDINALITY_SYNTHESIS_BINOMIAL,
        "binomial_cnf": CARDINALITY_SYNTHESIS_BINOMIAL,
        "cnf": CARDINALITY_SYNTHESIS_BINOMIAL,
        "reversible_counter": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "counter": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "binary_counter": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "structural": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
    }
    if s not in aliases:
        raise InvalidCardinalityConstraint(
            f"Unknown cardinality_synthesis {value!r}; "
            f"supported={list(SUPPORTED_CARDINALITY_SYNTHESIS)}"
        )
    return aliases[s]


def counter_width(n: int) -> int:
    """Hamming weight 0..n を保持する二進レジスタ幅 ⌈log2(n+1)⌉。"""
    if n < 0:
        raise InvalidCardinalityConstraint("n must be >= 0")
    if n == 0:
        return 1
    return int(math.ceil(math.log2(n + 1)))


def dedupe_preserve_order(items: Sequence[Any]) -> List[Any]:
    seen = set()
    out: List[Any] = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def evaluate_hamming_relation(weight: int, kind: str, k: int, *, n: int) -> bool:
    """古典的な Hamming Weight 関係評価。"""
    if kind == "at_most_one":
        kind, k = "at_most_k", 1
    elif kind == "exactly_one":
        kind, k = "exactly_k", 1
    if k < 0:
        raise InvalidCardinalityConstraint(f"k must be >= 0, got {k}")
    if kind == "at_most_k":
        return weight <= k
    if kind == "at_least_k":
        return weight >= k
    if kind == "exactly_k":
        return weight == k
    raise InvalidCardinalityConstraint(f"Unknown kind {kind!r}")


def evaluate_structured_cardinality(
    bits: Sequence[int],
    constraints: Sequence[StructuredCardinalityConstraint],
) -> bool:
    for cons in constraints:
        idxs = cons.qubit_indices
        # 重複 index は 1 回だけ
        uniq = dedupe_preserve_order(idxs)
        w = sum(int(bits[i]) for i in uniq)
        if not evaluate_hamming_relation(w, cons.kind, cons.k, n=len(uniq)):
            return False
    return True


def estimate_reversible_counter_resources(
    n_vars_in_constraint: int,
    *,
    num_constraints: int = 1,
    num_cnf_clauses: int = 0,
) -> Dict[str, Any]:
    """構造的計数方式の資源見積（列挙なし）。

    Binary counter:
      - counter width w = ⌈log2(n+1)⌉
      - clean ancilla: w (counter) + 1 (flag)  per cardinality block
        （複数制約は flag を直列 AND するか、flag を制約ごとに確保）
      - controlled increment: 各変数について O(w) の MCX/CX → O(n w) gates
      - compare + uncompute: 同オーダー

    注: カウンタ幅 w と総 ancilla 数は一致しない（flag / CNF ancilla を含む）。
    """
    n = int(n_vars_in_constraint)
    w = counter_width(n) if n > 0 else 1
    # 制約ごとに counter+flag を確保（単純で正しい。共有最適化は将来）
    card_ancilla = num_constraints * (w + 1)
    cnf_ancilla = int(num_cnf_clauses)
    total_ancilla = card_ancilla + cnf_ancilla
    # 粗い論理ゲート見積: 各制約で compute+uncompute の controlled-incr ≈ 2 * n * w
    # + compare ≈ O(w)
    logical_gates_est = num_constraints * (2 * n * w + 4 * w + 4) + 2 * cnf_ancilla
    return {
        "method": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "counter_width": w,
        "ancilla_kind": "clean",
        "cardinality_ancilla": card_ancilla,
        "cnf_clause_ancilla": cnf_ancilla,
        "ancilla_qubits": total_ancilla,
        "logical_qubits_state": None,  # 呼び出し側で n_business を設定
        "estimated_logical_gate_count": logical_gates_est,
        "complexity_note": (
            "Binary reversible counter: O(n log n) gates per constraint with "
            "O(log n) clean counter ancilla + 1 flag; not equal to counter width alone."
        ),
    }


def parse_structured_cardinality_list(
    raw: Optional[Sequence[Dict[str, Any]]],
) -> List[StructuredCardinalityConstraint]:
    if not raw:
        return []
    return [StructuredCardinalityConstraint.from_dict(dict(x)) for x in raw]


def get_structured_cardinality_from_spec(spec: Any) -> List[StructuredCardinalityConstraint]:
    """BooleanOracleSpec から構造化 Cardinality を取り出す。"""
    opts = getattr(spec, "compilation_options", None) or {}
    raw = opts.get("structured_cardinality") or []
    meta = getattr(spec, "metadata", None) or {}
    if not raw and isinstance(meta.get("structured_cardinality"), list):
        raw = meta["structured_cardinality"]
    return parse_structured_cardinality_list(raw)


def spec_uses_reversible_cardinality(spec: Any) -> bool:
    opts = getattr(spec, "compilation_options", None) or {}
    method = normalize_cardinality_synthesis(opts.get("cardinality_synthesis"))
    return method == CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER and bool(
        get_structured_cardinality_from_spec(spec)
    )


# ---------------------------------------------------------------------------
# Qiskit circuit primitives
# ---------------------------------------------------------------------------

def _controlled_increment_qiskit(qc: Any, ctrls: Sequence[int], counter: Sequence[int]) -> None:
    """|ctrl…⟩|c⟩ → |ctrl…⟩|c + 1⟩ when all ctrls are 1（幅内 modulo 2^w）。

    下位ビットが未更新のまま上位へキャリーするよう、MSB→LSB 順に適用する。
    """
    ctrls = list(ctrls)
    counter = list(counter)
    w = len(counter)
    if w == 0:
        return
    for i in range(w - 1, 0, -1):
        controls = ctrls + counter[:i]
        if not controls:
            qc.x(counter[i])
        elif len(controls) == 1:
            qc.cx(controls[0], counter[i])
        else:
            qc.mcx(controls, counter[i])
    if not ctrls:
        qc.x(counter[0])
    elif len(ctrls) == 1:
        qc.cx(ctrls[0], counter[0])
    else:
        qc.mcx(ctrls, counter[0])


def _match_value_to_flag_qiskit(
    qc: Any,
    counter: Sequence[int],
    value: int,
    flag: int,
) -> None:
    """counter == value のとき flag を反転（compute）。呼び出し側で同操作を再適用して uncompute。"""
    counter = list(counter)
    w = len(counter)
    if value < 0 or value >= (1 << w):
        # 表現不能 → 決して一致しない（何もしない）
        return
    # value の 0 ビットを X で立ててから全ビット制御
    zero_bits = [counter[i] for i in range(w) if ((value >> i) & 1) == 0]
    for q in zero_bits:
        qc.x(q)
    if w == 0:
        qc.x(flag)
    elif w == 1:
        qc.cx(counter[0], flag)
    else:
        qc.mcx(counter, flag)
    for q in zero_bits:
        qc.x(q)


def _compare_counter_qiskit(
    qc: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
) -> None:
    """比較結果を flag へ XOR。self-inverse（同じ呼び出しで uncompute 可）。"""
    counter = list(counter)
    w = len(counter)
    if kind == "exactly_k":
        _match_value_to_flag_qiskit(qc, counter, k, flag)
        return
    if kind == "at_most_k":
        # OR_{v=0..min(k,max_w)} [counter==v]
        upper = min(k, max_weight, (1 << w) - 1)
        for v in range(0, upper + 1):
            _match_value_to_flag_qiskit(qc, counter, v, flag)
        return
    if kind == "at_least_k":
        lower = max(k, 0)
        upper = min(max_weight, (1 << w) - 1)
        if lower > upper:
            return  # 充足不能 → flag を立てない
        for v in range(lower, upper + 1):
            _match_value_to_flag_qiskit(qc, counter, v, flag)
        return
    raise InvalidCardinalityConstraint(f"Unknown kind {kind!r}")


def _population_count_compute_qiskit(
    qc: Any,
    var_qubits: Sequence[int],
    counter: Sequence[int],
) -> None:
    """各変数が 1 のとき counter を +1（可逆）。"""
    for q in var_qubits:
        _controlled_increment_qiskit(qc, [q], counter)


def _population_count_uncompute_qiskit(
    qc: Any,
    var_qubits: Sequence[int],
    counter: Sequence[int],
) -> None:
    """population count の逆操作（変数を逆順に controlled-decrement = reverse increment seq）。"""
    # controlled increment は置換なので、逆順に逆ゲートを適用。
    # 自己逆でないため、increment の逆 = decrement。
    # decrement = increment のゲート逆順・逆ゲート。
    # ここでは increment を逆順変数で「逆回路」として展開する。
    for q in reversed(list(var_qubits)):
        _controlled_decrement_qiskit(qc, [q], counter)


def _controlled_decrement_qiskit(qc: Any, ctrls: Sequence[int], counter: Sequence[int]) -> None:
    """controlled increment の逆（LSB→MSB 順の逆操作）。"""
    ctrls = list(ctrls)
    counter = list(counter)
    w = len(counter)
    if w == 0:
        return
    # increment の逆順:
    # 1) 逆の LSB flip
    if not ctrls:
        qc.x(counter[0])
    elif len(ctrls) == 1:
        qc.cx(ctrls[0], counter[0])
    else:
        qc.mcx(ctrls, counter[0])
    # 2) 上位ビットを i=1..w-1 で
    for i in range(1, w):
        controls = ctrls + counter[:i]
        if not controls:
            qc.x(counter[i])
        elif len(controls) == 1:
            qc.cx(controls[0], counter[i])
        else:
            qc.mcx(controls, counter[i])


@dataclass
class CardinalityLayout:
    """レジスタ配置（探索量子ビット数は business n のまま）。"""

    num_state_qubits: int
    counter_blocks: List[Dict[str, Any]] = field(default_factory=list)
    cnf_ancilla_base: int = 0
    num_cnf_ancilla: int = 0
    flag_qubits: List[int] = field(default_factory=list)
    objective_qubit: int = 0
    total_qubits: int = 0
    num_ancilla: int = 0  # objective 以外の作業量子ビット
    ancilla_kind: str = "clean"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_state_qubits": self.num_state_qubits,
            "counter_blocks": list(self.counter_blocks),
            "cnf_ancilla_base": self.cnf_ancilla_base,
            "num_cnf_ancilla": self.num_cnf_ancilla,
            "flag_qubits": list(self.flag_qubits),
            "objective_qubit": self.objective_qubit,
            "total_qubits": self.total_qubits,
            "num_ancilla": self.num_ancilla,
            "ancilla_kind": self.ancilla_kind,
            "search_space_qubits": self.num_state_qubits,
            "search_space_dimension_note": (
                "Ancilla are work qubits only; Grover search dimension remains 2^n."
            ),
        }


def plan_cardinality_layout(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    num_cnf_clauses: int = 0,
) -> CardinalityLayout:
    n = int(num_state_qubits)
    m = int(num_cnf_clauses)
    cursor = n
    cnf_base = cursor
    cursor += m
    blocks: List[Dict[str, Any]] = []
    flags: List[int] = []
    for cons in constraints:
        idxs = tuple(dedupe_preserve_order(cons.qubit_indices))
        if any(i < 0 or i >= n for i in idxs):
            raise InvalidCardinalityConstraint(
                f"qubit index out of range for n={n}: {idxs}"
            )
        n_c = len(idxs)
        w = counter_width(n_c) if n_c > 0 else 1
        counter = list(range(cursor, cursor + w))
        cursor += w
        flag = cursor
        cursor += 1
        blocks.append(
            {
                "kind": cons.kind,
                "k": cons.k,
                "var_qubits": list(idxs),
                "counter": counter,
                "flag": flag,
                "counter_width": w,
                "max_weight": n_c,
                "variable_names": list(cons.variable_names),
            }
        )
        flags.append(flag)
    obj = cursor
    total = obj + 1
    return CardinalityLayout(
        num_state_qubits=n,
        counter_blocks=blocks,
        cnf_ancilla_base=cnf_base,
        num_cnf_ancilla=m,
        flag_qubits=flags,
        objective_qubit=obj,
        total_qubits=total,
        num_ancilla=total - n - 1,
        ancilla_kind="clean",
    )


def _emit_cardinality_blocks_qiskit(qc: Any, layout: CardinalityLayout, *, uncompute: bool = False) -> None:
    blocks = list(layout.counter_blocks)
    if uncompute:
        blocks = list(reversed(blocks))
    for block in blocks:
        vars_q = block["var_qubits"]
        counter = block["counter"]
        flag = block["flag"]
        if not uncompute:
            _population_count_compute_qiskit(qc, vars_q, counter)
            _compare_counter_qiskit(
                qc,
                counter,
                kind=block["kind"],
                k=int(block["k"]),
                flag=flag,
                max_weight=int(block["max_weight"]),
            )
        else:
            _compare_counter_qiskit(
                qc,
                counter,
                kind=block["kind"],
                k=int(block["k"]),
                flag=flag,
                max_weight=int(block["max_weight"]),
            )
            _population_count_uncompute_qiskit(qc, vars_q, counter)


def build_cardinality_oracle_qiskit(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    include_state_prep: bool = False,
) -> Tuple[Any, CardinalityLayout, Dict[str, Any]]:
    """Cardinality のみの bit-flip Oracle（CNF なし）。"""
    from qiskit import QuantumCircuit

    if num_state_qubits > MAX_REVERSIBLE_CARDINALITY_N:
        raise InvalidCardinalityConstraint(
            f"n={num_state_qubits} exceeds MAX_REVERSIBLE_CARDINALITY_N={MAX_REVERSIBLE_CARDINALITY_N}"
        )
    layout = plan_cardinality_layout(num_state_qubits, constraints, num_cnf_clauses=0)
    for b in layout.counter_blocks:
        if int(b["counter_width"]) > MAX_REVERSIBLE_COUNTER_WIDTH:
            raise InvalidCardinalityConstraint(
                f"counter width {b['counter_width']} exceeds "
                f"MAX_REVERSIBLE_COUNTER_WIDTH={MAX_REVERSIBLE_COUNTER_WIDTH}"
            )

    with EnumerationGuard(label="build_cardinality_oracle_qiskit"):
        t0 = time.perf_counter()
        qc = QuantumCircuit(layout.total_qubits, name="reversible_cardinality_oracle")
        if include_state_prep:
            for q in range(layout.num_state_qubits):
                qc.h(q)
        _emit_cardinality_blocks_qiskit(qc, layout, uncompute=False)
        # flags AND → objective
        flags = list(layout.flag_qubits)
        obj = layout.objective_qubit
        if not flags:
            qc.x(obj)  # 制約なし = 恒真
        elif len(flags) == 1:
            qc.cx(flags[0], obj)
        else:
            qc.mcx(flags, obj)
        _emit_cardinality_blocks_qiskit(qc, layout, uncompute=True)
        build_time = time.perf_counter() - t0

    resources = {
        "num_variables": layout.num_state_qubits,
        "num_clauses": 0,
        "num_literals": 0,
        "ancilla_qubits": layout.num_ancilla,
        "logical_qubits_state": layout.num_state_qubits,
        "total_qubits": layout.total_qubits,
        "objective_qubit": layout.objective_qubit,
        "oracle_logical_gate_count": int(qc.size()),
        "oracle_logical_depth": int(qc.depth()),
        "oracle_construction": "reversible_binary_counter",
        "cardinality_synthesis": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "ancilla_kind": "clean",
        "classical_enumerations_during_synthesis": 0,
        "layout": layout.to_dict(),
        "build_time_s": build_time,
        "counter_widths": [b["counter_width"] for b in layout.counter_blocks],
    }
    return qc, layout, resources


# ---------------------------------------------------------------------------
# PennyLane emitters (mirror Qiskit semantics)
# ---------------------------------------------------------------------------

def _pl_controlled_x(qml: Any, ctrls: Sequence[int], tgt: int, ctrl_vals: Optional[Sequence[int]] = None) -> None:
    ctrls = list(ctrls)
    if ctrl_vals is None:
        ctrl_vals = [1] * len(ctrls)
    else:
        ctrl_vals = list(ctrl_vals)
    if not ctrls:
        qml.PauliX(wires=tgt)
    elif len(ctrls) == 1:
        if ctrl_vals[0] == 0:
            qml.PauliX(wires=ctrls[0])
        qml.CNOT(wires=[ctrls[0], tgt])
        if ctrl_vals[0] == 0:
            qml.PauliX(wires=ctrls[0])
    elif len(ctrls) == 2 and ctrl_vals == [1, 1]:
        qml.Toffoli(wires=[ctrls[0], ctrls[1], tgt])
    else:
        qml.MultiControlledX(wires=list(ctrls) + [tgt], control_values=ctrl_vals)


def _controlled_increment_pennylane(qml: Any, ctrls: Sequence[int], counter: Sequence[int]) -> None:
    ctrls = list(ctrls)
    counter = list(counter)
    w = len(counter)
    for i in range(w - 1, 0, -1):
        _pl_controlled_x(qml, list(ctrls) + counter[:i], counter[i])
    _pl_controlled_x(qml, ctrls, counter[0])


def _controlled_decrement_pennylane(qml: Any, ctrls: Sequence[int], counter: Sequence[int]) -> None:
    ctrls = list(ctrls)
    counter = list(counter)
    w = len(counter)
    _pl_controlled_x(qml, ctrls, counter[0])
    for i in range(1, w):
        _pl_controlled_x(qml, list(ctrls) + counter[:i], counter[i])


def _match_value_to_flag_pennylane(qml: Any, counter: Sequence[int], value: int, flag: int) -> None:
    counter = list(counter)
    w = len(counter)
    if value < 0 or value >= (1 << w):
        return
    zero_bits = [counter[i] for i in range(w) if ((value >> i) & 1) == 0]
    for q in zero_bits:
        qml.PauliX(wires=q)
    _pl_controlled_x(qml, counter, flag)
    for q in zero_bits:
        qml.PauliX(wires=q)


def _compare_counter_pennylane(
    qml: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
) -> None:
    counter = list(counter)
    w = len(counter)
    if kind == "exactly_k":
        _match_value_to_flag_pennylane(qml, counter, k, flag)
        return
    if kind == "at_most_k":
        upper = min(k, max_weight, (1 << w) - 1)
        for v in range(0, upper + 1):
            _match_value_to_flag_pennylane(qml, counter, v, flag)
        return
    if kind == "at_least_k":
        lower = max(k, 0)
        upper = min(max_weight, (1 << w) - 1)
        if lower > upper:
            return
        for v in range(lower, upper + 1):
            _match_value_to_flag_pennylane(qml, counter, v, flag)
        return
    raise InvalidCardinalityConstraint(f"Unknown kind {kind!r}")


def _emit_cardinality_blocks_pennylane(qml: Any, layout: CardinalityLayout, *, uncompute: bool = False) -> None:
    blocks = list(layout.counter_blocks)
    if uncompute:
        blocks = list(reversed(blocks))
    for block in blocks:
        vars_q = block["var_qubits"]
        counter = block["counter"]
        flag = block["flag"]
        if not uncompute:
            for q in vars_q:
                _controlled_increment_pennylane(qml, [q], counter)
            _compare_counter_pennylane(
                qml,
                counter,
                kind=block["kind"],
                k=int(block["k"]),
                flag=flag,
                max_weight=int(block["max_weight"]),
            )
        else:
            _compare_counter_pennylane(
                qml,
                counter,
                kind=block["kind"],
                k=int(block["k"]),
                flag=flag,
                max_weight=int(block["max_weight"]),
            )
            for q in reversed(list(vars_q)):
                _controlled_decrement_pennylane(qml, [q], counter)


def build_cardinality_oracle_pennylane_ir(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    include_state_prep: bool = False,
) -> Tuple[Any, CardinalityLayout, Dict[str, Any]]:
    """PennyLane tape → QdAlgorithmIR。"""
    import pennylane as qml  # type: ignore
    from pennylane.transforms import decompose  # type: ignore

    from qudas.exchange.pennylane_io import pennylane_tape_to_ir
    from qudas.gate.ir import QdAlgorithmIR, QdGateIR
    from qudas.problem.amplitude import _compute_ir_depth

    if num_state_qubits > MAX_REVERSIBLE_CARDINALITY_N:
        raise InvalidCardinalityConstraint(
            f"n={num_state_qubits} exceeds MAX_REVERSIBLE_CARDINALITY_N={MAX_REVERSIBLE_CARDINALITY_N}"
        )
    layout = plan_cardinality_layout(num_state_qubits, constraints, num_cnf_clauses=0)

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

    with EnumerationGuard(label="build_cardinality_oracle_pennylane"):
        t0 = time.perf_counter()
        with qml.tape.QuantumTape() as oracle_tape:
            _emit_cardinality_blocks_pennylane(qml, layout, uncompute=False)
            flags = list(layout.flag_qubits)
            obj = layout.objective_qubit
            if not flags:
                qml.PauliX(wires=obj)
            else:
                _pl_controlled_x(qml, flags, obj)
            _emit_cardinality_blocks_pennylane(qml, layout, uncompute=True)

        if oracle_tape.operations:
            [oracle_dec], _ = decompose(
                oracle_tape, gate_set=supported_ops, max_expansion=12
            )
            oracle_ir = pennylane_tape_to_ir(oracle_dec)
        else:
            oracle_ir = QdAlgorithmIR(gates=[], num_qubits=layout.total_qubits)

        if include_state_prep:
            sp = [QdGateIR(gate="h", targets=[q]) for q in range(layout.num_state_qubits)]
            a_ir = QdAlgorithmIR(gates=sp + list(oracle_ir.gates), num_qubits=layout.total_qubits)
        else:
            a_ir = QdAlgorithmIR(gates=list(oracle_ir.gates), num_qubits=layout.total_qubits)
        build_time = time.perf_counter() - t0

    resources = {
        "num_variables": layout.num_state_qubits,
        "num_clauses": 0,
        "num_literals": 0,
        "ancilla_qubits": layout.num_ancilla,
        "logical_qubits_state": layout.num_state_qubits,
        "total_qubits": layout.total_qubits,
        "objective_qubit": layout.objective_qubit,
        "oracle_logical_gate_count": len(oracle_tape.operations),
        "oracle_logical_depth": None,
        "oracle_decomposed_gate_count": len(oracle_ir.gates),
        "oracle_decomposed_depth": _compute_ir_depth(oracle_ir),
        "oracle_construction": "reversible_binary_counter",
        "cardinality_synthesis": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "ancilla_kind": "clean",
        "classical_enumerations_during_synthesis": 0,
        "layout": layout.to_dict(),
        "build_time_s": build_time,
        "decomposition_sdk": "pennylane",
        "gate_basis": sorted({g.gate for g in a_ir.gates}),
        "counter_widths": [b["counter_width"] for b in layout.counter_blocks],
    }
    return a_ir, layout, resources


def verify_cardinality_oracle_qiskit(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    atol: float = 1e-8,
    max_n_for_full_enum: int = 10,
) -> Dict[str, Any]:
    """独立検証: 全基底で U_f|x⟩|0⟩|0⟩ = |x⟩|0⟩|f(x)⟩ かつ ancilla uncompute。"""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    if num_state_qubits > max_n_for_full_enum:
        raise ValueError(
            f"Full basis verification limited to n<={max_n_for_full_enum}, got {num_state_qubits}"
        )
    cons_list = list(constraints)
    qc_oracle, layout, resources = build_cardinality_oracle_qiskit(
        num_state_qubits, cons_list, include_state_prep=False
    )
    n = layout.num_state_qubits
    obj = layout.objective_qubit
    total = layout.total_qubits
    mismatches: List[Dict[str, Any]] = []
    for idx in range(1 << n):
        bits = [(idx >> q) & 1 for q in range(n)]
        expected_f = 1 if evaluate_structured_cardinality(bits, cons_list) else 0
        qc = QuantumCircuit(total)
        for q in range(n):
            if bits[q]:
                qc.x(q)
        qc.compose(qc_oracle, inplace=True)
        sv = Statevector.from_instruction(qc)
        probs = np.abs(np.asarray(sv.data)) ** 2
        peak = int(np.argmax(probs))
        expected_basis = idx + (expected_f << obj)
        if peak != expected_basis or probs[peak] < 1.0 - atol:
            mismatches.append(
                {
                    "input": idx,
                    "expected_basis": expected_basis,
                    "got_peak": peak,
                    "peak_prob": float(probs[peak]),
                    "expected_f": expected_f,
                }
            )
        # ancilla (n .. obj-1) must be |0>
        for a in range(n, obj):
            p1 = float(sv.probabilities([a])[1])
            if p1 > atol:
                mismatches.append({"input": idx, "ancilla": a, "p1": p1})
    return {
        "num_tested": 1 << n,
        "num_mismatches": len(mismatches),
        "mismatches": mismatches[:16],
        "ok": len(mismatches) == 0,
        "resources": resources,
        "layout": layout.to_dict(),
        "search_space_qubits": n,
    }


def audit_binomial_vs_reversible(
    n: int,
    k: int,
    *,
    relation: str = "at_most_k",
) -> Dict[str, Any]:
    """従来二項係数方式と可逆カウンタ方式の規模比較（合成時列挙なし）。"""
    from .business_constraints import MAX_BINOMIAL_CLAUSES, _ncr

    if relation == "exactly_k":
        n_clauses = _ncr(n, k + 1) + _ncr(n, n - k + 1) if 0 <= k <= n else None
        # at_most + at_least
        n_clauses_at_most = _ncr(n, k + 1) if k < n else 0
        n_clauses_at_least = _ncr(n, (n - k) + 1) if k > 0 else 0
        # encode_at_least_k uses at_most_(n-k) on negated → C(n, n-k+1) = C(n, k-1)? 
        # Actually encode_at_least_k_binomial(lits, k) = encode_at_most_k(neg, n-k)
        # which creates C(n, (n-k)+1) = C(n, n-k+1) = C(n, k-1) for k>=1
        n_clauses = n_clauses_at_most + (
            _ncr(n, (n - k) + 1) if k > 0 and k <= n else (0 if k <= 0 else 1)
        )
    elif relation == "at_least_k":
        n_clauses = _ncr(n, (n - k) + 1) if 0 < k <= n else (0 if k <= 0 else None)
    else:
        n_clauses = _ncr(n, k + 1) if k < n else 0

    binomial_ok = n_clauses is not None and n_clauses <= MAX_BINOMIAL_CLAUSES
    w = counter_width(n) if n > 0 else 1
    rev = estimate_reversible_counter_resources(n, num_constraints=1, num_cnf_clauses=0)
    return {
        "n": n,
        "k": k,
        "relation": relation,
        "binomial": {
            "num_clauses_estimate": n_clauses,
            "within_limit": binomial_ok,
            "limit": MAX_BINOMIAL_CLAUSES,
            "auxiliary_search_qubits": 0,
        },
        "reversible_counter": {
            "counter_width": w,
            "ancilla_qubits": rev["ancilla_qubits"],
            "ancilla_kind": "clean",
            "estimated_logical_gate_count": rev["estimated_logical_gate_count"],
            "auxiliary_search_qubits": 0,
            "within_construction_limit": n <= MAX_REVERSIBLE_CARDINALITY_N
            and w <= MAX_REVERSIBLE_COUNTER_WIDTH,
        },
    }


__all__ = [
    "CARDINALITY_SYNTHESIS_BINOMIAL",
    "CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER",
    "SUPPORTED_CARDINALITY_SYNTHESIS",
    "CARDINALITY_KINDS",
    "MAX_REVERSIBLE_CARDINALITY_N",
    "MAX_REVERSIBLE_COUNTER_WIDTH",
    "InvalidCardinalityConstraint",
    "StructuredCardinalityConstraint",
    "CardinalityLayout",
    "normalize_cardinality_synthesis",
    "counter_width",
    "dedupe_preserve_order",
    "evaluate_hamming_relation",
    "evaluate_structured_cardinality",
    "estimate_reversible_counter_resources",
    "parse_structured_cardinality_list",
    "get_structured_cardinality_from_spec",
    "spec_uses_reversible_cardinality",
    "plan_cardinality_layout",
    "build_cardinality_oracle_qiskit",
    "build_cardinality_oracle_pennylane_ir",
    "verify_cardinality_oracle_qiskit",
    "audit_binomial_vs_reversible",
]
