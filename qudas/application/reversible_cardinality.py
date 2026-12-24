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

# 比較回路戦略（v0.3.24）
# - direct: 定数 k との可逆加算キャリー比較 O(w)（既定）
# - or_of_equality: 旧方式。counter==v の OR 集約 O(min(k,n-k)·w)
COMPARATOR_STRATEGY_DIRECT = "direct"
COMPARATOR_STRATEGY_OR_EQUALITY = "or_of_equality"
COMPARATOR_STRATEGY_ALIASES = {
    "direct": COMPARATOR_STRATEGY_DIRECT,
    "constant": COMPARATOR_STRATEGY_DIRECT,
    "constant_comparator": COMPARATOR_STRATEGY_DIRECT,
    "reversible_comparator": COMPARATOR_STRATEGY_DIRECT,
    "borrow": COMPARATOR_STRATEGY_DIRECT,
    "or_of_equality": COMPARATOR_STRATEGY_OR_EQUALITY,
    "or-equality": COMPARATOR_STRATEGY_OR_EQUALITY,
    "equality_or": COMPARATOR_STRATEGY_OR_EQUALITY,
    "legacy": COMPARATOR_STRATEGY_OR_EQUALITY,
}
SUPPORTED_COMPARATOR_STRATEGIES = (
    COMPARATOR_STRATEGY_DIRECT,
    COMPARATOR_STRATEGY_OR_EQUALITY,
)
DEFAULT_COMPARATOR_STRATEGY = COMPARATOR_STRATEGY_DIRECT

CARDINALITY_KINDS = (
    "at_most_k",
    "at_least_k",
    "exactly_k",
    "at_most_one",
    "exactly_one",
)

# 合成・資源計測の安全上限（状態ベクトル・フルシミュは別制限）
MAX_REVERSIBLE_CARDINALITY_N = 64
MAX_REVERSIBLE_COUNTER_WIDTH = 8  # ceil(log2(n+1)) <= 8 → n <= 255


class InvalidCardinalityConstraint(ValueError):
    """Cardinality 制約が無効。"""


def normalize_comparator_strategy(value: Optional[str]) -> str:
    """比較回路戦略を正規化する。未指定時は direct（v0.3.24 既定）。"""
    if value is None or str(value).strip() == "":
        return DEFAULT_COMPARATOR_STRATEGY
    s = str(value).strip().lower()
    if s not in COMPARATOR_STRATEGY_ALIASES:
        raise InvalidCardinalityConstraint(
            f"Unknown comparator_strategy {value!r}; "
            f"supported={list(SUPPORTED_COMPARATOR_STRATEGIES)}"
        )
    return COMPARATOR_STRATEGY_ALIASES[s]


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
    comparator_strategy: Optional[str] = None,
    kind: str = "at_most_k",
    k: Optional[int] = None,
) -> Dict[str, Any]:
    """構造的計数方式の資源見積（列挙なし・経験的オーダー）。

    Binary counter:
      - counter width w = ⌈log2(n+1)⌉
      - clean ancilla: w (counter) + 1 (flag)  per cardinality block
        + 共有 compare workspace 1（direct 時）
      - controlled increment: 各変数について O(w) の MCX/CX → O(n w) gates
      - compare:
          * direct: O(w) 加算キャリー（k 非依存）
          * or_of_equality: O(#values · w)、#values ≈ k+1 or n-k+1

    注: カウンタ幅 w と総 Oracle gate 数を混同しない。
    本見積は実測ではなく estimation（上界証明ではない）。
    """
    n = int(n_vars_in_constraint)
    w = counter_width(n) if n > 0 else 1
    strategy = normalize_comparator_strategy(comparator_strategy)
    # 制約ごとに counter+flag を確保（単純で正しい。共有最適化は将来）
    card_ancilla = num_constraints * (w + 1)
    compare_workspace = 1 if strategy == COMPARATOR_STRATEGY_DIRECT else 0
    cnf_ancilla = int(num_cnf_clauses)
    total_ancilla = card_ancilla + cnf_ancilla + compare_workspace
    # compute+uncompute controlled-incr ≈ 2 * n * w
    counter_gates = num_constraints * (2 * n * w)
    if strategy == COMPARATOR_STRATEGY_OR_EQUALITY:
        kk = n // 2 if k is None else int(k)
        if kind == "exactly_k":
            n_eq = 1
        elif kind == "at_least_k":
            n_eq = max(0, n - kk + 1)
        else:
            n_eq = max(0, min(kk, n) + 1)
        # 各 equality: ~2w X + 1 MCX、compute+uncompute で ×2
        compare_gates = num_constraints * (2 * n_eq * (2 * w + 1))
        compare_note = (
            f"or_of_equality: ~{n_eq} equality MCX per constraint (k-dependent)"
        )
    else:
        # direct: add const (~w increments of slices) + CX + unadd, ×2 for uncompute
        # 各 power-of-two increment は最大 O(w) → 粗い O(w^2) / compare
        compare_gates = num_constraints * (2 * (2 * w * w + 4))
        compare_note = "direct constant comparator: O(w^2) logical gates, k-independent"
    logical_gates_est = counter_gates + compare_gates + 4 + 2 * cnf_ancilla
    return {
        "method": CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER,
        "comparator_strategy": strategy,
        "counter_width": w,
        "ancilla_kind": "clean",
        "cardinality_ancilla": card_ancilla,
        "compare_workspace_ancilla": compare_workspace,
        "cnf_clause_ancilla": cnf_ancilla,
        "ancilla_qubits": total_ancilla,
        "logical_qubits_state": None,  # 呼び出し側で n_business を設定
        "estimated_logical_gate_count": logical_gates_est,
        "estimation_status": "estimated",
        "complexity_breakdown": {
            "counter_build_uncompute": counter_gates,
            "comparator_compute_uncompute": compare_gates,
            "note": compare_note,
        },
        "complexity_note": (
            "Binary reversible counter O(n w) with w=O(log n); "
            f"comparator={strategy}. "
            "Gate complexity is NOT O(log n) merely because counter width is O(log n)."
        ),
    }


def parse_structured_cardinality_list(
    raw: Optional[Sequence[Dict[str, Any]]],
) -> List[StructuredCardinalityConstraint]:
    if not raw:
        return []
    return [StructuredCardinalityConstraint.from_dict(dict(x)) for x in raw]


def get_structured_cardinality_from_spec(
    spec: Any,
) -> List[StructuredCardinalityConstraint]:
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


def _controlled_increment_qiskit(
    qc: Any, ctrls: Sequence[int], counter: Sequence[int]
) -> None:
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


def _add_constant_extended_qiskit(
    qc: Any,
    reg: Sequence[int],
    constant: int,
    carry: int,
    *,
    inverse: bool = False,
) -> None:
    """拡張レジスタ reg||carry に古典定数を加算/減算（carry は初期 |0⟩）。"""
    reg = list(reg)
    w = len(reg)
    if constant < 0 or constant >= (1 << w):
        raise InvalidCardinalityConstraint(
            f"add_constant out of range: C={constant}, w={w}"
        )
    ext = reg + [carry]
    bits = [i for i in range(w) if ((constant >> i) & 1) == 1]
    if inverse:
        for i in reversed(bits):
            _controlled_decrement_qiskit(qc, [], ext[i:])
    else:
        for i in bits:
            _controlled_increment_qiskit(qc, [], ext[i:])


def _compare_geq_constant_qiskit(
    qc: Any,
    counter: Sequence[int],
    thresh: int,
    flag: int,
    work: int,
) -> None:
    """flag ^= [counter >= thresh]。counter/work は復元。"""
    counter = list(counter)
    w = len(counter)
    if thresh <= 0:
        qc.x(flag)
        return
    if thresh >= (1 << w):
        return
    C = (1 << w) - int(thresh)
    _add_constant_extended_qiskit(qc, counter, C, work, inverse=False)
    qc.cx(work, flag)
    _add_constant_extended_qiskit(qc, counter, C, work, inverse=True)


def _compare_counter_or_equality_qiskit(
    qc: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
) -> None:
    """旧方式: Equality の XOR 集約（OR）。self-inverse。"""
    counter = list(counter)
    w = len(counter)
    if kind == "exactly_k":
        _match_value_to_flag_qiskit(qc, counter, k, flag)
        return
    if kind == "at_most_k":
        upper = min(k, max_weight, (1 << w) - 1)
        for v in range(0, upper + 1):
            _match_value_to_flag_qiskit(qc, counter, v, flag)
        return
    if kind == "at_least_k":
        lower = max(k, 0)
        upper = min(max_weight, (1 << w) - 1)
        if lower > upper:
            return
        for v in range(lower, upper + 1):
            _match_value_to_flag_qiskit(qc, counter, v, flag)
        return
    raise InvalidCardinalityConstraint(f"Unknown kind {kind!r}")


def _compare_counter_direct_qiskit(
    qc: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
    work: int,
) -> None:
    """直接定数比較。flag ^= f(counter)。work は共有クリーン ancilla。"""
    counter = list(counter)
    if kind == "exactly_k":
        _match_value_to_flag_qiskit(qc, counter, k, flag)
        return
    if kind == "at_most_k":
        if k >= max_weight:
            qc.x(flag)
            return
        if k < 0:
            return
        # [c <= k] = NOT [c >= k+1]
        _compare_geq_constant_qiskit(qc, counter, k + 1, flag, work)
        qc.x(flag)
        return
    if kind == "at_least_k":
        if k <= 0:
            qc.x(flag)
            return
        if k > max_weight:
            return
        _compare_geq_constant_qiskit(qc, counter, k, flag, work)
        return
    raise InvalidCardinalityConstraint(f"Unknown kind {kind!r}")


def _compare_counter_qiskit(
    qc: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
    comparator_strategy: str = DEFAULT_COMPARATOR_STRATEGY,
    compare_workspace: Optional[int] = None,
) -> None:
    """比較結果を flag へ XOR。self-inverse（同じ呼び出しで uncompute 可）。"""
    strategy = normalize_comparator_strategy(comparator_strategy)
    if strategy == COMPARATOR_STRATEGY_OR_EQUALITY:
        _compare_counter_or_equality_qiskit(
            qc, counter, kind=kind, k=k, flag=flag, max_weight=max_weight
        )
        return
    if compare_workspace is None:
        raise InvalidCardinalityConstraint(
            "direct comparator requires compare_workspace ancilla"
        )
    _compare_counter_direct_qiskit(
        qc,
        counter,
        kind=kind,
        k=k,
        flag=flag,
        max_weight=max_weight,
        work=int(compare_workspace),
    )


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


def _controlled_decrement_qiskit(
    qc: Any, ctrls: Sequence[int], counter: Sequence[int]
) -> None:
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
    comparator_strategy: str = DEFAULT_COMPARATOR_STRATEGY
    compare_workspace: Optional[int] = None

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
            "comparator_strategy": self.comparator_strategy,
            "compare_workspace": self.compare_workspace,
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
    comparator_strategy: Optional[str] = None,
) -> CardinalityLayout:
    n = int(num_state_qubits)
    m = int(num_cnf_clauses)
    strategy = normalize_comparator_strategy(comparator_strategy)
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
    compare_workspace: Optional[int] = None
    if strategy == COMPARATOR_STRATEGY_DIRECT and blocks:
        # 共有クリーン作業ビット（加算キャリー）。制約間で直列再利用。
        compare_workspace = cursor
        cursor += 1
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
        comparator_strategy=strategy,
        compare_workspace=compare_workspace,
    )


def _emit_cardinality_blocks_qiskit(
    qc: Any, layout: CardinalityLayout, *, uncompute: bool = False
) -> None:
    blocks = list(layout.counter_blocks)
    if uncompute:
        blocks = list(reversed(blocks))
    for block in blocks:
        vars_q = block["var_qubits"]
        counter = block["counter"]
        flag = block["flag"]
        cmp_kwargs = dict(
            kind=block["kind"],
            k=int(block["k"]),
            flag=flag,
            max_weight=int(block["max_weight"]),
            comparator_strategy=layout.comparator_strategy,
            compare_workspace=layout.compare_workspace,
        )
        if not uncompute:
            _population_count_compute_qiskit(qc, vars_q, counter)
            _compare_counter_qiskit(qc, counter, **cmp_kwargs)
        else:
            _compare_counter_qiskit(qc, counter, **cmp_kwargs)
            _population_count_uncompute_qiskit(qc, vars_q, counter)


def build_cardinality_oracle_qiskit(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    include_state_prep: bool = False,
    comparator_strategy: Optional[str] = None,
) -> Tuple[Any, CardinalityLayout, Dict[str, Any]]:
    """Cardinality のみの bit-flip Oracle（CNF なし）。"""
    from qiskit import QuantumCircuit

    if num_state_qubits > MAX_REVERSIBLE_CARDINALITY_N:
        raise InvalidCardinalityConstraint(
            f"n={num_state_qubits} exceeds MAX_REVERSIBLE_CARDINALITY_N={MAX_REVERSIBLE_CARDINALITY_N}"
        )
    layout = plan_cardinality_layout(
        num_state_qubits,
        constraints,
        num_cnf_clauses=0,
        comparator_strategy=comparator_strategy,
    )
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
        "comparator_strategy": layout.comparator_strategy,
        "ancilla_kind": "clean",
        "classical_enumerations_during_synthesis": 0,
        "layout": layout.to_dict(),
        "build_time_s": build_time,
        "counter_widths": [b["counter_width"] for b in layout.counter_blocks],
        "synthesis_provenance": {
            "comparator_strategy": layout.comparator_strategy,
            "compare_workspace": layout.compare_workspace,
            "oracle_construction": "reversible_binary_counter",
        },
    }
    return qc, layout, resources


# ---------------------------------------------------------------------------
# PennyLane emitters (mirror Qiskit semantics)
# ---------------------------------------------------------------------------


def _pl_controlled_x(
    qml: Any, ctrls: Sequence[int], tgt: int, ctrl_vals: Optional[Sequence[int]] = None
) -> None:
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


def _controlled_increment_pennylane(
    qml: Any, ctrls: Sequence[int], counter: Sequence[int]
) -> None:
    ctrls = list(ctrls)
    counter = list(counter)
    w = len(counter)
    for i in range(w - 1, 0, -1):
        _pl_controlled_x(qml, list(ctrls) + counter[:i], counter[i])
    _pl_controlled_x(qml, ctrls, counter[0])


def _controlled_decrement_pennylane(
    qml: Any, ctrls: Sequence[int], counter: Sequence[int]
) -> None:
    ctrls = list(ctrls)
    counter = list(counter)
    w = len(counter)
    _pl_controlled_x(qml, ctrls, counter[0])
    for i in range(1, w):
        _pl_controlled_x(qml, list(ctrls) + counter[:i], counter[i])


def _match_value_to_flag_pennylane(
    qml: Any, counter: Sequence[int], value: int, flag: int
) -> None:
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


def _add_constant_extended_pennylane(
    qml: Any,
    reg: Sequence[int],
    constant: int,
    carry: int,
    *,
    inverse: bool = False,
) -> None:
    reg = list(reg)
    w = len(reg)
    if constant < 0 or constant >= (1 << w):
        raise InvalidCardinalityConstraint(
            f"add_constant out of range: C={constant}, w={w}"
        )
    ext = reg + [carry]
    bits = [i for i in range(w) if ((constant >> i) & 1) == 1]
    if inverse:
        for i in reversed(bits):
            _controlled_decrement_pennylane(qml, [], ext[i:])
    else:
        for i in bits:
            _controlled_increment_pennylane(qml, [], ext[i:])


def _compare_geq_constant_pennylane(
    qml: Any,
    counter: Sequence[int],
    thresh: int,
    flag: int,
    work: int,
) -> None:
    counter = list(counter)
    w = len(counter)
    if thresh <= 0:
        qml.PauliX(wires=flag)
        return
    if thresh >= (1 << w):
        return
    C = (1 << w) - int(thresh)
    _add_constant_extended_pennylane(qml, counter, C, work, inverse=False)
    _pl_controlled_x(qml, [work], flag)
    _add_constant_extended_pennylane(qml, counter, C, work, inverse=True)


def _compare_counter_or_equality_pennylane(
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


def _compare_counter_direct_pennylane(
    qml: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
    work: int,
) -> None:
    counter = list(counter)
    if kind == "exactly_k":
        _match_value_to_flag_pennylane(qml, counter, k, flag)
        return
    if kind == "at_most_k":
        if k >= max_weight:
            qml.PauliX(wires=flag)
            return
        if k < 0:
            return
        _compare_geq_constant_pennylane(qml, counter, k + 1, flag, work)
        qml.PauliX(wires=flag)
        return
    if kind == "at_least_k":
        if k <= 0:
            qml.PauliX(wires=flag)
            return
        if k > max_weight:
            return
        _compare_geq_constant_pennylane(qml, counter, k, flag, work)
        return
    raise InvalidCardinalityConstraint(f"Unknown kind {kind!r}")


def _compare_counter_pennylane(
    qml: Any,
    counter: Sequence[int],
    *,
    kind: str,
    k: int,
    flag: int,
    max_weight: int,
    comparator_strategy: str = DEFAULT_COMPARATOR_STRATEGY,
    compare_workspace: Optional[int] = None,
) -> None:
    strategy = normalize_comparator_strategy(comparator_strategy)
    if strategy == COMPARATOR_STRATEGY_OR_EQUALITY:
        _compare_counter_or_equality_pennylane(
            qml, counter, kind=kind, k=k, flag=flag, max_weight=max_weight
        )
        return
    if compare_workspace is None:
        raise InvalidCardinalityConstraint(
            "direct comparator requires compare_workspace ancilla"
        )
    _compare_counter_direct_pennylane(
        qml,
        counter,
        kind=kind,
        k=k,
        flag=flag,
        max_weight=max_weight,
        work=int(compare_workspace),
    )


def _emit_cardinality_blocks_pennylane(
    qml: Any, layout: CardinalityLayout, *, uncompute: bool = False
) -> None:
    blocks = list(layout.counter_blocks)
    if uncompute:
        blocks = list(reversed(blocks))
    for block in blocks:
        vars_q = block["var_qubits"]
        counter = block["counter"]
        flag = block["flag"]
        cmp_kwargs = dict(
            kind=block["kind"],
            k=int(block["k"]),
            flag=flag,
            max_weight=int(block["max_weight"]),
            comparator_strategy=layout.comparator_strategy,
            compare_workspace=layout.compare_workspace,
        )
        if not uncompute:
            for q in vars_q:
                _controlled_increment_pennylane(qml, [q], counter)
            _compare_counter_pennylane(qml, counter, **cmp_kwargs)
        else:
            _compare_counter_pennylane(qml, counter, **cmp_kwargs)
            for q in reversed(list(vars_q)):
                _controlled_decrement_pennylane(qml, [q], counter)


def build_cardinality_oracle_pennylane_ir(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    include_state_prep: bool = False,
    comparator_strategy: Optional[str] = None,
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
    layout = plan_cardinality_layout(
        num_state_qubits,
        constraints,
        num_cnf_clauses=0,
        comparator_strategy=comparator_strategy,
    )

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
            sp = [
                QdGateIR(gate="h", targets=[q]) for q in range(layout.num_state_qubits)
            ]
            a_ir = QdAlgorithmIR(
                gates=sp + list(oracle_ir.gates), num_qubits=layout.total_qubits
            )
        else:
            a_ir = QdAlgorithmIR(
                gates=list(oracle_ir.gates), num_qubits=layout.total_qubits
            )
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
        "comparator_strategy": layout.comparator_strategy,
        "ancilla_kind": "clean",
        "classical_enumerations_during_synthesis": 0,
        "layout": layout.to_dict(),
        "build_time_s": build_time,
        "decomposition_sdk": "pennylane",
        "gate_basis": sorted({g.gate for g in a_ir.gates}),
        "counter_widths": [b["counter_width"] for b in layout.counter_blocks],
        "synthesis_provenance": {
            "comparator_strategy": layout.comparator_strategy,
            "compare_workspace": layout.compare_workspace,
            "oracle_construction": "reversible_binary_counter",
        },
    }
    return a_ir, layout, resources


def get_comparator_strategy_from_spec(spec: Any) -> str:
    opts = getattr(spec, "compilation_options", None) or {}
    if "comparator_strategy" in opts:
        return normalize_comparator_strategy(opts.get("comparator_strategy"))
    meta = getattr(spec, "metadata", None) or {}
    if "comparator_strategy" in meta:
        return normalize_comparator_strategy(meta.get("comparator_strategy"))
    return DEFAULT_COMPARATOR_STRATEGY


def verify_cardinality_oracle_qiskit(
    num_state_qubits: int,
    constraints: Sequence[StructuredCardinalityConstraint],
    *,
    atol: float = 1e-8,
    max_n_for_full_enum: int = 10,
    comparator_strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """独立検証: 全基底で U_f|x⟩|0⟩|0⟩ = |x⟩|0⟩|f(x)⟩ かつ ancilla uncompute。

    期待真理値は古典 Hamming Weight（回路生成ロジック非共有）で評価する。
    """
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    if num_state_qubits > max_n_for_full_enum:
        raise ValueError(
            f"Full basis verification limited to n<={max_n_for_full_enum}, got {num_state_qubits}"
        )
    cons_list = list(constraints)
    qc_oracle, layout, resources = build_cardinality_oracle_qiskit(
        num_state_qubits,
        cons_list,
        include_state_prep=False,
        comparator_strategy=comparator_strategy,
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


def audit_comparator_strategies(
    n: int,
    k: int,
    *,
    kind: str = "at_most_k",
    measure: bool = True,
) -> Dict[str, Any]:
    """OR-of-Equality と Direct Comparator の論理資源比較（列挙なし）。"""
    cons = [
        StructuredCardinalityConstraint(kind=kind, qubit_indices=tuple(range(n)), k=k)
    ]
    rows: Dict[str, Any] = {}
    for strategy in SUPPORTED_COMPARATOR_STRATEGIES:
        est = estimate_reversible_counter_resources(
            n, num_constraints=1, comparator_strategy=strategy, kind=kind, k=k
        )
        entry: Dict[str, Any] = {
            "estimated": est,
            "measurement_status": "estimated",
        }
        if measure:
            t0 = time.perf_counter()
            qc, layout, res = build_cardinality_oracle_qiskit(
                n, cons, comparator_strategy=strategy
            )
            entry["measured"] = {
                "oracle_logical_gate_count": res["oracle_logical_gate_count"],
                "oracle_logical_depth": res["oracle_logical_depth"],
                "ancilla_qubits": res["ancilla_qubits"],
                "total_qubits": res["total_qubits"],
                "build_time_s": res["build_time_s"],
                "comparator_strategy": strategy,
                "compare_workspace": layout.compare_workspace,
            }
            entry["measurement_status"] = "measured"
            entry["wall_time_s"] = time.perf_counter() - t0
            del qc
        rows[strategy] = entry
    direct_g = (
        rows[COMPARATOR_STRATEGY_DIRECT]
        .get("measured", {})
        .get("oracle_logical_gate_count")
    )
    or_g = (
        rows[COMPARATOR_STRATEGY_OR_EQUALITY]
        .get("measured", {})
        .get("oracle_logical_gate_count")
    )
    delta = None
    if direct_g is not None and or_g is not None:
        delta = {
            "logical_gate_delta": direct_g - or_g,
            "logical_gate_ratio": (direct_g / or_g) if or_g else None,
            "improved_gates": direct_g < or_g,
        }
    return {
        "n": n,
        "k": k,
        "kind": kind,
        "strategies": rows,
        "comparison": delta,
    }


__all__ = [
    "CARDINALITY_SYNTHESIS_BINOMIAL",
    "CARDINALITY_SYNTHESIS_REVERSIBLE_COUNTER",
    "SUPPORTED_CARDINALITY_SYNTHESIS",
    "COMPARATOR_STRATEGY_DIRECT",
    "COMPARATOR_STRATEGY_OR_EQUALITY",
    "SUPPORTED_COMPARATOR_STRATEGIES",
    "DEFAULT_COMPARATOR_STRATEGY",
    "CARDINALITY_KINDS",
    "MAX_REVERSIBLE_CARDINALITY_N",
    "MAX_REVERSIBLE_COUNTER_WIDTH",
    "InvalidCardinalityConstraint",
    "StructuredCardinalityConstraint",
    "CardinalityLayout",
    "normalize_cardinality_synthesis",
    "normalize_comparator_strategy",
    "counter_width",
    "dedupe_preserve_order",
    "evaluate_hamming_relation",
    "evaluate_structured_cardinality",
    "estimate_reversible_counter_resources",
    "parse_structured_cardinality_list",
    "get_structured_cardinality_from_spec",
    "get_comparator_strategy_from_spec",
    "spec_uses_reversible_cardinality",
    "plan_cardinality_layout",
    "build_cardinality_oracle_qiskit",
    "build_cardinality_oracle_pennylane_ir",
    "verify_cardinality_oracle_qiskit",
    "audit_binomial_vs_reversible",
    "audit_comparator_strategies",
]
