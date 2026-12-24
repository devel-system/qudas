"""企業サンプル: Cardinality 比較回路の資源比較（旧 OR vs 直接 Comparator）。

大規模 Statevector は実行せず、合成・資源評価・古典 baseline に限定する。
"""

from __future__ import annotations

from qudas.application.reversible_cardinality import (
    StructuredCardinalityConstraint,
    audit_comparator_strategies,
    build_cardinality_oracle_qiskit,
    evaluate_structured_cardinality,
)


def main() -> None:
    sizes = [(12, 6), (16, 8), (20, 10), (32, 16)]
    print("=== comparator resource comparison (at_most_k) ===")
    for n, k in sizes:
        audit = audit_comparator_strategies(n, k, kind="at_most_k")
        cmp_ = audit.get("comparison") or {}
        d = audit["strategies"]["direct"]["measured"]
        o = audit["strategies"]["or_of_equality"]["measured"]
        print(
            {
                "n": n,
                "k": k,
                "direct_gates": d["oracle_logical_gate_count"],
                "or_gates": o["oracle_logical_gate_count"],
                "direct_ancilla": d["ancilla_qubits"],
                "or_ancilla": o["ancilla_qubits"],
                "improved_gates": cmp_.get("improved_gates"),
                "gate_ratio": cmp_.get("logical_gate_ratio"),
            }
        )

    # 小規模: 古典 baseline + 真理値一致のサンプル
    n, k = 8, 3
    items = [f"F{i}" for i in range(n)]
    cons = [
        StructuredCardinalityConstraint(
            kind="at_most_k",
            qubit_indices=tuple(range(n)),
            k=k,
            variable_names=tuple(items),
        )
    ]
    qc, layout, res = build_cardinality_oracle_qiskit(
        n, cons, comparator_strategy="direct"
    )
    marked = 0
    for i in range(1 << n):
        bits = [(i >> q) & 1 for q in range(n)]
        if evaluate_structured_cardinality(bits, cons):
            marked += 1
    print(
        {
            "small_n": n,
            "marked_by_classical_hamming": marked,
            "oracle_logical_gates": res["oracle_logical_gate_count"],
            "comparator_strategy": res["comparator_strategy"],
            "circuit_qubits": layout.total_qubits,
            "enumerations_during_synthesis": res[
                "classical_enumerations_during_synthesis"
            ],
        }
    )
    del qc


if __name__ == "__main__":
    main()
