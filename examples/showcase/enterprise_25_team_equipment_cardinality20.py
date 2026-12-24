"""企業サンプル: 20 項目のチーム・設備構成（Cardinality + 依存・排他）。

大規模側は回路合成・論理資源計測が主目的（重い decompose / 状態ベクトルはしない）。
"""

from __future__ import annotations

from qudas.application.business_constraints import compile_business_problem
from qudas.application.resource_contract import (
    RESOURCE_STAGE_LOGICAL,
    snapshot_from_synthesis_result,
)
from qudas.application.reversible_oracle import synthesize_reversible_cnf
from qudas.application.reversible_cardinality import audit_binomial_vs_reversible
from qudas.applications import BooleanFeasibilitySearch
from qudas.result import visualize_oracle_scaling


def main() -> None:
    items = [f"Slot{i:02d}" for i in range(20)]
    constraints = [
        {"type": "exactly_k", "items": items, "k": 10},
        {"type": "required", "item": "Slot00"},
        {"type": "forbid", "item": "Slot19"},
        {"type": "implies", "if": "Slot01", "then": "Slot02"},
        {"type": "mutex", "items": ["Slot03", "Slot04"]},
    ]

    audit = audit_binomial_vs_reversible(20, 10, relation="exactly_k")
    print("binomial_within_limit", audit["binomial"]["within_limit"])
    print("reversible_estimate", audit["reversible_counter"])

    spec = compile_business_problem(
        items=items,
        constraints=constraints,
        cardinality_synthesis="reversible_counter",
        name="team_equipment_n20",
    )
    print("num_variables", spec.num_variables)
    print("encoding", spec.metadata.get("encoding"))

    # 大規模: 論理レイアウト見積 + 合成時間（decompose は資源 dict の論理側を優先表示）
    syn_q = synthesize_reversible_cnf(spec, backend="qiskit", include_state_prep=False)
    snap = snapshot_from_synthesis_result(syn_q)
    print(
        "qiskit resources",
        {
            "total_qubits": syn_q.total_qubits,
            "ancilla": syn_q.num_ancilla,
            "logical_gates": snap.value(
                "logical_gate_count", resource_stage=RESOURCE_STAGE_LOGICAL
            ),
            "logical_depth": snap.value(
                "logical_circuit_depth", resource_stage=RESOURCE_STAGE_LOGICAL
            ),
            "decomposed_gates": syn_q.resources.get("oracle_decomposed_gate_count"),
            "search_space_qubits": syn_q.resources.get("search_space_qubits"),
            "enumerations": syn_q.resources.get(
                "classical_enumerations_during_synthesis"
            ),
            "build_time_s": syn_q.build_time_s,
        },
    )

    # 小規模版で古典 Baseline
    small_items = items[:6]
    app = BooleanFeasibilitySearch(
        items=small_items,
        constraints=[
            {"type": "exactly_k", "items": small_items, "k": 3},
            {"type": "required", "item": small_items[0]},
        ],
        oracle_synthesis="reversible_cnf",
        cardinality_synthesis="reversible_counter",
        classical_baseline=True,
    )
    classical = app.solve_classical()
    print(
        "small classical found",
        classical.get("found"),
        classical.get("assignment_bits"),
    )

    # scaling: 小〜中規模のみ（decompose 可能な範囲）
    rows = []
    for n, k in [(4, 2), (6, 3), (8, 4)]:
        for card in ("binomial", "reversible_counter"):
            its = [f"x{i}" for i in range(n)]
            sp = compile_business_problem(
                items=its,
                constraints=[{"type": "exactly_k", "items": its, "k": k}],
                cardinality_synthesis=card,
            )
            syn = synthesize_reversible_cnf(
                sp, backend="qiskit", include_state_prep=False
            )
            rows.append(
                {
                    "n": n,
                    "series_key": card,
                    "oracle_logical_gate_count": syn.resources.get(
                        "oracle_logical_gate_count"
                    ),
                    "ancilla_qubits": syn.num_ancilla,
                }
            )
    visualize_oracle_scaling(
        rows,
        metric="oracle_logical_gate_count",
        show=False,
        save_path="enterprise25_cardinality_scaling.png",
        title="Binomial vs reversible_counter (logical gates)",
    )
    print("saved enterprise25_cardinality_scaling.png")


if __name__ == "__main__":
    main()
