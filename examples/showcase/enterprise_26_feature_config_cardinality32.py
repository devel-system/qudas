"""企業サンプル: 32 機能の構成探索（Cardinality + 依存）。資源評価中心。"""

from __future__ import annotations

from qudas.application.business_constraints import (
    MAX_BINOMIAL_CLAUSES,
    compile_business_problem,
)
from qudas.application.oracle_resource import (
    ResourceBudget,
    estimate_layout_for_strategy,
)
from qudas.application.reversible_cardinality import audit_binomial_vs_reversible
from qudas.application.reversible_oracle import synthesize_reversible_cnf


def main() -> None:
    n, k = 32, 16
    items = [f"Feat{i:02d}" for i in range(n)]
    audit = audit_binomial_vs_reversible(n, k, relation="exactly_k")
    print(
        "binomial_within_limit",
        audit["binomial"]["within_limit"],
        "limit",
        MAX_BINOMIAL_CLAUSES,
    )
    print("reversible", audit["reversible_counter"])

    constraints = [
        {"type": "exactly_k", "items": items, "k": k},
        {"type": "required", "item": "Feat00"},
        {"type": "implies", "if": "Feat01", "then": "Feat02"},
        {"type": "mutex", "items": ["Feat03", "Feat04", "Feat05"]},
    ]
    spec = compile_business_problem(
        items=items,
        constraints=constraints,
        cardinality_synthesis="reversible_counter",
        name="feature_config_n32",
    )
    layout = estimate_layout_for_strategy(spec, "standard")
    print("layout_estimate", layout)

    # 合成は行うが、巨大回路の深い decompose 待ちを避けるため論理指標を主に報告
    budget = ResourceBudget(
        max_total_qubits=256,
        max_ancilla=128,
        resource_stage="logical",
        optimize_for="balanced",
    )
    syn = synthesize_reversible_cnf(
        spec,
        backend="qiskit",
        include_state_prep=False,
        synthesis_strategy="standard",
        resource_budget=budget,
    )
    print(
        {
            "total_qubits": syn.total_qubits,
            "ancilla": syn.num_ancilla,
            "logical_gates": syn.resources.get("oracle_logical_gate_count"),
            "logical_depth": syn.resources.get("oracle_logical_depth"),
            "decomposed_gates": syn.resources.get("oracle_decomposed_gate_count"),
            "enumerations": syn.resources.get(
                "classical_enumerations_during_synthesis"
            ),
            "search_space": syn.resources.get("search_space_qubits"),
            "build_time_s": syn.build_time_s,
        }
    )


if __name__ == "__main__":
    main()
