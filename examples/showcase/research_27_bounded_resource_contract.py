"""研究サンプル: Bounded Compilation と Resource Contract の段階区別。"""

from __future__ import annotations

from qudas.application.business_constraints import compile_business_problem
from qudas.application.oracle_resource import ResourceBudget, ResourceBudgetExceeded
from qudas.application.resource_contract import (
    are_resources_comparable,
    snapshot_from_synthesis_result,
)
from qudas.application.reversible_oracle import synthesize_reversible_cnf


def _spec(n: int, k: int):
    items = [f"x{i}" for i in range(n)]
    return compile_business_problem(
        items=items,
        constraints=[{"kind": "at_most_k", "variables": items, "k": k}],
        cardinality_synthesis="reversible_counter",
        name=f"research_card_n{n}",
    )


def main() -> None:
    for n, k in ((8, 4), (20, 10), (32, 16)):
        syn_q = synthesize_reversible_cnf(
            _spec(n, k),
            backend="qiskit",
            include_state_prep=False,
            resource_budget=ResourceBudget(resource_stage="logical"),
        )
        snap = snapshot_from_synthesis_result(syn_q)
        rep = syn_q.resources.get("decomposition_report") or {}
        print(
            {
                "n": n,
                "sdk": "qiskit",
                "decomp_status": rep.get("status"),
                "logical_gates": syn_q.resources.get("oracle_logical_gate_count"),
                "decomposed_measured": syn_q.resources.get(
                    "oracle_decomposed_gate_count"
                ),
                "decomposed_estimated": syn_q.resources.get(
                    "oracle_decomposed_gate_count_estimated"
                ),
                "decomposed_upper_bound": syn_q.resources.get(
                    "oracle_decomposed_gate_count_upper_bound"
                ),
                "snapshot_metrics": len(snap.metrics),
            }
        )

    # 未計測を成功扱いしない
    try:
        synthesize_reversible_cnf(
            _spec(32, 16),
            backend="qiskit",
            include_state_prep=False,
            resource_budget=ResourceBudget(
                max_decomposed_gates=1_000_000,
                resource_stage="decomposed",
                require_verified_resources=True,
            ),
        )
        print({"require_verified": "UNEXPECTED_PASS"})
    except ResourceBudgetExceeded as exc:
        print({"require_verified": "rejected", "reason": str(exc)[:160]})

    # Cross-SDK comparable key（compiled は PennyLane unsupported）
    syn_pl = synthesize_reversible_cnf(
        _spec(6, 2),
        backend="pennylane",
        include_state_prep=False,
        resource_budget=ResourceBudget(resource_stage="logical"),
    )
    syn_qk = synthesize_reversible_cnf(
        _spec(6, 2),
        backend="qiskit",
        include_state_prep=False,
        resource_budget=ResourceBudget(resource_stage="logical"),
    )
    a = snapshot_from_synthesis_result(syn_qk)
    b = snapshot_from_synthesis_result(syn_pl)
    cmp_info = are_resources_comparable(a, b, resource_stage="logical")
    print(
        {
            "logical_comparable": cmp_info.get("comparable"),
            "reasons": (cmp_info.get("reasons") or [])[:3],
        }
    )


if __name__ == "__main__":
    main()
