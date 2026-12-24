#!/usr/bin/env python3
"""企業サンプル: 設備・案件の二値選択（制約充足）。最適化目的とは分離。"""

from __future__ import annotations

from qudas.algorithms import AmplitudeAmplification
from qudas.application.oracle_resource import compare_synthesis_strategies
from qudas.applications import BooleanFeasibilitySearch
from qudas.result import visualize_oracle_resources


def main() -> None:
    app = BooleanFeasibilitySearch(
        items=["LineA", "LineB", "Backup", "Inspector", "NightShift"],
        constraints=[
            {"type": "exactly_one", "items": ["LineA", "LineB"]},
            {"type": "implies", "if": "NightShift", "then": "Inspector"},
            {
                "type": "at_most_k",
                "items": ["LineA", "LineB", "Backup", "Inspector", "NightShift"],
                "k": 3,
            },
            {"type": "forbid", "item": "Backup"},  # 今回は予備系を使わない
        ],
        classical_baseline="dpll_like",
        synthesis_strategy="standard",
        name="equipment_selection",
    )

    classical = app.solve_classical()
    print(
        "classical solutions hint:",
        classical.get("num_marked"),
        classical.get("assignment"),
    )

    out = app.solve(
        AmplitudeAmplification(
            solution_count="unknown",
            max_oracle_queries=96,
            backend="qiskit",
            execution_mode="exact",
            seed=5,
        )
    )
    print("quantum found:", out.get("found"), out.get("assignment"))

    # 資源比較（可視化はファイル保存のみ）
    bos = app.to_problem().boolean_oracle_spec
    cmp = compare_synthesis_strategies(bos, backend="qiskit")
    visualize_oracle_resources(
        cmp, show=False, save_path="equipment_oracle_resources.png"
    )
    print("selected strategy under default budget:", cmp.get("selected_strategy"))
    print("wrote equipment_oracle_resources.png")

    assert classical["found"] is True
    assert out.get("quantum_advantage_claimed") is False


if __name__ == "__main__":
    main()
