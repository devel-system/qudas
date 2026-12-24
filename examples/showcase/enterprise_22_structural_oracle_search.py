#!/usr/bin/env python3
"""Enterprise sample: structural CNF oracle + Grover/BBHT + classical baseline.

業務イメージ: 二値の構成選択（必須・禁止・同時選択禁止・依存）。
利用者は量子回路を直接設計せず、制約を宣言する。
"""

from __future__ import annotations

import json

from qudas.algorithms import AmplitudeAmplification
from qudas.applications import BooleanFeasibilitySearch


def main() -> None:
    # 項目: wifi, vpn, firewall, logging  （同時に wifi+vpn 禁止、firewall 必須、logging は vpn 依存）
    search = BooleanFeasibilitySearch(
        variable_names=["wifi", "vpn", "firewall", "logging"],
        oracle_spec={"kind": "cnf", "clauses": [[3]]},  # firewall 必須 (DIMACS: x3)
        constraints=[
            {"kind": "fix", "variable": "firewall"},
            {"kind": "at_most_one", "variables": ["wifi", "vpn"]},
            {"kind": "implies", "if": "vpn", "then": "logging"},
        ],
        oracle_synthesis="reversible_cnf",
        classical_baseline="dpll_like",
        name="config_feasibility",
    )

    classical = search.solve_classical(method="dpll_like")
    print("=== Classical baseline ===")
    print(
        json.dumps(
            {k: classical[k] for k in ("found", "assignment", "classical_baseline")},
            indent=2,
        )
    )

    quantum = search.solve(
        AmplitudeAmplification(
            backend="pennylane",
            execution_mode="exact",
            solution_count="unknown",
            max_oracle_queries=64,
            seed=42,
        )
    )
    print("=== Quantum BBHT (structural oracle) ===")
    keys = [
        "found",
        "assignment",
        "oracle_synthesis",
        "outcome",
        "cost_breakdown",
        "quantum_classical_comparison",
        "quantum_advantage_claimed",
    ]
    print(json.dumps({k: quantum.get(k) for k in keys}, indent=2, default=str))


if __name__ == "__main__":
    main()
