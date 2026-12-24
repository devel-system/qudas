#!/usr/bin/env python3
"""企業サンプル: 機能構成の依存・排他・必須・Cardinality 探索。

CNF を手書きせず、業務制約 DSL から Classical / Grover(BBHT) を切り替える。
"""

from __future__ import annotations

from qudas.algorithms import AmplitudeAmplification
from qudas.applications import BooleanFeasibilitySearch


def main() -> None:
    business = {
        "items": ["Auth", "SSO", "AuditLog", "LegacyLogin", "ApiGateway"],
        "constraints": [
            {"type": "required", "item": "Auth"},
            {"type": "implies", "if": "SSO", "then": "Auth"},
            {"type": "mutually_exclusive", "items": ["SSO", "LegacyLogin"]},
            {
                "type": "exactly_k",
                "items": ["Auth", "SSO", "AuditLog", "LegacyLogin", "ApiGateway"],
                "k": 3,
            },
            {"type": "implies", "if": "ApiGateway", "then": "AuditLog"},
        ],
        "name": "feature_configuration_search",
        "classical_baseline": True,
    }

    app = BooleanFeasibilitySearch.from_business(business)
    classical = app.solve_classical(method="dpll_like")
    print("classical:", classical["found"], classical.get("assignment"))

    quantum = app.solve(
        AmplitudeAmplification(
            solution_count="unknown",
            max_oracle_queries=128,
            backend="qiskit",
            execution_mode="exact",
            seed=21,
            synthesis_strategy="min_ancilla",
        )
    )
    print(
        "quantum:",
        quantum.get("found"),
        quantum.get("assignment"),
        "oracle=",
        quantum.get("oracle_synthesis"),
        "strategy=",
        (quantum.get("cost_breakdown") or {}).get("synthesis_strategy")
        or (quantum.get("oracle_provenance") or {}).get("synthesis_strategy"),
    )
    assert classical["found"] is True
    if quantum.get("found"):
        assert quantum.get("is_feasible") is True


if __name__ == "__main__":
    main()
