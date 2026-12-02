# Resource-Aware Reversible Oracle (v0.3.20)

## Strategies

| strategy | layout | notes |
|----------|--------|-------|
| standard | n + m + 1 | clause-per-ancilla (v0.3.18/19) |
| min_ancilla | n + 1 | BitFlipOracleGate / ESOP |
| min_depth | n + m + 1 + workspace | clean-ancilla MCX (`synth_mcx_n_clean_m15`) |
| sdk_hls | n + 1 | BitFlip + HighLevelSynthesis |

Mathematics of \(U_f\) is preserved across strategies. Semantic verification is outside synthesis.

## Budget

`ResourceBudget` rejects compilation when measured resources exceed limits.
Outcome `resource_budget_exceeded` is not an UNSAT proof.

From v0.3.23, budgets may specify `resource_stage` (`logical` / `decomposed` / `compiled`).
See [`resource-contract.md`](resource-contract.md).
