# Business Constraint DSL (v0.3.21 / v0.3.22)

```python
from qudas.applications import BooleanFeasibilitySearch

app = BooleanFeasibilitySearch(
    items=["A", "B", "C"],
    constraints=[
        {"type": "required", "item": "A"},
        {"type": "implies", "if": "A", "then": "B"},
        {"type": "exactly_k", "items": ["A", "B", "C"], "k": 2},
    ],
    oracle_synthesis="reversible_cnf",
    cardinality_synthesis="reversible_counter",  # v0.3.22: binomial (default) | reversible_counter
)
```

## Cardinality encoding

| `cardinality_synthesis` | Behavior |
|-------------------------|----------|
| `binomial` (default) | Binomial CNF on **search variables only** (no auxiliary Grover qubits). Too-large encodings raise at compile time. |
| `reversible_counter` | Structural reversible binary counter. Work ancilla are clean and uncomputed; search dimension stays \(2^n\). |

Duplicate items inside one cardinality constraint are deduplicated so the same variable is not counted twice.
