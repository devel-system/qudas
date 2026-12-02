# Business Constraint DSL (v0.3.21)

```python
from qudas.applications import BooleanFeasibilitySearch

app = BooleanFeasibilitySearch(
    items=["A", "B", "C"],
    constraints=[
        {"type": "required", "item": "A"},
        {"type": "implies", "if": "A", "then": "B"},
        {"type": "exactly_k", "items": ["A", "B", "C"], "k": 2},
    ],
)
```

Cardinality uses binomial CNF on **search variables only** (no auxiliary Grover qubits).
Too-large encodings raise at compile time.
