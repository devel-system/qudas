# 構造化 Oracle / 制約充足ガイド（v0.3.18–0.3.19）

## 最短例

```python
from qudas.applications import BooleanFeasibilitySearch
from qudas.algorithms import AmplitudeAmplification

search = BooleanFeasibilitySearch(
    variable_names=["wifi", "vpn", "firewall"],
    clauses=[[3]],  # firewall 必須 (DIMACS)
    constraints=[
        {"kind": "at_most_one", "variables": ["wifi", "vpn"]},
        {"kind": "fix", "variable": "firewall"},
    ],
    oracle_synthesis="reversible_cnf",
    classical_baseline="dpll_like",
)

classical = search.solve_classical()
quantum = search.solve(
    AmplitudeAmplification(
        backend="pennylane",
        execution_mode="exact",
        solution_count="unknown",
        max_oracle_queries=64,
        seed=42,
    )
)
```

## 3 階層 I/O

1. Application: 業務項目・制約・探索予算
2. Algorithm: Grover (known M) / BBHT (unknown M) / Classical baseline
3. Framework: Qiskit / PennyLane / 古典ソルバ → 正規化結果

## 注意

- `truth_table` は合成前に 2^n 列挙する（後方互換）
- `reversible_cnf` は合成時列挙なし。予算内未発見は UNSAT 証明ではない
- Query Complexity と Gate Complexity を混同しない
