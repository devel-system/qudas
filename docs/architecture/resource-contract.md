# Cross-SDK Resource Contract（v0.3.23 / v0.3.26）

## Resource Stages

| Stage | Meaning | Typical metrics |
|-------|---------|-----------------|
| `logical` | Qudas IR / Oracle 構成段階 | logical qubits, ancilla, logical gates/depth, oracle queries |
| `decomposed` | ゲート分解後 | decomposed gates/depth, 1q/2q, multi-controlled, decomposition ancilla, basis |
| `compiled` | SDK transpile / ターゲット条件付き | compiled gates/depth, total qubits, opt level, compilation time |

Physical QPU 固有指標（エラー率・Queue・実機実行時間）は未計測なら含めない。

## Measurement status（v0.3.26）

| Status | Meaning |
|--------|---------|
| `measured` | 実際に構築・分解した回路から得た値 |
| `derived_exact` | 数学的に厳密導出した値（例: atomic gate の展開コスト = 1） |
| `derived` | legacy alias（`derived_exact` 推奨） |
| `proven_upper_bound` | 分解規則に基づき証明できる上界 |
| `proven_lower_bound` | 証明できる下界（例: partial 展開済みゲート数） |
| `upper_bound` | **ヒューリスティック**上界（証明なし・後方互換キー） |
| `estimated` | 経験的・ヒューリスティックな点推定 |
| `not_available` | 取得できなかった値（0 埋めしない） |
| `unsupported` | 対象外（例: PennyLane compiled） |

**経験的に推定が実測より大きかったという事実だけでは、数学的上界を証明したことにならない。**
MCX / Toffoli の分解コストは現状 `estimated` / `upper_bound`(heuristic) であり、`proven_upper_bound` を名乗らない。

Atomic 1q/2q のみ `derived_exact` / `proven_upper_bound` を付与する（rule_version: `v0.3.26-atomic-proven-mcx-heuristic-1`）。

Depth の証明済み上界は並列性・ancilla 再利用の未整理のため **主張しない**（lower bound のみ）。

## Comparability

- Same Logical IR
- Same Decomposition Basis
- Different Basis / SDK-specific（数値保持、`comparable=False`）
- Same Backend / optimization conditions（compiled）

## ResourceBudget 判定（v0.3.26）

資源値 R、上限 B:

| 判定 | 条件 | verdict |
|------|------|---------|
| 安全受理 | measured R≤B、または proven_upper U≤B | `accepted_measured` / `accepted_proven_upper` |
| 安全拒否 | measured R>B、または proven_lower L>B | `budget_exceeded` |
| 未確定 | 推定・heuristic upper のみ | `resource_unverified` |

- `require_verified_resources=True`: 未検証を成功としない（`ResourceUnverified`）
- `reject_unknown_resources=True`: 未計測を予算内とみなさない
- heuristic upper > B は **超過の証明ではない**。ゲート上限がある場合は安全側に拒否し、`verdict=resource_unverified`
- logical 値を decomposed の検証証拠として使わない

`ResourceUnverified` は `ResourceBudgetExceeded` の下位クラス（既存 catch 互換）。

## Cross-SDK

- Qiskit: logical / decomposed（bounded） / compiled（transpile）
- PennyLane: decomposed は IR ゲート数（再分解なし）を measured 扱い、compiled は `unsupported`
