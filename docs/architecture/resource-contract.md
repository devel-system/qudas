# Cross-SDK Resource Contract（v0.3.23）

## Resource Stages

| Stage | Meaning | Typical metrics |
|-------|---------|-----------------|
| `logical` | Qudas IR / Oracle 構成段階 | logical qubits, ancilla, logical gates/depth, oracle queries |
| `decomposed` | ゲート分解後 | decomposed gates/depth, 1q/2q, multi-controlled, decomposition ancilla, basis |
| `compiled` | SDK transpile / ターゲット条件付き | compiled gates/depth, total qubits, opt level, compilation time |

Physical QPU 固有指標（エラー率・Queue・実機実行時間）は未計測なら含めない。

## Measurement status

`measured` / `estimated` / `derived` / `not_available` / `unsupported`

未測定値を `0` で埋めない。

## Comparability

- Same Logical IR
- Same Decomposition Basis
- Different Basis / SDK-specific（数値保持、`comparable=False`）
- Same Backend / optimization conditions（compiled）

## ResourceBudget

`resource_stage` で判定段階を明示。`measure_compiled=True` のときのみ transpile 実測。
見積り通過後に compiled が予算超過なら実行前に `ResourceBudgetExceeded`。
