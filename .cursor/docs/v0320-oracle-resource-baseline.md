# v0.3.20 Oracle Resource Baseline

調査日: 2026-12-02  
基準 HEAD: `5e74ce1` (v0.3.19) → `feature/v0.3.20-oracle-optimization`  
SDK: Qiskit 2.6.2 / PennyLane 0.42.3

## 現行 (v0.3.19) standard 合成

- レジスタ: `n` state + `m` clause ancilla + 1 objective
- 手順: polarity X → MCX(clause unsat) → AND to objective → uncompute
- 合成時 `2^n` 列挙: 0

## 非自明 CNF 実測トレードオフ (Qiskit, include_state_prep=False)

問題: `(x0∨x1)∧(¬x0∨x2)∧(x1∨¬x2∨x3)∧(¬x1∨¬x3)` — n=4, m=4, L=9

| strategy | ancilla | total_q | decomp_gates | decomp_depth | semantic |
|----------|---------|---------|--------------|--------------|----------|
| standard | 4 | 9 | 285 | 187 | OK |
| min_ancilla | 0 | 5 | 249 | 190 | OK |
| min_depth | 4 (+ws) | ~10 | ~235 | ~135 | OK |
| sdk_hls | 0 | 5 | ~249 | ~190 | OK |

### 解釈

- **min_ancilla / sdk_hls**: qubit 大幅削減（9→5）。depth はほぼ同等〜やや悪化しうる。
- **min_depth**: 分解後 depth 改善（187→135 程度）と引き換えに workspace qubit が増える。
- 改善が無い軸は「改善した」と主張しない。選択は `ResourceBudget.optimize_for` で行う。

## 方式定義

1. `standard` — clause-per-ancilla（v0.3.18/19 互換）
2. `min_ancilla` — BitFlipOracleGate / ESOP（作業 ancilla 0）
3. `min_depth` — standard + `synth_mcx_n_clean_m15`
4. `sdk_hls` — BitFlip + HighLevelSynthesis + flatten
