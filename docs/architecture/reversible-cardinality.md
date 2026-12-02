# Reversible Cardinality Compilation（v0.3.22）

## 目的

Hamming Weight 制約

\[
f(x)=[w(x)\le k],\quad [w(x)\ge k],\quad [w(x)=k]
\]

を、組合せ \(\binom{n}{k+1}\) CNF 展開に依存せず、可逆 Binary Counter で構成する。

## 数学的構成

1. 幅 \(w=\lceil\log_2(n+1)\rceil\) の clean counter ancilla を \(|0\rangle\) で確保
2. 各業務変数 \(x_i=1\) のとき controlled-increment（探索変数には追加しない）
3. 比較結果を flag へ書き、CNF 充足指標と AND して objective へ XOR
4. 比較・計数を Uncompute し、作業 ancilla を \(|0\rangle\) へ戻す

\[
U_f|x\rangle|0\ldots0\rangle|b\rangle = |x\rangle|0\ldots0\rangle|b\oplus f(x)\rangle
\]

## 選択 API

```python
BooleanFeasibilitySearch(
    items=items,
    constraints=[...],
    oracle_synthesis="reversible_cnf",
    cardinality_synthesis="reversible_counter",  # or "binomial" (default)
)
```

既定は `binomial`（v0.3.21 互換）。過大な二項係数は暗黙フォールバックせず明示拒否する。

## 計算量

| 方式 | 節 / 中間表現 | Ancilla（作業） | ゲート規模の目安 |
|------|---------------|-----------------|------------------|
| binomial CNF | \(\Theta(\binom{n}{k+1})\) | 0（探索） | 節数依存 |
| reversible counter | \(O(1)\) 構造 | \(O(\log n)\) clean / 制約 | \(O(n\log n)\) / 制約 |

カウンタ幅 \(w\) と総 ancilla 数は一致しない（flag・CNF ancilla を含む）。

## 禁止事項

- 合成時の \(2^n\) 全列挙
- 充足割当ての事前生成
- 巨大二項係数への暗黙フォールバック
- カウンタ補助変数の探索空間への混入
