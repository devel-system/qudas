# Reversible Constant Comparator（v0.3.24）

## 目的

可逆 Binary Counter 上の Hamming Weight 比較について、
`at_most_k` / `at_least_k` の **OR-of-Equality** 集約を、
定数 \(k\) との **直接比較（加算キャリー）** へ置き換え、
論理ゲート数を削減する。

Boolean 意味・探索空間 \(2^n\)・clean ancilla uncompute は維持する。

## 数学的構成

カウンタ値を \(c = w(x) \in \{0,\ldots,n\}\)、幅 \(w=\lceil\log_2(n+1)\rceil\) とする。

1. Population count（既存）で \(c\) を clean counter に書く
2. 拡張レジスタ \(c \| b\)（\(b\): 共有 compare workspace）へ定数
   \(C = 2^w - t\) を可逆加算する
3. キャリー \(b = [c \ge t]\) を flag へ XOR し、加算を Uncompute
4. At Most: \(t = k+1\) の後に flag を反転して \([c \le k]\)
5. At Least: \(t = k\) で \([c \ge k]\)
6. Exactly: 従来どおり単一 Equality（既に \(O(1)\) MCX）
7. flag を objective へ XOR し、比較・計数を Uncompute

定数 TRUE / FALSE へ数学的に簡約できる場合（例: \(k \ge n\) の at_most）は
X(flag) のみとし、加算を省略する。

## 計算量（構造）

| 部分 | OR-of-Equality | Direct |
|------|----------------|--------|
| Counter build+uncompute | \(O(n w)\) | \(O(n w)\) |
| Comparator | \(O(\#\mathrm{eq}\cdot w)\), \(\#\mathrm{eq}\sim k\) or \(n-k\) | \(O(w^2)\)（k 非依存） |
| Ancilla / 制約 | \(w+1\) | \(w+1\) + 共有 workspace 1 |

**注意**: カウンタ幅が \(O(\log n)\) であることと、Oracle 全体のゲート複雑さが \(O(\log n)\) であることを混同しない。

## API

```python
BooleanFeasibilitySearch(
    items=...,
    constraints=[...],
    cardinality_synthesis="reversible_counter",
    comparator_strategy="direct",          # 既定（v0.3.24）
    # comparator_strategy="or_of_equality" # 旧方式明示選択
)
```

`cardinality_synthesis="reversible_counter"` は維持。比較戦略だけが追加オプション。

## 実測傾向（logical, at_most_k, k=n/2）

ゲート数は改善、ancilla は +1、depth は規模により改善または微増。
詳細は `audit_comparator_strategies(n, k)`。
