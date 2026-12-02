# BBHT 未知解個数探索（v0.3.17）

## 原論文

Boyer, Brassard, Høyer, Tapp,
“Tight bounds on quantum searching”, Fortschritte der Physik 46 (1998).

## アルゴリズム（理想 Oracle モデル）

入力: サイズ $N=2^n$ の探索空間、（未知の）解個数 $M\ge 1$、拡大率 $\lambda=6/5$。

1. $m\leftarrow 1$。
2. 以下を繰り返す:
   - $j$ を $\{0,1,\dots,\lfloor m\rfloor-1\}$ から一様ランダムに選ぶ。
   - Grover 反復を $j$ 回適用して測定する。
   - 古典 Oracle で解なら停止（成功）。
   - さもなくば $m\leftarrow\min(\lambda m,\sqrt{N})$。

$M\ge 1$ のとき、期待 Oracle クエリ数は $O(\sqrt{N/M})$（理想 Oracle モデル）。

## Qudas 実装上の前提と制限

1. **Oracle 構築**: 現行の宣言的 Boolean Oracle は古典全列挙で marked states を構築する。
   そのため $O(\sqrt{N/M})$ は **Oracle 構築コストを含まない理想クエリ複雑度** であり、
   実行時間の保証として扱わない。`quantum_advantage_claimed=False`。
2. **既知 M との違い**: `solution_count="known"`（既定）は $M$ から最適 $k$ を選ぶ。
   `solution_count="unknown"` は BBHT で $k$ をランダム化し、$M$ を反復選択に使わない。
3. **$M=0$**: 有限予算内の未発見は `outcome="not_found_within_budget"` とし、
   「解が存在しないことの証明」にはしない。
4. **停止**: `max_oracle_queries`（フラグ量子ビット構成での Oracle 適用回数予算）で打ち切る。

## 結果の区別

| 結果 | 意味 |
|------|------|
| `found=True` | 測定候補を古典 Oracle で検証し解を確認 |
| `outcome=not_found_within_budget` | 予算内で未発見（不可能性の証明ではない） |
| `status=error` | 入力不正・依存欠落・実行失敗 |
