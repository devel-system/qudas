.. _whatsnew-0-3-21:

Qudas 0.3.21 の変更点
================================

業務制約を宣言して Boolean 探索を組み立てられるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.21 節を参照。

追加
----

- 必須、禁止、implies、mutex、cardinality を宣言できる
- ``BooleanFeasibilitySearch.from_business`` と ``items=``。手書きの CNF は不要
- cardinality は探索変数だけの二項符号化。補助の探索量子ビットは使わない
- ``visualize_oracle_resources`` と ``visualize_oracle_scaling`` を追加
