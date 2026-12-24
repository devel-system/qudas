.. _whatsnew-0-3-24:

Qudas 0.3.24 の変更点
================================

可逆カウンタ上の定数比較を、直接比較に切り替えた。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.24 節を参照。

追加
----

- ``at_most_k`` と ``at_least_k`` を、可逆二進カウンタ上で直接比較
- ``comparator_strategy="direct"`` が既定。``"or_of_equality"`` は従来方式として残す
- 比較用ワークスペースを共有（アンシラ +1）。真理値と探索空間 ``2^n`` は変えない
- ``audit_comparator_strategies`` でゲート数、深さ、アンシラを比較

関連: ``docs/architecture/reversible-comparator.md``
