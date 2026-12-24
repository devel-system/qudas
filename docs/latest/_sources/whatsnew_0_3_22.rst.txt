.. _whatsnew-0-3-22:

Qudas 0.3.22 の変更点
================================

cardinality 制約を、二項係数 CNF ではなく可逆カウンタで合成できるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.22 節を参照。

追加
----

- ``cardinality_synthesis="reversible_counter"``。At Most K / At Least K / Exactly K を二進カウンタで構築
- きれいなアンシラと Uncompute を使う。探索空間は業務変数だけの ``2^n``
- 既定は ``"binomial"``。二項係数の上限を超える規模（n=16 / 20 / 32 など）でも構造的 Oracle を作れる
- Business Constraint DSL、BooleanFeasibilitySearch、Grover / BBHT から利用できる
- ``audit_binomial_vs_reversible`` と ``verify_cardinality_oracle_qiskit`` で監査できる

互換性
------

- ``cardinality_synthesis="binomial"`` は既定のまま維持

関連: ``docs/architecture/reversible-cardinality.md``
