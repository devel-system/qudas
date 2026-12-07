Boolean / 業務制約探索 Application
==================================

いつ使うか
----------

CNF や業務制約（必須・禁止・cardinality など）から実行可能解を探したいとき。
Grover / BBHT と古典ベースラインを同じ入力から比較できます。

制限
----

- シミュレータ上の量子探索が古典 SAT より遅いことは起こり得ます。量子優位性は主張しません
- Oracle 合成や資源予算の詳細は Framework / Algorithm 側のページも参照してください

API
---

.. autoclass:: qudas.application.boolean_search.BooleanFeasibilitySearch
   :members:
   :undoc-members:

.. autoclass:: qudas.application.boolean_search.BooleanFeasibilitySearchAdapter
   :members:
   :show-inheritance:
