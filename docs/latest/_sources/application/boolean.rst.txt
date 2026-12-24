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

代表例（古典 Baseline）
------------------------

.. code-block:: python

   from qudas.applications import BooleanFeasibilitySearch

   app = BooleanFeasibilitySearch(
       num_variables=3,
       oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
   )
   classical = app.solve_classical(method="brute_force")
   print(classical["found"], classical["assignment"])

実行結果の例::

   True {'x0': 0, 'x1': 1, 'x2': 0}

API
---

.. autoclass:: qudas.application.boolean_search.BooleanFeasibilitySearch
   :members:
   :undoc-members:

.. autoclass:: qudas.application.boolean_search.BooleanFeasibilitySearchAdapter
   :members:
   :show-inheritance:
