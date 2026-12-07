組合せ最適化 Application
========================

いつ使うか
----------

ネットワーク分割、資源割当、巡回経路など、グラフや容量制約付きの組合せ問題を
業務入力のまま解きたいとき。同一入力で Classical / Annealing / QAOA などを切り替えられます。

制限
----

- TSP の大規模インスタンスや、量子ビット上限を超える定式化は実行前に拒否されます
- 制約の扱い（事後評価か問題組み込みか）は ``constraint_mode`` で明示します

API
---

.. autoclass:: qudas.application.maxcut.MaxCutNetworkPartitionAdapter
   :members:
   :show-inheritance:

.. autoclass:: qudas.application.knapsack.KnapsackResourceAllocationAdapter
   :members:
   :show-inheritance:

.. autoclass:: qudas.application.tsp.TSPRouteOptimizationAdapter
   :members:
   :show-inheritance:

関連 Problem: ``MaxCutProblem`` / ``KnapsackProblem`` / ``TSPProblem``（``qudas.problem``）
