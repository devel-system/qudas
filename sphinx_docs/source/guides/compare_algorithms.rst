Algorithm を比較する
====================

目的
----

同じ Problem に対して、複数 Algorithm の目的値や時間を共通 Result で比べます。

例
--

.. code-block:: python

   from qudas import metrics
   from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
   from qudas.api import compare_experiments
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   comparison = compare_experiments(
       problem,
       algorithms=[
           ClassicalExact(),
           DimodExact(),
           SimulatedAnnealing(num_reads=50, seed=1),
       ],
   )
   print(comparison.summary_table([metrics.problem_objective, metrics.total_time]))

注意
----

- 指標の意味が違うものは比較できません（Metrics 側で拒否します）
- ショット付き変分手法は、同一 seed でも SDK 間で数値が一致するとは限りません

関連: :doc:`../algorithm/index` / :doc:`../result/index`
