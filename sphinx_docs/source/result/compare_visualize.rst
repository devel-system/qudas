比較と可視化
============

``compare_experiments`` / ``benchmark`` と、Matplotlib 可視化です。
未計測値を 0 埋めして成功に見せることはしません。
ガイド: :doc:`../guides/compare_algorithms`

単一 Result の保存・Metrics 評価は :doc:`experiment_result`、
指標定義は :doc:`metrics` を参照してください。

代表例（数値表 + visualize → PNG）
------------------------------------

.. code-block:: python

   from qudas import metrics
   from qudas.api import compare_experiments
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0), (0, 2)])
   comparison = compare_experiments(
       problem,
       algorithms=["classical.exact", "annealing.dimod_exact"],
   )
   print(comparison.best("problem_objective").algorithm)
   print(
       [
           (row["algorithm"], row["problem_objective"])
           for row in comparison.summary_table([metrics.problem_objective])
       ]
   )
   comparison.visualize(
       metrics=[metrics.problem_objective],
       show=False,
       save_path="result_compare_objective.png",
   )

実行結果の例（数値）::

   classical.exact
   [('classical.exact', 3.0), ('annealing.dimod_exact', 3.0)]

実行結果の例（図）:

.. figure:: ../img/result_compare_objective.png
   :align: center
   :width: 70%

   ``QdComparisonResult.visualize`` の出力例（problem_objective）。

API
---

.. autofunction:: qudas.api.compare_experiments

.. autofunction:: qudas.api.solve_many

.. autofunction:: qudas.api.compare

.. autoclass:: qudas.result.compare.QdComparisonResult
   :members: best, summary_table, compare_metric, metric_values, visualize
   :undoc-members:

.. autofunction:: qudas.api.benchmark

.. autoclass:: qudas.result.benchmark.QdBenchmarkResult
   :members: scaling_summary
   :undoc-members:

.. autofunction:: qudas.result.visualize.visualize_experiment_result

.. autofunction:: qudas.result.visualize.visualize_comparison
