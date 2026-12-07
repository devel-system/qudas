比較と可視化
============

``compare_experiments`` / ``benchmark`` と、Matplotlib 可視化です。
未計測値を 0 埋めして成功に見せることはしません。
ガイド: :doc:`../guides/compare_algorithms`

.. autofunction:: qudas.api.compare_experiments

.. autofunction:: qudas.api.solve_many

.. autofunction:: qudas.api.compare

.. autoclass:: qudas.result.compare.QdComparisonResult
   :members: best, summary_table, compare_metric, metric_values
   :undoc-members:

.. autofunction:: qudas.api.benchmark

.. autofunction:: qudas.result.visualize.visualize_experiment_result
