比較と可視化
============

``compare_experiments`` / ``benchmark`` と、Matplotlib 可視化です。
未計測値を 0 埋めして成功に見せることはしません。
ガイド: :doc:`../guides/compare_algorithms`

単一 Result の保存・Metrics 評価は :doc:`experiment_result`、
指標定義は :doc:`metrics` を参照してください。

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
