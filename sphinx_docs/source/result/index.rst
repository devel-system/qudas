Result・Metrics・可視化
========================

Framework 出力を正規化したあとの、比較と可視化の層です。
数値（``best`` / ``summary_table``）と図（``visualize``）の両方で判断できるようにします。

読み方
------

1. 単一実験: :doc:`experiment_result` （save / evaluate_metrics / visualize）
2. 指標定義: :doc:`metrics`
3. 複数 Algorithm 比較・描画: :doc:`compare_visualize`

層の地図
--------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 領域
     - 役割
     - 主な入口
   * - Experiment Result
     - 単一実行の正規化結果
     - ``QdExperimentResult`` / ``solve``
   * - Metrics
     - 意味つき指標（比較不能なものは拒否）
     - ``qudas.metrics`` （:doc:`metrics`）
   * - Comparison
     - 複数 Algorithm の表・最良解
     - ``compare_experiments`` / ``QdComparisonResult``
   * - 可視化
     - Matplotlib 図（``save_path`` で PNG 可）
     - ``comparison.visualize`` / ``result.visualize``

代表例（比較の数値）
--------------------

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

実行結果の例::

   classical.exact
   [('classical.exact', 3.0), ('annealing.dimod_exact', 3.0)]

``annealing.dimod_exact`` には annealing 向け extra（dimod）が必要です。
コアだけの最短比較は ``algorithms=["classical.exact"]`` でも構いません。

同じ比較の図
------------

``comparison.visualize(..., save_path=...)`` で PNG を書けます。
下図は上記入力で生成した静的アセットです（再生成は
``python scripts/generate_sphinx_result_figures.py``）。

.. figure:: ../img/result_compare_objective.png
   :align: center
   :width: 70%

   MaxCut 三角＋対角1本に対する ``problem_objective`` 比較
   （classical.exact と annealing.dimod_exact、いずれも 3.0）。

ガイド: :doc:`../guides/compare_algorithms` / :doc:`../guides/api_examples`

.. toctree::
   :maxdepth: 1

   experiment_result
   metrics
   compare_visualize
