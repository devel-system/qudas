Algorithm を比較する
====================

目的
----

同じ Problem に対して、複数 Algorithm の目的値や時間を共通 Result で比べます。
表（``summary_table``）と図（``visualize``）の両方を使います。

代表例
------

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

実行結果の例::

   classical.exact
   [('classical.exact', 3.0), ('annealing.dimod_exact', 3.0)]

.. figure:: ../img/result_compare_objective.png
   :align: center
   :width: 70%

   同じ比較の ``problem_objective`` 棒グラフ（静的アセット）。

``annealing.dimod_exact`` には dimod（annealing extra）が必要です。
コアだけなら ``algorithms=["classical.exact"]`` に減らしてください。

流れ
----

1. ``compare_experiments(problem, algorithms=[...])`` で型付き比較結果を得る
2. ``best`` / ``summary_table`` で指標ごとの最良解と一覧を見る
3. ``visualize(..., save_path=...)`` で図を残す
4. 必要なら ``benchmark`` で seed・サイズを変えた統計比較へ進む

詳細な呼び出し契約は ``qudas.api.compare_experiments`` と
``QdComparisonResult`` の docstring（Examples）を見てください。

注意
----

- 指標の意味が違うものは比較できません（Metrics 側で拒否します）
- ショット付き変分手法は、同一 seed でも SDK 間で数値が一致するとは限りません

関連: :doc:`../algorithm/index` / :doc:`../result/index` / :doc:`../result/compare_visualize` / :doc:`api_examples`
