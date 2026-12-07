Algorithm を比較する
====================

目的
----

同じ Problem に対して、複数 Algorithm の目的値や時間を共通 Result で比べます。

代表例
------

コア依存だけの最短比較です。``algorithms`` に複数 ID / インスタンスを並べると同じ表形式で並びます。

.. code-block:: python

   from qudas import metrics
   from qudas.api import compare_experiments
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   comparison = compare_experiments(
       problem,
       algorithms=["classical.exact"],
   )
   print(comparison.best("problem_objective").algorithm)
   print(comparison.summary_table([metrics.problem_objective, metrics.feasibility]))

実行結果の例::

   classical.exact
   [{'algorithm': 'classical.exact', 'backend': 'classical', 'paradigm': 'classical',
     'status': 'ok', 'sense': 'maximize', 'problem_objective': 2.0, 'feasibility': True}]

``annealing.dimod_exact`` などを足すと、同じキー構造の行が追加されます。

流れ
----

1. ``compare_experiments(problem, algorithms=[...])`` で型付き比較結果を得る
2. ``best`` / ``summary_table`` で指標ごとの最良解と一覧を見る
3. 必要なら ``benchmark`` で seed・サイズを変えた統計比較へ進む

詳細な呼び出し契約は ``qudas.api.compare_experiments`` と
``QdComparisonResult`` の docstring を正本とします。

注意
----

- 指標の意味が違うものは比較できません（Metrics 側で拒否します）
- ショット付き変分手法は、同一 seed でも SDK 間で数値が一致するとは限りません

関連: :doc:`../algorithm/index` / :doc:`../result/index` / :doc:`../result/compare_visualize` / :doc:`api_examples`
