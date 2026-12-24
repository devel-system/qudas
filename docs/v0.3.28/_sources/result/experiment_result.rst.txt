QdExperimentResult
==================

共通の実験結果です。目的値（``problem_objective``）と最小化エネルギーなどを混同しないよう、
Metrics と組み合わせて使います。

代表例
------

.. code-block:: python

   from qudas import metrics
   from qudas.api import solve
   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   result = solve(
       MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0), (0, 2)]),
       ClassicalExact(),
   )
   print(result.status, result.problem_objective)
   print(result.evaluate_metrics([metrics.problem_objective, metrics.feasibility]))
   result.visualize(show=False, save_path="result_single.png")

実行結果の例::

   ok 3.0
   {'problem_objective': 3.0, 'feasibility': True}

単一 Result の ``visualize`` は、ゲート測定カウントやアニーリング履歴など
中身に応じて図の種類が変わります（古典解のみでもスカラー指標のサマリー図を書けます）。
Algorithm 横断の棒グラフは
:doc:`compare_visualize` の ``QdComparisonResult.visualize`` を使います。

.. autoclass:: qudas.result.common.QdExperimentResult
   :members:
   :undoc-members:
   :show-inheritance:
