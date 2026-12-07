Pipeline を組み立てて実行する
==============================

目的
----

``QdPipeline`` または ``build_pipeline_model`` でステップ列／3 階層仕様を作り、
すぐ実行します。JSON 保存や再現性検査は次のステップ
（:doc:`save_pipeline`）です。

代表例 1: Algorithm をステップにする
------------------------------------

.. code-block:: python

   from qudas import QdPipeline
   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = QdPipeline([("solver", ClassicalExact())]).optimize(problem)["solver"]
   print(result.problem_objective)

実行結果の例::

   2.0

代表例 2: Application から 3 階層 Model を作る
----------------------------------------------

.. code-block:: python

   from qudas.application import MaxCutNetworkPartitionAdapter

   app_input = {
       "nodes": ["a", "b", "c"],
       "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}],
   }
   model = MaxCutNetworkPartitionAdapter().build_pipeline_model("classical.exact")
   out = model.run(app_input)
   print([n.id for n in model.nodes], out["cut_value"])

実行結果の例::

   ['encode', 'solve', 'decode'] 2.0

使い分け
--------

- 業務入力だけ: Adapter の ``execute`` （:doc:`start_from_problem`）
- Algorithm を手でつなぐ: ``QdPipeline`` にステップ列を渡す
- 仕様オブジェクトとして持ち回る: ``build_pipeline_model`` のあと ``run``
- 別環境へ渡す・再現を見る: :doc:`save_pipeline`

関連: :doc:`../pipeline/index` / :doc:`../pipeline/model_exchange` / :doc:`api_examples`
