Pipeline を組み立てて実行する
==============================

目的
----

3 階層（encode → solve → decode）をステップとして組み立てて実行します。
JSON 保存や再現性検査は次のステップ（:doc:`save_pipeline`）です。

代表例 1: 3 階層を手で組む
--------------------------

.. code-block:: python

   from qudas.algorithms import ClassicalExact
   from qudas.pipeline.typed import TypedPipeline

   app_input = {
       "nodes": ["a", "b", "c"],
       "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}],
   }
   tp = TypedPipeline(name="maxcut_3layer")
   tp.add_step(
       "encode",
       "qudas.application.encode",
       parameters={"adapter_id": "maxcut.network_partition"},
   )
   tp.add_step("solve", ClassicalExact())
   tp.add_step(
       "decode",
       "qudas.application.decode",
       parameters={"adapter_id": "maxcut.network_partition"},
   )
   tp.connect("encode", "solve")
   tp.connect("solve", "decode")
   out = tp.model.run(app_input)
   print([n.id for n in tp.model.nodes], out["cut_value"])

実行結果の例::

   ['encode', 'solve', 'decode'] 2.0

代表例 2: Adapter に組ませる
----------------------------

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

``QdPipeline`` で context / results を使う
------------------------------------------

.. code-block:: python

   from qudas import QdPipeline
   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   pipe = QdPipeline([("solver", ClassicalExact())])
   pipe.set_context({"run_id": "demo"})
   result = pipe.optimize(problem)["solver"]
   print(result.problem_objective, pipe.get_context()["run_id"], list(pipe.get_results()))

実行結果の例::

   2.0 demo ['solver']

使い分け
--------

- 業務入力だけ: Adapter の ``execute`` （:doc:`start_from_problem`）
- 3 階層を手で見せる: ``TypedPipeline`` （上の代表例 1）
- 同じ 3 階層を短く: ``build_pipeline_model``
- Algorithm + context / ``to_model``: ``QdPipeline``
- 別環境へ渡す・再現を見る: :doc:`save_pipeline`

``QdPipeline`` / ``TypedPipeline`` / ``QdPipelineModel`` の違い（なぜ分かれているか）は
:doc:`../pipeline/index` の「概念の違い」を参照してください。

関連: :doc:`../pipeline/index` / :doc:`../pipeline/typed_contract` / :doc:`../pipeline/model_exchange` / :doc:`api_examples`
