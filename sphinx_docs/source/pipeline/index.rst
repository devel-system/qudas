パイプライン
============

まず **組み立てて実行する** 層です。実行オーケストレータ（``QdPipeline``）と、
3 階層仕様（``QdPipelineModel``）の作り方を先に掴み、保存・再現は必要になったら後段へ進みます。

読み方
------

1. 作って走らせる（このページ）
2. 保存・復元・再現性（任意）: :doc:`model_exchange` / :doc:`../guides/save_pipeline`
3. Branch / Join など Typed 経路（任意）: :doc:`typed_contract`

層の地図
--------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 領域
     - 役割
     - 主な入口
   * - 作成・実行（Runtime）
     - 名前付きステップ列を組んで fit / optimize / predict
     - ``QdPipeline``
   * - 作成・実行（3階層 Model）
     - encode → solve → decode の仕様を作って ``run``
     - ``build_pipeline_model`` / ``QdPipelineModel``
   * - 保存・交換（任意）
     - JSON Envelope と再現性検査
     - :doc:`model_exchange`
   * - Typed / Steps（拡張）
     - Contract 検証・Mixin
     - :doc:`typed_contract` / :doc:`steps/base`

代表例 1: ``QdPipeline`` で組む
--------------------------------

Algorithm を名前付きステップとして渡します。

.. code-block:: python

   from qudas import QdPipeline
   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = QdPipeline([("solver", ClassicalExact())]).optimize(problem)["solver"]
   print(result.problem_objective)

実行結果の例::

   2.0

代表例 2: ``build_pipeline_model`` で 3 階層を組む
--------------------------------------------------

Application Adapter から encode / solve / decode ノードを持つ仕様を作り、そのまま実行します
（ここではまだ保存しません）。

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

業務入力だけなら ``adapter.execute(...)`` でも同等の結果を得られます
（:doc:`../guides/start_from_problem`）。Pipeline 層は「ステップとして見える形」で
同じ流れを組むときに使います。

サポートする主な操作（``QdPipeline``）
--------------------------------------

- ``fit`` / ``optimize`` / ``predict``
- ``get_results`` / ``get_models``
- ``set_context`` / ``get_context``

未サポート
----------

- 公開メソッドとしての ``transform`` / ``fit_transform``
- ``set_params`` の step ネスト指定

ガイド: :doc:`../guides/build_pipeline` / :doc:`../guides/save_pipeline` / :doc:`../guides/api_examples`

.. autoclass:: qudas.pipeline.QdPipeline
   :members:
   :undoc-members:
   :show-inheritance:

.. toctree::
   :maxdepth: 1

   model_exchange
   typed_contract
   steps/base
   steps/iterator_mixin
   steps/optimizer_mixin
