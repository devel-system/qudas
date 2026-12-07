パイプライン
============

まず **組み立てて実行する** 層です。3 階層（Application → Algorithm → Application）を
ステップとして見える形にするのが主目的で、保存・再現は必要になったら後段へ進みます。

読み方
------

1. 作って走らせる（このページ）
2. 保存・復元・再現性（任意）: :doc:`model_exchange` / :doc:`../guides/save_pipeline`
3. Typed / Contract の詳細: :doc:`typed_contract`

層の地図
--------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 領域
     - 役割
     - 主な入口
   * - 作成・実行（3階層・手組み）
     - encode → solve → decode を明示接続して実行
     - ``TypedPipeline`` （:doc:`typed_contract`）
   * - 作成・実行（3階層・近道）
     - Adapter が同じ 3 ノード仕様を生成
     - ``build_pipeline_model`` / ``QdPipelineModel``
   * - 作成・実行（Runtime）
     - 名前付きステップ列・context / results / ``to_model``
     - ``QdPipeline``
   * - 保存・交換（任意）
     - JSON Envelope と再現性検査
     - :doc:`model_exchange`
   * - 上級（段数が多い）
     - Parallel / Sub-Pipeline（例: multi_threshold）
     - ``QdPipelineModel`` + Advanced Runtime

概念の違い（なぜ分かれているか）
--------------------------------

名前に Pipeline が付くものが複数あります。現状コードでは次の三分法で読んでください
（クラス統合は将来検討。ここでは CURRENT のみ）。

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - 名前
     - 正体
     - 役割
   * - ``QdPipeline``
     - 実行時オーケストレータ
     - 生きたステップ列。fit / optimize / predict、context / results。
       データの受け渡しは主に transform / next_params
   * - ``TypedPipeline``
     - Model の組み立てファサード
     - 中身は ``QdPipelineModel``。add_step / connect でノードと Contract を明示し、
       実行は model.run（必要なら Advanced Runtime）
   * - ``QdPipelineModel``
     - 永続可能な計算仕様
     - JSON Envelope の正。保存・復元・再現性・Parallel などはここが中心

使い分け（現状）:

- 3 階層を手で組む（型の違う段をつなぐ）→ ``TypedPipeline`` または ``build_pipeline_model``
- Algorithm を載せて context / results / to_model → ``QdPipeline``
- 保存・交換・再現 → ``QdPipelineModel`` （:doc:`model_exchange`）

encode / solve / decode を ``QdPipeline`` のリストだけで組む経路は、
現状の Contract 検証と optimize のデータフローでは想定していません。
詳細は :doc:`typed_contract` も参照してください。

代表例 1: 3 階層を手で組む（``TypedPipeline``）
------------------------------------------------

単一の solver ラップでは Pipeline の意義が見えません。encode / solve / decode を接続します。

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

.. note::

   同じ 3 段を ``QdPipeline([encode, solve, decode])`` のリストだけで組む経路は、
   現状の Contract 検証と ``optimize`` のデータ受け渡し（``transform`` /
   ``next_params`` 中心）では想定していません。3 階層の手組みは
   ``TypedPipeline`` か次の ``build_pipeline_model`` を使います。

代表例 2: Adapter に 3 階層を組ませる
--------------------------------------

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

業務入力だけなら ``adapter.execute(...)`` でも同等です
（:doc:`../guides/start_from_problem`）。

``QdPipeline`` の機能ツアー（context / results / to_model）
------------------------------------------------------------

Algorithm をステップとして載せ、共有 context・結果辞書・永続仕様化を使います。

.. code-block:: python

   from qudas import QdPipeline
   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   pipe = QdPipeline([("solver", ClassicalExact())])
   pipe.set_context({"run_id": "demo"})
   result = pipe.optimize(problem)["solver"]
   print(
       result.problem_objective,
       pipe.get_context()["run_id"],
       list(pipe.get_results()),
       [n.id for n in pipe.to_model(name="one").nodes],
   )

実行結果の例::

   2.0 demo ['solver'] ['solver']

上級: 段数が多い Model（multi_threshold）
------------------------------------------

複数閾値リスクでは、閾値ごとに project → encode → solve → decode の Sub-Pipeline を並べ、
aggregate で束ねます（Parallel）。入口は ``ProbabilityEstimation(...).build_pipeline_model(..., app_input=...)``
です。実行には振幅推定系の依存が必要なことが多いので、まずはノード構造の理解用とし、
コアの 3 段手組み（上の代表例）を先に使ってください。

サポートする主な操作（``QdPipeline``）
--------------------------------------

- ``fit`` / ``optimize`` / ``predict``
- ``get_results`` / ``get_models``
- ``set_context`` / ``get_context``
- ``to_model`` / ``validate_contracts``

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
