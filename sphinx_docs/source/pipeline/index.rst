パイプライン
============

実行オーケストレータ（``QdPipeline``）と、永続仕様（``QdPipelineModel``）を分けて扱います。
3 階層 I/O の Algorithm 境界を、ステップ列や保存可能なモデルとして組み立てる層です。

読み方
------

- 実行時のステップ列: このページの ``QdPipeline``
- 保存・復元・再現性: :doc:`model_exchange` とガイド :doc:`../guides/save_pipeline`
- Branch / Join など Typed 経路: :doc:`typed_contract`
  （Sequential 業務では必須ではない）

層の地図
--------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 領域
     - 役割
     - 主な入口
   * - Runtime
     - 名前付きステップ列の実行（fit / optimize / predict）
     - ``QdPipeline``
   * - Model Exchange
     - JSON Envelope の保存・復元・再現性検査
     - ``QdPipelineModel`` （:doc:`model_exchange`）
   * - Typed / Contract
     - 入出力 Contract 検証（Branch / Join / Parallel 向け）
     - :doc:`typed_contract`
   * - Steps / Mixins
     - ステップ基底と Iterator / Optimizer 拡張
     - :doc:`steps/base`

代表例（実行）
--------------

.. code-block:: python

   from qudas import QdPipeline
   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = QdPipeline([("solver", ClassicalExact())]).optimize(problem)["solver"]
   print(result.problem_objective)

実行結果の例::

   2.0

サポートする主な操作
--------------------

- ``fit`` / ``optimize`` / ``predict``
- ``get_results`` / ``get_models``
- ``set_context`` / ``get_context``

未サポート
----------

- 公開メソッドとしての ``transform`` / ``fit_transform``
- ``set_params`` の step ネスト指定

ガイド: :doc:`../guides/save_pipeline` / :doc:`../guides/api_examples`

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
