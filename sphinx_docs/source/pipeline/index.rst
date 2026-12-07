パイプライン
============

実行オーケストレータ（``QdPipeline``）と、永続仕様（``QdPipelineModel``）を分けて扱います。
3 階層 I/O の Algorithm 境界を、ステップ列や保存可能なモデルとして組み立てる層です。

ガイド: :doc:`../guides/save_pipeline`

サポートする主な操作
--------------------

- ``fit`` / ``optimize`` / ``predict``
- ``get_results`` / ``get_models``
- ``set_context`` / ``get_context``

未サポート
----------

- 公開メソッドとしての ``transform`` / ``fit_transform``
- ``set_params`` の step ネスト指定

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
