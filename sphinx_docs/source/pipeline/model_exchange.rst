Pipeline Model Exchange
=======================

実行時の ``QdPipeline`` とは別に、永続化・交換の正は ``QdPipelineModel`` です。
ガイド: :doc:`../guides/save_pipeline`

要点
----

- JSON Envelope として保存・読込できる
- 秘密情報と未登録コードは保存・復元しない
- ``verify_reproducibility()`` で exact / numerical / statistical などを分類する

詳細はリポジトリ内 ``docs/guides/model-exchange.md`` / ``docs/guides/pipeline-model.md`` も参照してください。

API
---

.. autoclass:: qudas.pipeline.model.QdPipelineModel
   :members:
   :undoc-members:

.. autofunction:: qudas.model.provenance.verify_result_reproducibility
