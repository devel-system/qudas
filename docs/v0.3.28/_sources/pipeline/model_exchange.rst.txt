Pipeline Model Exchange
=======================

作成・実行の次のステップです。実行時の ``QdPipeline`` とは別に、
永続化・交換の正は ``QdPipelineModel`` です。

先に組んで走らせる手順は :doc:`index` とガイド :doc:`../guides/build_pipeline` を正とします。
保存の手順は :doc:`../guides/save_pipeline` を参照してください。

要点
----

- JSON Envelope として保存・読込できる
- 秘密情報と未登録コードは保存・復元しない
- ``verify_reproducibility()`` で exact / numerical / statistical などを分類する

代表例（保存・再現）
--------------------

すでに ``build_pipeline_model`` で作った仕様を、保存して読み戻します。

.. code-block:: python

   from qudas.application import MaxCutNetworkPartitionAdapter
   from qudas.pipeline.model import QdPipelineModel

   app_input = {
       "nodes": ["a", "b", "c"],
       "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}],
   }
   model = MaxCutNetworkPartitionAdapter().build_pipeline_model("classical.exact")
   reference = model.run(app_input)
   model.save("pipeline_model.json")

   loaded = QdPipelineModel.load("pipeline_model.json")
   report = loaded.verify_reproducibility(app_input, reference_result=reference)
   print(reference["cut_value"], report["reproducibility"], report["reproduced"])

実行結果の例::

   2.0 exact True

レポートには ``reason`` / ``differences`` / ``environment_compatibility`` なども入ります。

API
---

.. autoclass:: qudas.pipeline.model.QdPipelineModel
   :members:
   :undoc-members:

.. autofunction:: qudas.model.provenance.verify_result_reproducibility
