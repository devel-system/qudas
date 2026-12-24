Pipeline を保存・復元する
==========================

目的
----

すでに組み立てた ``QdPipelineModel`` を JSON として保存し、別環境で読み戻して
再現性を検査します。まずは組んで実行する手順（:doc:`build_pipeline`）を先に読んでください。

代表例
------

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
   print(report["reproducibility"], report["reproduced"])

実行結果の例::

   exact True

``report`` には ``reason`` / ``differences`` / ``environment_compatibility`` なども入ります。

流れ
----

1. Adapter から ``build_pipeline_model(...)`` で仕様を作る（:doc:`build_pipeline`）
2. ``save`` / ``load`` で JSON Envelope を交換する
3. ``verify_reproducibility`` で exact / numerical / statistical などを判定する

詳しい引数の例は API 側（``QdPipelineModel.save`` / ``load`` /
``verify_reproducibility``）の docstring（Examples）を見てください。

安全上の拒否
------------

- ``api_key`` / ``token`` などの秘密情報
- 未登録の ``type_id`` や任意の import パス
- 任意 Python Callable（FMQA の ``evaluator=...`` など）

永続化が必要な評価関数は、登録済み ``evaluator_id`` か宣言的 ``evaluator_spec`` を使います。
学習済み SVM 重みの pickle 保存は行いません（再実行時に再学習します）。

関連: :doc:`build_pipeline` / :doc:`../pipeline/index` / :doc:`../pipeline/model_exchange` / :doc:`api_examples`
