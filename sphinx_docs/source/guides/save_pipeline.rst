Pipeline を保存・復元する
==========================

目的
----

Application → Algorithm → Application の流れを ``QdPipelineModel`` として JSON 保存し、
別環境で読み戻して再現性を検査します。

流れ
----

1. Adapter から ``build_pipeline_model(...)`` で仕様を作る
2. ``save`` / ``load`` で JSON Envelope を交換する
3. ``verify_reproducibility`` で exact / numerical / statistical などを判定する

呼び出し契約と短い実行例は API 側（``QdPipelineModel.save`` / ``load`` /
``verify_reproducibility``）を正本とします。

安全上の拒否
------------

- ``api_key`` / ``token`` などの秘密情報
- 未登録の ``type_id`` や任意の import パス
- 任意 Python Callable（FMQA の ``evaluator=...`` など）

永続化が必要な評価関数は、登録済み ``evaluator_id`` か宣言的 ``evaluator_spec`` を使います。
学習済み SVM 重みの pickle 保存は行いません（再実行時に再学習します）。

関連: :doc:`../pipeline/index` / :doc:`../pipeline/model_exchange` / :doc:`api_examples`
