Typed Pipeline と Contract
==========================

構築時・実行時に入出力 Contract を検証する経路です。
Sequential な業務（Application → Algorithm → 結果）では必須ではありません。

いつ使うか
----------

- Branch / Join / Parallel / Sub-Pipeline など、型付き接続が欲しいとき
- ``validate_contracts(strict=True)`` で入出力の不一致を早めに検知したいとき

通常の ``QdPipeline`` / ``QdPipelineModel`` は Contract 未指定でも動きます。
永続化・再現性の入口は :doc:`model_exchange` と :doc:`../guides/save_pipeline` です。

関連実装: ``qudas.pipeline.typed`` / ``qudas.core.contract``
