Typed Pipeline と Contract
==========================

構築時・実行時に入出力 Contract を検証する経路です。
Sequential な業務では必須ではありませんが、Branch / Join / Parallel / Sub-Pipeline を使うときに有効です。

詳細はリポジトリ内 ``docs/guides/v0.3.2-typed-io.md`` と
``docs/architecture/io-contract.md`` を参照してください。

関連実装: ``qudas.pipeline.typed`` / ``qudas.core.contract``
