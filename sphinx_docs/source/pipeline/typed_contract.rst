Typed Pipeline と Contract
==========================

構築時・実行時に入出力 Contract を検証し、ノードを明示接続する経路です。

いつ使うか
----------

- 3 階層を手で組む（encode / solve / decode）とき — :doc:`index` の代表例 1
- Branch / Join / Parallel / Sub-Pipeline など、型付き接続が欲しいとき
- ``validate_contracts(strict=True)`` で入出力の不一致を早めに検知したいとき

Sequential な業務入力だけなら ``adapter.execute(...)`` や
``build_pipeline_model`` で足りることが多いです。永続化・再現性は
:doc:`model_exchange` と :doc:`../guides/save_pipeline` です。

関連実装: ``qudas.pipeline.typed`` / ``qudas.core.contract``
