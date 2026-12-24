Typed Pipeline と Contract
==========================

``TypedPipeline`` は新しい実行エンジンではなく、契約つきの ``QdPipelineModel`` を
組み立てる入口です。生きたステップ列を回す ``QdPipeline`` とは役割が違います。
全体の三分法は :doc:`index` の「概念の違い」を正とします。

``QdPipeline`` との違い（いまの実装）
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - 観点
     - ``QdPipeline``
     - ``TypedPipeline``
   * - 持ちもの
     - name と step の実行時リスト
     - ノード / エッジ / Contract の仕様（model）
   * - つなぎ方
     - リスト順（暗黙の逐次）
     - add_step と connect（明示）
   * - 得意なこと
     - Algorithm、context / results / to_model
     - encode / solve / decode など型の違う段の接続
   * - 実行の実体
     - 自身が optimize 等を実行
     - model.run（必要なら Advanced Runtime）

いつ使うか
----------

- 3 階層を手で組む（encode / solve / decode）とき — :doc:`index` の代表例 1
- Branch / Join / Parallel / Sub-Pipeline など、型付き接続が欲しいとき
- validate_contracts（strict=True）で入出力の不一致を早めに検知したいとき

Sequential な業務入力だけなら adapter の execute や
``build_pipeline_model`` で足りることが多いです。永続化・再現性は
:doc:`model_exchange` と :doc:`../guides/save_pipeline` です。

関連実装: ``qudas.pipeline.typed`` / ``qudas.core.contract``
