.. _whatsnew-0-3-16:

Qudas 0.3.16 の変更点
================================

複数閾値のリスク評価を Pipeline に保存できるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.16 節を参照。

追加
----

- 固定した有限個の閾値を、並列サブパイプラインとして ``QdPipelineModel`` に保存・復元
- Bonferroni の配分を ``simultaneous_coverage`` に記録
- shots やオラクル回数と、状態準備の回路生成コストを分けて集計。一部失敗を成功として扱わない
- ``gate`` / ``pennylane`` に IQAE 用の ``scipy`` を追加。``ml`` / ``benchmark`` / ``transform`` の extra を追加
- サンプル ``examples/showcase/enterprise_19_multi_threshold_pipeline.py``
  （当時パス ``examples/v03x/``）

互換性
------

- ``amplify<1.7`` と ``requires-python>=3.8`` は維持

既知の制限
----------

- VaR / CVaR は公開 API に含めない
- 未知の解個数に対する Grover（BBHT）は未実装
- ``qudas[all]`` は、すべての Python と SDK の組み合わせで使えるとは限らない
