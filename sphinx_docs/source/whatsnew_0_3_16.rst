What's New in Qudas 0.3.16
==========================

**Qudas 0.3.16** （ローカル開発チェックポイント・審査完了まで未公開）は、
複数閾値リスク評価の Pipeline / Model Exchange 統合と Optional Dependencies 整備です。

主な変更点
----------

- **multi_threshold Pipeline 統合** (``qudas.application.risk_multi_threshold``):
  事前固定の有限閾値集合を Parallel Sub-Pipeline + Join Aggregate として
  ``QdPipelineModel`` に保存・復元可能。Bonferroni 配分を ``simultaneous_coverage`` に明示する。

- **資源集計の分離**:
  shots / oracle queries と State Preparation の回路生成コストを混同しない集計を追加。
  部分失敗時は ``overall_status`` で成功を偽装しない。

- **Optional Dependencies**:
  ``gate`` / ``pennylane`` に IQAE 用 ``scipy`` を追加。
  ``ml`` / ``benchmark`` / ``transform`` extras を追加。
  ``amplify<1.7`` と ``requires-python>=3.8`` は維持。

- **サンプル**: ``examples/v03x/enterprise_19_multi_threshold_pipeline.py``

既知の制限
----------

- VaR / CVaR は同時被覆付き分位点逆変換が未確立のため公開 API 外
- 未知解個数 Grover（BBHT）は未実装
- ``qudas[all]`` は全 Python×SDK 組合せで無条件成立するとは限らない
