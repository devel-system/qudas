.. _whatsnew-0-3-1:

Qudas 0.3.1 の変更点
================================

Algorithm、Pipeline、Metrics、可視化を同じ流れで使えるように追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.1 節を参照。

追加
----

- ``qudas.core.contract`` に ``IOLayer``、``DataContract``、``StepIOContract``、``ContractViolationError`` を追加。既存の ``input_schema`` / ``output_schema`` と統合
- ``qudas.algorithms`` に ``ClassicalExact``、``DimodExact``、``QAOA``、``QdAlgorithm``、``register_custom_algorithm`` を追加
- ``qudas.metrics`` に型付き指標と ``register_metric`` を追加。欠損値を 0 として扱わない
- ``compare_experiments()`` と ``QdComparisonResult``、``QdExperimentResult.visualize()`` を追加
- ``QdPipeline`` から Algorithm を実行し、``to_model()`` で保存・復元・再実行できる

互換性
------

- 文字列 ID の ``solve()``、辞書を返す ``qudas.api.compare()``、``QdPipeline``、既存の ``visualize()`` は維持
