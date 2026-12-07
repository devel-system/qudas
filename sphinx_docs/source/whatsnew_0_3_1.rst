Qudas 0.3.1 の変更点
================================

Qudas 0.3.1 は、0.3.0 の構造（``AlgorithmSpec`` / ``AlgorithmPackage`` / ``QdPipeline`` / ``QdPipelineModel`` / ``QdExperimentResult`` / Gate・Annealing Output）を活かしつつ、Algorithm・Pipeline・Metrics・Visualization を一貫した API で扱えるようにする後方互換（Additive）アップデートです。

主な追加機能
------------

- **3階層統一 I/O Contract の基礎** (``qudas.core.contract``):
  ``IOLayer``, ``DataContract``, ``StepIOContract``, ``ContractViolationError`` を追加し、既存 ``input_schema`` / ``output_schema`` と統合。設計仕様は ``docs/architecture/io-contract.md`` に整備。
- **Algorithm クラス API** (``qudas.algorithms``):
  型注釈・パラメータ検証・設定/状態分離・JSON 保存互換を備えた ``ClassicalExact``, ``DimodExact``, ``QAOA``, ``QdAlgorithm`` および ``register_custom_algorithm`` を追加。
- **共通 Metrics** (``qudas.metrics``):
  ``MetricSpec`` / ``MetricDirection`` に基づく型付き指標（``problem_objective``, ``total_time``, ``qpu_time``, ``feasibility``, ``minimized_energy``, ``num_qubits``, ``gate_count``, ``circuit_depth``, ``shots``）とカスタム登録 ``register_metric`` を追加。欠損を 0 とみなさず、最大化/最小化および異方式比較の検証を実施。
- **型付き比較と可視化統合** (``qudas.result``, ``qudas.api``):
  ``compare_experiments()`` → ``QdComparisonResult``、``QdExperimentResult.visualize()``、``QdComparisonResult.visualize()`` を追加。既存 ``QdGateOutput.visualize()`` / ``QdAnnealingOutput.visualize()`` へ処理を委譲。
- **Pipeline 統合**:
  ``QdPipeline([("solver", QAOA(...))])`` を薄い ``AlgorithmStepAdapter`` 経由でサポートし、``QdPipeline.to_model()`` による ``QdPipelineModel`` への保存・復元・再実行を統合。

後方互換性
----------

- 従来の ``solve(problem, "classical.exact")`` 等の文字列 ID、辞書を返す ``qudas.api.compare()``、``QdPipeline``、``QdGateOutput.visualize()``、``QdAnnealingOutput.visualize()`` はすべて維持しています。
