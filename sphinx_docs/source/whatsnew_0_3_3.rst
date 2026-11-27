What's New in Qudas 0.3.3
=========================

**Qudas 0.3.3** （ローカル開発チェックポイント・審査完了まで未公開）は、v0.3.0〜v0.3.2 で導入した 3 階層統一 I/O 基盤について、**意味保存・業務制約の正当性・統計的 Benchmark・再現性検証** を体系的に強化したリリースです。

主な変更点
----------

- **形式変換と意味保存の独立検証**:
  - ``verify_annealing_equivalence()`` による小規模問題全ビット列挙 ($2^n$) でのエネルギー・定数項等価性検証
  - ``QdAnnealingIR`` / ``QdAnnealingExecutor`` / ``ConversionGraph`` 全経路での ``offset``・重複キー正準化・Spin/Binary 変換の一貫化と定数項ドロップ報告
  - Qiskit 2.x での ``QdAlgorithmIR.from_qasm()`` 回転角（``inst.params``）・``clbits`` 配線バグ修正および ``verify_measurement_probabilities()`` のショット誤差・状態ベクトル検証対応
- **Application I/O 制約の意味分離 & 第二 Problem 検証**:
  - ``MaxCutNetworkPartitionAdapter`` / ``MaxCutProblem`` へ ``constraint_mode="post_hoc"|"constrained"`` を導入し、事後評価のみか問題組み込みかを明示
  - 「問題自体の構造的実行不可能」と「Solver の実行可能解未発見」を分離し、違反解に最適解認定を付与しない仕様へ修正
  - ``KnapsackResourceAllocationAdapter`` （ ``knapsack.resource_allocation`` ）を追加し、MaxCut と同一 ``ApplicationAdapter`` 契約の汎用性を実証
- **統計 Benchmark と可視化**:
  - ``compile_time``, ``classical_optimize_time``, ``anneal_time``, ``queue_wait_time``, ``num_variables``, ``num_reads``, ``compute_optimality_gap()`` を追加
  - ``QdComparisonResult.summarize_by_algorithm()`` / ``QdBenchmarkResult`` / ``qudas.api.benchmark()`` による複数試行統計・95% 信頼区間・ ``problem_fingerprint`` 一致検査
  - ``visualize_benchmark_distribution()``, ``visualize_algorithm_comparison()``, ``visualize_scaling()`` の追加（非対話 ``Agg`` / PNG 保存対応）
- **Provenance・環境互換性・再現性分類**:
  - ``QdPipelineModel.verify_reproducibility()`` / ``verify_result_reproducibility()`` （ ``exact`` / ``numerical`` / ``statistical`` / ``unreproducible`` / ``unverified`` ）を追加
  - Backend Capability（ ``requires_qpu``, ``min_qubits_required``, ``required_dependencies`` ）検査と秘密情報サニタイズの強化
