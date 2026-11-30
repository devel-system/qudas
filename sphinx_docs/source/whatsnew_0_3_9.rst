What's New in Qudas 0.3.9
=========================

**Qudas 0.3.9** （ローカル開発チェックポイント・審査完了まで未公開）は、実問題から直接開始できる **Gate Application Library** (``qudas.applications``) を整備したリリースです。

主な変更点
----------

- **Gate Application Adapter 群とユーザー向けファサード** (``qudas.application``, ``qudas.applications``):
  - ``ProbabilityEstimation`` / ``ProbabilityEstimationAdapter`` (``probability.risk_estimation``): 故障確率・欠品確率・損失確率・期待損失推定（VaR / CVaR は未実装として明示）
  - ``QuantumKernelClustering`` / ``QuantumKernelClusteringAdapter`` (``clustering.quantum_kernel``): Spectral / Agglomerative クラスタリングと古典 RBF 比較
  - ``VQEGroundState`` / ``VQEGroundStateAdapter`` (``vqe.ground_state``): Pauli ハミルトニアン基底状態エネルギー推定
- **3 階層 I/O 統合**:
  - いずれの Application も内部で共通の ``QdProblem`` / ``QdAlgorithm`` / ``QdPipelineModel`` を再利用し、独立ランタイムを増やさず JSON 保存・復元に対応
