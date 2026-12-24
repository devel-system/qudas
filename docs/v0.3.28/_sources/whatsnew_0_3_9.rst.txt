.. _whatsnew-0-3-9:

Qudas 0.3.9 の変更点
================================

実問題から始める Gate Application を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.9 節を参照。

追加
----

- ``ProbabilityEstimation`` （``probability.risk_estimation``）。故障・欠品・損失の確率と期待損失。VaR / CVaR は未実装
- ``QuantumKernelClustering`` （``clustering.quantum_kernel``）。Spectral / Agglomerative と、古典 RBF との比較
- ``VQEGroundState`` （``vqe.ground_state``）。Pauli ハミルトニアンの基底状態エネルギー
- いずれも既存の Problem / Algorithm / Pipeline を再利用し、JSON で保存・復元できる
