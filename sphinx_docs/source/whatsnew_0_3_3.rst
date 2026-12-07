.. _whatsnew-0-3-3:

Qudas 0.3.3 の変更点
================================

意味保存、制約の区別、統計 Benchmark、再現性の分類を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.3 節を参照。

追加
----

- ``verify_annealing_equivalence()`` で、小規模問題のエネルギーと定数項を全ビット列挙して検証
- ``verify_measurement_probabilities()`` で、ショット誤差と状態ベクトルを検証
- バックエンド能力（必要量子ビット、依存パッケージ）と秘密情報の除去を検査
- MaxCut に ``constraint_mode="post_hoc"`` と ``"constrained"`` を追加。事後評価か、問題への組み込みかを明示
- ``KnapsackResourceAllocationAdapter`` （``knapsack.resource_allocation``）を追加
- 時間指標（``compile_time``、``anneal_time`` など）と ``compute_optimality_gap()`` を追加
- ``qudas.api.benchmark()`` で複数試行の統計、95% 信頼区間、``problem_fingerprint`` の一致を確認
- ``visualize_benchmark_distribution()``、``visualize_algorithm_comparison()``、``visualize_scaling()`` を追加
- ``verify_reproducibility()`` で再現性を exact / numerical / statistical / unreproducible / unverified に分類

変更
----

- ``QdAnnealingIR``、``QdAnnealingExecutor``、``ConversionGraph`` で定数項、重複キー、Spin / Binary 変換を揃える
- 問題自体が実行不可能な場合と、Solver が実行可能解を見つけなかった場合を区別。違反解は最適解にしない

修正
----

- Qiskit 2.x の ``QdAlgorithmIR.from_qasm()`` で、回転角と ``clbits`` の配線を修正
