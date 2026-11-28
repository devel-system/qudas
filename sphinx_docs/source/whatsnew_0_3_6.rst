What's New in Qudas 0.3.6
=========================

**Qudas 0.3.6** （ローカル開発チェックポイント・審査完了まで未公開）は、環境互換性・統計 Benchmark の信頼性・問題サイズ依存性・企業価値計測・3 階層 Acceptance Suite による総合品質ゲートを完了したリリースです。

主な変更点
----------

- **コア環境・OpenQASM3 移植性**:
  - ``requires-python = ">=3.8"`` に対する AST 互換検証およびオプション SDK 未導入コア環境（ ``numpy + matplotlib`` ）での ``solve`` / ``TSPRouteOptimizationAdapter`` / OpenQASM 3 → ``QdAlgorithmIR`` 動作を確認
- **統計 Benchmark 信頼性強化** (``qudas.metrics``, ``qudas.result``):
  - 非有限値（ ``NaN`` / ``Inf`` ）フィルタリング、異環境・異制約モード・重複 ``random_seed`` の警告、 ``KnapsackProblem`` サイズ自動推論を追加
- **総合 Acceptance Test (D1〜D10) & 企業価値比較計測**:
  - ``examples/benchmark_value_comparison_v036.py`` および ``tests/e2e/test_v036_acceptance_e2e.py`` により、3 問題横断の再利用性・オーバーヘッド分離・ハイブリッド反復境界（VQE風 / FMQA風）を検証
