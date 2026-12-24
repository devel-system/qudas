.. _whatsnew-0-3-6:

Qudas 0.3.6 の変更点
================================

Benchmark の信頼性を上げ、コア環境と受け入れテストを確認。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.6 節を参照。

追加
----

- Benchmark で ``NaN`` / ``Inf`` を除外。環境、制約モード、``random_seed`` の食い違いを警告
- ``KnapsackProblem`` のサイズを自動推論
- 企業価値の比較サンプル ``examples/evaluation/benchmark_value_overhead.py``
  （当時 ``examples/benchmark_value_comparison_v036.py``）
- 3 階層の受け入れテスト ``tests/e2e/test_v036_acceptance_e2e.py``

確認
----

- オプション SDK なし（numpy と matplotlib のみ）で、``solve``、TSP、OpenQASM 3 から ``QdAlgorithmIR`` への変換が動作
