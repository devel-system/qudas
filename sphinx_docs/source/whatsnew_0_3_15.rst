What's New in Qudas 0.3.15
==========================

**Qudas 0.3.15** （ローカル開発チェックポイント・審査完了まで未公開）は、実用 Gate Application
拡充リリースです。既存の IQAE / Grover 演算子基盤を再利用し、閾値リスク評価と Boolean 探索を
3 階層 I/O / Pipeline / Catalog へ統合します。

主な変更点
----------

- **閾値リスク評価** (``qudas.application.probability``):
  ``threshold_exceedance`` と ``multi_threshold`` を追加。
  古典厳密値・古典 Monte Carlo・IQAE 信頼区間を併記し、
  VaR / CVaR は同時被覆未解決のため公開 API に含めない。

- **Grover / Amplitude Amplification** (``aa.grover``, ``search.boolean_feasibility``):
  宣言的 Oracle・Qiskit / PennyLane・解析的成功確率検証・Pipeline 保存を備えた
  最小実用 Algorithm / Application を追加。
  Oracle 構築に古典全列挙を用いるため量子優位性は主張しない。

- **Catalog / サンプル**:
  Algorithm / Application Catalog の対応範囲を更新し、
  ``examples/v03x/enterprise_17_*.py`` / ``enterprise_18_*.py`` と
  ``sandbox/research_08_*.py`` を追加。

既知の制限
----------

- VaR / CVaR、未知解個数の Grover（BBHT / Quantum Counting）は未実装
- multi_threshold の Pipeline 統合は v0.3.16 で追加（本バージョン時点では Adapter 実行）
- Grover は変数数 12 以下の宣言的 Oracle / 既知 M を対象とする
