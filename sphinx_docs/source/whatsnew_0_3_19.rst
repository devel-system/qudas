What's New in Qudas 0.3.19
==========================

**Qudas 0.3.19** （ローカル開発チェックポイント・審査完了まで未公開）は、
構造化 Oracle を実問題向け Application I/O と古典 Baseline 比較へ接続します。

主な変更点
----------

- **BooleanFeasibilitySearch 強化**: 業務制約（必須・禁止・AMO/EO・implies）、``oracle_synthesis``、古典 Baseline 比較
- **古典 SAT Baseline**: brute force / 軽量 DPLL を同一 Application 入力から実行（CDCL 高度ソルバとは区別）
- **Pipeline / Model Exchange**: 宣言的 ``BooleanOracleSpec`` を JSON 保存（callable は拒否）
- **企業サンプル**: ``enterprise_22_structural_oracle_search.py``
- v0.3.18 の構造化可逆 Oracle・Grover/BBHT 統合を前提とする

既知の制限
----------

- シミュレータ上の量子探索が古典 SAT より遅いことは正常に起こりうる
- 量子優位性は主張しない（共通 I/O・自動化・相互運用の価値を評価）
- 適応的 VaR / CVaR 探索は未対応（v0.3.17 の固定支持保証を維持）
