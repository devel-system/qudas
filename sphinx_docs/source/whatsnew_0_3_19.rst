.. _whatsnew-0-3-19:

Qudas 0.3.19 の変更点
================================

構造化 Oracle を、業務制約の Application と古典 SAT の比較につないだ。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.19 節を参照。

追加
----

- ``BooleanFeasibilitySearch`` に、必須・禁止・AMO / EO・implies、``oracle_synthesis``、古典ベースライン比較を追加
- 同じ入力から brute force と軽量 DPLL を実行。高度な CDCL ソルバとは区別
- 宣言的な ``BooleanOracleSpec`` を JSON に保存。呼び出し可能オブジェクトは拒否
- サンプル ``enterprise_22_structural_oracle_search.py``

既知の制限
----------

- シミュレータ上の量子探索が古典 SAT より遅いことは起こりうる。量子優位性は主張しない
- 閾値を適応的に探す VaR / CVaR は未対応。0.3.17 の固定支持点による保証は維持
