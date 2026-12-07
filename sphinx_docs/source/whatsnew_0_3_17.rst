.. _whatsnew-0-3-17:

Qudas 0.3.17 の変更点
================================

離散分布上の保証付き VaR / CVaR と、解個数未知の BBHT を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.17 節を参照。

追加
----

- ``mode="var_cvar"``。固定した支持点上の同時な累積分布から、保証付きの区間を出す。閾値の適応的な選択はしない
- ``AmplitudeAmplification(solution_count="unknown")`` を、解個数が既知のときの回数選択と区別
- 予算内に見つからなくても、解がないことの証明にはしない
- サンプル ``enterprise_20_var_cvar_certified.py``、``enterprise_21_bbht_unknown_m.py``

既知の制限
----------

- 実機雑音の下での統計保証は対象外
- Quantum Counting は未実装
- Oracle は古典の全列挙で作る。理想的な問い合わせ回数に、構築コストは含まない
