.. _whatsnew-0-3-18:

Qudas 0.3.18 の変更点
================================

構造化された Boolean 制約から、可逆 Oracle を合成できるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.18 節を参照。

追加
----

- ``BooleanOracleSpec`` で CNF と、AMO / EO / implies などの構造を JSON に保存
- ``reversible_cnf`` は合成時に ``2^n`` の全列挙をしない
- Grover / BBHT で ``oracle_synthesis="reversible_cnf"`` を選べる。未知の解個数では印付き状態を事前計算しない
- 合成経路で印付き状態の全列挙を呼ばないことをテストで固定
- アンシラ数、ゲート数、深さ、構築時間を、問い合わせ回数とは別に記録

互換性
------

- 既定の真理値表（全列挙）の経路は維持

既知の制限
----------

- シミュレータ上の量子探索が、古典 SAT より遅いことがある。量子優位性は主張しない
- 一般の cardinality 合成は未対応。CNF に展開できる構造のみ
- Quantum Counting は未実装
