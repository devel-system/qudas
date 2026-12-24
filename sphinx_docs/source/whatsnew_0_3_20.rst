.. _whatsnew-0-3-20:

Qudas 0.3.20 の変更点
================================

可逆 Oracle の合成で、資源の予算と戦略を選べるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.20 節を参照。

追加
----

- 合成戦略 ``standard``、``min_ancilla``、``min_depth``、``sdk_hls``
- ``ResourceBudget`` で量子ビット、アンシラ、深さ、ゲート数の上限を指定。超過したら失敗
- ``compare_synthesis_strategies`` で意味の検証と戦略の比較
- Grover / BBHT から合成戦略を選択できる。合成中の全列挙は行わない
