.. _whatsnew-0-3-15:

Qudas 0.3.15 の変更点
================================

閾値リスク評価と、宣言的 Oracle の Grover 探索を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.15 節を参照。

追加
----

- ``threshold_exceedance`` と ``multi_threshold`` を追加。古典の厳密値、Monte Carlo、IQAE の信頼区間を併記
- Grover （``aa.grover``、``search.boolean_feasibility``）を追加。Qiskit / PennyLane、成功確率の検証、Pipeline 保存に対応
- サンプル ``examples/showcase/enterprise_17_*.py``、``enterprise_18_*.py`` を追加
  （当時パス ``examples/v03x/``。現行は ``showcase/``）
  （当時併記していた ``sandbox/research_08_*.py`` は後に削除。公開サンプルの正は ``examples/``）

既知の制限
----------

- VaR / CVaR と、未知の解個数に対する Grover（BBHT）は未実装
- ``multi_threshold`` の Pipeline 保存は 0.3.16 で追加。本版は Adapter からの実行
- Grover は変数 12 個以下、宣言的 Oracle、既知の解個数に限る。Oracle 構築は古典の全列挙であり、量子優位性は主張しない
