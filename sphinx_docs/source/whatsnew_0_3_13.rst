.. _whatsnew-0-3-13:

Qudas 0.3.13 の変更点
================================

QAOA を Qiskit と PennyLane の両方で実行できるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.13 節を参照。

追加
----

- QUBO から Ising への変換と回路生成を両 SDK で共有。``backend="qiskit"`` または ``"pennylane"``
- 期待値は ``shots`` または ``exact``。最適化手法、初期パラメータ、``max_qubits`` （既定 12）を指定できる
- ``problem_scope="general_qubo"`` のとき、量子ビット上限内の Knapsack と、都市数 3 以下の TSP を実行できる
- 上限を超える問題は実行前に拒否。Catalog に対応条件を記載
- Pipeline への保存・復元、依存関係の不足検出、比較の可視化に対応

互換性
------

- 既存の ``algorithm_id="qaoa.qiskit"`` と、保存済み JSON はそのまま読める
- PennyLane 実行時の由来情報に、Qiskit 依存は含めない

既知の制限
----------

- 標準の X-mixer と QUBO ペナルティのみ。制約を保つ XY-mixer は未実装
- ``max_qubits`` を超える規模（都市数 4 以上の TSP など）は未対応
- 変分最適化のため、大域最適解への到達は保証しない
