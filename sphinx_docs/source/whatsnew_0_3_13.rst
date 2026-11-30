What's New in Qudas 0.3.13
==========================

**Qudas 0.3.13** （ローカル開発チェックポイント・審査完了まで未公開）は、QAOA（``qaoa.qiskit`` / ``qudas.algorithms.QAOA``）の PennyLane バックエンド移植と Qiskit / PennyLane 間の数学的同値性・Application 再利用・3 階層 Pipeline 保存復元を検証した Gate SDK 可搬性リリースです。

主な変更点
----------

- **QAOA の Qiskit / PennyLane 両 SDK 対応** (``qudas.algorithms.qaoa``, ``qudas.algorithms.solvers.QAOA``):
  - QUBO -> Ising ハミルトニアン厳密変換（定数項 ``ising_offset``、1 体力 ``h_i``、2 体力 ``J_ij``）と共通 ``QdAlgorithmIR`` 回路生成（初期 ``|+>^n``、各層 ``exp(-i gamma H_C)`` 続いて ``exp(-i beta H_M)``）を両 SDK で共有
  - ``backend="qiskit" | "pennylane"``、 ``expectation_mode="shots" | "exact"``、 ``optimizer``（ ``finite_diff``, ``cobyla``, ``powell``, ``nelder-mead``, ``spsa`` ）、 ``init_params``、 ``problem_scope``（ ``"maxcut"`` 既定 / ``"general_qubo"`` オプトイン）、 ``max_qubits``（既定 12）をサポート
  - PennyLane 実行時の Provenance / 依存メタデータから Qiskit 依存（ ``qiskit``, ``qiskit-aer`` ）を厳格に除外しつつ、既存 ``algorithm_id="qaoa.qiskit"`` および事前保存済み JSON モデルとの後方互換性を維持
- **Application / 3 階層 Pipeline 統合**:
  - ``MaxCutNetworkPartitionAdapter`` （ ``post_hoc`` / ``constrained`` ）に加え、 ``problem_scope="general_qubo"`` 指定時に ``KnapsackResourceAllocationAdapter`` （スラック含む量子ビット数 ``<= max_qubits`` ）および ``TSPRouteOptimizationAdapter`` （ ``N <= 3`` 、9 量子ビット）を Qiskit / PennyLane 両方で共通 I/O スキーマのまま実行可能に統合
  - ``N >= 4`` TSP や大規模 Knapsack 等の制約超過ケースは実行前に明示エラーで拒否し、Catalog メタデータへ対応条件と未実装範囲（XY-mixer 等）を正確に記載
  - ``QdPipelineModel`` / ``TypedPipeline`` / ``AlgorithmPackage`` での 3 階層保存・復元・互換性検査（ ``available_backends``, 欠損依存検出）・再現性検証・比較可視化を統合

既知の制限
----------

- 標準 X-mixer による QUBO ペナルティ定式化のみを提供し、制約保存 XY-mixer QAOA や ``max_qubits`` （既定 12）を超える規模（ ``N >= 4`` の TSP 等）は未実装
- 変分最適化の性質上、一般の非凸風景における大域最適解到達は保証しない
