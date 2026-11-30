What's New in Qudas 0.3.10
==========================

**Qudas 0.3.10** （ローカル開発チェックポイント・審査完了まで未公開）は、FMQA ハイブリッドアルゴリズム、PennyLane Gate SDK 対応、Catalog 拡充を追加したリリースです。

主な変更点
----------

- **ブラックボックス最適化と FMQA** (``qudas.problem.blackbox``, ``qudas.algorithms.fmqa``):
  - ``BlackBoxBinaryProblem`` と ``FMQA`` (``fmqa.hybrid``: 2 次 FM 代理モデル学習 → 定数項 w0 保存 QUBO 変換 → Annealing / サンプリング → 候補評価・データ更新) を追加
- **PennyLane Gate SDK 相互運用** (``qudas.exchange.pennylane_io``, ``qudas.gate.executor``):
  - ``QdAlgorithmIR`` ↔ PennyLane ``QuantumTape`` 双方向変換、``QdGateExecutor(provider="pennylane")``、および ``VQE`` / ``QuantumKernel`` の ``backend="pennylane"`` 1 引数切替に対応
- **Catalog と統合サンプル**:
  - ``qudas.api.catalog()`` へアルゴリズム・アプリケーションメタデータおよびサンプルコードを収録（``examples/v03x/`` 6 本を追加）
