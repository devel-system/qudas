.. _whatsnew-0-3-10:

Qudas 0.3.10 の変更点
================================

FMQA、PennyLane、Catalog を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.10 節を参照。

追加
----

- ``BlackBoxBinaryProblem`` と ``FMQA`` （``fmqa.hybrid``）を追加。代理モデルから QUBO へ変換し、候補を評価してデータを更新
- ``QdAlgorithmIR`` と PennyLane ``QuantumTape`` の相互変換、``QdGateExecutor(provider="pennylane")`` を追加
- ``VQE`` と ``QuantumKernel`` を ``backend="pennylane"`` で切り替えられる
- ``qudas.api.catalog()`` にアルゴリズム、アプリケーション、サンプル（現行 ``examples/showcase/``）を収録
