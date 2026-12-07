.. _whatsnew-0-3-5:

Qudas 0.3.5 の変更点
================================

TSP、Simulated Annealing、OpenQASM 3、実 Provider のメタデータを追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.5 節を参照。

追加
----

- ``TSPRouteOptimizationAdapter`` （``tsp.route_optimization``）を追加。巡回路の回転・反転の正規化、非対称距離、無効巡回路の保護に対応
- ``SimulatedAnnealing`` （``annealing.simulated_annealing``）と ``QdAnnealingExecutor(provider="neal")`` を追加
- OpenQASM 3 の静的サブセットを、``qiskit-qasm3-import`` がなくても読み書きできる
- amplify / pyqubo / sympy / pulp との変換経路を拡張
- ``ProviderJobMetadata`` を追加。秘密情報は除外し、未提供の項目は ``None`` のままにする
