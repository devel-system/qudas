What's New in Qudas 0.3.5
=========================

**Qudas 0.3.5** （ローカル開発チェックポイント・審査完了まで未公開）は、第三の Application Adapter（TSP）・ ``SimulatedAnnealing`` アルゴリズム・OpenQASM 3 静的サブセット／アニーリング相互運用・実 Provider メタデータ境界を追加したリリースです。

主な変更点
----------

- **第三の Application Adapter (TSP)**:
  - ``TSPRouteOptimizationAdapter`` （ ``tsp.route_optimization`` ）を追加し、MaxCut / Knapsack と同一の ``ApplicationAdapter`` ・ ``TypedPipeline`` 契約が巡回経路問題にも成立することを検証
  - 回転・反転正規化（ ``canonicalize_tour`` ）、非対称距離行列、 ``constraint_mode="post_hoc"|"constrained"`` 、無効巡回路保護を追加
- **SimulatedAnnealing アルゴリズム & 実行安定化**:
  - ``dwave-neal`` ベースの ``SimulatedAnnealing`` （ ``annealing.simulated_annealing`` ）を追加し、 ``QdAnnealingExecutor(provider="neal")`` および Benchmark / Model 保存に対応
- **SDK 相互運用性拡大**:
  - ``qiskit-qasm3-import`` 未導入環境向けの OpenQASM 3 静的サブセットパーサ・出力および ``amplify`` / ``pyqubo`` / ``sympy`` / ``pulp`` 双方向変換経路を拡張
- **実 Provider メタデータ境界**:
  - ``ProviderJobMetadata`` / ``normalize_provider_metadata()`` / ``apply_provider_metadata()`` を追加（秘密情報除外、未提供項目 ``None`` 維持・推測補完なし）
