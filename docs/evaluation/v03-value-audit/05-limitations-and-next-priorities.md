# 05. 限界

## v0.3のまま維持すべき機能

- ApplicationAdapter + encode/solve/decode
- QdExperimentResult / compare_experiments / metrics
- QdPipelineModel JSON + verify_reproducibility
- ConversionGraph の UNSUPPORTED 明示拒否
- Algorithm クラスの Application 横断再利用

## 利用価値が低い、または複雑すぎる機能（相対）

- 最小 Exact 一発実行のための厚い経路（Direct dimodで足りる）
- 制御フロー全種を常時要求する TypedPipeline（Sequentialで十分な業務が多い）
- 利用者に露出するアルゴリズムメタデータ肥大（例: PennyLane実行でも `qaoa.qiskit`）

## 不要な再設計・機能追加

- 今すぐの Gate↔Annealing 万能変換
- 新規巨大抽象レイヤ
- 未測定ROIを理由にした大規模API破壊
- 実QPU統合を価値証明の前提にすること
