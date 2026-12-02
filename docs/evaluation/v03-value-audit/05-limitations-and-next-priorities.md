# 05. 限界と次の優先事項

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

## 優先的に改善すべきAPI（v0.4候補）

1. **backend と algorithm_id の整合**（実行バックエンドを結果に正確反映）
2. **SDK切替時の数値再現モード**（`expectation_mode="exact"` 等を既定ガイド化）
3. **「薄い入口」API**（単純実行向けの学習コスト低減）
4. **エラーメッセージと schema 例のDX**（u/v 等の初見摩擦）
5. **資源指標の横断スキーマ固定**（Gate/Annealingで揃える）

## v0.4で本当に必要な改良

- 利用者価値が実証済みの3階層経路を壊さない安定化
- 移植時の意味保存（コード差分ゼロだけでなく結果契約）
- ドキュメントで Direct SDK を推奨する場面を明記

## 不要な再設計・機能追加

- 今すぐの Gate↔Annealing 万能変換
- 新規巨大抽象レイヤ
- 未測定ROIを理由にした大規模API破壊
- 実QPU統合を価値証明の前提にすること
