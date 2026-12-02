# 03. 当初構想との整合（評価C）

## 一次資料（構想の源泉）

| 資料 | 内容 |
|------|------|
| Tag `v0.2.0` README | 「量子計算における最適化問題の入出力データ変換」— 初期は **データ変換ライブラリ** |
| v0.3.0 README (`ca88c03`) | Pipeline / Model Exchange / Problem・Algorithm Library / Conversion Graph を柱に再定義 |
| `docs/architecture/io-contract.md` | **3階層 I/O 統一**（単一形式への強制ではなく Contract）を明示 |
| `.cursor/docs/architecture.md` 等 | v0.2.5 CURRENT（歴史資料）。現行は io-contract 側が正 |

後から追加された目標（構造化 Oracle、VaR/CVaR、ResourceBudget 等）は **元々の研究目的の拡張** として区別する。

---

## 階層別評価

### Application I/O

| 観点 | Status | Evidence |
|------|--------|----------|
| 業務入力の共通 Schema | 条件付き対応 | MaxCut/Knapsack/TSP/Kernel/Prob/FMQA/Boolean 等。網羅はカタログ依存 |
| Problem 変換の標準化 | 完全対応 | `ApplicationAdapter.to_problem` |
| Result→業務出力 | 完全対応 | `from_result` / `execute` |
| 型・形状・意味・制約検証 | 完全対応 | `e_validation_cases.py` 6/6、`tests/test_application_adapter.py` |
| Algorithm変更時 Input 不変 | 完全対応 | 同一 `MAXCUT_APP_INPUT` で Classical/Dimod/QAOA |

**User Benefit**: 業務JSONを変えずにソルバ比較できる。  
**Remaining Gap**: Adapter ごとのスキーマ学習コスト、エラーメッセージの統一感。

### Algorithm I/O

| 観点 | Status | Evidence |
|------|--------|----------|
| Algorithm クラス利用 | 完全対応 | `QdAlgorithm` 系 |
| Step I/O Contract | 完全対応 | `StepIOContract` / TypedPipeline |
| 型・形状・意味検証 | 完全対応 | ContractViolationError |
| Quantum/Classical Pipeline | 完全対応 | encode-solve-decode、FMQA 等 |
| Loop/Branch/Join/Parallel | 条件付き対応 | 実装あり。本評価の主測は Sequential 3層 |
| 保存・復元・再利用 | 完全対応 | `b_pipeline.py` exact |
| 実行状態と設定の分離 | 条件付き対応 | Model は設定中心。学習済み重み等は再学習方針 |

### Framework I/O

| 観点 | Status | Evidence |
|------|--------|----------|
| 共通 Domain IR | 条件付き対応 | Gate IR / Annealing IR は分離。統一IRではない |
| SDK間変換 | 条件付き対応 | ConversionGraph。gate↔annealing UNSUPPORTED |
| 意味保存検証 | 条件付き対応 | safe_convert / may_drop_constant |
| 不可能変換の拒否 | 完全対応 | UNSUPPORTED |
| Result 正規化 | 完全対応 | `normalize_framework_output` → QdExperimentResult |
| Backend Capability | 条件付き対応 | envelope の backend_requirements 等 |

### Model Exchange / Reproducibility

| 観点 | Status | Evidence |
|------|--------|----------|
| Pipeline JSON | 完全対応 | QdPipelineModel |
| AlgorithmPackage | 完全対応 | v0.3.0 から存在、v0.3.28でも動作 |
| SDK依存記録 | 条件付き対応 | dependencies / environment check |
| 異環境再実行 | 条件付き対応 | compatibility check あり。本評価は同一環境 |
| 結果比較 | 完全対応 | compare_experiments / metrics |
| 任意コード復元防止 | 完全対応 | Callable/秘密の保存拒否（設計・テスト） |

### Result / Metrics / Visualization

| 観点 | Status | Evidence |
|------|--------|----------|
| 共通 Result | 完全対応 | QdExperimentResult |
| Objective 意味保持 | 完全対応 | problem_objective vs minimized_energy |
| 実行時間比較 | 完全対応 | metrics.total_time |
| Gate/Qubit/Depth/Shots | 条件付き対応 | アルゴリズム依存で ResourceInfo |
| 統計的保証 | 条件付き対応 | IQAE 等。QAOA shots は保証なし |
| Measured/Estimated/Proven | 部分対応 | 領域によりフィールド存在。全体統一ラベルは弱い |

---

## Acceptance Criteria 10項目（独立評価）

`results/acceptance-matrix.csv` 参照。

| ID | 判定 | 備考 |
|----|------|------|
| 1 同一App Inputで複数Algorithm | PASS | a_maxcut |
| 2 Algorithm/SDK変更でApp大幅改修不要 | PASS | backend=/algorithm入替 |
| 3 各階層 Contract 検証 | PASS | validation cases + 既存tests |
| 4 SDK変換の可否・損失確認 | CONDITIONAL | 変換グラフあり、完全相互運用ではない |
| 5 異Framework Result正規化 | PASS | |
| 6 共通 Application Output | PASS | |
| 7 Pipeline 保存復元再利用 | PASS | |
| 8 共通指標比較 | CONDITIONAL | 主要指標あり、資源指標は偏り |
| 9 再現性検証 | PASS | exact |
| 10 工数削減効果 | PARTIAL | LOC/差分は実測、人時は未実測 |

**Release Acceptance の PASS と本評価の区別**:  
Release は技術完成度・回帰・互換の合格。本評価は **利用価値の実証**（コード量・移植差分・実行証拠）。AC10 は Release では扱わない利用者経済性であり、ここでは PARTIAL。

---

## 構想達成の総括

1. **十分達成**: Application↔Problem↔Algorithm の分離、Contract検証、Pipeline Model交換、Result正規化の中核  
2. **条件付き達成**: Framework相互運用、資源・統計指標の横断比較、制御フロー全種の実測  
3. **未達/弱い**: Gate↔Annealing 直接変換、SDK切替時の数値一致契約、人時ROI、内部実装肥大に対する利用者APIの単純さ  
4. **構想と実装の差**: 初期は「変換ライブラリ」、v0.3 で「3階層ハイブリッドアプリ基盤」へ拡張。元READMEの QuData中心像は現行の一部に後退  
5. **v0.4優先**: API表層の簡素化、backendメタデータ正確化、再現性モード（exact expectation）の既定化、ドキュメントでの「使うべき/使わなくてよい」ガイド
