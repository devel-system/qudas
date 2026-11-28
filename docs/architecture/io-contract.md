# 3階層統一 I/O Contract 設計仕様（v0.3.6 統一契約・相互運用・総合検証版）

最終更新: 2026-11-28 / 対象版: v0.3.6  
関連: [`docs/architecture/interoperability.md`](interoperability.md)、[`docs/guides/v0.3.3-semantic-benchmark.md`](../guides/v0.3.3-semantic-benchmark.md)、[`docs/guides/v0.3.2-typed-io.md`](../guides/v0.3.2-typed-io.md)、[`docs/guides/v0.3.1-unified-api.md`](../guides/v0.3.1-unified-api.md)

## 1. 目的と基本原則

Qudas の最上位目的は、量子・アニーリング・古典ハイブリッドアプリケーションにおける **3階層の入出力** を、単一形式へ無理に潰すのではなく、**各階層のデータ構造・意味（Semantics）・変換規則・検証方法を共通 Contract と型付き Pipeline によって統一的に接続すること** である。

```text
Application Input (業務データ・グラフ・資産・制約条件など)
    │  [Application Boundary: ApplicationAdapter.to_problem() / qudas.application.encode]
    ▼
Problem (OptimizationProblem / MaxCutProblem / KnapsackProblem / TSPProblem)
    │  [Algorithm Boundary: StepIOContract / TypedPipeline / QdAlgorithm / QdPipeline]
    ▼
Algorithm / Pipeline (古典・量子ハイブリッド処理、Branch/Join/Loop/Sub-Pipeline/Parallel)
    │  [Framework Boundary: ConversionGraph.safe_convert / Executor]
    ▼
Framework Input (QdGateInput / QdAnnealingInput / QdAnnealingIR / Ising / Qiskit / dimod 等)
    │  [Backend Execution]
    ▼
Framework Output (QdGateOutput / QdAnnealingOutput / SDK Result)
    │  [normalize_framework_output() + problem.reevaluate()]
    ▼
Algorithm Result (QdExperimentResult / TimingBreakdown / ResourceInfo / Metrics)
    │  [Application Boundary: ApplicationAdapter.from_result() / qudas.application.decode]
    ▼
Application Output (分割グループ・カット値・制約充足・再評価情報: SDK 非依存)
```

---

## 2. 3階層の Contract 仕様とクラス対応

### 2.1 `DataContract` / `StepIOContract` の表現項目

`qudas.core.contract.DataContract` は各階層の境界で最低限以下を保持・検証し、JSON Schema (`to_schema_dict()` / `from_schema_dict()`, `x-qudas-contract` 拡張) で往復可能である。

| 項目 | フィールド | 検証内容 |
|------|-----------|----------|
| 階層 | `layer` | `IOLayer.APPLICATION` / `ALGORITHM` / `FRAMEWORK` |
| データ種別 | `data_kind` | 論理種別一致（例: `application_input.maxcut.network_partition`, `optimization_problem`, `experiment_result`, `gate_input`, `gate_output`, `annealing_input`, `annealing_output`, `qubo_model`, `ising_model`, `artifact`） |
| Python 型 | `python_types` / `python_type_names` | `isinstance` / MRO サブクラス互換性（JSON 復元後も保持） |
| 必須属性 | `required_attrs` | ダックタイピング属性存在検査 |
| 形状・次元 | `shape` / `ndim` / `dtype` | 配列・ネスト列の次元・軸長・要素型（ragged 配列拒否） |
| 意味・役割 | `role` / `semantics` | 役割一致（`problem_input`, `algorithm_result`, `variational_params` 等）、`objective_sense` 一致 |
| 単位 | `unit` | 適用時の一致検証（例: `radians` vs `energy` の不整合拒否） |
| 必須・任意 | `required` / `allow_none` | `None` 許可・必須制約 |
| 変数順序 | `variable_order` | 例: `"problem.variables"` または明示タプル |
| ビット順序 | `bit_order` | `"little_endian"` / `"big_endian"` / `"variable_keyed"` の一致検査 |
| バージョン | `schema_version` | major バージョン一致 |
| 変換処理 | `conversion_format` / `artifact_type` / `converter_id` | `ConversionGraph` または `ArtifactConverterRegistry` の安全経路解決 |

### 2.2 3階層の対応表

| 階層 | 代表入力 Contract | 代表出力 Contract | 実装クラス / ファクトリ |
|------|------------------|------------------|-------------------------|
| **Application I/O** (`application`) | `application_input.<adapter_id>`（JSON Schema + 業務制約検証） | `application_output.<adapter_id>`（SDK 非依存ビジネス出力） | `ApplicationAdapter`, `MaxCutNetworkPartitionAdapter`, `KnapsackResourceAllocationAdapter`, `TSPRouteOptimizationAdapter`, `qudas.application.encode` / `decode` |
| **Algorithm I/O** (`algorithm`) | `make_problem_input_contract(...)`, `make_artifact_contract(...)` | `make_experiment_result_contract()` | `QdAlgorithm` (`ClassicalExact`, `DimodExact`, `SimulatedAnnealing`, `QAOA`), `AlgorithmStepAdapter`, `QdPipeline`, `TypedPipeline`, `TypedStep`, `QdExperimentResult`, `ProviderJobMetadata` |
| **Framework I/O** (`framework`) | `make_gate_input_contract()`, `make_annealing_input_contract()`, `make_qubo_contract()`, `make_ising_contract()` | `make_gate_output_contract()`, `make_annealing_output_contract()` | `QdGateInput/Executor/Output`, `QdAnnealingIR/Input/Executor/Output`, `normalize_framework_output()`, `verify_framework_output_contract()` |

---

## 3. Typed Pipeline（構築時・実行時検証と制御フロー）

### 3.1 既存との統合方針と後方互換

- 新規の実行エンジンを重複実装せず、既存の `QdPipelineModel`、`AdvancedPipelineRuntime`、`QdPipeline` へ `TypedPipeline` / `TypedStep` / `validate_pipeline_model_contracts()` / `validate_pipeline_contracts()` を統合する。
- **Contract 未指定 Step は従来どおり動作** する（`strict=False` 既定で後方互換を維持）。
- 型付き Contract が付与された Step / Node 間では、構築時（`validate()`, `validate_contracts()`, `assert_valid()`）および実行時（`run()`, `optimize()`, `_execute_node()`）に入出力・変換経路を厳格検証し、違反時は `ContractViolationError` を送出する。

### 3.2 制御フロー別 I/O 条件

| 制御フロー | 検証される I/O 条件 |
|-----------|---------------------|
| **Sequential / Graph (DAG)** | 全ノードの `resolve_node_contracts()` 解決（明示宣言とコンポーネント契約の整合含む）、トポロジカル順の全エッジ互換性検証、入口 `input_schema` と出口 `output_schema` の整合 |
| **Branch** | 分岐条件の宣言辞書形式検証（`eq`/`ne`/`lt`/`le`/`gt`/`ge`、任意コード不可）、`input_schema` → 両ブランチ先頭ノード互換、ダイヤモンド合流（`join="last"` 時は真偽ブランチ出力間の相互互換性検査、実行時は非選択側エッジのみ `dead_edges` として扱い合流ノードを保護） |
| **Join** | `join="list"` は `list` 入力、`join="dict"` は `dict` 入力、`join="last"` は各前任出力との互換性を検証。カスタムリデューサ Step 接続時は集計値を入力 Contract 検証後に渡す |
| **Parallel** | 各ブランチの非空検証・内部エッジ検証、`input_schema` → 各ブランチ先頭互換、各ブランチ末尾 → `join` ノード間のエッジおよび戦略別 Contract 整合 |
| **Sub-Pipeline** | 埋め込みモデルの再帰的 Contract / DAG 検証、外側ノードの `input_contract`/`output_contract` と内側境界（`input_schema`/`output_schema` または先頭・末尾ノード）との互換検証 |
| **Loop** | `iterations` / `max_iterations >= 1`、`terminate_when` 宣言検証、フィードバックループ時は最終出力 Contract → 先頭入力 Contract の互換性（`loop_feedback_compatible`）を静的・実行時の双方で検証 |

---

## 4. 変換境界・責務分離・情報損失防止

| 境界 | 担う機構 | 責務と制限 |
|------|---------|-----------|
| Application ↔ Problem | `ApplicationAdapter` + 既存 `Problem.from_*()` / `decode()` / `reevaluate()` | 業務データ検証、Problem 生成、計算結果の SDK 非依存復元と制約・目的値独立再評価 |
| Artifact コンテナ間 (`ArtifactBase`) | `ArtifactConverterRegistry` (`safe_convert`) | `QuantumArtifact` ↔ `ClassicalArtifact` 等の Pipeline 内部ラッパー変換。`APPROXIMATE` / `UNSUPPORTED` は無条件自動適用不可 |
| Domain / Framework 形式間 | `ConversionGraph` (`safe_convert`) | `qubo` / `annealing_ir` / `dimod_bqm` / `ising` / `qd_algorithm_ir` / `qiskit` / `openqasm2` 等の変換。`allow_approximate=False`, `allow_problem_level=False` が既定 |

- **非互換接続**: 型・形状・次元・dtype・役割・単位・ビット順序・変数順序・目的方向・スキーマメジャーバージョンのいずれかが不一致の場合は `ContractCompatibilityReport(compatible=False)` となり、明確な診断メッセージとともに `ContractViolationError` で拒否する。
- **未対応変換**: `gate` ↔ `annealing`、`qir` ↔ `qd_algorithm_ir` 等は `UNSUPPORTED` であり、自動変換を許可しない。

---

## 5. Framework I/O 整合規約（定数項・符号・変数順・ビット順・正規化）

1. **QUBO 定数項 (`offset` / `constant`) の保存**
   - `BinaryOptimizationProblem.constant`（例: `KnapsackProblem` のペナルティ定数 \(P C^2\)）は `to_model("annealing_ir")` / `"qudata"` / `"dimod_bqm"` を通じて `QdAnnealingIR.offset` および `dimod.BinaryQuadraticModel.offset` へ引き継ぐ。
   - `QdAnnealingIR` の加減算・`from_dimod_bqm()`・`to_dimod_bqm()`・`annealing_ir` ↔ `ising` 変換・`QdAnnealingExecutor` 実行・`run_annealing_dimod` すべてで `offset` を保存し、`provenance["constant_offset"]` として記録する。
2. **符号・目的分離**
   - `problem_objective`（元問題 `sense` 基準）と `minimized_energy`（QUBO 最小化エネルギー）を分離し、`MaxCut` 等の最大化問題でも符号逆転を明示維持する。
3. **変数順序・ビット順序の正規規約**
   - Problem 変数順序は `problem.variables` を正とする。
   - Gate 系（Qiskit）は `bit_order="little_endian"`（`bits[-1]` が `variables[0]`）、Annealing 系は `bit_order="variable_keyed"`（変数名キー辞書）を正とする。
   - `bitstring_to_assignment()`・`verify_measurement_objective_correspondence()` により、測定分布と目的関数値の対応を独立検算できる。
4. **SDK 出力の正規化 (`normalize_framework_output`)**
   - `QdGateOutput` / `QdAnnealingOutput` に対して `verify_framework_output_contract()` による Contract 検査を実施した上で、`bit_order`, `variable_order`, `shots` / `num_reads`, `timing`, `resources`, `problem.reevaluate()` 結果を共通 `QdExperimentResult` へ正規化する。
   - 契約で期待する `bit_order` とブロック内 `bit_order` が矛盾する場合は `ContractViolationError` で拒否する。

---

## 6. 保存・復元・セキュリティ・異環境再現性

- `QdPipelineModel`（`QdModelEnvelope` 形式 JSON）はノードの `input_contract` / `output_contract`、エッジの変換フラグ、`input_schema` / `output_schema`、`dependencies`、`execution_requirements`（`python`, `qudas_version`, `model_schema_version`, `contract_schema_version`, `dependency_versions`, `adapter_id`, `schema_version`）、`backend_capabilities`（`algorithm_id`, `supported_problems`, `required_dependencies`, `requires_qpu`, `min_qubits_required`）および `QdModelEnvelope.provenance` を保存・復元する。
- **任意コード実行禁止**: JSON 復元は登録済み `ComponentRegistry` / `ALGORITHM_CLASS_REGISTRY` / `APPLICATION_ADAPTER_REGISTRY` のみを許可し、未登録 `type_id` は `validate()` / `materialize()` / `run()` で拒否する。
- **秘密情報禁止**: `token`, `api_key`, `password`, `secret`, `access_token`, `private_key`, `amplify_token`, `ibm_token` を含むモデルは `QdPipelineModel.to_envelope()` / `QdModelEnvelope.save()` で即拒否し、ロード後検証でも検出・拒否する。
- **異環境互換チェックと再現性検証の分離**:
  - `model.check_environment_compatibility()` は実行環境・依存・Backend Capability の充足を事前検査する。
  - `model.verify_reproducibility()` / `verify_result_reproducibility()` は実際の実行結果を比較し、`exact` / `numerical` / `statistical` / `unreproducible` / `unverified` に分類する（`seed` 保存のみを再現保証とみなさない）。

---

## 7. Application 制約モード・Benchmark 統計比較規約

- **Application 制約モード (`constraint_mode`)**:
  - `"post_hoc"`（既定）: 無制約問題として求解し、解取得後に業務制約を評価する（`enforcement_mode="post_hoc_evaluation_only"` または Knapsack の `"capacity_in_problem_business_post_hoc"`）。
  - `"constrained"`: 構造制約を問題モデル・探索へ組み込む（`enforcement_mode="in_problem_constraints"`）。
  - 出力の `constraint_checks["feasibility_status"]` は `"feasible"` / `"problem_structurally_infeasible"` / `"solver_no_feasible_solution_found"` を区別し、違反解に対して `constrained_optimal_certified=True` を付与しない。
- **Benchmark 統計評価 (`QdComparisonResult.summarize_by_algorithm`, `QdBenchmarkResult`)**:
  - `problem_fingerprint` 不一致の結果同士の無条件比較、エラー/欠損の 0 丸め、未計測 `qpu_s` の推測値補完、QAOA と Classical Exact の収束保証同一視、Gate 資源と Annealing 資源の無条件比較を禁止する。

---

## 8. エラー一覧

| 状況 | 例外 / 表現 |
|------|-------------|
| Application 入力・業務制約・出力不正 | `ApplicationValidationError`（`ContractViolationError` サブクラス） |
| Typed Pipeline / ステップ入出力・変換・DAG 契約違反 | `ContractViolationError` |
| Algorithm パラメータ型・範囲不正 | `TypeError` / `ValueError` |
| 秘密情報埋め込み（保存時・検証時） | `ValueError` / `PipelineRuntimeError` |
| 未対応・未許可変換 | `ConversionError` / `ContractViolationError` |
| 複数アルゴリズム一括比較時の個別失敗 | `QdExperimentResult(status="error", message=...)` |
