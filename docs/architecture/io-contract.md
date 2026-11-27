# 3階層統一 I/O Contract 設計仕様（v0.3.1 基礎版）

最終更新: 2026-11-27 / 対象版: v0.3.1  
関連: [`docs/architecture/interoperability.md`](interoperability.md)、[`docs/guides/v0.3.1-unified-api.md`](../guides/v0.3.1-unified-api.md)

## 1. 目的と基本原則

Qudas の最上位目的は、量子・古典ハイブリッドアプリケーションにおける **3階層の入出力** を、単一形式へ無理に潰すのではなく、**各階層の意味（Semantics）を保持したまま共通 Contract と Pipeline によって統一的に接続すること** である。

```text
Application Input (業務データ・グラフ・資産・距離表など)
    │  [Application Boundary: Encode / Validate]
    ▼
Problem (OptimizationProblem / MaxCutProblem / KnapsackProblem / TSPProblem)
    │  [Algorithm Boundary: StepIOContract / QdAlgorithm / QdPipeline]
    ▼
Algorithm / Pipeline (古典・量子ハイブリッド処理、反復、分岐、Join、Sub-Pipeline)
    │  [Framework Boundary: Domain IR / ConversionGraph / Executor]
    ▼
Framework Input (QdGateInput / QdAnnealingInput / Qiskit / dimod / Amplify 等)
    │  [Backend Execution]
    ▼
Framework Output (QdGateOutput / QdAnnealingOutput / SDK Result)
    │  [Result Normalization + Problem Re-evaluation]
    ▼
Algorithm Result (QdExperimentResult / TimingBreakdown / ResourceInfo / Metrics)
    │  [Application Boundary: Decode / Business Interpretation]
    ▼
Application Output (カット分割・選択アイテム・巡回ルート・業務KPI)
```

---

## 2. 3階層の責務と既存クラス対応

### 2.1 Application I/O 層（`IOLayer.APPLICATION`）

| 項目 | 仕様 |
|------|------|
| **入力責務** | 業務データ（エッジリスト、NetworkX グラフ、価値/重み/容量、都市座標・距離行列）の受け取り、ドメイン制約・形状の検証、`OptimizationProblem` への符号化 |
| **出力責務** | 計算解（バイナリ割当等）の業務意味への復元（`decode`）、元問題の目的関数での再評価（`evaluate`）、制約充足判定（`evaluate_constraints` / `reevaluate`） |
| **既存クラス対応** | `OptimizationProblem`, `BinaryOptimizationProblem`, `MaxCutProblem`, `KnapsackProblem`, `TSPProblem` |
| **データ型・形状** | グラフ `(nodes, edges)`、配列・辞書・スカラー。`problem.to_dict()` / `from_dict()` は JSON 互換 |
| **意味・単位** | `problem.sense`（`"maximize"` / `"minimize"`）を明示。目的関数は元問題の単位・符号で評価（QUBO 最小化エネルギーとは分離） |
| **検証規則** | `problem.validate() -> List[str]`（空リストで妥当）。例: 未知変数参照、負容量、非正方距離行列、brute-force 上限超過を拒否 |
| **v0.3.1 実装状況** | **部分対応**: Problem 側の `from_*` / `validate` / `decode` / `reevaluate` は実装済み。汎用 `ApplicationAdapter` クラス・業務出力専用スキーマは **v0.3.2 課題** |

### 2.2 Algorithm I/O 層（`IOLayer.ALGORITHM`）

| 項目 | 仕様 |
|------|------|
| **入力責務** | 互換 `OptimizationProblem`（または `ArtifactBase` で包まれた問題・中間データ）の受け取り、Algorithm 固有パラメータの型・範囲検証 |
| **出力責務** | 計算方式横断で比較可能な正規化結果 `QdExperimentResult`、または Pipeline 次段へ渡す `ArtifactBase`（`QuantumArtifact` / `ClassicalArtifact`）の返却 |
| **既存クラス対応** | `QdAlgorithm` (`ClassicalExact`, `DimodExact`, `QAOA`), `AlgorithmSpec`, `AlgorithmPackage`, `QdPipeline`, `QdPipelineModel`, `AdvancedPipelineRuntime`, `AlgorithmStepAdapter`, `ArtifactBase`, `QdExperimentResult`, `QdComparisonResult`, `MetricSpec` |
| **データ型・形状** | 入力: `OptimizationProblem` / `ArtifactBase` / Step固有データ。出力: `QdExperimentResult` / `ArtifactBase` / Step結果辞書 |
| **意味・単位** | `problem_objective`（元問題 `sense` 基準）と `minimized_energy`（QUBO 最小化エネルギー）を厳密分離。時間単位は秒 (`s`) で `total_s` と `qpu_s` / `anneal_s` / `classical_optimize_s` を分離。欠損値は `None`（`0` にしない） |
| **設定と実行状態の分離** | `QdAlgorithm` は **設定（algorithm_id + 検証済みパラメータ）のみ** を保持し、実行状態（`models`, `results`, `context`, `RuntimeState`）を一切保持しない。実行状態は `QdPipeline` / `AlgorithmStepAdapter` / `RuntimeState` に閉じ込める |
| **検証規則** | `DataContract` / `StepIOContract`（`qudas.core.contract`）による入出力検証。既存 `AlgorithmSpec.input_schema` / `output_schema` および `QdPipelineModel.input_schema` / `output_schema` へ `to_schema_dict()`（`x-qudas-contract` 拡張）で統合 |
| **v0.3.1 実装状況** | **対応済み（最小基礎）**: `DataContract`, `StepIOContract`, `ContractViolationError`, `QdAlgorithm`, `AlgorithmStepAdapter`, `QdPipeline.to_model()`, `MetricSpec`, `QdComparisonResult`。DAG 全エッジ間の自動型推論・型付き TypedPipeline は **v0.3.2 課題** |

### 2.3 Framework I/O 層（`IOLayer.FRAMEWORK`）

| 項目 | 仕様 |
|------|------|
| **入力責務** | Gate / Annealing / Classical の Domain IR と外部 SDK（Qiskit, OpenQASM, dimod, Amplify, PyQUBO, PuLP, SciPy 等）形式との相互変換 |
| **出力責務** | SDK 固有の実行結果（Qiskit counts, dimod SampleSet, Amplify Result 等）を `QdGateOutput` / `QdAnnealingOutput` へ正規化し、統計情報・元データ構造を保持 |
| **既存クラス対応** | `QdGateIR`, `QdAlgorithmIR`, `QdGateBlock`, `QdGateInput`, `QdGateExecutor`, `QdGateOutput`, `QdAnnealingIR`, `QdAnnealingBlock`, `QdAnnealingInput`, `QdAnnealingExecutor`, `QdAnnealingOutput`, `QuData`, `ConversionGraph`, `ConversionReport`, `QdModelEnvelope`, `qudas.exchange.*` |
| **データ型・形状** | QUBO: `dict[(var_i, var_j), float]`（正規化キー）、Ising: `{linear, quadratic, offset, vartype}`、Gate: `QdAlgorithmIR(gates, num_qubits)`、出力: `results[block_label]` 辞書 |
| **変数順序・ビット順序** | 下記「3. 変数順序・ビット順序規約」を参照 |
| **検証規則** | `ConversionGraph.can_convert()` / `convert()` + `ConversionReport`、`verify_unitary_equivalence` / `verify_measurement_probabilities` / `verify_qubo_equivalence` / `verify_qubo_energy` / `verify_ising_energy` |
| **v0.3.1 実装状況** | **対応済み（既存再利用）**: Gate/Annealing IR・ConversionGraph・意味保存検証をそのまま利用。QAOA 実行結果も `raw["gate_output"]` / `raw["annealing_output"]` として既存 Output 構造へ接続。OpenQASM3 動的制御・QIR 実行アダプタ・全 SDK 出力の自動 Contract 検査は **v0.3.2 以降** |

---

## 3. 変数順序・ビット順序の規約

異なる SDK・計算方式を横断する際、最もバグを生みやすい変数順序とビット順序を次のように定める。

1. **Problem 変数順序（正規順）**
   - `problem.variables` のリスト順を正とする。
   - `MaxCutProblem`: ノード集合を明示指定順、または `sorted(nodes, key=str)` で並べた `x{node}`（例: `["x0", "x1", "x2"]`）。
   - `KnapsackProblem`: アイテム変数 `x0..x{n-1}` の後にスラック変数 `s0..s{k-1}`。
   - `TSPProblem`: `x_{city}_{time}`（都市×時刻の one-hot）。
2. **Annealing（QUBO / dimod / Amplify）**
   - 変数名キー（文字列）ベースの辞書でマッピングするため、物理インデックス順への依存を避ける。
   - `problem.decode(raw_solution)` が必ず `problem.variables` に基づいて正規化する。
3. **Gate（Qiskit）のビット順序**
   - 回路の量子ビット `i` は `problem.nodes[i]`（すなわち `problem.variables[i]`）に対応する。
   - Qiskit の測定ビット列は **little-endian**（先頭文字 `bits[0]` が最上位量子ビット `n-1`、末尾 `bits[-1]` が量子ビット `0`）である。
   - したがって `bits[::-1][i]` を `problem.variables[i]` へ割り当てる変換を正規規約とする（`run_qaoa_qiskit` の `bitstring_to_sol` と一致）。
   - 将来（v0.3.2）は `DataContract.semantics["bit_order"] = "little_endian" | "big_endian"` により SDK 差異を自動変換する。

---

## 4. 変換境界・情報損失・未対応変換・エラー方針

### 4.1 変換境界

| 境界 | 方向 | 担う機構 |
|------|------|----------|
| Application ↔ Problem | 業務データ ↔ `OptimizationProblem` | `Problem.from_*()`, `Problem.decode()`, `Problem.reevaluate()` |
| Problem ↔ Algorithm / Pipeline | `OptimizationProblem` ↔ `QdExperimentResult` | `StepIOContract`, `QdAlgorithm`, `AlgorithmStepAdapter`, `QdPipeline` |
| Algorithm ↔ Framework | Problem/IR ↔ SDK Input/Output | `Problem.to_model()`, `ConversionGraph`, `QdGateExecutor`, `QdAnnealingExecutor` |
| Pipeline 内 Step 間 | `ArtifactBase` ↔ `ArtifactBase` | `ArtifactConverterRegistry`（`ConversionGraph` とは別責務） |

### 4.2 情報損失と未対応変換

- すべての形式変換は `ConversionKind`（`LOSSLESS` / `PROBLEM_LEVEL` / `APPROXIMATE` / `UNSUPPORTED`）で分類する。
- **未対応変換を成功扱いしない**（例: 任意の Gate 回路 ↔ Annealing QUBO 変換は `UNSUPPORTED` かつ `ConversionError`）。
- **元データ不在時に分布や指標を捏造・推定しない**:
  - 測定分布がない Result に対してビット列ヒストグラムを描画しない。
  - 未取得の Metric（例: Classical の `num_qubits`、`qpu_s`）は `None` を保持し、`0` へ変換しない。
- **異なる計算方式の資源指標を無条件比較しない**:
  - `num_qubits`, `gate_count`, `circuit_depth`, `shots` は `paradigms=("gate",)`, `cross_paradigm_comparable=False` と宣言し、異方式比較時に警告・非適用表示を行う。

### 4.3 エラーの扱い

| 状況 | 例外 / 表現 |
|------|-------------|
| Algorithm パラメータ型・範囲不正 | `TypeError` / `ValueError`（生成時に即拒否） |
| 秘密情報（`token`, `api_key`, `password`, `secret`）の埋め込み | `ValueError` / `PipelineRuntimeError` / `validate()` エラー |
| Pipeline Step / Algorithm の入出力契約違反 | `ContractViolationError`（`ValueError` のサブクラス） |
| 未対応の形式変換 | `ConversionError` + `ConversionReport(success=False)` |
| 複数アルゴリズム一括比較時の個別実行失敗 | `QdExperimentResult(status="error", message=...)` として記録し他アルゴリズムの比較を継続 |

---

## 5. v0.3.1 における対応範囲と v0.3.2 以降の課題

| 領域 | v0.3.1 の状態 | v0.3.2 以降の計画 |
|------|--------------|-------------------|
| `DataContract` / `StepIOContract` / `ContractViolationError` | **実装済み**（`qudas.core.contract`） | DAG 全ノード・全エッジ間の自動型検証と暗黙変換候補提示 |
| `AlgorithmSpec` / `QdPipelineModel` の `input_schema` / `output_schema` 統合 | **実装済み**（`to_schema_dict()` 連携） | JSON Schema からの完全双方向復元 (`DataContract.from_schema_dict`) |
| `QdAlgorithm` + `AlgorithmStepAdapter` での入出力検証 | **実装済み** | 任意の古典前処理・後処理 Step への `StepIOContract` 適用 |
| Application 層専用 Adapter (`ApplicationAdapter`) | **未実装**（Problem クラスの `from_*` / `decode` を利用） | 業務入出力スキーマ検証・単位変換・ドメイン出力モデル |
| Framework 出力の完全統一正規化（Qiskit / dimod / Amplify / OpenQASM3 / QIR） | **部分対応**（Gate/Annealing Output 委譲 + `QdExperimentResult`） | SDK ごとのビット順序・Shot統計・QPU時間・ノイズ情報の統一マッピング |
