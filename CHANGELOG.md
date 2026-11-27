# Changelog

## 今後のバージョン（0.3.0 以降）の予定
### Planned for Future Release
- `QuDataInput` / `QuDataOutput` の削除（0.3.0 では維持。次の互換区切りで再計画）
- Executor naive fallback のデフォルト raise / 明示 opt-in
- 変換用 extras と実行用 extras の分離検討
- QIR Adapter 実装（Contract は先行）
- OpenQASM3 classical control / dynamic circuits
- Graph Coloring 等の追加 Problem（必要時）

---

## [Unreleased]

（ローカル開発ブランチ上で v0.3.1 を整備中。審査完了まで未公開）

---

## [0.3.1] - 2026-11-27 (local checkpoint, unpublished)
### Added
- **3階層統一 I/O Contract 基礎** (`qudas.core.contract`): `IOLayer`, `DataContract`, `StepIOContract`, `ContractViolationError` および設計仕様書 `docs/architecture/io-contract.md`
- **Algorithm クラス API** (`qudas.algorithms`): 型注釈・パラメータ検証・設定/状態分離・JSON 互換を備えた `QdAlgorithm`, `ClassicalExact`, `DimodExact`, `QAOA`, `register_custom_algorithm`
- **共通 Metrics** (`qudas.metrics`): `MetricSpec`, `MetricDirection`, `register_metric`, `validate_metric_comparison`、組み込み 9 指標（`problem_objective`, `total_time`, `qpu_time`, `feasibility`, `minimized_energy`, `num_qubits`, `gate_count`, `circuit_depth`, `shots`）
- **型付き比較と可視化統合** (`qudas.result`, `qudas.api`): `compare_experiments()` → `QdComparisonResult`、`QdExperimentResult.visualize()`、`QdComparisonResult.visualize()`（既存 `QdGateOutput.visualize()` / `QdAnnealingOutput.visualize()` へ優先委譲）
- **Pipeline 統合**: `AlgorithmStepAdapter`、`QdPipeline([("solver", QAOA(...))])`、`QdPipeline.to_model()`、シリアライズ可能 Step `qudas.algorithm.runner`
- ガイド・サンプル: `docs/guides/v0.3.1-unified-api.md`, `examples/maxcut_unified_v031.py`

### Changed
- `qudas.api.solve` / `solve_many` / `compare` が文字列 ID に加え `QdAlgorithm` インスタンスも受理するよう拡張（既存 API 完全互換）
- `QdGateOutput.visualize()` / `QdAnnealingOutput.visualize()` に任意引数 `show` / `save_path` と Figure 返却を追加（引数なし呼び出し完全互換）
- `qaoa.qiskit` runner が実回路から `gate_count` / `circuit_depth` を算出し、`raw["gate_output"]` と問題 `provenance` を付与するよう改善

---

## [0.3.0] - 2026-11-25
### Added
- **Pipeline Model** (`QdPipelineModel`): Node/Edge/Parameters/ControlFlow の JSON 永続化・検証・`materialize()`→`QdPipeline`
- **Advanced Pipeline Runtime**: Branch / Join / Sub-Pipeline / 論理 Parallel / 安全 Loop
- **Conversion Graph** (`qudas.model.graph`): 経路探索・最弱 kind・Capability 同期
- **意味保存検証** (`qudas.exchange.verify`): ユニタリ（位相込み）/ 測定確率 / QUBO / Ising / Pipeline 型
- **Model Envelope** (`qudas.model`): schema_version / ConversionReport（lossless/approximate/problem_level/unsupported）
- **Problem Library**: `MaxCutProblem`, `KnapsackProblem`, `TSPProblem`, `BinaryOptimizationProblem`
- **Algorithm Library / Package**: classical.exact / annealing.dimod_exact / qaoa.qiskit（サンプル）
- **共通 Result** (`QdExperimentResult`) と比較 (`compare_results`)
- **Exchange**: Qiskit/OpenQASM2/OpenQASM3（部分）Import、Capability Check、QIR Contract、Gate↔Annealing 拒否
- 高レベル API `qudas.api.solve` / `compare` / `catalog`
- 位置づけと比較: `docs/competitive-comparison.md`、ベンチマーク: `docs/benchmarks/`
- 相互運用仕様: `docs/architecture/interoperability.md`
- ガイド: `docs/guides/*.md`、サンプル `examples/maxcut_compare.py`

### Security
- レガシー FMQA サンプルから Amplify トークンのハードコードを除去し、`AMPLIFY_TOKEN` 環境変数を必須化

### Changed
- `annealing` / `all` extra の Amplify 依存を `amplify>=1.0,<1.7` に制約（後述の既知制限のため）

### Notes
- 既存 Stable API（`QdPipeline` / `QuData` / Gate・Annealing）は維持（Additive リリース）
- `QdPipeline.models`（学習格納）と `QdPipelineModel`（仕様）は別概念
- QAOA 実装は論文の完全再現ではない（Adapt 実証用）
- 分散 Scheduler / 独自 QASM・QIR コンパイラは非目標
- OpenQASM3 は部分対応、QIR は Adapter Contract のみ、Gate↔Annealing 任意変換は unsupported
- QPLAT 専用実装は本公開ツリーに含まない

### Known Limitations
- **Amplify 1.7.2+ × Qiskit 同一プロセス:** macOS arm64 / Python 3.10・3.12 で、Qudas を介さずとも `import amplify` と `import qiskit` の併用で segfault を確認。原因は Amplify ネイティブ拡張側（Qudas ロジックではない）。ゲートとアニーリングを同一プロセスで使う場合は `amplify<1.7`（例: 1.6.3）を使用するか、プロセスを分離すること
- Amplify 単体（qiskit 非ロード）の 1.7.3 は同環境で動作確認済み。qiskit なしで 1.7.x が必要な場合は個別に上書きインストール可能（自己責任）

---

## [0.2.6] - 2026-09-18
### Added
- `QuData` facade 向け契約テスト（`tests/qudata/test_qudata_facade.py`）
- Sphinx whatsnew（0.2.3 / 0.2.4 / 0.2.5 / 0.2.6）と `docs/v0.2.6` スナップショット

### Changed
- **QuData 責務の明確化:** 変換専用 Public 入口として維持。実装の正は `QdAnnealingIR` / `QdAnnealingOutput`。実行は Executor 別経路
- `QuData.input(mode="gate")` を `NotImplementedError` に変更（回路は `qudas.gate` を使用）
- Pipeline の公式サポート API を現行実装に合わせて文書化（未サポートを明示）
- packaging: `find_packages` 化、`__version__` は開発ツリーで `VERSION` 優先
- README / Sphinx / DEVELOPER.md を上記方針に合わせて更新

### Deprecated
- `QuDataInput` / `QuDataOutput`（`DeprecationWarning`。移行先は `QuData` または annealing 側クラス。削除は v0.3 目標）

### Fixed
- `qudas.core` の新名（`QdInputBase` 等）が `__all__` と一致しない問題を修正
- Executor の naive fallback 時に警告を出すよう変更（黙った成功を回避）
- CI の存在しない `requirements.txt` 参照を削除

---

## [0.2.5] - 2026-08-27
### Fixed
- 量子ゲート Executor（`QdGateExecutor`）の qiskit 実行時、測定ゲートありの回路で `measure_all()` による二重測定が起きる問題を修正。

---

## [0.2.4] - 2026-08-27
### Fixed
- Amplify SDK のバージョン差による実行バグを修正（`from_amplify` が v0 / v1 両対応）。

---

## [0.2.3] - 2026-08-27
### Fixed
- 量子ゲートの qiskit による実行のバグ修正。

---

## [0.2.2] - 2026-05-15
### Changed
- Sphinx ドキュメントの構成整理、概念図の更新、`README.md` の整備（全体像・インストール例・パイプライン節など）。ライブラリの公開 API に関する機能追加はありません。

### Fixed
- 既存動作を変えない範囲の軽微な修正（後方互換を維持）。

---

## [0.2.1] - 2026-03-13
### Added
- パイプラインを拡張: `artifacts`、`base`、`blocks`（`base_block` / `classical_block` / `quantum_block`）、`converter` を追加し、パイプライン基盤を整備。
- アニーリング・ゲート両方の出力（`QdAnnealingOutput` / ゲート出力）に統計情報を追加。`qudas.core.statistics` を新設。
- VQE 用サンプルコードを追加（`examples/vqe/run_vqe.py`、`examples/vqe/vqe_steps.py`）。

### Changed
- パイプライン構造を更新（`pipeline.py` の拡張、ステップ関連の整理）。
- `README.md` およびドキュメントを修正。
- import 周りを整理（`qudas/__init__.py`、`qudas/annealing/ir.py`、`qudata_input.py`、`qudata_output.py`、`pyproject.toml` の依存定義など）。

### Fixed
- バージョン表記の修正（`pyproject.toml`）。
- `.gitignore` に必要な無視パターンを追加。

---

## [0.2.0] - 2025-07-18
### Added
- 量子ゲート方式に対応する `qudas.gate` パッケージを追加し、`QdGateExecutor` などの主要 API を実装。
- `README.md` を「利用者向け」「開発者向け」に分割し、クイックスタート & API 遷移ガイドを追加。
- `run_split()` によるブロック並列実行機能を Gate Executor に実装。

### Changed
- アニーリング API を刷新: `AnnealingExecutor.execute()` → `QdAnnealingExecutor.run()`、戻り値を dict から `QdAnnealingOutput` へ変更。
- `VERSION` を `0.1.5` → `0.2.0` に更新。

### Deprecated / Removed
- 旧 `AnnealingExecutor` クラスは非推奨。v0.3 で削除予定。

### Fixed
- 小規模なバグ修正および型ヒントの改善。

---

## [0.1.0] - 2024-10-16
### Added
- パッケージの基本的な構成を作成（`qudas`ディレクトリにメインコードを配置）。
- `examples`ディレクトリにサンプルコードを追加。
- ドキュメントを`docs`ディレクトリに配置。
- ユニットテストを`test`ディレクトリに追加。
- パッケージメタデータの定義を`pyproject.toml`に追加。
- ライセンス情報を`LICENSE`ファイルに記載。
- パッケージの概要を`README.md`に記載。

### Fixed
- 初期セットアップ時のディレクトリ構造とファイル配置に関する修正。

### Changed
- 初期リリース。
