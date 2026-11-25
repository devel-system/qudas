# Changelog

## ローカル RC について

公開準備中の配布メタデータは **`0.3.0rc1`**（PEP 440）です。  
正式 PyPI / Git Tag 公開時は **`0.3.0`** に上げてから公開してください。RC 成果物を本番版と混同しないでください。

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

（なし — 次世代機能は 0.3.0 に取り込み済み）

---

## [0.3.0] - 2026-11-25 (RC: 0.3.0rc1)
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

### Notes
- 既存 Stable API（`QdPipeline` / `QuData` / Gate・Annealing）は維持（Additive リリース）
- `QdPipeline.models`（学習格納）と `QdPipelineModel`（仕様）は別概念
- QAOA 実装は論文の完全再現ではない（Adapt 実証用）
- 分散 Scheduler / 独自 QASM・QIR コンパイラは非目標
- OpenQASM3 は部分対応、QIR は Adapter Contract のみ、Gate↔Annealing 任意変換は unsupported
- QPLAT 専用実装は本公開ツリーに含まない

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
