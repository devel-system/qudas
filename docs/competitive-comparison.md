# Positioning vs Related Tools

最終更新: 2026-11-25  
証拠区分: **実測** / **実装確認** / **公式ドキュメント確認**

Qudas は既存 SDK を置き換えず、Gate / Annealing / Classical を横断する変換・Pipeline・Problem/Algorithm 再利用を提供する独立 Python ライブラリです。本ページは利用者向けに、位置づけと既知の制限をまとめます。詳細な相互運用仕様は [`docs/architecture/interoperability.md`](architecture/interoperability.md) を参照してください。

---

## 1. 比較対象（情報源）

| ツール | 主な情報源 | 証拠 |
|--------|------------|------|
| Fixstars Amplify SDK | 公式ドキュメント（features / intermediate） | 公式ドキュメント確認 |
| D-Wave Ocean / dwave-hybrid | 公式ドキュメント（flow / conversion） | 公式ドキュメント確認 |
| Qiskit | Qiskit API / OpenQASM | 実装確認 |
| PennyLane | 公式ドキュメント（from_qasm3 等） | 公式ドキュメント確認 |
| scikit-learn Pipeline | 公式ドキュメント | 公式ドキュメント確認 |
| Prefect / Covalent | 公式ドキュメント | 公式ドキュメント確認 |
| ONNX | 公式 IR / Versioning | 公式ドキュメント確認 |

---

## 2. 観点別の位置づけ（要約）

| 観点 | 典型的な既存ツール | Qudas |
|------|-------------------|-------|
| Domain 横断 | 各 SDK は自領域に強い | Gate / Annealing / Classical の Hub |
| 形式変換 | SDK 内変換が中心 | QuData / Domain IR + Conversion Graph（意味クラス付き） |
| Pipeline | 実行オーケストレーションや pickle 寄りが多い | Runtime（`QdPipeline`）と永続仕様（`QdPipelineModel`）を分離 |
| 問題・アルゴリズム | 問題定式化や Sampler 合成が強い製品あり | Problem と Algorithm Package を分離し共通 Result で比較 |
| 分散実行 | Prefect 等が強い | 分散 Scheduler は非目標（論理 Parallel まで） |

---

## 3. Qudas が担う範囲 / 担わない範囲

### 担う範囲（実装済みまたは部分対応）

- Conversion Graph と Capability / ConversionReport
- `QdPipelineModel` の JSON 永続化・検証・再実行
- Problem Library（MaxCut / Knapsack / TSP）と複数 Algorithm 再利用
- OpenQASM2、OpenQASM3（部分）、意味保存検証

### 担わない / 意図的に制限する範囲

| 項目 | 状態 |
|------|------|
| Gate ↔ Annealing の任意相互変換 | unsupported（問題レベル翻訳のみ） |
| OpenQASM3 classical control / dynamic circuits | 未対応（Capability で明示） |
| QIR | Adapter Contract のみ（独自 LLVM ツールチェインは非目標） |
| 分散 Scheduler / Prefect 級オーケストレーション | 非目標 |
| ONNX 完全互換 protobuf | 非目標（Envelope / schema_version 概念のみ参考） |
| Amplify 級の問題クラス網羅 | 非目標（再利用設計を優先） |
| 論文アルゴリズムの完全自動移植 | 非目標 |

既存 SDK が優勢な制約定式化・量子コンパイル・大規模分散は、再利用または Adapter 接続を前提とします。

---

## 4. 根拠付きの長所・短所

### Qudas の強み（実装確認）

- Domain 横断 Hub として変換の意味クラス（lossless / approximate / problem_level / unsupported）を明示できる
- Runtime と永続 Model を分離し、任意コード実行なしでモデルを復元できる
- 同一 Problem を複数 Algorithm / Backend で比較し、共通 Result で再評価できる

### 既存ツールが優位な点（公式ドキュメント確認）

- **Amplify**: 制約・次数低減・変数変換が成熟
- **dwave-hybrid**: Branch / Parallel / Loop 合成が豊富
- **Prefect**: 大規模並列・分散ランタイム
- **ONNX**: Operator set / IR version のエコシステム
- **Qiskit / PennyLane**: 回路・微分・ハードウェア実行の深さ

---

## 5. Benchmark

ローカル計測の要約は [`docs/benchmarks/summary.md`](benchmarks/summary.md)、生データは [`docs/benchmarks/results.json`](benchmarks/results.json) です。再実行は `scripts/benchmark_compare.py` を使用します。

結果は `measured` / `implementation_check` / `docs_check` / `skipped` を区別して記録します。推測のみの優位性主張は行いません。
