# 02. Direct SDK 比較（評価B）

環境: `results/environment.json`（Python 3.12.11 / qiskit 2.6.2 / pennylane 0.45.1 / dimod 0.12.23 / sklearn 1.9.1）

比較は **①最小 Algorithm 実行** と **②同等アプリケーション機能** を分離する。

---

## ユースケース一覧

| # | 問題 | Direct | Qudas | 実行 |
|---|------|--------|-------|------|
| 1 | MaxCut Exact | dimod | App/Problem + DimodExact | PASS |
| 2 | MaxCut QAOA | Qiskit / PennyLane | QAOA backend= | PASS |
| 3 | Probability | 古典解析 | IQAE ProbabilityEstimation | PASS |
| 4 | Quantum Kernel Cls | sklearn + PL kernel | QuantumKernelClassification | PASS |
| 5 | Boolean Feasibility | 古典全探索 | AmplitudeAmplification App | PASS |
| + | Feature Selection | （古典 brute は App 内比較） | FMQA FeatureSelection | PASS |

Amplify クラウドは認証禁止のため **Not Tested**。

---

## 1. MaxCut・ネットワーク分割

### 比較① 最小

| | Direct dimod | Qudas Problem+DimodExact |
|--|--------------|--------------------------|
| User LOC | 44 | （solve 数行で足りるが App例は44） |
| 中央値時間 | **0.14 ms** | Problem経路 0.38–0.45 ms |
| 出力 | SampleSet energy | QdExperimentResult |

**判定**: 最小実行は Direct が速い・同等に短い。

### 比較② 同等App機能

| | Direct manual | Qudas Application |
|--|---------------|-------------------|
| コード | `b2_pipeline_manual.py` LOC 64 | `a_maxcut.py` LOC 44 |
| 検証 | 手書き assert | ApplicationValidationError |
| 出力 | cut/groups 手組み立て | 共通 App Output |
| 保存 | 任意 JSON | QdPipelineModel + 再現API |

削減率: **(64−44)/64 = 31.2%**

---

## 2. VQE / QAOA

本評価の主測は QAOA（同一 MaxCut）。

| | Direct Qiskit | Direct PennyLane | Qudas |
|--|---------------|------------------|-------|
| LOC | 45–60 | 54 | 39（両backend） |
| SDK切替差分 | 別ファイル全面 | 別ファイル全面 | `backend=` 1引数 |
| 実測 cut（本設定） | 5.0 | 2.5 | 5.0 / 2.5 |

Qudas の利点は **実行一行の短さというより API 面の統一**。数値一致は別問題。

---

## 3. Probability / Risk

| | Direct | Qudas |
|--|--------|-------|
| 実装 | `b4_probability_classical.py` LOC 13 | IQAE via ProbabilityEstimation |
| 結果 | analytic p=0.22 | estimated_probability≈0.22000000000000003 |
| 追加価値 | なし（解析） | 信頼区間・backend切替・Pipeline交換（本評価では exact mode） |

単純な既知分布の期待値だけなら Direct/古典が最短。Qudas は推定アルゴリズムと保証の枠組みが価値。

---

## 4. QuantumKernel Classification / Clustering

| | Direct | Qudas |
|--|--------|-------|
| 実装 | sklearn RBF + 手書き PennyLane kernel SVM | 同一 `QuantumKernel` を Classification/Clustering に注入 |
| LOC | 47 | reuse スクリプト内で両App実行 |
| 精度（本データ） | 両方 acc=1.0 | classification labels [0,1] |

単一分類タスクなら Direct で十分。**同一 kernel 実装の Clustering 再利用と Pipeline 交換**が Qudas 側の差。

---

## 5. Boolean Constraint Search

| | Direct 古典 | Qudas Grover/AA |
|--|-------------|-----------------|
| 解の個数 | 6/8 | found=True（探索Algorithm） |
| 位置づけ | 正解集合の列挙 | 量子探索デモ（advantage 非主張） |

数学的に同じ「充足解を求める」でも Algorithm が異なるため、LOC だけで優劣しない。

---

## 時間・資源（MaxCut Exact）

`results/benchmark-results.csv` / `results/figures/timing_maxcut_exact.png`

| case | median |
|------|--------|
| direct_dimod_maxcut | 0.12–0.14 ms |
| qudas_dimod_problem | ~0.45 ms |
| qudas_app_dimod | ~0.53 ms |
| convert / algorithm / normalize | 0.037 / 0.32 / 0.06 ms |
| pipeline roundtrip | ~3.5 ms |
| qudas_qaoa_qiskit | ~8.4 ms |
| qudas_qaoa_pennylane | ~16.6 ms |

Qudas オーバーヘッドは変換・検証・正規化に分散。絶対値は小規模問題ではノイズ近傍だが、**最小経路では常に Direct が有利**。

---

## Qudas を使わなくてよいケース

1. 単一 SDK・単一スクリプト・結果スキーマ不要
2. 既知の古典解析で十分な確率計算
3. dimod Exact を数行で回すだけ
4. Amplify/QPU 生APIを直接叩きたい運用（本評価対象外）

## Qudas が効くケース

1. 同一 App Input で Classical/Annealing/Gate を比較
2. Qiskit↔PennyLane を製品コードで切り替える
3. Pipeline を JSON で他環境へ渡す
4. 入力検証・秘密混入拒否・再現性検査を標準化したい
