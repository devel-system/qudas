# 01. Before / After コード比較（評価A）

測定定義: **空白・コメント除外 LOC、Import 行を含む**（`scripts/measure_loc.py`）。

比較バージョン（実在）:

| ラベル | 実体 |
|--------|------|
| 初期Qudas | Tag `v0.2.6`（QuData / Annealing stack / 利用者自作 Pipeline） |
| v0.3.0 | Commit `ca88c03` |
| v0.3.6 | Commit `72c2ac8` |
| v0.3.28 | Commit `dc90b67` |

---

## Example A: MaxCut（ネットワーク分割）

### 1. 実現したい業務処理

4ノード重み付きグラフを2グループに分割し、カット値を最大化する。古典厳密解は **5.0**（独立全探索で確認）。

共通データ: `code/shared/problem_data.py`

### 2. 初期Qudas（v0.2.6 様式）

利用者が QUBO を手計算し、`QdAnnealing*` で実行し、カット値を手で復元する。  
完全コード: `code/legacy/v0.2.6_style_maxcut_annealing.py`（LOC **36**, PASS）

```python
qubo = maxcut_qubo_dict()  # 利用者手書き変換
block = QdAnnealingBlock(qubo, label="maxcut")
output = QdAnnealingExecutor(provider="dimod").run(QdAnnealingInput([block]))
assignment = {int(k): int(v) for k, v in output.results["maxcut"]["solution"].items()}
cut = sum(w for u, v, w in MAXCUT_EDGES if assignment[u] != assignment[v])
```

当時に無いもの: `MaxCutProblem`、ApplicationAdapter、共通 `problem_objective`、Pipeline Model 交換。

### 3. v0.3.0

`MaxCutProblem` + `solve`/`compare` + `AlgorithmPackage`。  
完全コード: `code/legacy/v0.3.0_style_maxcut.py`（LOC **51**, PASS）  
出典スナップショット: `code/legacy/v0.3.0/maxcut_compare.py`

```python
problem = MaxCutProblem.from_edge_list(MAXCUT_EDGES)
table = compare(problem, algorithms=["classical.exact", "annealing.dimod_exact", "qaoa.qiskit"], ...)
pkg = AlgorithmPackage.from_spec(get_algorithm("annealing.dimod_exact")); pkg.save(...)
```

Application 業務スキーマ（`nodes`/`edges`/`u`/`v`）と Typed Contract は未整備。

### 4. v0.3.28

完全コード: `code/qudas-v0328/a_maxcut.py`（LOC **44**, PASS）

```python
adapter = MaxCutNetworkPartitionAdapter()
classical = adapter.execute(MAXCUT_APP_INPUT, ClassicalExact())
dimod_out = adapter.execute(MAXCUT_APP_INPUT, DimodExact())
qaoa_out = adapter.execute(MAXCUT_APP_INPUT, QAOA(...))  # 近似Algorithm（別物）
```

実行結果（抜粋）: classical/dimod cut=**5.0**、qaoa cut=**3.5**（近似である旨を明示）。

### 5. Direct SDK

- dimod Exact: `code/direct-sdk/b1_maxcut_dimod.py`（LOC **44**, PASS）→ cut=5.0
- Qiskit QAOA: `code/direct-sdk/b1_maxcut_qiskit_qaoa.py`（LOC **60**, PASS）→ cut=5.0（別Algorithm）

### 6–12. LOC / I/O / 結論

| 実装 | User LOC | Persistence | Result正規化 | 入力検証 |
|------|----------|-------------|--------------|----------|
| v0.2.6 style | 36 | なし | raw dict | 手書き |
| v0.3.0 | 51 | AlgorithmPackage | QdExperimentResult | Problem層 |
| v0.3.28 App | 44 | Pipeline別例 | App Output + Result | Application Contract |
| Direct dimod min | 44 | なし | SDK固有 | 手書き |
| Direct manual app相当 | 64 | 自前JSON（安全機構なし） | 手書き | 手書き |

**不要になった処理（v0.3.28）**: QUBO手組み立て、割当→カット再計算の定型、結果キー掘り。  
**増えた処理**: Application schema（`u`/`v`）の理解、Adapter/Algorithm API の学習。  
**結論**: 最小 Exact では Direct とほぼ同等。業務I/O・Algorithm切替・検証を含めると Qudas が短い。

---

## Example B: Hybrid Pipeline（保存・復元）

### 初期Qudas

`examples/fmqa/main.py`（v0.2.6）は利用者自作 Step + Amplify TOKEN。  
本評価では **NOT_EXECUTED**（認証禁止）。ソース: `code/legacy/v0.2.6/fmqa_main.py`。

### v0.3.28

完全コード: `code/qudas-v0328/b_pipeline.py`（LOC **55**, PASS）

- `adapter.build_pipeline_model(DimodExact())` → `save`/`load` → `run`
- `validate()==[]`、`verify_reproducibility` → **exact / compatible=True**
- cut_value 再実行とも **5.0**

### Direct 同等フロー

`code/direct-sdk/b2_pipeline_manual.py`（LOC **64**, PASS）  
validate→QUBO→dimod→decode を手書き。JSON保存は結果のダンプのみ（Registry/秘密拒否/再現APIなし）。

**結論**: Pipeline の技術資産化（モデル交換・再現検証）は v0.3.28 で明確に追加された価値。初期Qudasの自作 Step 列とは質が異なる。

---

## Example C: SDK切替（QAOA）

### Qudas

`code/sdk-switch/c_qudas_qaoa_switch.py`（LOC **39**, PASS）

```python
QAOA(..., backend="qiskit", ...)
QAOA(..., backend="pennylane", ...)  # 差分はこの引数
```

実測: qiskit objective=**5.0**、pennylane objective=**2.5**（同一 seed/shots/opt_steps でも不一致）。  
`algorithm` メタデータは両者とも `qaoa.qiskit`（命名の粗さ）。

### Direct

- `c_direct_qaoa_qiskit.py` LOC 45 / cut 5.0
- `c_direct_qaoa_pennylane.py` LOC 54 / cut 2.5
- unified diff: `results/sdk-switch-direct-unified.diff`（変更行≈55）

**結論**: コード移植負担は Qudas が圧倒的に小さい。一方で **意味的に同じ出力を保証するには追加の期待値モード/パラメータ契約が必要**（現状の shots+COBYLA 短ステップでは不十分）。

---

## Example D: Algorithm 再利用

完全コード: `code/qudas-v0328/d_algorithm_reuse.py`（PASS）

| Algorithm | Applications | ソース根拠 |
|-----------|--------------|------------|
| `QuantumKernel` | Classification / Clustering | 同一 `qudas/algorithms/quantum_kernel.py` を import |
| `IterativeAmplitudeEstimation` | ProbabilityEstimation | `amplitude_estimation.py` |
| `FMQA` | FeatureSelection / BinaryDesignOptimization | `fmqa.py` / `fmqa_app.py` |
| `AmplitudeAmplification` | BooleanFeasibilitySearch | `amplitude_amplification.py` |

実行: classification pred=[0,1]、IQAE p≈0.22（解析解0.22と一致）、Boolean found=True。  
FMQA は `selected_features=['feat_0']`（ヒューリスティック、古典最良と一致しない場合あり — 出力に明示）。

初期Qudasにこれらの Application Library は無い（再利用は利用者責任）。

---

## 機能カバレッジ（バージョン横断）

詳細: `results/compatibility-matrix.csv`
