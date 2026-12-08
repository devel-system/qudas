
# Qudas

Qudas は、量子・アニーリング・古典をまたぐ **ハイブリッドアプリケーションを統一的に開発・検証・移植・再利用する** ための Python ライブラリです。既存の SDK（Qiskit、PennyLane、dimod、Amplify など）を置き換えません。ハブとして各 SDK をつなぎます。

目的は「短いコードで量子計算を一回実行すること」ではありません。代わりに Application / Algorithm / Framework の 3 階層 I/O と Pipeline で、入力検証・Algorithm 切替・共通 Result・必要なら仕様の保存までを扱います。QUBO や回路を一回だけ試すなら、各 SDK を直接使う方が向く場合があります。

### ドキュメントの参照先

| 用途 | いちばん詳しい説明 |
|------|--------------------|
| 利用者向けの使い方・導入 | **Sphinx**（[`sphinx_docs/source/`](sphinx_docs/source/)、ビルド後は [`docs/latest/`](docs/latest/)） |
| API の短い例 | docstring `Examples` |
| 実行サンプルの優先順位 | [`examples/README.md`](examples/README.md)（本線は Application） |
| 版付き詳細・相互運用 | [`docs/guides/`](docs/guides/)、[`docs/architecture/`](docs/architecture/) |
| 価値評価の数値・実験 | [`docs/evaluation/`](docs/evaluation/) |

本 README は GitHub 向けの要約です。使い方の詳細は Sphinx の「はじめに」を優先してください。

### いつ使うか（要約）

| 場面 | おすすめ |
|------|----------|
| QUBO / Exact を 1 回だけ | Direct SDK の方が自然 |
| 同一業務入力で複数 Algorithm 比較 | Qudas を推奨 |
| Qiskit ↔ PennyLane を `backend=` で切替 | Qudas を推奨（書き方）。有限ショットの数値一致は別問題 |
| Pipeline を保存・再現したい | Qudas を推奨 |
| 単一 SDK の短い実験ノート | Direct SDK の方が自然 |

### 最初に試す例（Application）

```python
from qudas.application import MaxCutNetworkPartitionAdapter
from qudas.algorithms import ClassicalExact, DimodExact

app_input = {
    "nodes": ["a", "b", "c"],
    "edges": [
        {"u": "a", "v": "b"},
        {"u": "b", "v": "c"},
        {"u": "c", "v": "a"},
    ],
}
adapter = MaxCutNetworkPartitionAdapter()
print(adapter.execute(app_input, ClassicalExact())["cut_value"])
print(adapter.execute(app_input, DimodExact())["cut_value"])  # needs qudas[annealing]
```

同じ流れの実行スクリプト: [`examples/maxcut_application.py`](examples/maxcut_application.py)（優先順位は [`examples/README.md`](examples/README.md)）

### 評価で確認できたこと（注意つき）

v0.3.x 価値評価の実測例: 同等 App の利用者コード行数 約 31% 削減、2 Gate SDK 対応コード行数 約 61% 削減、SDK 切替の変更量約 1 行、異常系検出 6/6。**行数の削減は、実際の作業時間の削減と同義ではありません。** 企業 ROI は未実測です。

### v0.4 で優先すること（方針）

新機能の大量追加より、(1) SDK 横断の意味・統計・実行再現 Contract、(2) もっと短い入り口の API、に加え Pipeline 記法の簡素化や algorithm_id / backend の責務整理を検討します。詳細は Sphinx `guides/roadmap_v04`。

### 実装状況と既知の制限（要約）

本ツリーは **v0.3.28（ローカル開発チェックポイント）** です。PyPI 現行最新は `0.2.6`（v0.3 系は審査完了まで未公開）です。
Python は `requires-python >=3.8` を維持しつつ、**フル検証済み（Optional SDK 含む）は 3.10 / 3.11 / 3.12**。3.8 / 3.9 は Core Verified。Optional SDK の版は **宣言レンジ（`pyproject.toml`）／既知の衝突／検証済み代表環境** に分けて管理します（`docs/compatibility/optional-sdk-versions.md`）。詳細は同ディレクトリの `python-support-audit-v0328.md` と Sphinx / `docs/architecture/interoperability.md` も参照してください。

下位レイヤの構成要素（必要になったら）: `QdPipeline` / `QdPipelineModel`、`QuData` / `QdAnnealingIR`、Gate・Annealing Executor、Conversion Graph、Problem / Algorithm Library、Advanced Pipeline Runtime（分散 Scheduler は非目標）。

---

## 1️⃣ ライブラリ利用者向けドキュメント

### 1-1. インストール
```bash
pip install qudas  # コアのみ（numpy + matplotlib）
pip install "qudas[annealing]"  # zsh 等では角括弧をクォート推奨
pip install "qudas[gate]"
pip install "qudas[all]"
# or
pip install git+https://github.com/devel-system/qudas.git@v0.3.0  # タグ公開後
```

**オプション**（zsh などでは角括弧をクォートしてください。上記コードブロック参照）
- `pip install qudas` … コアのみ（numpy + matplotlib）。`import qudas` はサブモジュールを eager load します（SDK は遅延 import）
- `pip install qudas[gate]` … 量子ゲート実行（Qiskit）+ IQAE 用 scipy
- `pip install qudas[pennylane]` … PennyLane 相互運用 + IQAE 用 scipy（Qiskit 非依存）
- `pip install qudas[annealing]` … データ変換 + アニーリング実行（dimod, Amplify, PyQUBO, PuLP, pandas, networkx, sympy, scipy）
- `pip install qudas[transform]` … 変換層のみ（pandas / networkx / sympy / scipy。Amplify なし）
- `pip install qudas[ml]` / `qudas[benchmark]` … scikit-learn（QuantumKernel 分類等）
- `pip install qudas[all]` … gate + pennylane + annealing + ml（`amplify<1.7` 制約あり。全 Python×SDK 組合せが無条件成立するとは限らない）

**Optional SDK の版（表記方針）**

- **宣言レンジ（正）:** `pyproject.toml` の extras（要約は [`docs/compatibility/optional-sdk-versions.md`](docs/compatibility/optional-sdk-versions.md)）
- **検証済み代表版:** [`docs/compatibility/python-support-audit-v0328.md`](docs/compatibility/python-support-audit-v0328.md) の Representative dependency versions
- 全 SDK のパッチ版マトリクスは README 前面に常設しません（ずれやすいため）

**既知の制限（Amplify × Qiskit）**

- `annealing` / `all` は `amplify>=1.0,<1.7` を要求します
- Amplify **1.7.2 以降**は、同一プロセスで Qiskit と併用するとネイティブ segfault することがあります（Qudas 非経由でも再現。macOS arm64 / Python 3.10・3.12 で確認）
- ゲートとアニーリングを同じプロセスで使う場合は、上記制約どおり `amplify<1.7` を使うか、プロセスを分けてください
- Amplify 単体（Qiskit 非ロード）の 1.7.x 自体は動作しますが、公式 extra では安全側に `<1.7` を採用しています

**変換だけ使う場合の依存（0.3.x）**

形式変換（`QuData` / `QdAnnealingIR`）に必要な SDK は現状 `annealing` extra にまとまっています。コア（numpy / matplotlib）に加え、変換で使うパッケージの目安は次のとおりです。

| 用途 | パッケージ |
|------|------------|
| 行列・表・グラフ・数式・古典最適化まわり | `dimod`, `PuLP`, `pyqubo`, `pandas`, `networkx`, `sympy`, `scipy` |
| Amplify の Poly 入出力（`from_amplify` / `to_amplify`）およびクラウド実行 | `amplify`（`qudas[annealing]` に含まれる） |

Amplify 形式やアニーリング実行が不要なら、上記の変換用パッケージだけを個別に入れても構いません。インストール一式が欲しければ従来どおり `qudas[annealing]` を使ってください。変換用 extra の分離は将来の非破壊追加として検討中です。

### 1-2. ライブラリの全体像（構成図）

3 階層 I/O と下位レイヤの概念図です（詳細な読み方は Sphinx トップページ）。

![Application / Algorithm / Framework の 3 階層 I/O](sphinx_docs/source/img/three_layer_io.png)

**QdPipeline（下位）** … ランタイムコンテキスト、古典ステップ列、Executor への委譲、最適化ループのフィードバックなどの関係。

![QdPipeline の概念](sphinx_docs/source/img/fmqa_pipeline.png)

**変換と実行（下位）** … `QuData` / `QdAnnealingIR` が QUBO 系の相互変換。変換のみに Executor は不要です。

![QuData を中心としたゲート・アニーリングとデータの流れ](sphinx_docs/source/img/data_abstract.png)

### 1-3. クイックスタート（追加例）

先頭の Application 例が最短です。以下は Problem / 比較 / Pipeline の追加パターン（副線）です。詳細は Sphinx の `problem/index`・ガイドと [examples/](examples/) を参照してください。

#### 1-3-0. Problem → Algorithm → 比較・Pipeline・可視化
```python
from qudas import QdPipeline, metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import solve, compare_experiments
from qudas.problem import MaxCutProblem

problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

# 1. Algorithm クラスによる単独実行（従来の文字列 ID "classical.exact" 等も継続利用可能）
solver = QAOA(p=1, shots=256, opt_steps=5, seed=42)
result = solve(problem, solver)
print(result.status, result.problem_objective)
print(result.evaluate_metrics([metrics.problem_objective, metrics.feasibility]))

# 2. 複数アルゴリズムの型付き比較と Metrics・可視化
comparison = compare_experiments(
    problem,
    algorithms=[ClassicalExact(), DimodExact(), solver],
)
print(comparison.best("problem_objective").algorithm)
print(
    [
        (row["algorithm"], row["problem_objective"])
        for row in comparison.summary_table([metrics.problem_objective])
    ]
)
# PNG を残す（対話表示が不要なら show=False）。図の見本は Sphinx result/ を参照
comparison.visualize(
    metrics=[metrics.problem_objective, metrics.total_time],
    show=False,
    save_path="result_compare_objective.png",
)

# 3. 同一 Algorithm を Pipeline Step として組み込み + Pipeline Model 保存
pipeline = QdPipeline([("solver", solver)])
pipe_result = pipeline.optimize(problem)["solver"]
print(pipe_result.problem_objective)
```

実行サンプル（本線）: [`examples/maxcut_application.py`](examples/maxcut_application.py)（Application・第一） / [`examples/maxcut_unified.py`](examples/maxcut_unified.py)（比較・Pipeline） / SDK 移植・Model 交換は [`examples/showcase/`](examples/showcase/)  
地図・優先順位: [`examples/README.md`](examples/README.md)  
使い方の説明は Sphinx ガイドを優先。短縮実行ガイド: [`docs/guides/v0.3.27-user-guides.md`](docs/guides/v0.3.27-user-guides.md)

#### 1-3-1. QuData の生成
```python
from qudas import QuData

# QUBO (dict) から生成
qubo = {('q0', 'q1'): 1.0, ('q2', 'q2'): -1.0}
qudata = QuData.input(qubo)
print(qudata.prob)               # => {('q0', 'q1'): 1.0, ('q2', 'q2'): -1.0}
```

#### 1-3-2. 四則演算
```python
q1 = QuData.input({('q0', 'q1'): 1.0})
q2 = QuData.input({('q0', 'q0'): 2.0})
print((q1 + q2).prob)            # => {('q0','q1'):1.0, ('q0','q0'):2.0}
print((q1 ** 2).prob)            # => {('q0','q1'):1.0, ('q0','q2','q1'):-2.0}
```

#### 1-3-3. データ形式変換
| from | to | サンプルコード |
|------|----|----------------|
| PyQUBO | Amplify | `QuData.input().from_pyqubo(expr).to_amplify()` |
| NumPy 配列 | dimod-BQM | `QuData.input().from_array(arr).to_dimod_bqm()` |
| CSV | PuLP | `QuData.input().from_csv('qudata.csv').to_pulp()` |

### データ形式の変換（入力・変換専用）

デバイスへの様々な入力形式を `QuData.input()`（実体は `QdAnnealingIR`）経由で変換できます。**実行（Executor）は不要**です。

#### pyqubo から Amplify への変換
```python
from pyqubo import Binary
from qudas import QuData

# Pyqubo で問題を定義
q0, q1 = Binary("q0"), Binary("q1")
prob = (q0 + q1) ** 2

# QuData に Pyqubo の問題を渡す
qudata = QuData.input().from_pyqubo(prob)
print(qudata.qubo)  # 出力: {('q0', 'q0'): 1.0, ('q0', 'q1'): 2.0, ('q1', 'q1'): 1.0}

# Amplify 形式に変換
amplify_prob = qudata.to_amplify()
print(amplify_prob)
```

#### 配列から BQM への変換
```python
import numpy as np
from qudas import QuData

# Numpy 配列を定義
prob = np.array([
    [1, 1, 0],
    [0, 2, 0],
    [0, 0, -1],
])

# QuData に配列を渡す
qudata = QuData.input().from_array(prob)
print(qudata.qubo)  # 出力: {('q_0', 'q_0'): 1, ('q_0', 'q_1'): 1, ('q_1', 'q_1'): 2, ('q_2', 'q_2'): -1}

# BQM 形式に変換
bqm_prob = qudata.to_dimod_bqm()
print(bqm_prob)
```

#### CSV から PuLP への変換
```python
import pulp
from qudas import QuData

# CSVファイルのパス
csv_file_path = './data/qudata.csv'

# QuData に CSV を渡す
qudata = QuData.input().from_csv(csv_file_path)
print(qudata.qubo)  # 出力: {('q_0', 'q_0'): 1.0, ('q_0', 'q_2'): 2.0, ...}

# PuLP 形式に変換
pulp_prob = qudata.to_pulp()
print(pulp_prob)
```

### データ形式の変換（出力・変換専用）

ソルバ結果などを `QuData.output()`（実体は `QdAnnealingOutput`）へ取り込み、必要なら別形式へ出せます。  
出力側に `.qubo` / `to_amplify()` はありません（入力変換は `QuData.input()` を使います）。

#### PuLP 結果の取り込み
```python
import pulp
from qudas import QuData

prob = pulp.LpProblem("Test_Problem", pulp.LpMinimize)
x = pulp.LpVariable('x', lowBound=0, upBound=1, cat='Binary')
y = pulp.LpVariable('y', lowBound=0, upBound=1, cat='Binary')
prob += 2 * x - y
prob.solve()

out = QuData.output().from_pulp(prob)
print(out.results["block0"]["solution"])  # 変数値
print(out.results["block0"]["energy"])    # 目的関数値
print(out.results["block0"]["device"])    # 'pulp'
```

#### SciPy 結果から dimod SampleSet へ
```python
import numpy as np
from sympy import symbols, lambdify
from scipy.optimize import minimize, Bounds
from qudas import QuData

q0, q1, q2 = symbols('q0 q1 q2')
objective_function = 2 * q0 - q1 - q2
f = lambdify([q0, q1, q2], objective_function, 'numpy')
q = [0.5, 0.5, 0.5]
bounds = Bounds([0, 0, 0], [1, 1, 1])
res = minimize(lambda q: f(q[0], q[1], q[2]), q, method='SLSQP', bounds=bounds)

out = QuData.output().from_scipy(res)
print(out.results["block0"]["solution"])
dimod_samples = out.to_dimod()  # dimod.SampleSet
print(dimod_samples)
```

---

### 1-4. **NEW** 量子ゲート実行 (v0.2 系で追加)
量子ゲート方式の回路を `QdGateExecutor` で実行できます。`qudas[gate]` を入れると Qiskit 系依存が揃い、内部ではシミュレータを呼び出します。

以下ではテストコードと同様に、代表的な 4 パターンの実行／変換例を示します。

#### 1-4-1. 純粋な Qudas での実行
```python
from qudas.gate import (
    QdGateIR, QdGateBlock,
    QdGateInput, QdGateExecutor,
)

# H + CX でベル状態を生成する 2qubit 回路
gates = [
    QdGateIR(gate='h', targets=[0]),
    QdGateIR(gate='cx', targets=[1], controls=[0]),
]
block = QdGateBlock(label='bell', gates=gates, num_qubits=2)
qd_input = QdGateInput(blocks=[block])

# 実行
executor = QdGateExecutor(provider='default')
output = executor.run(qd_input)
print(output.results['bell'])  # => {'counts': {'00': 512, '11': 512}, 'device': 'qiskit'}
```

#### 1-4-2. Qudas の回路 → Qiskit へ変換して実行
```python
from qudas.gate import (
    QdGateIR, QdGateBlock,
    QdGateInput, QdGateExecutor,
)
from qiskit.primitives import Sampler

# H + CX でベル状態を生成する 2qubit 回路
gates = [
    QdGateIR(gate='h', targets=[0]),
    QdGateIR(gate='cx', targets=[1], controls=[0]),
]
block = QdGateBlock(label='bell', gates=gates, num_qubits=2)

ir = block.to_ir()               # QdGateBlock → QdAlgorithmIR
qc = ir.to_qiskit()              # → qiskit.QuantumCircuit
qc.measure_all()

sampler = Sampler()
result = sampler.run([qc], shots=256).result()
counts = result.quasi_dists[0]
print(counts)
```

#### 1-4-3. 外部フレームワーク (Qiskit) の回路 → Qudas で実行
```python
from qiskit import QuantumCircuit
qc = QuantumCircuit(1, 1)
qc.h(0)
qc.measure(0, 0)

# Qiskit → QdAlgorithmIR
from qudas.gate.ir import QdAlgorithmIR
ir = QdAlgorithmIR.from_qasm(qc)

# QdAlgorithmIR → QdGateBlock → Qudas 実行
block = QdGateBlock(label='block0', gates=ir.gates, num_qubits=1)
qd_input = QdGateInput(blocks=[block])
output = QdGateExecutor().run(qd_input)
print(output.results["block0"])
```

#### 1-4-4. 外部フレームワーク → さらに別フレームワークへ変換して実行
```python
from qiskit import QuantumCircuit, qasm2
from qiskit.primitives import Sampler

# オリジナル回路
qc_original = QuantumCircuit(1, 1)
qc_original.x(0)
qc_original.measure(0, 0)

# Qiskit → OpenQASM 文字列
qasm_str = qasm2.dumps(qc_original)

# OpenQASM → QdAlgorithmIR (qudas) → Qiskit 再生成
from qudas.gate.ir import QdAlgorithmIR
ir = QdAlgorithmIR.from_qasm(qasm_str)
qc_converted = ir.to_qiskit()

# 別 backend (再度 Qiskit シミュレータ) で実行
sampler = Sampler()
result = sampler.run([qc_converted], shots=128).result()
counts = result.quasi_dists[0]
print(counts)
```

* 複数ブロックを並列に実行したい場合は `QdGateExecutor.run_split()` を利用してください。

### 1-5. **NEW** アニーリング実行 API (v0.2 系で追加)
v0.1 にはアニーリング実行 API は存在しません。v0.2 で新規に追加されました。以下の使用例をご参照ください。

#### 使用例
```python
from qudas.annealing import QdAnnealingInput, QdAnnealingBlock, QdAnnealingExecutor

# QUBO と Block を用意
qubo = {('q0', 'q1'): 1.0, ('q1', 'q1'): -1.0}
block = QdAnnealingBlock(qubo, label='block0')

# 入力 & 実行
qd_input = QdAnnealingInput([block])
executor = QdAnnealingExecutor(provider='default')
output = executor.run(qd_input)

# 結果
solution = output.results["block0"]["solution"]
energy = output.results["block0"]["energy"]
device = output.results["block0"]["device"]
print(solution, energy, device)
```

### 1-6. パイプライン（`QdPipeline` / `Pipeline`）

古典・量子ステップを名前付きでつなぐパイプラインは `qudas.pipeline` の `QdPipeline`（互換別名 `Pipeline`）を利用します。

**サポートする主な操作:** `fit` / `optimize` / `predict` / `get_results` / `get_models` / `set_context`  
**未サポート:** 公開 `transform` / `fit_transform`、および `set_params(step__param=...)` 形式のネスト解決

3 階層本線の Pipeline / Model 交換は [`examples/showcase/enterprise_15_3layer_pipeline_exchange.py`](examples/showcase/enterprise_15_3layer_pipeline_exchange.py) と [`examples/README.md`](examples/README.md) を参照してください。  
Pipeline 時代の長めデモは [`examples/legacy/`](examples/legacy/)（`fmqa` / `vqe` / `qsvm-gate`）にあります。単体テストは [tests/test_pipeline.py](tests/test_pipeline.py)。実行結果への統計情報（`qudas.core.statistics`）は v0.2.1 で追加され、本版でも利用できます。

---

## ライセンス
このプロジェクトはApache-2.0ライセンスの下で提供されています。詳細は`LICENSE`ファイルを参照してください。

## 謝辞
本成果は、国立研究開発法人新エネルギー・産業技術総合開発機構 (ＮＥＤＯ) の助成事業として得られたものです。

---

## 開発者向けドキュメント

開発に関する詳細な手順やガイドラインは `DEVELOPER.md` を参照してください。

## テストコード

自動テストは `tests/` にあります。`qudata`・ゲート・アニーリング・パイプラインごとにモジュールを分けています。公開サンプルの地図は [`examples/README.md`](examples/README.md)、手動スモークは `examples/manual/` を参照してください。

実行方法は `DEVELOPER.md` の「テスト」節を参照してください。
