# 06. 再現手順

## 環境

- OS: macOS arm64（評価時 `macOS-26.5.1-arm64`）
- Python: 3.12.11（リポジトリの `.venv-py312`）
- Qudas: 0.3.28 @ `dc90b67`
- 主要SDK: qiskit 2.6.2, pennylane 0.45.1, dimod 0.12.23, scikit-learn 1.9.1
- Seed=42, Shots=256, QAOA p=1, opt_steps=5, Repeat=5
- 詳細: `results/environment.json`

## ブランチ

```bash
git checkout analysis/v03-value-and-architecture-evaluation
# 起点は dc90b67。ライブラリ本体は変更しない。
```

## 実行

```bash
export MPLCONFIGDIR=/tmp/mpl-qudas
export LOKY_MAX_CPU_COUNT=4
PY=.venv-py312/bin/python

# 個別サンプル（リポジトリルートで）
$PY docs/evaluation/v03-value-audit/code/qudas-v0328/a_maxcut.py
$PY docs/evaluation/v03-value-audit/code/qudas-v0328/b_pipeline.py
$PY docs/evaluation/v03-value-audit/code/sdk-switch/c_qudas_qaoa_switch.py
# ... 他は results/evidence-index.csv 参照

# 計測
$PY docs/evaluation/v03-value-audit/scripts/measure_loc.py
$PY docs/evaluation/v03-value-audit/scripts/run_benchmarks.py
```

注: Qiskit Aer を含む一部実行は、制限付き sandbox で OpenMP SHM エラー（Abort trap）になる場合がある。その場合は通常のローカルシェルで再実行すること。

## 実行できない例

| 例 | 理由 |
|----|------|
| v0.2.6 FMQA main | AMPLIFY_TOKEN / 有料クラウド禁止 → NOT_EXECUTED |
| Amplify Direct | 同上 |
| 実QPU | 禁止 |

## 過去バージョンについて

v0.2.6 / v0.3.0 / v0.3.6 のソースは `git show` でスナップショット保存済み。  
過去版パッケージを現在のSDK群でフルインストールして動作検証してはいない。  
「様式コード」は現行ツリー上で同等APIを実行可能なものに限り PASS としている。
