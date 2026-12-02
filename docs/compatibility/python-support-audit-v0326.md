# Python / Optional Dependency Support Audit（v0.3.26）

## Declared support

- `requires-python = ">=3.8"`（破壊的変更なし・今回は下限を維持）
- Classifiers に個別 Python バージョンは未記載（CONDITIONAL）

## Full-suite verification（2026-12-02）

| Python | Env | Result | Notes |
|--------|-----|--------|-------|
| 3.10.13 | `.qudas-v03-venv` | **749 passed / 3 skipped** | 主検証環境 |
| 3.11.18 | `.venv-py311` | **749 passed / 3 skipped** | 依存解決成功 |
| 3.12.11 | `.venv-py312` | **749 passed / 3 skipped** | 依存解決成功 |
| 3.8.12 | `.venv` | Core 一部 **24 passed**（io/result/metrics/e2e_suite） | フル suite は旧依存組合せ・未実施扱い |
| 3.9.2 | system | 構文互換のみ確認可能なバイナリあり | フル依存未検証 |

### Skip 理由（3.10 / 3.11 共通）

1. `tests/qudata/legacy/test_output.py`: `AMPLIFY_TOKEN` 未設定
2. `tests/test_v0324_comparator_optimization.py` ×2: n=0 layout edge（classical API でカバー）

## Representative dependency versions

### Python 3.10 (`.qudas-v03-venv`)

- numpy 2.2.6, scipy 1.15.3, qiskit 2.6.2, qiskit-aer 0.17.2
- pennylane 0.42.3, dimod 0.12.x, amplify 1.6.3, scikit-learn 1.x

### Python 3.11 (`.venv-py311`)

- numpy 2.4.6, scipy 1.17.1, qiskit 2.6.2, pennylane 0.45.1
- dimod 0.12.23, amplify 1.6.3, sklearn 1.9.1

### Python 3.12 (`.venv-py312`)

- numpy 2.5.5, scipy 1.18.1, qiskit 2.6.2, pennylane 0.45.1
- dimod 0.12.23, amplify 1.6.3, sklearn 1.9.1

## Optional extras notes

- `pennylane` extra は Qiskit を要求しない（維持）
- `amplify>=1.0,<1.7`（qiskit 同一プロセス segfault 回避）維持
- `all` extra は全 Python×全 SDK で無条件成立しない（コメント明記済み）
- Python 3.8 / 3.9 を「保証済み」とは記載しない（構文互換 + 部分実行のみ）

## Recommendation（破壊的変更なし）

- 当面 `requires-python >=3.8` を維持
- README / docs で **推奨: 3.10–3.12（フル検証済）**、3.8/3.9 は **best-effort / 未フル検証** と明示
- v0.4 候補: 下限を `>=3.10` へ引き上げ（移行ガイド必須）
