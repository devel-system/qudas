# Python / Optional Dependency Support Audit（v0.3.28）

最終更新: 2026-12-02  
対象 HEAD: `feature/v0.3.28-release-readiness`（ローカル未公開）

## Declared support

- `requires-python = ">=3.8"`（**破壊的下限変更なし**・ユーザー承認待ち事項として維持）
- Classifiers: Programming Language :: Python :: 3.8–3.12 を記載

## Verification matrix（v0.3.28 最終コード）

| Python | 区分 | Result | 検証内容 |
|--------|------|--------|----------|
| 3.10.13 | Optional SDK Verified | **872 passed / 3 skipped** | フル suite（qiskit/pennylane/dimod/neal/sklearn/amplify） |
| 3.11.18 | Optional SDK Verified | **872 passed / 3 skipped** | 同上（最終 HEAD） |
| 3.12.11 | Optional SDK Verified | **872 passed / 3 skipped** | 同上（最終 HEAD） |
| 3.8.12 | Core Verified | Core API + catalog + exact solve + pipeline JSON + F-01/F-02/F-03 回帰 20 passed / 1 skipped | Wheel クリーン導入・`pip check` OK。フル suite / Gate SDK は未実施 |
| 3.9.18 | Core Verified + Partial Optional | 上記 Core + sdist 導入 + `dimod` Exact 実行 OK | フル suite / Gate SDK は未実施 |

### Support labels（区別）

1. **Core Verified**: numpy/matplotlib + 公開 Core API / Catalog / Problem / Pipeline / Result
2. **Optional SDK Verified**: Gate / Annealing / ML extras を含むフル回帰
3. **Installable but Not Fully Tested**: パッケージ導入は可能だがフル suite 未実施
4. **Unsupported**: なし（宣言範囲内）
5. **Not Tested**: 3.8/3.9 の Qiskit / PennyLane / Amplify フル経路

### Skip（3.10–3.12 共通）

1. `AMPLIFY_TOKEN` 未設定（クラウド認証。モック無し経路のみ SKIP）
2. n=0 Comparator Layout ×2: 空 qubit 集合の回路レイアウトは Framework I/O 非対応。古典 Hamming API で意味を検証済み

## Representative dependency versions

表記の役割分担（Declared / Hazard / Verified）は [`optional-sdk-versions.md`](optional-sdk-versions.md) を参照。本節は **Verified**（実測の代表版）です。宣言レンジの正は `pyproject.toml`。

### Python 3.10 (`.qudas-v03-venv`, arm64)

- numpy 2.2.6, scipy 1.15.3, qiskit 2.6.2, qiskit-aer 0.17.2
- pennylane 0.42.3, dimod 0.12.22, neal 0.6.0, amplify 1.6.3, sklearn 1.7.2

### Python 3.11 (`.venv-py311`, arm64)

- numpy 2.4.6, scipy 1.17.1, qiskit 2.6.2, qiskit-aer 0.18.4
- pennylane 0.45.1, dimod 0.12.23, amplify 1.6.3, sklearn 1.9.1

### Python 3.12 (`.venv-py312`, arm64)

- numpy 2.5.5, scipy 1.18.1, qiskit 2.6.2, qiskit-aer 0.18.4
- pennylane 0.45.1, dimod 0.12.23, amplify 1.6.3, sklearn 1.9.1

### Python 3.8 Core (x86_64 / Rosetta)

- numpy 1.24.4, matplotlib 3.7.5, qudas 0.3.28（core-only）

### Python 3.9 Core (x86_64 / Rosetta)

- numpy 1.26.4, matplotlib 3.9.4, qudas 0.3.28；追加検証で dimod による Exact 実行 OK

## Optional extras

- `pennylane` extra は Qiskit を要求しない（catalog の `required_dependencies_by_backend` と一致）
- `amplify>=1.0,<1.7` 維持
- `all` extra は全 Python×全 SDK で無条件成立しない（既存注記維持）

## requires-python 判定

- **矛盾なし（条件付き）**: 下限 3.8 は Core 実行で裏付けあり。フル機能保証は 3.10–3.12。
- 3.8/3.9 は公式 EOL だが、ユーザー承認なしの下限引き上げは未実施。
- v0.4 候補: `>=3.10` への破壊的下限変更（移行ガイド必須）。
