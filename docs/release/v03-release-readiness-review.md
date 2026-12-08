# Qudas v0.3 Release Readiness Review（v0.3.28 Closure）

Date: 2026-12-02  
Technical candidate HEAD: `feature/v0.3.28-release-readiness`  
**READY は技術判定であり、公開許可ではない。Push / PR / Tag / PyPI は未実施。**

## Verdict: READY

F-01 / F-02 / F-03 をコード・テスト・配布物で解消。  
Python 3.10 / 3.11 / 3.12 は **同一最終 HEAD** でフル回帰 PASS。  
sdist から生成 HTML 履歴を除外し、Wheel / sdist 再ビルド / クリーンインストールを確認。

残る非ブロッカー: Amplify クラウド SKIP、n=0 回路レイアウト非対応（古典 API でカバー）、3.8/3.9 は Core Verified（フル suite 未実施）。

## Quality gates（v0.3.28 最終コード）

| Gate | Result |
|------|--------|
| pytest 3.10 | **872 passed / 3 skipped** |
| pytest 3.11 | **872 passed / 3 skipped** |
| pytest 3.12 | **872 passed / 3 skipped** |
| pytest 3.8 Core + F-01/02/03 | 20 passed / 1 skipped（pennylane 欠如） |
| pytest 3.9 Core + F-01/02/03 | 20 passed / 1 skipped |
| Sphinx -W | PASS（警告 0） |
| Wheel / sdist / Twine | PASS（qudas-0.3.28） |
| sdist → rebuild wheel → clean install | PASS |
| packaging hygiene | PASS |
| pip check (3.10–3.12, 3.8/3.9 core) | No broken requirements |
| sandbox 15 | 当時 **15/15 OK**（`sandbox/` は後に削除。実行デモの地図は `examples/README.md`、網羅は `examples/showcase/`） |
| examples showcase | PASS |
| enterprise_28 | PASS |

### Skips（共通）

1. AMPLIFY_TOKEN 未設定（legacy amplify output）
2. n=0 comparator layout ×2（古典 Hamming API でカバー。0-qubit 回路レイアウトは Framework 非対応）

## Catalog（90 pairs）

| 分類 | ペア数 |
|------|-------:|
| Supported | 17 |
| Supported with Conditions | 2 |
| Partially Supported | 0 |
| Unsupported | 71 |

`catalog_gaps` = []（F-01 解消）。分類数は v0.3.27 から変化なし。

## Findings closure

| ID | Status | Fix |
|----|--------|-----|
| F-01 | **Resolved** | `conditional_problems` / `support_conditions` を Algorithm / catalog に追加 |
| F-02 | **Resolved** | `required_dependencies_by_backend` + `dependencies_for_backend()` |
| F-03 | **Resolved** | `PipelineRuntimeError(RuntimeError, ValueError)`、`materialize()` も同型 |

## Packaging

| Artifact | Before (0.3.27) | After (0.3.28) |
|----------|----------------:|---------------:|
| sdist size | 6.9M | 1.0M |
| sdist files | 1852 | 413 |
| wheel size | 472K | 472K |

## Support declaration

- `requires-python >=3.8` 維持（Core Verified on 3.8/3.9；フル保証は 3.10–3.12）
- 詳細: `docs/compatibility/python-support-audit-v0328.md`

## v0.4 candidates（構造変更・分離推奨）

- Python 下限を >=3.10 へ（移行ガイド必須）
- Depth の proven upper bound 強化
- CI に 3.11/3.12 を常設
- list_algorithms CSV vs catalog list 表現統一（F-04）
