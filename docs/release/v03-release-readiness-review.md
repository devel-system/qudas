# Qudas v0.3 Release Readiness Review（Checkpoint C）

Date: 2026-12-02  
Technical candidate HEAD: feature/v0.3.27-integration-readiness（本レビュー時点）  
**READY は技術判定であり、公開許可ではない。Push / PR / Tag / PyPI は未実施。**

## Verdict: CONDITIONAL

高優先度の数学的誤保証・公開 API 破壊・Model Exchange 重大欠陥は解消。  
ただし Python 3.8/3.9 のフル未検証、sdist 肥大、カタログメタデータ不整合（F-01/F-02）が残る。

## Quality gates（記録）

| Gate | Result |
|------|--------|
| pytest 3.10 (v0.3.27) | **850 passed / 3 skipped** |
| pytest 3.11 (v0.3.26 code) | 749 passed / 3 skipped |
| pytest 3.12 (v0.3.26 code) | 749 passed / 3 skipped |
| Sphinx -W | PASS |
| Wheel / sdist / Twine | PASS（qudas-0.3.27） |
| packaging hygiene | 2 passed |
| pip check | No broken requirements |
| sandbox 15 | **15/15 OK** |
| enterprise_28 sample | PASS |

### Skips（共通）

1. AMPLIFY_TOKEN 未設定（legacy amplify output）
2. n=0 comparator layout ×2（classical API でカバー）

## Resource reliability（A）

- measured / derived_exact / proven_* / estimated / upper_bound(heuristic) / not_available / unsupported を区別
- Budget: `budget_exceeded` vs `resource_unverified`
- Bounded compile: soft memory only; native preempt 非保証を文書化

## 3-layer I/O（B）

- Acceptance tests + matrix + representative E2E-A/B/C PASS
- Catalog Supported 17 / Conditional 2 / Unsupported 71（90 pairs）

## Packaging / security

- Wheel は qudas パッケージ中心
- sdist は docs 履歴込みで肥大（CONDITIONAL）
- 秘密キー suffix 検出を強化
- sandbox / .cursor / venv は配布対象外（MANIFEST / find packages）

## Support declaration gap

- `requires-python >=3.8` 維持（破壊的変更なし）
- フル検証: 3.10–3.12
- 3.8/3.9: 構文 + 部分実行のみ → 保証済みと記載しない

## v0.4 candidates

- Python 下限を >=3.10 へ
- Catalog metadata 整合（F-01/F-02）
- 例外型統一（F-03）
- sdist から過去 HTML / sphinx build を除外
- Depth の proven upper bound（必要なら）
- CI に 3.11/3.12 を追加
