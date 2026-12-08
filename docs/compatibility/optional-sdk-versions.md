# Optional SDK 互換の表記方針

最終更新: 2026-12-08  
関連: [`python-support-audit-v0328.md`](python-support-audit-v0328.md)、`pyproject.toml`、Sphinx `guides/install`

## 方針（要約）

Qudas は相手 SDK を置き換えないハブです。利用者向けに **全 SDK のパッチ版マトリクスを前面常設しない**一方、次は必ず辿れるようにします。

| 層 | 意味 | 正（Source of Truth） |
|----|------|----------------------|
| **Declared** | `pip` が入れる許容レンジ | `pyproject.toml` の `[project.optional-dependencies]` |
| **Hazard** | pip だけでは伝わらない衝突・上限 | README / Sphinx install（要約）、本ページ |
| **Verified** | リリース主張の根拠となる実測環境 | `docs/compatibility/python-support-audit-*.md` |

- 宣言レンジを README に全文複製しない（ずれやすい）。要約とリンクにとどめる。
- 「対応」と言うときは **Declared** と **Verified** を混同しない（Python 版と同じ区別）。
- v0.4 の実行再現 Contract では、結果側に SDK・版を記録する前提を維持する（実装は今後）。

## Declared（要約。正は pyproject）

| Extra | 主なパッケージ制約（要約） |
|-------|---------------------------|
| コア | `numpy>=1.24,<3` / `matplotlib>=3.7` |
| `gate` | `qiskit>=1.0` / `qiskit-aer>=0.14` / `scipy>=1.10` |
| `pennylane` | `pennylane>=0.38` / `scipy>=1.10`（Qiskit 非要求） |
| `annealing` | `dimod>=0.12` / `amplify>=1.0,<1.7` / `pyqubo>=1.4` / `PuLP>=2.7,<4` ほか |
| `transform` | `pandas` / `networkx` / `sympy` / `scipy`（Amplify なし） |
| `ml` / `benchmark` | `scikit-learn>=1.3` |
| `all` | gate + pennylane + annealing + ml（全 Python×SDK が無条件成立するとは限らない） |

権威ある一覧は常にリポジトリ直下の `pyproject.toml` を見てください。

## Hazard（利用者向けに明示）

1. **Amplify × Qiskit（同一プロセス）**  
   - 公式 extra は `amplify>=1.0,<1.7`  
   - Amplify 1.7.2 以降は、同一プロセスで Qiskit と併用するとネイティブ segfault しうる（Qudas 非経由でも再現例あり）  
   - 併用する場合は `<1.7` を守るか、プロセスを分ける

2. **`qudas[all]`**  
   - 便利導入用。全組合せの保証表ではない

## Verified

代表環境の実測パッケージ版は監査ドキュメントの **Representative dependency versions** を参照してください。

- 現行: [`python-support-audit-v0328.md`](python-support-audit-v0328.md)

フル検証済み（Optional SDK 含む）の目安は Python **3.10 / 3.11 / 3.12**。3.8 / 3.9 は Core Verified。

## 意図的に書かないもの

- README / Sphinx トップへの全 SDK パッチ版の常設表
- 「すべての Declared 組合せを検証済み」という暗示
