.. _whatsnew-0-3-25:

Qudas 0.3.25 の変更点
================================

回路分解に上限を設け、測れた資源と推定を区別する。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.25 節を参照。

追加
----

- Qiskit 分解を上限内で実行。途中までと、スキップした部分を報告
- 資源を measured / estimated / upper_bound / not_available に区別
- ``ResourceBudget`` に ``require_verified_resources`` と ``reject_unknown_resources`` を追加

関連: ``docs/architecture/bounded-compilation.md``
