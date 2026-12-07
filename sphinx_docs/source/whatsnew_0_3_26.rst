.. _whatsnew-0-3-26:

Qudas 0.3.26 の変更点
================================

資源が予算内か、未検証なのかを分けて判定する。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.26 節を参照。

変更
----

- 測定状態に ``derived_exact``、``proven_upper_bound``、``proven_lower_bound`` を追加
- ``budget_exceeded`` と ``resource_unverified`` を区別
- 有界分解のキャッシュキーを強化し、メモリ使用を監視
- 可視化で Measured / Estimated / Bound / N/A を区別
- Python 3.10 / 3.11 / 3.12 のフルテスト結果を記録

互換性
------

- 既存の ``upper_bound`` と ``derived`` は維持

関連: ``docs/architecture/resource-contract.md``、``docs/architecture/bounded-compilation.md``
