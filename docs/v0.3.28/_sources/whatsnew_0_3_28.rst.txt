.. _whatsnew-0-3-28:

Qudas 0.3.28 の変更点
================================

Catalog の対応条件と依存関係を正確にし、公開ドキュメントを 0.3.28 に揃える。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.28 節を参照。

修正
----

- Algorithm / catalog に ``conditional_problems`` と ``support_conditions`` を追加し、QAOA の Knapsack / TSP を無条件 Supported と混同しない
- ``required_dependencies_by_backend`` と ``dependencies_for_backend()`` を追加。PennyLane 実行時に Qiskit を必須依存として扱わない
- ``PipelineRuntimeError`` が ``ValueError`` としても扱えるようにし、未登録 ``type_id`` の拒否を統一

追加
----

- Python / Optional SDK の対応監査（``docs/compatibility/python-support-audit-v0328.md``）

変更
----

- 公開サンプルを Application 本線に整理。ショーケースは ``examples/showcase/``、旧スタイルは ``examples/legacy/``
- Optional SDK の版は宣言レンジ、既知の衝突、検証済み代表環境に分けて記載

関連: ``docs/guides/v0.3.27-user-guides.md``、``docs/compatibility/optional-sdk-versions.md``
