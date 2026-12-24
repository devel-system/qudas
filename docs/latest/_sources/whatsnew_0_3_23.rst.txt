.. _whatsnew-0-3-23:

Qudas 0.3.23 の変更点
================================

資源を Logical / Decomposed / Compiled の段階に分けて比較できるようにした。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.23 節を参照。

追加
----

- ``resource_contract``。資源の段階と ``measurement_status`` （measured / estimated / derived / not_available / unsupported）を記録
- ``are_resources_comparable`` と ``compare_resource_snapshots`` で比較できるかを判定
- Qiskit の transpile で Compiled の資源を測る。物理 QPU の指標は含めない
- ``ResourceBudget`` に ``resource_stage``、``target_basis``、ゲート数・深さ・コンパイル時間の上限を追加
- ``visualize_resource_contract_comparison`` と、スケーリングの可視化を拡張
- サンプル ``enterprise_25_team_equipment_cardinality20.py``、``enterprise_26_feature_config_cardinality32.py``

関連: ``docs/architecture/resource-contract.md``
