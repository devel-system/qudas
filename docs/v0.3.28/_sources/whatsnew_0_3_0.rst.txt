.. _whatsnew-0-3-0:

Qudas 0.3.0 の変更点
================================

正式版 ``0.3.0``。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.0 節を参照。

追加
----

- Pipeline Model（``QdPipelineModel``）と Advanced Pipeline Runtime
- Conversion Graph / Model Envelope / 意味保存検証
- Problem / Algorithm / Result ライブラリと高レベル API（``qudas.api``）
- Exchange（Qiskit / OpenQASM2 / OpenQASM3 部分 / QIR Contract）

セキュリティ
------------

- レガシー FMQA サンプルの Amplify トークンハードコードを除去（``AMPLIFY_TOKEN`` 必須）

互換性
------

- 既存 Stable API（``QdPipeline`` / ``QuData`` / Gate・Annealing）は維持（Additive）
- ``QuDataInput`` / ``QuDataOutput`` は本版でも維持（削除は後続で再計画）
- ``annealing`` / ``all`` extra の Amplify 依存は ``amplify>=1.0,<1.7``

既知の制限
----------

- Amplify 1.7.2 以降は、同一プロセスで Qiskit と併用するとネイティブ segfault する場合がある（Qudas 非経由でも再現）。ゲートとアニーリングを併用する場合は ``amplify<1.7`` を使うか、プロセスを分離すること

関連: :doc:`whatsnew_0_2_6`
