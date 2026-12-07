Qudas 0.3.2 の変更点
================================

Qudas 0.3.2 は、0.3.1 で整備した ``QdAlgorithm``・``QdPipeline``・``QdPipelineModel``・``Metrics``・``Visualization`` を維持しながら、**Application / Algorithm / Framework の 3階層を型付き Pipeline で接続** するアップデートです。

主な追加・拡張機能
------------------

- **Typed Pipeline** (``qudas.pipeline.typed``, ``qudas.core.contract``):
  ``DataContract`` に形状・次元・dtype・役割・単位・必須/任意・変数順序・ビット順序・スキーマバージョン・変換識別子を追加し、JSON Schema 双方向復元（``from_schema_dict()`` / ``StepIOContract.from_dict()``）に対応しました。
  ``TypedPipeline`` / ``TypedStep`` / ``validate_pipeline_model_contracts()`` / ``validate_pipeline_contracts()`` により、構築時・実行時の型検証、DAG 検証、および Branch / Join / Sub-Pipeline / Loop / Parallel の入出力検証を提供します。
- **安全な変換経路検証** (``ArtifactConverterRegistry.safe_convert``, ``ConversionGraph.safe_convert``):
  ``APPROXIMATE`` および ``PROBLEM_LEVEL`` 変換の無条件自動適用を禁止し、``UNSUPPORTED`` 変換と非互換エッジを ``ContractViolationError`` で拒否します。
- **Application I/O 層** (``qudas.application``):
  ``ApplicationAdapter``, ``MaxCutNetworkPartitionAdapter``, ``register_application_adapter``, ``qudas.application.encode`` / ``decode`` ステップを追加。既存 ``MaxCutProblem.from_edge_list()``・``decode()``・``reevaluate()`` を再利用し、同一 Application Input で ``ClassicalExact`` / ``DimodExact`` / ``QAOA`` を SDK 非依存出力として切り替え可能です。
- **Framework I/O 整合と正規化** (``qudas.exchange.normalize``, ``qudas.exchange.verify``, ``qudas.annealing``):
  ``QdAnnealingIR.offset`` を導入して QUBO 定数項を保持・伝播させ、``normalize_framework_output()``, ``verify_framework_output_contract()``, ``verify_measurement_objective_correspondence()`` によりビット順序・変数順序・shots/計算資源を統一検証します。
- **Pipeline Exchange 強化** (``QdPipelineModel``):
  3階層 Contract、``dependencies``、``execution_requirements``、``backend_capabilities`` の保存・復元、秘密情報・未登録コードの保存/実行拒否、異環境互換検査 ``check_environment_compatibility()`` を追加しました。

後方互換性
----------

- Contract 未指定の既存 ``QdPipeline`` / ``QdPipelineModel``、文字列 ID ベースの ``solve()`` / ``compare()``、``QdGateOutput.visualize()`` / ``QdAnnealingOutput.visualize()`` はすべて維持しています。
