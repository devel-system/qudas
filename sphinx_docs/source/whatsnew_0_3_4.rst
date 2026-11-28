What's New in Qudas 0.3.4
=========================

**Qudas 0.3.4** （ローカル開発チェックポイント・審査完了まで未公開）は、3 階層統一 I/O Contract・定数項意味保存・Typed Pipeline Runtime 状態隔離・制約充足判定の健全性を強化したリリースです。

主な変更点
----------

- **統一 I/O Contract 異常系強化** (``qudas.core.contract``):
  - ``DataContract.allow_nan`` と有限値検査（ ``NaN`` / ``Inf`` 拒否）、 ``unit`` / ``variable_order`` / ``provenance`` 検証を追加
- **定数項ドロップの意味保存保証** (``qudas.model.graph``, ``qudas.exchange``):
  - 定数項（ ``offset`` ）を失う ``qubo`` 変換を ``ConversionKind.APPROXIMATE`` （ ``semantic_equivalence="constant_shift_only"`` ）へ分類し、 ``safe_convert(..., allow_constant_shift=False)`` 既定で明示拒否
  - ``QdAnnealingIR.__pow__`` / ``from_array``、 ``QdGateExecutor`` 複数測定配線、 ``TSPProblem`` one-hot 定数項累積（ ``2*n*P`` ）を修正
- **Typed Pipeline / Runtime 状態隔離**:
  - ``TypedPipeline.add_step()`` の ``QdAlgorithm`` 直接指定対応、 ``AdvancedPipelineRuntime`` の ``_ParallelJoinInput`` 保護・未選択ブランチ除外・ ``context`` 深層コピー隔離・ ``loop_feedback`` 検証・サブパイプライン再帰検証を修正
- **制約最適化判定の健全性**:
  - 大規模問題で必要条件のみから実行不可能／最適を誤断定しない ``structurally_feasible=None`` / ``proof_scope`` 区分を確立
