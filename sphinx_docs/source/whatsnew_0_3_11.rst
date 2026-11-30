What's New in Qudas 0.3.11
==========================

**Qudas 0.3.11** （ローカル開発チェックポイント・審査完了まで未公開）は、Gate Application 再利用、IQAE の PennyLane 対応、FMQA Application 化、Model Exchange / Catalog / Sphinx の統合仕上げを実施したリリースです。

主な変更点
----------

- **Quantum Kernel 教師あり分類 Application** (``qudas.application.classification``):
  - 既存 ``QuantumKernel`` を複製せずに再利用する ``QuantumKernelClassification`` / ``QuantumKernelClassificationAdapter`` (``classification.quantum_kernel``) を追加
  - Train-only 前処理 fit（データリーク防止）、scikit-learn ``precomputed`` SVC、Train/Test カーネル診断（``K_test`` への無条件 PSD 射影禁止）、明示的確率校正ゲート（``probability=True`` 時のみ）、古典 RBF SVM 比較、安全な再学習ベースの保存方針を整備
- **Iterative Amplitude Estimation の PennyLane 対応** (``qudas.algorithms.amplitude_estimation``, ``qudas.problem.amplitude``):
  - 共通の推定ロジックを維持したまま ``IterativeAmplitudeEstimation(backend="pennylane")`` に対応（Qiskit 非依存の ``QdAlgorithmIR`` 状態準備・オラクル・Grover 演算子分解と ``QdGateExecutor(provider="pennylane")`` 実行）
  - 統計監査情報（単一ラウンド Clopper-Pearson、Bonferroni 反復予算、同一 k 累積プーリング時の逐次仮定上の注意）を ``provenance.statistical_audit`` へ記録
- **FMQA Application 化と安全な評価関数管理** (``qudas.application.fmqa_app``, ``qudas.application.fmqa_evaluators``):
  - 共通 ``BlackBoxBinaryProblem`` + ``FMQA`` を再利用する ``FeatureSelection`` (``fmqa.feature_selection``) および ``BinaryDesignOptimization`` (``fmqa.design_optimization``) を追加
  - 評価関数の 4 区分（宣言的 JSON ``evaluator_spec``、登録済み ``evaluator_id``、実行時任意 Callable、非シリアライズ）を厳格分離し、任意 Python Callable や ``pickle``/``eval`` の JSON 保存を禁止
- **Model Exchange・Metrics・可視化・Catalog・ドキュメント統合**:
  - ``QdPipelineModel.verify_reproducibility()`` / ``check_environment_compatibility()`` を全 v0.3.x Application・PennyLane バックエンド・登録済み評価関数 ID に対応
  - 新規 Metrics（``classification_accuracy``, ``classification_f1``, ``kernel_psd_delta``, ``fm_qubo_mismatch``, ``blackbox_evaluations``）、FMQA 収束・Train/Test Kernel 可視化、数学的意味の異なる指標の比較禁止検査を追加
  - ``qudas.api.catalog()`` へ型付きパラメータ・保存可否・制約・実装済み/部分対応/未実装の区分を追加

未対応・既知の制限
------------------

- 学習済み scikit-learn SVM 重みの pickle 保存（推論専用モデル永続化）は安全上の理由から未対応（Pipeline 再実行による再学習を正式サポート）
- 任意 Python Callable 評価関数の JSON Pipeline 保存は不可（宣言的 ``evaluator_spec`` または登録済み ``evaluator_id`` を利用）
- VaR / CVaR・CUDA-Q バックエンド・実クラウド QPU へのジョブ送信は未対応
