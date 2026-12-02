Qudas 利用者ガイド (v0.3.11)
==============================

目的別の最短コード例と設計ガイドです。すべてのアプリケーションは共通の 3 階層統一 I/O
（Application → Problem → Algorithm / Pipeline → Framework → Result → Application Output）上で動作します。

1. 初めて Qudas を使う場合
--------------------------

まずは利用可能なアルゴリズム・アプリケーション・制約を ``catalog()`` で確認できます。

.. code-block:: python

   from qudas.api import catalog

   cat = catalog()
   print([a["algorithm_id"] for a in cat["algorithm_catalog"]])
   print([a["adapter_id"] for a in cat["application_catalog"]])
   print([item["id"] for item in cat["partial_or_unimplemented"]])

2. 実問題から開始する場合（最短コードの Gate / FMQA Application 例）
--------------------------------------------------------------------

Quantum Kernel 教師あり分類 (``QuantumKernelClassification``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import QuantumKernelClassification

   out = QuantumKernelClassification(
       X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
       y_train=[0, 0, 1, 1],
       X_test=[[0.15, 0.15], [2.45, 2.4]],
       y_test=[0, 1],
   ).solve(backend="qiskit", execution_mode="exact")
   print(out["predicted_labels"], out["classification_metrics"]["accuracy"])

Quantum Kernel クラスタリング (``QuantumKernelClustering``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import QuantumKernelClustering

   out = QuantumKernelClustering(
       features=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
       n_clusters=2,
   ).solve(backend="pennylane", execution_mode="exact")
   print(out["cluster_labels"], out["cluster_metrics"]["silhouette_score"])

確率・期待損失推定 (``ProbabilityEstimation``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import ProbabilityEstimation

   out = ProbabilityEstimation(
       outcomes=[
           {"label": "ok", "probability": 0.80, "is_event": False},
           {"label": "fault", "probability": 0.20, "is_event": True},
       ],
       domain="failure_probability",
   ).solve(backend="pennylane", epsilon=0.03, shots=100, seed=42)
   print(out["estimated_probability"], out["confidence_interval"])

閾値超過・複数閾値リスク (同一 IQAE の再利用)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import ProbabilityEstimation

   out = ProbabilityEstimation(
       outcomes=[
           {"label": "none", "probability": 0.5, "loss": 0.0},
           {"label": "hit", "probability": 0.5, "loss": 100.0},
       ],
       domain="threshold_exceedance",
       threshold=50.0,
   ).solve(backend="qiskit", epsilon=0.03, seed=42)
   # VaR/CVaR は unsupported_metrics に明示（同時被覆未解決のため非公開）

Boolean 実行可能解探索 (``BooleanFeasibilitySearch`` / Grover)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import BooleanFeasibilitySearch

   out = BooleanFeasibilitySearch(
       num_variables=3,
       oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
   ).solve(backend="pennylane", execution_mode="exact", seed=42)
   print(out["found"], out["assignment"], out["quantum_advantage_claimed"])

基底状態推定 (``VQEGroundState``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import VQEGroundState

   out = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8}).solve(
       backend="pennylane", expectation_mode="exact", max_iter=30, seed=42
   )
   print(out["estimated_ground_energy"], out["gap_to_exact"])

FMQA 特徴量選択・設計最適化 (``FeatureSelection`` / ``BinaryDesignOptimization``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from qudas.applications import FeatureSelection, BinaryDesignOptimization

   fs_out = FeatureSelection(
       features=X, targets=y, constraints={"max_features": 3}
   ).solve(seed=42)

   design_out = BinaryDesignOptimization(
       variables=["m0", "m1", "m2"],
       evaluator_spec={"kind": "quadratic_binary", "params": {"linear": [-2.0, 1.0, -1.5]}},
   ).solve(seed=42)

3. Algorithm を比較する場合
---------------------------

.. code-block:: python

   from qudas import metrics
   from qudas.algorithms import ClassicalExact, DimodExact, SimulatedAnnealing
   from qudas.api import compare_experiments
   from qudas.problem import MaxCutProblem

   prob = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   cmp_res = compare_experiments(
       prob,
       algorithms=[ClassicalExact(), DimodExact(), SimulatedAnnealing(num_reads=50, seed=1)],
   )
   print(cmp_res.summary_table([metrics.problem_objective, metrics.total_time]))

4. SDK を変更する場合（Qiskit ↔ PennyLane の 1 引数切替）
----------------------------------------------------------

``VQE``, ``IterativeAmplitudeEstimation``, ``QuantumKernel`` はいずれも同じ Problem /
Application 入力のまま ``backend="qiskit"`` と ``backend="pennylane"`` を切り替えられます。

.. code-block:: python

   from qudas.algorithms import QuantumKernel
   from qudas.applications import QuantumKernelClassification

   app = QuantumKernelClassification(X_train, y_train, X_test, y_test=y_test)
   out_qk = app.solve(QuantumKernel(backend="qiskit", execution_mode="exact"))
   out_pl = app.solve(QuantumKernel(backend="pennylane", execution_mode="exact"))

5. Pipeline を保存・復元する場合（Model Exchange）
--------------------------------------------------

.. code-block:: python

   from qudas.pipeline.model import QdPipelineModel

   pm = app.build_pipeline_model(QuantumKernel(backend="pennylane", execution_mode="exact"))
   pm.save("pipeline_model.json")

   loaded = QdPipelineModel.load("pipeline_model.json")
   report = loaded.verify_reproducibility(app.app_input, trials=2)
   assert report["reproduced"]

注意:

- ``QuantumKernelClassification`` の学習済み SVM 重みは pickle 保存されず、再実行時に安全に再学習されます。
- FMQA で任意 Python Callable (``evaluator=...``) を渡した場合はインメモリ実行専用となり、JSON 保存は安全上拒否されます。永続化が必要な場合は ``evaluator_spec``（宣言的 JSON）または登録済み ``evaluator_id`` を使用してください。

6. 独自 Algorithm を追加する場合
--------------------------------

``QdAlgorithm`` を継承し ``algorithm_id``・``validate_parameters`` と ``@register_runner`` を定義します。

.. code-block:: python

   from qudas.algorithms.base import QdAlgorithm, register_algorithm_class
   from qudas.algorithm.runners import register_runner

   @register_algorithm_class
   class MyCustomSolver(QdAlgorithm):
       algorithm_id = "custom.solver"
       compatible_problems = ("maxcut",)

7. 独自 Application Adapter を追加する場合
------------------------------------------

``ApplicationAdapter`` を継承し ``_build_problem`` / ``_build_output`` と I/O Schema を定義すると、
3 階層 Contract・Pipeline 保存・Catalog 登録を自動的に共有できます。

.. code-block:: python

   from qudas.application.base import ApplicationAdapter, register_application_adapter

   @register_application_adapter("custom.domain")
   class MyAdapter(ApplicationAdapter):
       adapter_id = "custom.domain"
       problem_id = "maxcut"
       ...

8. Result・Metrics・Visualization を使う場合
--------------------------------------------

.. code-block:: python

   from qudas import metrics
   from qudas.result.visualize import visualize_experiment_result

   values = metrics.evaluate_metrics(result, [metrics.problem_objective, metrics.total_time])
   fig = visualize_experiment_result(result, show=False, save_path="result.png")
