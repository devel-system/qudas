Application Catalog
===================

実装済み Application と、部分対応・未実装の区分を返す API です。
使い方のガイドは :doc:`../guides/catalog` を参照してください。

実装済み一覧
------------

``catalog()["application_catalog"]`` が返す入口です（adapter_id 昇順）。

.. list-table::
   :header-rows: 1
   :widths: 28 18 22 18 40

   * - adapter_id
     - problem_id
     - category
     - default_algorithm
     - supported_algorithms（抜粋）
   * - ``classification.quantum_kernel``
     - quantum_kernel
     - classification
     - ``quantum_kernel.qiskit``
     - quantum_kernel.qiskit
   * - ``clustering.quantum_kernel``
     - quantum_kernel
     - clustering
     - ``quantum_kernel.qiskit``
     - quantum_kernel.qiskit
   * - ``fmqa.design_optimization``
     - blackbox_binary
     - design_optimization
     - ``fmqa.hybrid``
     - fmqa.hybrid
   * - ``fmqa.feature_selection``
     - blackbox_binary
     - feature_selection
     - ``fmqa.hybrid``
     - fmqa.hybrid
   * - ``knapsack.resource_allocation``
     - knapsack
     - combinatorial_optimization
     - ``classical.exact``
     - classical.exact, annealing.dimod_exact, annealing.simulated_annealing
   * - ``maxcut.network_partition``
     - maxcut
     - combinatorial_optimization
     - ``classical.exact``
     - classical.exact, annealing.dimod_exact, annealing.simulated_annealing, qaoa.qiskit
   * - ``probability.risk_estimation``
     - amplitude_estimation
     - probability_estimation
     - ``qae.iterative``
     - qae.iterative
   * - ``search.boolean_feasibility``
     - grover_search
     - search
     - ``aa.grover``
     - aa.grover
   * - ``tsp.route_optimization``
     - tsp
     - combinatorial_optimization
     - ``classical.exact``
     - classical.exact, annealing.dimod_exact, annealing.simulated_annealing
   * - ``vqe.ground_state``
     - hamiltonian
     - variational_eigenvalue
     - ``vqe.qiskit``
     - vqe.qiskit

すべて ``implementation_status=implemented`` です。詳細な制約・Metrics・永続化可否は
``catalog()`` の各エントリ、または対応ページを参照してください。

- 組合せ: :doc:`combinatorial`
- 確率: :doc:`probability`
- カーネル: :doc:`kernel`
- VQE: :doc:`vqe`
- FMQA: :doc:`fmqa`
- Boolean: :doc:`boolean`

部分対応・未実装（Application 関連の例）
----------------------------------------

``catalog()["partial_or_unimplemented"]`` から、Application 寄りの項目例です。
無いものとして扱わず、Catalog で明示された制限として読んでください。

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - id
     - 内容の目安
   * - ``classification.trained_svm_weight_persistence``
     - 学習済み SVM 重みの pickle 永続化はしない
   * - ``fmqa.arbitrary_callable_json_persistence``
     - 任意 Callable 評価関数は JSON Pipeline に保存できない
   * - ``probability.var_cvar.adaptive_threshold_search``
     - VaR / CVaR の一部経路は未対応または制限付き

コードで確認する
----------------

.. code-block:: python

   from qudas.api import catalog
   from qudas.application import list_application_adapters

   cat = catalog()
   for a in cat["application_catalog"]:
       print(a["adapter_id"], "->", a["problem_id"], a["default_algorithm"])

   for a in list_application_adapters():
       print(a["adapter_id"], a["schema_version"])

実行結果の例（先頭）::

   classification.quantum_kernel -> quantum_kernel quantum_kernel.qiskit
   clustering.quantum_kernel -> quantum_kernel quantum_kernel.qiskit
   ...

API
---

.. autofunction:: qudas.api.catalog

.. autofunction:: qudas.application.list_application_adapters
