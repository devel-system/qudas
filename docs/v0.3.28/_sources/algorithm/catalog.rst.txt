Algorithm Catalog
=================

実装済み Algorithm の一覧です。``catalog()["algorithm_catalog"]`` が返す入口と対応します。
比較の使い方は :doc:`../guides/compare_algorithms`、独自追加は :doc:`../guides/extend` を参照してください。

実装済み一覧
------------

.. list-table::
   :header-rows: 1
   :widths: 24 18 28 30 28

   * - algorithm_id
     - category
     - compatible_problems
     - supported_backends
     - 主な依存
   * - ``aa.grover``
     - amplitude_amplification
     - grover_search
     - qiskit, pennylane
     - qiskit / pennylane
   * - ``annealing.dimod_exact``
     - annealing_exact
     - maxcut, knapsack, tsp, binary_optimization
     - dimod_exact
     - dimod
   * - ``annealing.simulated_annealing``
     - annealing_heuristic
     - maxcut, knapsack, tsp, binary_optimization
     - dwave_neal_sa
     - dimod, dwave-neal
   * - ``classical.exact``
     - classical_exact
     - maxcut, knapsack, tsp, binary_optimization
     - numpy_exact
     - （コア）
   * - ``fmqa.hybrid``
     - hybrid_annealing
     - blackbox_binary
     - simulated_annealing, dimod_exact, random_search
     - numpy, scipy, dimod, neal
   * - ``qae.iterative``
     - amplitude_estimation
     - amplitude_estimation
     - qiskit, pennylane
     - qiskit / pennylane, scipy
   * - ``qaoa.qiskit``
     - variational_gate
     - maxcut（既定）
     - qiskit, pennylane
     - qiskit / pennylane
   * - ``quantum_kernel.qiskit``
     - quantum_kernel
     - quantum_kernel
     - qiskit, pennylane
     - qiskit / pennylane
   * - ``vqe.qiskit``
     - variational_gate
     - hamiltonian
     - qiskit, pennylane
     - qiskit / pennylane, scipy

すべて ``implementation_status=implemented`` です。制約・推奨 Metrics の詳細は
``catalog()`` の各エントリを参照してください。

- Classical / Annealing: :doc:`classical_annealing`
- Gate（QAOA / VQE / IQAE / Kernel）: :doc:`gate`
- FMQA: :doc:`fmqa`
- Amplitude Amplification: :doc:`amplitude_amplification`

コードで確認する
----------------

.. code-block:: python

   from qudas.api import catalog

   for a in catalog()["algorithm_catalog"]:
       print(a["algorithm_id"], "->", a["category"], a["supported_backends"])

実行結果の例（抜粋）::

   aa.grover -> amplitude_amplification ['qiskit', 'pennylane']
   classical.exact -> classical_exact ['numpy_exact']
   ...

API
---

``catalog()`` の詳細シグネチャは :doc:`../application/catalog` も参照してください。

.. autofunction:: qudas.algorithms.list_algorithm_classes
