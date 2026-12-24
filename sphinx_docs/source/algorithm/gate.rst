Gate Algorithm（QAOA / VQE / IQAE / QuantumKernel）
====================================================

いつ使うか
----------

ゲート方式の変分・推定・カーネル手法を、Qiskit / PennyLane の ``backend=`` 切替付きで使いたいとき。

制限
----

- 有限ショット最適化の数値は、SDK 間で一致するとは限りません
- QAOA の規模や mixer 種別には上限・未実装範囲があります（Catalog を確認）

代表例（QAOA・Gate SDK が必要）
--------------------------------

.. code-block:: python

   from qudas.algorithms import QAOA
   from qudas.problem import MaxCutProblem

   result = QAOA(
       p=1, shots=256, opt_steps=5, seed=42,
       backend="qiskit", expectation_mode="exact",
   ).run(MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)]))
   print(result.status, result.problem_objective, result.solution)

実行結果の例::

   ok 2.0 {'x0': 1, 'x1': 0, 'x2': 0}

VQE / IQAE / QuantumKernel も ``QdExperimentResult`` を返し、目的値や
``solution`` 内の推定値・カーネル診断を確認できます（各クラス ``Examples`` 参照）。

API
---

.. autoclass:: qudas.algorithms.solvers.QAOA
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.qaoa.run_qaoa

.. autoclass:: qudas.algorithms.vqe.VQE
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.vqe.run_vqe

.. autoclass:: qudas.algorithms.amplitude_estimation.IterativeAmplitudeEstimation
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.amplitude_estimation.run_iterative_amplitude_estimation

.. autoclass:: qudas.algorithms.quantum_kernel.QuantumKernel
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.quantum_kernel.run_quantum_kernel
