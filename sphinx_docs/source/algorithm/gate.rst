Gate Algorithm（QAOA / VQE / IQAE / QuantumKernel）
====================================================

いつ使うか
----------

ゲート方式の変分・推定・カーネル手法を、Qiskit / PennyLane の ``backend=`` 切替付きで使いたいとき。

制限
----

- 有限ショット最適化の数値は、SDK 間で一致するとは限りません
- QAOA の規模や mixer 種別には上限・未実装範囲があります（Catalog を確認）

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
