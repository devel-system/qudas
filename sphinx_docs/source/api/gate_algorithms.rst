ゲート方式アルゴリズム (VQE / IQAE / QuantumKernel / QAOA / Grover)
====================================================================

QAOA (Quantum Approximate Optimization Algorithm)
-------------------------------------------------

.. autoclass:: qudas.algorithms.solvers.QAOA
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.qaoa.run_qaoa

.. autofunction:: qudas.algorithms.qaoa.qubo_to_ising_hamiltonian

.. autofunction:: qudas.algorithms.qaoa.build_qaoa_ir

VQE (Variational Quantum Eigensolver)
-------------------------------------

.. autoclass:: qudas.algorithms.vqe.VQE
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.vqe.run_vqe

Iterative Amplitude Estimation (IQAE)
-------------------------------------

.. autoclass:: qudas.algorithms.amplitude_estimation.IterativeAmplitudeEstimation
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.amplitude_estimation.run_iterative_amplitude_estimation

.. autofunction:: qudas.algorithms.amplitude_estimation.build_grover_operator_ir

.. autofunction:: qudas.algorithms.amplitude_estimation.build_grover_power_ir

.. autofunction:: qudas.algorithms.amplitude_estimation.invert_gate_ir

Quantum Kernel
--------------

.. autoclass:: qudas.algorithms.quantum_kernel.QuantumKernel
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.quantum_kernel.run_quantum_kernel

Amplitude Amplification / Grover Search
---------------------------------------

.. autoclass:: qudas.algorithms.amplitude_amplification.AmplitudeAmplification
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.amplitude_amplification.run_amplitude_amplification
