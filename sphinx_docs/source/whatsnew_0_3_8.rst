What's New in Qudas 0.3.8
=========================

**Qudas 0.3.8** （ローカル開発チェックポイント・審査完了まで未公開）は、ゲート方式アルゴリズム群（VQE・IQAE・Quantum Kernel）および対応 Metric / 可視化を導入したリリースです。

主な変更点
----------

- **共通 Problem 基底とゲート系 Problem / Algorithm**:
  - ``qudas.problem`` に ``QdProblem``, ``HamiltonianProblem``, ``AmplitudeEstimationProblem``, ``QuantumKernelProblem`` を追加
  - ``qudas.algorithms`` に ``VQE`` (``vqe.qiskit``), ``IterativeAmplitudeEstimation`` (``qae.iterative``), ``QuantumKernel`` (``quantum_kernel.qiskit``) を追加
- **ゲート系 Metrics と可視化** (``qudas.metrics.builtins``, ``qudas.result.visualize``):
  - ``vqe_exact_gap``, ``estimation_error_bound``, ``absolute_estimation_error``, ``oracle_queries``, ``kernel_alignment``, ``kernel_min_eigenvalue`` を追加
  - VQE 収束曲線・IQAE 信頼区間収縮・Quantum Kernel ヒートマップの可視化を追加
