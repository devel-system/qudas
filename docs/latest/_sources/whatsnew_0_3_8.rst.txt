.. _whatsnew-0-3-8:

Qudas 0.3.8 の変更点
================================

VQE、IQAE、Quantum Kernel と、対応する指標・可視化を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.8 節を参照。

追加
----

- 問題クラス ``HamiltonianProblem``、``AmplitudeEstimationProblem``、``QuantumKernelProblem`` を追加
- ``VQE`` （``vqe.qiskit``）、``IterativeAmplitudeEstimation`` （``qae.iterative``）、``QuantumKernel`` （``quantum_kernel.qiskit``）を追加
- エネルギー差、推定誤差、オラクル呼び出し回数、カーネルの指標を追加
- VQE の収束曲線、IQAE の信頼区間、Quantum Kernel のヒートマップを可視化
