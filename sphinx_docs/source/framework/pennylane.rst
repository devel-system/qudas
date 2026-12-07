PennyLane 相互運用
==================

``QdAlgorithmIR`` と PennyLane ``QuantumTape`` の橋渡し、および Gate Executor の
``provider="pennylane"`` 経路です。

高レベルでは Application / Algorithm の ``backend="pennylane"`` を優先し、
本モジュールは IR 相互変換が必要なときだけ使います。
ガイド: :doc:`../guides/switch_sdk`

.. automodule:: qudas.exchange.pennylane_io
   :members:
   :undoc-members:
