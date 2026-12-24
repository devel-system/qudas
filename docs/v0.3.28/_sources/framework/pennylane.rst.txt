PennyLane 相互運用
==================

``QdAlgorithmIR`` と PennyLane ``QuantumTape`` の橋渡し、および Gate Executor の
``provider="pennylane"`` の相互運用です。

高レベルでは Application / Algorithm の ``backend="pennylane"`` を優先し、
本モジュールは IR 相互変換が必要なときだけ使います。
ガイド: :doc:`../guides/switch_sdk`

代表例（PennyLane が必要）
--------------------------

.. code-block:: python

   from qudas.exchange.pennylane_io import ir_to_pennylane_tape
   from qudas.gate import QdGateIR
   from qudas.gate.ir import QdAlgorithmIR

   ir = QdAlgorithmIR(gates=[QdGateIR("h", targets=[0])])
   tape = ir_to_pennylane_tape(ir)
   print(type(tape).__name__, len(tape.operations))

実行結果の例::

   QuantumTape 1

.. automodule:: qudas.exchange.pennylane_io
   :members:
   :undoc-members:
