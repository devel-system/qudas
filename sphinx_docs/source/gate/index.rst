Gate
====

Framework 層のゲート実行スタックです。Input / IR / Executor / Output を提供します。
上位の Application / Algorithm から使う場合は、まず :doc:`../algorithm/gate` を参照してください。

主な外部形式は Qiskit の ``QuantumCircuit`` です。変換は ``gate.ir`` や Executor 周辺、
PennyLane 相互運用は :doc:`../framework/pennylane` です。全体配置は :doc:`../index` の下位レイヤ図を参照してください。

代表例（Block 構築・コア）
--------------------------

.. code-block:: python

   from qudas.gate import QdGateIR, QdGateBlock

   block = QdGateBlock(
       [QdGateIR("h", targets=[0]), QdGateIR("cx", controls=[0], targets=[1])],
       label="bell",
   )
   print(block.num_qubits, len(block.gates))

実行結果の例::

   2 2

Executor 実行（Qiskit が必要）は ``QdGateExecutor`` の docstring を参照してください。
``results["block0"]["counts"]`` / ``shots`` が得られます。

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   input
   output
   executor
   block
   ir
