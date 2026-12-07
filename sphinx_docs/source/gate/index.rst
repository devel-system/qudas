Gate
====

Framework 層のゲート実行スタックです。Input / IR / Executor / Output を提供します。
上位の Application / Algorithm から使う場合は、まず :doc:`../algorithm/gate` を参照してください。

主な外部形式は Qiskit の ``QuantumCircuit`` です。変換は ``gate.ir`` や Executor 周辺、
PennyLane 相互運用は :doc:`../framework/pennylane` です。全体配置は :doc:`../index` の下位レイヤ図を参照してください。

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   input
   output
   executor
   block
   ir