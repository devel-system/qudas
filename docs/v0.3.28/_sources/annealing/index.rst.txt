Annealing
=========

Framework 層のアニーリング（QUBO）スタックです。役割は次の二つに分かれます。

1. 変換（canonical） — :class:`~qudas.annealing.QdAnnealingIR` が実装本体。Public 入口は :class:`~qudas.qudata.QuData` も可（Executor 不要）
2. 実行 — Block / Input / Executor / Output

上位の Algorithm 比較では :doc:`../algorithm/classical_annealing` も参照してください。
全体配置は :doc:`../index` の下位レイヤ図を参照してください。

代表例（変換・コア）
--------------------

.. code-block:: python

   import numpy as np
   from qudas.annealing import QdAnnealingIR

   ir = QdAnnealingIR({("q0", "q0"): 1.0, ("q0", "q1"): -1.0})
   print(ir.offset, ir.qubo[("q0", "q1")])
   print(QdAnnealingIR().from_array(np.eye(2)).to_array().shape)

実行結果の例::

   0.0 -1.0
   (2, 2)

実行（dimod が必要）は ``QdAnnealingExecutor`` の docstring ``Examples`` を参照してください。
解とエネルギーが ``results["block0"]`` に入ります。

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   ir
   input
   output
   executor
   block
