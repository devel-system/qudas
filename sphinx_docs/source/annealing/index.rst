Annealing
=========

Framework 層のアニーリング（QUBO）スタックです。役割は次の二つに分かれます。

1. 変換（canonical） — :class:`~qudas.annealing.QdAnnealingIR` が実装本体。Public 入口は :class:`~qudas.qudata.QuData` も可（Executor 不要）
2. 実行 — Block / Input / Executor / Output

上位の Algorithm 比較では :doc:`../algorithm/classical_annealing` も参照してください。
全体配置は :doc:`../index` の下位レイヤ図を参照してください。

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   ir
   input
   output
   executor
   block
