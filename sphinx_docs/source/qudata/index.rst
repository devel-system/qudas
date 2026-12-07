QuData
=================================

:class:`~qudas.qudata.QuData` は、最適化・QUBO まわりの **変換専用 Public 入口** です。

* **入口:** ``QuData.input()`` / ``QuData.output()``
* **実装の正:** :class:`~qudas.annealing.QdAnnealingIR` （入力変換・演算）および :class:`~qudas.annealing.QdAnnealingOutput` （結果取り込み）
* **実行は別経路:** :doc:`../annealing/index` の Executor。変換だけなら不要です
* **回路変換は対象外:** :doc:`../gate/index` を参照

代表例
------

.. code-block:: python

   import numpy as np
   from qudas import QuData

   ir = QuData.input({"q0": 1.0, ("q0", "q1"): -1.0})
   print(ir.qubo[("q0", "q1")])
   ir2 = QuData.input().from_array(np.array([[1.0, 0.5], [0.0, -1.0]]))
   print(ir2.qubo[("q_0", "q_1")], ir2.to_array().shape)

実行結果の例::

   -1.0
   0.5 (2, 2)

変換対応（抜粋）
----------------

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - メソッド
     - 依存
     - 用途
   * - dict / ``from_array`` / ``to_array``
     - コア
     - 行列・辞書との往復
   * - ``from_dimod_bqm`` / ``to_dimod_bqm``
     - dimod
     - BQM 相互変換
   * - ``from_amplify`` / ``to_amplify``
     - Amplify
     - Poly 相互変換
   * - ``from_networkx`` / ``to_networkx``
     - networkx
     - グラフ（problem_level な経路あり）
   * - ``from_json`` / ``to_json`` / CSV
     - コア
     - ファイル入出力

.. note::

   レガシーの :class:`~qudas.qudata.QuDataInput` / :class:`~qudas.qudata.QuDataOutput` は **Deprecated** です（v0.3 で削除予定）。
   新規コードでは ``QuData`` または annealing 側クラスを使ってください。

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   main
   base
   input
   output
