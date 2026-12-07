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

変換対応一覧（入力 IR）
------------------------

``QuData.input()`` / ``QdAnnealingIR`` が公開する ``from_*`` / ``to_*`` です。
ドキュメント上で対応範囲を確認するための一覧です。

.. list-table::
   :header-rows: 1
   :widths: 36 18 46

   * - メソッド
     - 依存
     - 用途
   * - dict コンストラクタ / ``to_dict`` / ``from_dict``
     - コア
     - 内部表現・シリアライズ
   * - ``from_array`` / ``to_array``
     - コア（numpy）
     - 行列との往復
   * - ``from_csv`` / ``to_csv``
     - コア
     - CSV 入出力
   * - ``from_json`` / ``to_json``
     - コア
     - JSON 入出力
   * - ``from_dimod_bqm`` / ``to_dimod_bqm``
     - dimod
     - BQM 相互変換
   * - ``from_amplify`` / ``to_amplify``
     - Amplify
     - Poly 相互変換
   * - ``from_pyqubo`` / ``to_pyqubo``
     - PyQUBO
     - PyQUBO 相互変換
   * - ``from_pulp`` / ``to_pulp``
     - PuLP
     - 線形計画モデルとの往復
   * - ``from_networkx`` / ``to_networkx``
     - networkx
     - グラフ（problem_level な経路あり）
   * - ``from_pandas`` / ``to_pandas``
     - pandas
     - DataFrame との往復
   * - ``from_sympy`` / ``to_sympy``
     - sympy
     - 数式表現との往復

形式間の保証レベル（lossless / approximate / unsupported）は
:doc:`../framework/conversion` を参照してください。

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
