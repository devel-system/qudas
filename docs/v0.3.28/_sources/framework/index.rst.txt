Framework・相互運用
====================

Gate / Annealing / 各 SDK との境界です。Qudas は SDK を置き換えず、
Domain IR と変換・実行スタックでハブとしてつなぎます。

読み方
------

- 変換だけ（QUBO など）: :doc:`../qudata/index` と :doc:`conversion`
- Gate / Annealing 実行スタック: :doc:`../gate/index` / :doc:`../annealing/index`
- SDK 切替の手順: :doc:`../guides/switch_sdk`
- 高レベル比較は Algorithm / Application 側の ``backend=`` を優先

層の区分
--------

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - 区分
     - 役割
     - 主な入口
   * - Conversion
     - 形式どうしの変換と保証（lossless / approximate / unsupported）
     - ``check_conversion`` / ``safe_convert`` （:doc:`conversion`）
   * - QuData / Annealing IR
     - QUBO 変換専用（実行しない）
     - ``QuData.input()`` / ``QdAnnealingIR``
   * - Annealing 実行
     - Block / Input / Executor / Output
     - ``QdAnnealingExecutor``
   * - Gate 実行
     - Block / Input / Executor / Output
     - ``QdGateExecutor``
   * - PennyLane IO
     - ``QdAlgorithmIR`` ↔ PennyLane Tape
     - :doc:`pennylane` （高レベルは Algorithm 側の ``backend``）

代表例（変換・コア）
--------------------

.. code-block:: python

   from qudas import QuData
   from qudas.exchange import check_conversion

   ir = QuData.input({"q0": 1.0, ("q0", "q1"): -1.0})
   print(ir.qubo[("q0", "q1")])
   print(check_conversion("annealing_ir", "qubo").kind.value)
   print(check_conversion("qiskit", "dimod_bqm").success)

実行結果の例::

   -1.0
   lossless
   False

ガイド: :doc:`../guides/switch_sdk` / :doc:`../guides/three_layer` / :doc:`../guides/api_examples`

.. toctree::
   :maxdepth: 2

   conversion
   ../gate/index
   ../annealing/index
   ../qudata/index
   ../core/index
   pennylane
