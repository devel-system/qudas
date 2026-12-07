Conversion Graph と意味保存
============================

いつ使うか
----------

形式間の変換経路を探し、lossless / approximate / unsupported を明示したまま変換したいとき。

流れ
----

1. ``check_conversion(source, target)`` で経路と保証レベルを確認する
2. 必要なら ``safe_convert`` / ``convert`` で実行する（近似・定数欠落は opt-in）
3. Gate ↔ Annealing の任意相互変換は unsupported

代表例
------

.. code-block:: python

   from qudas.exchange import check_conversion

   ok = check_conversion("annealing_ir", "qubo")
   print(ok.success, ok.kind.value)
   bad = check_conversion("qiskit", "dimod_bqm")
   print(bad.success)

実行結果の例::

   True lossless
   False

領域の地図
----------

``list_capabilities()`` の経路は、次の領域に分かれます（計 42）。
ドキュメント上で対応範囲を確認するための一覧です。

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - 領域
     - 中心 IR
     - 典型フォーマット
   * - Annealing
     - ``annealing_ir``
     - qubo / ising / dimod_bqm / amplify / pulp / pyqubo / sympy / networkx
   * - Gate
     - ``qd_algorithm_ir``
     - qiskit / openqasm2 / openqasm3 / pennylane_tape / gate_input / qir
   * - 横断・境界
     - （なし）
     - ``gate`` ↔ ``annealing`` は unsupported。``problem`` → ``qubo`` は problem_level

Annealing 系の経路
------------------

中心は ``annealing_ir`` です（kind 順 → source / target、計 24）。

.. list-table::
   :header-rows: 1
   :widths: 24 24 16 36

   * - source
     - target
     - kind
     - メモ
   * - amplify
     - annealing_ir
     - lossless
     -
   * - amplify
     - qubo
     - lossless
     -
   * - annealing_input
     - annealing_ir
     - lossless
     -
   * - annealing_ir
     - amplify
     - lossless
     -
   * - annealing_ir
     - annealing_input
     - lossless
     -
   * - annealing_ir
     - dimod_bqm
     - lossless
     -
   * - annealing_ir
     - ising
     - lossless
     -
   * - annealing_ir
     - pyqubo
     - lossless
     -
   * - annealing_ir
     - qubo
     - lossless
     - Annealing canonical
   * - annealing_ir
     - sympy
     - lossless
     -
   * - dimod_bqm
     - annealing_ir
     - lossless
     -
   * - dimod_bqm
     - qubo
     - lossless
     -
   * - ising
     - annealing_ir
     - lossless
     -
   * - ising
     - qubo
     - lossless
     -
   * - pulp
     - annealing_ir
     - lossless
     -
   * - pyqubo
     - annealing_ir
     - lossless
     -
   * - pyqubo
     - qubo
     - lossless
     -
   * - qubo
     - amplify
     - lossless
     -
   * - qubo
     - annealing_ir
     - lossless
     -
   * - qubo
     - dimod_bqm
     - lossless
     -
   * - qubo
     - ising
     - lossless
     -
   * - sympy
     - annealing_ir
     - lossless
     -
   * - annealing_ir
     - pulp
     - problem_level
     - 問題依存
   * - networkx
     - qubo
     - problem_level
     - 辺→二次項（問題依存）

Gate 系の経路
-------------

中心は ``qd_algorithm_ir`` です（kind 順 → source / target、計 15）。

.. list-table::
   :header-rows: 1
   :widths: 24 24 16 36

   * - source
     - target
     - kind
     - メモ
   * - gate_input
     - qd_algorithm_ir
     - lossless
     -
   * - openqasm2
     - qd_algorithm_ir
     - lossless
     -
   * - openqasm2
     - qiskit
     - lossless
     -
   * - pennylane_tape
     - qd_algorithm_ir
     - lossless
     -
   * - qd_algorithm_ir
     - gate_input
     - lossless
     -
   * - qd_algorithm_ir
     - openqasm2
     - lossless
     -
   * - qd_algorithm_ir
     - pennylane_tape
     - lossless
     -
   * - qd_algorithm_ir
     - qiskit
     - lossless
     - Gate IR からの書き出し
   * - qiskit
     - openqasm2
     - lossless
     -
   * - qiskit
     - qd_algorithm_ir
     - lossless
     - Gate IR への取り込み
   * - openqasm3
     - qd_algorithm_ir
     - approximate
     - サブセットのみ
   * - openqasm3
     - qiskit
     - approximate
     - サブセットのみ
   * - qd_algorithm_ir
     - openqasm3
     - approximate
     - サブセットのみ
   * - qiskit
     - openqasm3
     - approximate
     - サブセットのみ
   * - qir
     - qd_algorithm_ir
     - unsupported
     -

横断・境界の経路
----------------

領域をまたぐ、または境界そのものを示す経路です（計 3）。

.. list-table::
   :header-rows: 1
   :widths: 24 24 16 36

   * - source
     - target
     - kind
     - メモ
   * - problem
     - qubo
     - problem_level
     - 問題依存の翻訳
   * - annealing
     - gate
     - unsupported
     - 任意相互変換は不可（問題レベル翻訳を使う）
   * - gate
     - annealing
     - unsupported
     - 任意回路→QUBO は不可

要点
----

- 経路のどこかに近似変換があれば、全体を無損失とは報告しません
- 定数項ドロップなど意味が変わる変換は、既定で安全側に拒否できます
- Gate ↔ Annealing の任意相互変換は unsupported です

詳細はリポジトリ内 ``docs/guides/conversion-graph.md`` と
``docs/architecture/interoperability.md`` を参照してください。

コードで確認する
----------------

.. code-block:: python

   from qudas.exchange import list_capabilities

   for c in list_capabilities():
       if c["kind"] != "lossless":
           print(c["kind"], c["source"], "->", c["target"])

関連実装: ``qudas.model.graph`` / ``qudas.exchange``

関連: :doc:`../guides/switch_sdk` / :doc:`../guides/api_examples`

.. autofunction:: qudas.exchange.check_conversion
.. autofunction:: qudas.exchange.list_capabilities
