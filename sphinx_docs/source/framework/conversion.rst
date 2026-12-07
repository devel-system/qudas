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

代表経路（抜粋）
----------------

``list_capabilities()`` が返す経路の一部です（全体は約 40 本）。

.. list-table::
   :header-rows: 1
   :widths: 22 22 16 40

   * - source
     - target
     - kind
     - メモ
   * - annealing_ir
     - qubo / dimod_bqm / ising
     - lossless
     - Annealing canonical 周辺
   * - qubo
     - annealing_ir / dimod_bqm / ising
     - lossless
     - 相互変換
   * - qiskit
     - qd_algorithm_ir
     - lossless
     - Gate IR への取り込み
   * - qd_algorithm_ir
     - qiskit
     - lossless
     - Gate IR からの書き出し
   * - openqasm3
     - qiskit / qd_algorithm_ir
     - approximate
     - サブセットのみ
   * - networkx
     - qubo
     - problem_level
     - 辺→二次項（問題依存）
   * - gate
     - annealing
     - unsupported
     - 任意回路→QUBO は不可
   * - annealing
     - gate
     - unsupported
     - 問題レベル翻訳（例: QAOA）を使う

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
