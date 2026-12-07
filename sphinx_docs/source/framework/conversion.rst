Conversion Graph と意味保存
============================

いつ使うか
----------

形式どうしの変換可否を探し、lossless / approximate / unsupported を明示したまま変換したいとき。

流れ
----

1. ``check_conversion(source, target)`` で変換の可否と保証レベルを確認する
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

Annealing・Gate の分け方
------------------------

``list_capabilities()`` が返す変換は、次の区分に分かれます（計 42）。
ドキュメント上で対応範囲を確認するための一覧です。

形式 ID の種類（混同しない）:

- **Qudas の IR / ラッパ**: ``annealing_ir``（``QdAnnealingIR``）、``annealing_input``、
  ``qd_algorithm_ir``、``gate_input``
- **中間 dict（クラス名ではない）**: ``qubo``、``ising``
  （Conversion が扱う dict 形。``qubo`` は ``QdAnnealingIR(qubo=...)`` に渡せる形、
  ``ising`` は ``linear`` / ``quadratic`` / ``offset`` / ``vartype="SPIN"``）
- **外部 SDK・ライブラリ**: ``dimod_bqm``、``amplify``、``qiskit``、``networkx`` など

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - 区分
     - 中心（Qudas IR）
     - 主な形式 ID
   * - Annealing
     - ``annealing_ir``
     - 中間 dict: ``qubo``, ``ising`` ／ 外部: ``dimod_bqm``, ``amplify``, ``pulp``, ``pyqubo``, ``sympy``, ``networkx``
   * - Gate
     - ``qd_algorithm_ir``
     - Qudas: ``gate_input`` ／ 外部: ``qiskit``, ``openqasm2``, ``openqasm3``, ``pennylane_tape``, ``qir``
   * - 横断・境界
     - （なし）
     - ``gate`` ↔ ``annealing`` は unsupported。``problem`` → ``qubo`` は problem_level

Annealing 側の変換一覧
----------------------

中心は ``annealing_ir``（``QdAnnealingIR``）です（kind 順 → source / target、計 24）。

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
     - 外部 → Qudas IR
   * - amplify
     - qubo
     - lossless
     - 外部 → 中間 dict
   * - annealing_input
     - annealing_ir
     - lossless
     - Qudas ラッパ → IR
   * - annealing_ir
     - amplify
     - lossless
     - Qudas IR → 外部
   * - annealing_ir
     - annealing_input
     - lossless
     - Qudas IR → ラッパ
   * - annealing_ir
     - dimod_bqm
     - lossless
     - Qudas IR → 外部
   * - annealing_ir
     - ising
     - lossless
     - Qudas IR → 中間 dict
   * - annealing_ir
     - pyqubo
     - lossless
     - Qudas IR → 外部
   * - annealing_ir
     - qubo
     - lossless
     - Qudas IR → 中間 dict（Annealing の正本からの取り出し）
   * - annealing_ir
     - sympy
     - lossless
     - Qudas IR → 外部
   * - dimod_bqm
     - annealing_ir
     - lossless
     - 外部 → Qudas IR
   * - dimod_bqm
     - qubo
     - lossless
     - 外部 → 中間 dict
   * - ising
     - annealing_ir
     - lossless
     - 中間 dict → Qudas IR
   * - ising
     - qubo
     - lossless
     - 中間 dict 同士
   * - pulp
     - annealing_ir
     - lossless
     - 外部 → Qudas IR
   * - pyqubo
     - annealing_ir
     - lossless
     - 外部 → Qudas IR
   * - pyqubo
     - qubo
     - lossless
     - 外部 → 中間 dict
   * - qubo
     - amplify
     - lossless
     - 中間 dict → 外部
   * - qubo
     - annealing_ir
     - lossless
     - 中間 dict → Qudas IR
   * - qubo
     - dimod_bqm
     - lossless
     - 中間 dict → 外部
   * - qubo
     - ising
     - lossless
     - 中間 dict 同士
   * - sympy
     - annealing_ir
     - lossless
     - 外部 → Qudas IR
   * - annealing_ir
     - pulp
     - problem_level
     - 線形サブセットのみ（問題依存）
   * - networkx
     - qubo
     - problem_level
     - 辺→二次項（問題依存）→ 中間 dict

Gate 側の変換一覧
-----------------

中心は ``qd_algorithm_ir``（``QdAlgorithmIR``）です（kind 順 → source / target、計 15）。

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
     - Qudas ラッパ → IR
   * - openqasm2
     - qd_algorithm_ir
     - lossless
     - 外部 → Qudas IR
   * - openqasm2
     - qiskit
     - lossless
     - 外部同士
   * - pennylane_tape
     - qd_algorithm_ir
     - lossless
     - 外部 → Qudas IR
   * - qd_algorithm_ir
     - gate_input
     - lossless
     - Qudas IR → ラッパ
   * - qd_algorithm_ir
     - openqasm2
     - lossless
     - Qudas IR → 外部
   * - qd_algorithm_ir
     - pennylane_tape
     - lossless
     - Qudas IR → 外部
   * - qd_algorithm_ir
     - qiskit
     - lossless
     - Qudas IR → 外部
   * - qiskit
     - openqasm2
     - lossless
     - 外部同士
   * - qiskit
     - qd_algorithm_ir
     - lossless
     - 外部 → Qudas IR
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
     - アダプタ契約のみ（パーサなし）

横断・境界の変換一覧
--------------------

区分をまたぐ、または境界そのものを示す変換です（計 3）。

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
     - Problem → 中間 dict（問題依存）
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

- 変換のどこかに近似があれば、全体を無損失とは報告しません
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
