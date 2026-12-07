SDK を切り替える
================

目的
----

Application Input や Algorithm の使い方を保ったまま、Gate 系の実行 SDK を
``backend=`` で切り替えます。よく使う使い方の一つです。

代表例（書き方）
----------------

.. code-block:: python

   from qudas.algorithms import QAOA

   qiskit_algorithm = QAOA(p=2, shots=1024, backend="qiskit")
   pennylane_algorithm = QAOA(p=2, shots=1024, backend="pennylane")
   print(qiskit_algorithm.backend, pennylane_algorithm.backend)

実行結果の例::

   qiskit pennylane

Application 側では、同じ業務入力に対して Algorithm オブジェクト（または ID）を
差し替えるだけで比較できます（:doc:`start_from_problem` /
:doc:`compare_algorithms`）。

他の渡し方
----------

- 高レベル ``solve``: ``app.solve(backend="pennylane", ...)`` のように kwargs で渡す
- Adapter ``execute``: ``adapter.execute(app_input, "qaoa.qiskit", backend="pennylane")``

詳しい引数の例は、各 Application / Algorithm の docstring（Examples）を見てください。

移植のしやすさと数値の一致は別
------------------------------

書き方をほとんど変えずに SDK を切り替えられることは、v0.3.x で確認されています。
一方、有限 shots の変分最適化では、同一 seed でも最終の目的関数値が
SDK 間で一致しないことがあります（評価例では Qiskit 側と PennyLane 側で異なる値）。

厳密には次を分けて考えます（v0.4 で Contract として整理する方針。詳細は
:doc:`roadmap_v04`）。

- 回路の数学的同値性（同じパラメータなら同じ状態・期待値か）
- 統計的同値性（shots 実行の分布が整合するか）
- 最適化結果の再現性（最終解・収束まで一致するか）

境界
----

- Gate ↔ Annealing の任意変換は unsupported です
- 未導入の SDK を指定した場合は、曖昧に成功せず明示エラーになります

形式変換だけなら ``qudas.exchange.check_conversion`` /
:doc:`../framework/conversion` と :doc:`../qudata/index` を参照してください。

関連: :doc:`when_to_use` / :doc:`../framework/index` / :doc:`../algorithm/gate` / :doc:`api_examples`
