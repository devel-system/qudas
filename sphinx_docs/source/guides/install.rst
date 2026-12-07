インストールと最短実行
======================

目的
----

コアだけの環境で、Problem を一つ解けるところまで進みます。
ゲートやアニーリングの SDK は、後から extra で足せます。

インストール
------------

.. code-block:: bash

   pip install qudas                 # コア（numpy + matplotlib）
   pip install "qudas[annealing]"    # 変換 + アニーリング実行
   pip install "qudas[gate]"         # Qiskit ベースのゲート実行
   pip install "qudas[pennylane]"    # PennyLane 相互運用
   pip install "qudas[all]"          # まとめて導入（全組合せが無条件成立するとは限らない）

変換だけ使いたい場合も、現状の変換用依存は ``annealing`` extra に含まれます。

Amplify を Qiskit と同じプロセスで使う場合は ``amplify<1.7`` を守ってください。
Amplify 1.7.2 以降は、同一プロセスで Qiskit と併用するとネイティブ segfault することがあります。

最短実行
--------

コア依存だけで動く例です。返り値の形（status / 目的値 / 解）を確認してください。

.. code-block:: python

   from qudas.api import solve
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = solve(problem, "classical.exact")
   print(result.status, result.problem_objective, result.solution)

実行結果の例::

   ok 2.0 {'x0': 1, 'x1': 0, 'x2': 0}

業務入力の検証や Application 層は、次のガイドへ進んでください。
引数パターンの詳細は API docstring（``Examples``）を見てください。

次のステップ
------------

- 3 階層の考え方: :doc:`three_layer`
- 何が使えるか確認: :doc:`catalog`
- 業務データから始める: :doc:`start_from_problem`
