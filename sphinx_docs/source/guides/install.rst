インストールと最短実行
======================

目的
----

コアだけの環境で、Application から一つ実行できるところまで進みます。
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

Optional SDK の版
-----------------

相手 SDK の版は次の 3 層で扱います。全 SDK のパッチ版表はガイド前面に常設しません。

- **Declared（正）:** リポジトリの ``pyproject.toml`` extras
- **Hazard:** pip だけでは伝わらない衝突（下記 Amplify × Qiskit）
- **Verified:** ``docs/compatibility/python-support-audit-v0328.md`` の代表環境

方針の要約と Declared の一覧表は
``docs/compatibility/optional-sdk-versions.md`` を参照してください。
v0.4 では実行再現 Contract の一部として、結果側に SDK・版を記録する方針です
（:doc:`roadmap_v04`）。

Amplify を Qiskit と同じプロセスで使う場合は ``amplify<1.7`` を守ってください。
Amplify 1.7.2 以降は、同一プロセスで Qiskit と併用するとネイティブ segfault することがあります。

最短実行
--------

トップページや Application と同じ本線です。業務入力（dict）から Adapter で実行します。

.. code-block:: python

   from qudas.application import MaxCutNetworkPartitionAdapter
   from qudas.algorithms import ClassicalExact

   app_input = {
       "nodes": ["a", "b", "c"],
       "edges": [
           {"u": "a", "v": "b"},
           {"u": "b", "v": "c"},
           {"u": "c", "v": "a"},
       ],
   }
   out = MaxCutNetworkPartitionAdapter().execute(app_input, ClassicalExact())
   print(out["cut_value"], out["groups"])

実行結果の例::

   2.0 {'group_a': ['b', 'c'], 'group_b': ['a']}

Algorithm 層だけを直接触る場合は ``MaxCutProblem`` と ``solve`` /
``ClassicalExact().run`` も使えます（:doc:`../problem/index` /
:doc:`../algorithm/index`）。最初の一歩は上記の Adapter を推奨します。

詳しい引数の例は API docstring（``Examples``）を見てください。

次のステップ
------------

- 3 階層の考え方: :doc:`three_layer`
- 何が使えるか確認: :doc:`catalog`
- 業務データから始める: :doc:`start_from_problem`
