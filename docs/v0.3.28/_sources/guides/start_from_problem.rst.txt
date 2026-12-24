実問題から始める
================

目的
----

業務データ（dict）から Application を起動し、SDK 非依存の出力を得る流れを掴みます。
個別 Application の詳細と API は :doc:`../application/index` にあります。

考え方
------

1. Application Input を用意する（グラフ、制約、観測など）
2. Adapter または高レベルクラスで Problem へ変換し、Algorithm を実行する
3. Application Output（グループ分け、確率、割当など）を受け取る

入力を変えずに Algorithm だけ差し替えられることが、Qudas の主な利点です。

代表例（MaxCut）
----------------

.. code-block:: python

   from qudas.application import MaxCutNetworkPartitionAdapter

   adapter = MaxCutNetworkPartitionAdapter()
   app_input = {
       "nodes": ["web", "api", "db", "cache"],
       "edges": [
           {"u": "web", "v": "api", "weight": 3.0},
           {"u": "api", "v": "db", "weight": 2.0},
           {"u": "db", "v": "cache", "weight": 1.0},
           {"u": "cache", "v": "web", "weight": 2.0},
       ],
   }
   out = adapter.execute(app_input, "classical.exact")
   print(out["groups"], out["cut_value"])

実行結果の例::

   {'group_a': ['api', 'cache'], 'group_b': ['web', 'db']} 8.0

同じ ``app_input`` のまま Algorithm ID やインスタンスだけ差し替えられます。

Algorithm 層だけを直接触る場合は :doc:`../problem/index` を参照してください
（本線は上記の Adapter です）。

引数パターン
------------

- Adapter 系（MaxCut / Knapsack / TSP）: ``execute(app_input, algorithm, **params)``
  - ``constraint_mode`` は Adapter 側で消費、残りは Algorithm へ転送
- 高レベル ``solve`` 系（Boolean / Probability / VQE / Kernel / FMQA）:
  - ``algorithm is None`` のとき ``**params`` が対応 Algorithm コンストラクタへ渡る
  - 例: ``app.solve(backend="pennylane", seed=0)``

詳細な呼び出し契約は各 Application クラス / ``execute`` / ``solve`` の docstring
（``Examples``）を見てください。

用途別の入口
------------

- 組合せ最適化（MaxCut / Knapsack / TSP）: :doc:`../application/combinatorial`
- 確率・リスク: :doc:`../application/probability`
- 量子カーネル: :doc:`../application/kernel`
- VQE: :doc:`../application/vqe`
- FMQA: :doc:`../application/fmqa`
- Boolean / 業務制約探索: :doc:`../application/boolean`
- 例の読み方: :doc:`api_examples`
