Problem
=======

SDK 非依存の最適化問題表現です。Application の ``to_problem`` と
Algorithm の入力の接点になります。

本線との関係
------------

- **最初の一歩（本線）**: 業務 dict → Application Adapter
  （:doc:`../guides/install` / :doc:`../application/index`）
- **このページ（副線）**: Algorithm や ``solve(problem, ...)`` を直接書くとき

Adapter を使うと、内部で Problem が作られます。普段は Problem を手で組む必要はありません。

いつ触るか
----------

- ``ClassicalExact().run(problem)`` や ``solve(problem, ...)`` で解くとき
- 複数 Algorithm を同じ Problem で比較するとき（:doc:`../guides/compare_algorithms`）
- 独自 Algorithm を試すとき（:doc:`../guides/extend`）

代表例（Algorithm 直叩き）
--------------------------

.. code-block:: python

   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = ClassicalExact().run(problem)
   print(result.status, result.problem_objective, result.solution)

実行結果の例::

   ok 2.0 {'x0': 1, 'x1': 0, 'x2': 0}

主な Problem（抜粋）
--------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - クラス
     - 用途の目安
   * - ``MaxCutProblem``
     - グラフ分割・カット
   * - ``KnapsackProblem``
     - 容量つき割当
   * - ``TSPProblem``
     - 巡回ルート
   * - ``BlackBoxBinaryProblem``
     - ブラックボックス二値最適化（FMQA 等）
   * - ``GroverSearchProblem`` 等
     - 振幅増幅・探索系

対応関係は Application Catalog / Algorithm の ``compatible_problems`` も参照してください
（:doc:`../guides/catalog` / :doc:`../algorithm/catalog`）。

関連: :doc:`../application/index` / :doc:`../algorithm/index` / :doc:`../guides/start_from_problem`
