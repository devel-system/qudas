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

実装済み一覧
------------

``PROBLEM_REGISTRY`` に登録されている Problem です（``problem_id`` 昇順）。
ドキュメント上で対応範囲を確認するための一覧です。

.. list-table::
   :header-rows: 1
   :widths: 28 32 22 40

   * - problem_id
     - クラス
     - problem_kind
     - 用途の目安
   * - ``amplitude_estimation``
     - ``AmplitudeEstimationProblem``
     - probability_estimation
     - 事象確率・リスク推定（IQAE 等）
   * - ``blackbox_binary``
     - ``BlackBoxBinaryProblem``
     - blackbox_binary
     - ブラックボックス二値最適化（FMQA 等）
   * - ``grover_search``
     - ``GroverSearchProblem``
     - search
     - 振幅増幅・実行可能解探索
   * - ``hamiltonian``
     - ``HamiltonianProblem``
     - hamiltonian
     - 基底状態推定（VQE 等）
   * - ``knapsack``
     - ``KnapsackProblem``
     - optimization
     - 容量つき割当
   * - ``maxcut``
     - ``MaxCutProblem``
     - optimization
     - グラフ分割・カット
   * - ``quantum_kernel``
     - ``QuantumKernelProblem``
     - kernel
     - 量子カーネル分類・クラスタリング
   * - ``tsp``
     - ``TSPProblem``
     - optimization
     - 巡回ルート

共通基底（レジストリ外）: ``QdProblem`` / ``OptimizationProblem`` /
``BinaryOptimizationProblem``（``problem_id="binary_optimization"``。
組合せ系 Algorithm の ``compatible_problems`` に含まれる）。

対応関係は Application Catalog / Algorithm の ``compatible_problems`` も参照してください
（:doc:`../guides/catalog` / :doc:`../algorithm/catalog` /
:doc:`../application/catalog`）。

関連: :doc:`../application/index` / :doc:`../algorithm/index` / :doc:`../guides/start_from_problem`
