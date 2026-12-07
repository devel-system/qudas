Algorithm
=========

Problem を受け取り、共通の ``QdExperimentResult`` を返す解法層です。
文字列 ID（例: ``"classical.exact"``）とクラス API の両方を使えます。

ガイド: :doc:`../guides/compare_algorithms` / :doc:`../guides/switch_sdk` / :doc:`../guides/extend`

本線は Application Adapter（:doc:`../guides/install` / :doc:`../application/index`）です。
Problem を直接扱うのは Algorithm 層の副線です（:doc:`../problem/index`）。

代表例（ClassicalExact）
------------------------

.. code-block:: python

   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = ClassicalExact().run(problem)
   print(result.status, result.problem_objective, result.solution)

実行結果の例::

   ok 2.0 {'x0': 1, 'x1': 0, 'x2': 0}

一覧は :doc:`catalog` を参照してください。各ページの autodoc ``Examples`` にも
``status`` だけでなく目的値・解などの実値を載せています。

.. toctree::
   :maxdepth: 1

   catalog
   classical_annealing
   gate
   fmqa
   amplitude_amplification
