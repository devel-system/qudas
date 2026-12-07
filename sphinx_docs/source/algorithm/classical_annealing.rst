Classical / Annealing Algorithm
===============================

いつ使うか
----------

Exact や古典サンプリング、シミュレーテッドアニーリングでベースラインを取りたいとき。
Application 比較の対照群としても使います。

代表例（ClassicalExact）
------------------------

.. code-block:: python

   from qudas.algorithms import ClassicalExact
   from qudas.problem import MaxCutProblem

   result = ClassicalExact().run(
       MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   )
   print(result.status, result.problem_objective, result.solution)

実行結果の例::

   ok 2.0 {'x0': 1, 'x1': 0, 'x2': 0}

``DimodExact`` / ``SimulatedAnnealing`` も同じ Problem で ``problem_objective`` と
``solution`` が得られます（dimod / neal が必要）。

API
---

.. autoclass:: qudas.algorithms.solvers.ClassicalExact
   :members:
   :show-inheritance:

.. autoclass:: qudas.algorithms.solvers.DimodExact
   :members:
   :show-inheritance:

.. autoclass:: qudas.algorithms.solvers.SimulatedAnnealing
   :members:
   :show-inheritance:
