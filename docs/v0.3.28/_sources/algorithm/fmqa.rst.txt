FMQA Algorithm
==============

いつ使うか
----------

ブラックボックス評価を、Factorization Machine の代理モデル経由で最適化したいとき。
Application 層の FeatureSelection / BinaryDesignOptimization から再利用されます。

代表例 (random_search, コア経路)
--------------------------------

.. code-block:: python

   from qudas.algorithms import FMQA
   from qudas.problem import BlackBoxBinaryProblem

   problem = BlackBoxBinaryProblem(
       num_variables=4,
       evaluator=lambda x: -sum(x),
   )
   result = FMQA(
       latent_dim=2, max_iterations=3, sampler="random_search", seed=0
   ).run(problem)
   print(result.status, result.problem_objective, result.solution["best_binary"])

実行結果の例::

   ok -4.0 [1, 1, 1, 1]

API
---

.. autoclass:: qudas.algorithms.fmqa.FMQA
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: qudas.algorithms.fmqa.FactorizationMachineSurrogate
   :members:
   :undoc-members:

.. autofunction:: qudas.algorithms.fmqa.run_fmqa
