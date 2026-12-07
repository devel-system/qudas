SDK を切り替える
================

目的
----

Application Input を保ったまま、Gate 系 Algorithm の ``backend=`` だけを切り替えます。

例
--

.. code-block:: python

   import importlib.util

   from qudas.algorithms import AmplitudeAmplification
   from qudas.applications import BooleanFeasibilitySearch

   app = BooleanFeasibilitySearch(
       num_variables=3,
       oracle_spec={"kind": "cnf", "clauses": [[1, 2], [-1, 3]]},
   )
   for backend, module in (("pennylane", "pennylane"), ("qiskit", "qiskit_aer")):
       if importlib.util.find_spec(module) is None:
           print("skip", backend)
           continue
       out = app.solve(
           AmplitudeAmplification(backend=backend, execution_mode="exact", seed=3)
       )
       print(backend, out["found"], out["assignment"])

境界
----

- Gate ↔ Annealing の任意変換は unsupported です
- 未導入の SDK を指定した場合は、曖昧に成功せず明示エラーになります
- 移植が容易であることと、有限ショット最適化の数値一致は別問題です

関連: :doc:`../framework/index` / :doc:`../algorithm/gate`
