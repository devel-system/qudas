VQE Application
===============

いつ使うか
----------

Pauli ハミルトニアンの基底状態エネルギーを、業務寄りの入口から推定したいとき。

代表例（Gate SDK が必要）
--------------------------

.. code-block:: python

   from qudas.applications import VQEGroundState

   out = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8}).solve(
       backend="pennylane", expectation_mode="exact", max_iter=20, seed=0
   )
   print(out["estimated_ground_energy"])

実行結果の例::

   -1.0

API
---

.. autoclass:: qudas.application.vqe_app.VQEGroundState
   :members:
   :undoc-members:

.. autoclass:: qudas.application.vqe_app.VQEGroundStateAdapter
   :members:
   :show-inheritance:

関連 Algorithm: :doc:`../algorithm/gate`
