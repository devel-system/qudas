確率・リスク Application
========================

いつ使うか
----------

故障・欠品・損失などの事象確率や、閾値超過リスクを IQAE などで推定したいとき。

制限
----

- VaR / CVaR の公開範囲は実装と Catalog の ``unsupported_metrics`` に従います
- 統計保証は理想的な測定モデルを前提とする場合があります（実機雑音は別問題）

代表例（Gate SDK が必要）
--------------------------

.. code-block:: python

   from qudas.applications import ProbabilityEstimation

   out = ProbabilityEstimation(
       outcomes=[
           {"label": "ok", "probability": 0.8, "is_event": False},
           {"label": "fault", "probability": 0.2, "is_event": True},
       ],
       domain="failure_probability",
   ).solve(backend="pennylane", epsilon=0.05, shots=100, seed=42)
   print(out["estimated_probability"])

実行結果の例::

   0.2

API
---

.. autoclass:: qudas.application.probability.ProbabilityEstimation
   :members:
   :undoc-members:

.. autoclass:: qudas.application.probability.ProbabilityEstimationAdapter
   :members:
   :show-inheritance:
