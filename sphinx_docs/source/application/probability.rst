確率・リスク Application
========================

いつ使うか
----------

故障・欠品・損失などの事象確率や、閾値超過リスクを IQAE などで推定したいとき。

制限
----

- VaR / CVaR の公開範囲は実装と Catalog の ``unsupported_metrics`` に従います
- 統計保証は理想的な測定モデルを前提とする場合があります（実機雑音は別問題）

API
---

.. autoclass:: qudas.application.probability.ProbabilityEstimation
   :members:
   :undoc-members:

.. autoclass:: qudas.application.probability.ProbabilityEstimationAdapter
   :members:
   :show-inheritance:
