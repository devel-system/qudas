FMQA Algorithm
==============

いつ使うか
----------

ブラックボックス評価を、Factorization Machine の代理モデル経由で最適化したいとき。
Application 層の FeatureSelection / BinaryDesignOptimization から再利用されます。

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
