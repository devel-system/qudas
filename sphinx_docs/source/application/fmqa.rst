FMQA Application
================

いつ使うか
----------

ブラックボックスな二値最適化（特徴選択・設計変数など）を、代理モデル経由で解きたいとき。

制限
----

- 任意 Python Callable の評価関数は JSON Pipeline に保存できません
- 永続化には ``evaluator_spec`` または登録済み ``evaluator_id`` を使います

API
---

.. autoclass:: qudas.application.fmqa_app.FeatureSelection
   :members:
   :undoc-members:

.. autoclass:: qudas.application.fmqa_app.FeatureSelectionAdapter
   :members:
   :show-inheritance:

.. autoclass:: qudas.application.fmqa_app.BinaryDesignOptimization
   :members:
   :undoc-members:

.. autoclass:: qudas.application.fmqa_app.BinaryDesignOptimizationAdapter
   :members:
   :show-inheritance:

.. automodule:: qudas.application.fmqa_evaluators
   :members:
   :undoc-members:

関連 Algorithm: :doc:`../algorithm/fmqa`
