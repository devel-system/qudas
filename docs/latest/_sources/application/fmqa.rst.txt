FMQA Application
================

いつ使うか
----------

ブラックボックスな二値最適化（特徴選択・設計変数など）を、代理モデル経由で解きたいとき。

制限
----

- 任意 Python Callable の評価関数は JSON Pipeline に保存できません
- 永続化には ``evaluator_spec`` または登録済み ``evaluator_id`` を使います

代表例（FeatureSelection・コア経路）
------------------------------------

.. code-block:: python

   import numpy as np
   from qudas.applications import FeatureSelection

   X = np.random.RandomState(0).randn(20, 4)
   y = X[:, 0] - 0.5 * X[:, 1]
   out = FeatureSelection(
       features=X,
       targets=y,
       constraints={"max_features": 2},
       run_classical_baseline=False,
   ).solve(sampler="random_search", max_iterations=3, seed=0)
   print(out["selected_features"], out["selected_indices"])

実行結果の例::

   ['feat_0', 'feat_1'] [0, 1]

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
