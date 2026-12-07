量子カーネル Application
========================

いつ使うか
----------

特徴量から教師あり分類やクラスタリングを行い、古典 RBF などと比較したいとき。
Algorithm 層の ``QuantumKernel`` を再利用します。

制限
----

- 学習済み SVM 重みの pickle 保存はしません（Pipeline 再実行で再学習）
- テストカーネルへの無条件な PSD 射影は行いません

代表例（分類・Gate SDK が必要）
--------------------------------

.. code-block:: python

   from qudas.applications import QuantumKernelClassification

   out = QuantumKernelClassification(
       X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
       y_train=[0, 0, 1, 1],
       X_test=[[0.15, 0.15], [2.45, 2.4]],
       y_test=[0, 1],
   ).solve(backend="pennylane", execution_mode="exact")
   print(out["predicted_labels"])

実行結果の例::

   [0, 1]

API
---

.. autoclass:: qudas.application.classification.QuantumKernelClassification
   :members:
   :undoc-members:

.. autoclass:: qudas.application.classification.QuantumKernelClassificationAdapter
   :members:
   :show-inheritance:

.. autoclass:: qudas.application.clustering.QuantumKernelClustering
   :members:
   :undoc-members:

.. autoclass:: qudas.application.clustering.QuantumKernelClusteringAdapter
   :members:
   :show-inheritance:
