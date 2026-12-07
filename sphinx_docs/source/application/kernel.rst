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
