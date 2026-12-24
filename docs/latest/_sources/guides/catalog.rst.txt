カタログの見方
==============

目的
----

実装済み・部分対応・未実装を、コードを書く前に確認します。

使い方
------

.. code-block:: python

   from qudas.api import catalog

   cat = catalog()
   app_ids = [a["adapter_id"] for a in cat["application_catalog"]]
   alg_ids = [a["algorithm_id"] for a in cat["algorithm_catalog"]]
   print("maxcut.network_partition" in app_ids)
   print("classical.exact" in alg_ids)
   print(len(cat["partial_or_unimplemented"]) >= 1)
   print(cat["partial_or_unimplemented"][0]["id"])

実行結果の例::

   True
   True
   True
   iqae.noisy_hardware_statistical_guarantee

Application 一覧の別入口:

.. code-block:: python

   from qudas.application import list_application_adapters

   for a in list_application_adapters()[:3]:
       print(a["adapter_id"], "->", a["problem_id"])

実行結果の例（先頭数件）::

   classification.quantum_kernel -> quantum_kernel
   clustering.quantum_kernel -> quantum_kernel
   fmqa.design_optimization -> blackbox_binary

見方のコツ
----------

- ``application_catalog`` / ``algorithm_catalog`` … 利用を想定した入口
- ``compatible_problems`` / ``supported_backends`` … 切替できる範囲
- ``problems`` / ``metrics`` … Problem・指標の登録一覧（ドキュメント一覧は下記）
- ``partial_or_unimplemented`` … 未実装や条件付きを明示した項目（無いものとして扱わない）

ドキュメント上の一覧（コードを書かずに確認する）:

- Application: :doc:`../application/catalog`
- Algorithm: :doc:`../algorithm/catalog`
- Problem: :doc:`../problem/index`
- Metrics: :doc:`../result/metrics`
- QuData 変換: :doc:`../qudata/index`
- Conversion Graph: :doc:`../framework/conversion`

次のステップ
------------

- 実問題から始める: :doc:`start_from_problem`
- Application API: :doc:`../application/index`
