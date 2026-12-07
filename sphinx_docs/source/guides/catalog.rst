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
   print([a["adapter_id"] for a in cat["application_catalog"]])
   print([a["algorithm_id"] for a in cat["algorithm_catalog"]])
   print([item["id"] for item in cat["partial_or_unimplemented"]])

見方のコツ
----------

- ``application_catalog`` / ``algorithm_catalog`` … 利用を想定した入口
- ``compatible_problems`` / ``supported_backends`` … 切替できる範囲
- ``partial_or_unimplemented`` … 未実装や条件付きを明示した項目（無いものとして扱わない）

Application 一覧の別入口:

.. code-block:: python

   from qudas.application import list_application_adapters

   for a in list_application_adapters():
       print(a["adapter_id"], "->", a["problem_id"])

次のステップ
------------

- 実問題から始める: :doc:`start_from_problem`
- Application API: :doc:`../application/index`
