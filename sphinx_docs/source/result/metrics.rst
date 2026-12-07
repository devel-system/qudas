Metrics と Contract
===================

型付き指標と、3 階層 I/O の Contract です。意味の違う指標の比較は拒否します。

代表指標（抜粋）
----------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 入口
     - 用途の目安
   * - ``metrics.problem_objective``
     - 問題の目的値（最大化 / 最小化は sense で扱う）
   * - ``metrics.feasibility``
     - 実行・解が実行可能か
   * - ``metrics.minimized_energy``
     - エネルギー系（目的値と混同しない）
   * - ``metrics.list_metrics()``
     - 登録済み指標の一覧

比較・可視化の手順は :doc:`../guides/compare_algorithms` と :doc:`index` を参照してください。

API
---

.. automodule:: qudas.metrics.spec
   :members:
   :undoc-members:

.. automodule:: qudas.metrics.builtins
   :members:
   :undoc-members:

.. autoclass:: qudas.core.contract.DataContract
   :members:
   :undoc-members:

.. autoclass:: qudas.core.contract.StepIOContract
   :members:
   :undoc-members:

.. autoclass:: qudas.application.base.ApplicationAdapter
   :members:
   :undoc-members:
