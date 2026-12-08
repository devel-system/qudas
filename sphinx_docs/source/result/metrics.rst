Metrics と Contract
===================

型付き指標と、3 階層 I/O の Contract です。意味の違う指標の比較は拒否します。

実装済み一覧
------------

``metrics.list_metrics()`` / ``catalog()["metrics"]`` が返す登録済み指標です
（``metric_id`` 昇順）。ドキュメント上で対応範囲を確認するための一覧です。

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - metric_id（``metrics.<id>``）
     - direction
     - 用途の目安
   * - ``absolute_estimation_error``
     - minimize
     - 確率推定と厳密値の絶対誤差
   * - ``anneal_time``
     - minimize
     - アニーリング実時間（ゲート QPU 時間と混同しない）
   * - ``blackbox_evaluations``
     - minimize
     - ブラックボックス評価の総呼び出し回数
   * - ``circuit_depth``
     - minimize
     - ゲート回路の深さ
   * - ``classical_optimize_time``
     - minimize
     - 古典最適化・パラメータ更新時間
   * - ``classification_accuracy``
     - maximize
     - 教師あり分類の正解率
   * - ``classification_f1``
     - maximize
     - 教師あり分類の Macro F1
   * - ``compile_time``
     - minimize
     - 回路コンパイル／トランスパイル時間
   * - ``estimation_error_bound``
     - minimize
     - IQAE 信頼区間の半幅（目的関数と混同しない）
   * - ``feasibility``
     - maximize
     - 制約充足可否
   * - ``fm_qubo_mismatch``
     - minimize
     - FM 代理モデルと QUBO エネルギーの最大誤差
   * - ``gate_count``
     - minimize
     - ゲート総数
   * - ``kernel_alignment``
     - neutral
     - 量子カーネルと古典基準のコサイン類似度
   * - ``kernel_min_eigenvalue``
     - maximize
     - カーネル行列の最小固有値（PSD 診断）
   * - ``kernel_psd_delta``
     - minimize
     - 負固有値違反量（0 なら PSD）
   * - ``minimized_energy``
     - minimize
     - QUBO / Ising 等の最小化エネルギー（``problem_objective`` と分離）
   * - ``num_qubits``
     - minimize
     - 量子ビット数
   * - ``num_reads``
     - neutral
     - アニーリング読取り回数（``shots`` と無条件同一視しない）
   * - ``num_variables``
     - neutral
     - 決定変数数
   * - ``oracle_queries``
     - minimize
     - 振幅推定のオラクル総呼び出し回数
   * - ``problem_objective``
     - problem_sense
     - 元問題の目的値（sense に応じて最大化／最小化）
   * - ``qpu_time``
     - minimize
     - 量子デバイス実行時間（``total_time`` と区別）
   * - ``queue_wait_time``
     - minimize
     - ジョブ待機時間
   * - ``shots``
     - neutral
     - ゲート測定ショット数
   * - ``total_time``
     - minimize
     - 壁時計の総実行時間
   * - ``vqe_exact_gap``
     - minimize
     - VQE 推定と厳密基底エネルギーの差

補助関数: ``metrics.evaluate_metrics`` / ``metrics.compute_optimality_gap`` /
``metrics.validate_metric_comparison``。

代表例（評価値）
----------------

.. code-block:: python

   from qudas import metrics
   from qudas.api import solve
   from qudas.problem import MaxCutProblem

   result = solve(
       MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)]),
       "classical.exact",
   )
   print(metrics.evaluate_metrics(result, [metrics.problem_objective, metrics.feasibility]))

実行結果の例::

   {'problem_objective': 2.0, 'feasibility': True}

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
