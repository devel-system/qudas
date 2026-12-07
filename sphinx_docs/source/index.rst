.. Qudas documentation master file

Qudas
=====

Qudas は、量子・アニーリング・古典をまたぐハイブリッドアプリケーションを、
Application / Algorithm / Framework の 3 階層 I/O と Pipeline で
組み立て・実行し、必要に応じて保存・交換・比較・再利用するための Python ライブラリです。
既存の SDK（Qiskit、PennyLane、dimod、Amplify など）を置き換えません。Hub としてつなぎます。

できること
----------

- 同じ業務入力のまま Classical / Annealing / QAOA などの Algorithm を切り替える
- SDK の切替を利用者コードの小さな差分（例: ``backend=``）で行う
- Pipeline（``QdPipeline`` / ``build_pipeline_model``）を組み立てて実行する
- 型・形状・意味・制約を Contract で検証し、不正入力や非互換な変換を拒否する
- 必要なら Pipeline を JSON として保存・復元し、再現性を検査する
- 共通の Result / Metrics で実験を比較・可視化する

価値の中心は「最短の一行実行」だけではなく、組み立て・検証・再利用・交換・正規化です。
単純な Exact ソルバの一発実行だけなら、各 SDK を直接使う方が向く場合があります。

3 階層の流れ
------------

単一の中間形式へ無理に潰すのではなく、各階層の契約でつなぎます。

.. code-block:: text

   Application Input（業務データ・制約）
       │  ApplicationAdapter / encode
       ▼
   Problem
       │  QdAlgorithm / QdPipeline / TypedPipeline
       ▼
   Algorithm / Pipeline
       │  ConversionGraph / Executor
       ▼
   Framework I/O（Gate / Annealing / 各 SDK）
       │  normalize + reevaluate
       ▼
   QdExperimentResult → Application Output（SDK 非依存）

.. figure:: ./img/three_layer_io.png
   :align: center
   :width: 90%

   Application / Algorithm / Framework の 3 階層 I/O。

読み方
------

- 用途別ガイド: :doc:`guides/index`
- インストールと最短実行: :doc:`guides/install`
- 実問題から始める: :doc:`guides/start_from_problem`
- Application / Algorithm / Framework: :doc:`application/index` / :doc:`algorithm/index` / :doc:`framework/index`
- Pipeline の組み立て・実行（保存は任意）: :doc:`pipeline/index`
- Result / Metrics / 可視化（数値と図）: :doc:`result/index`

カタログで対応範囲を確認する例:

.. code-block:: python

   from qudas.api import catalog

   cat = catalog()
   print([a["adapter_id"] for a in cat["application_catalog"]])
   print([a["algorithm_id"] for a in cat["algorithm_catalog"]])

インストール
------------

- ``pip install qudas`` … コア（NumPy + matplotlib）
- ``pip install "qudas[annealing]"`` … データ変換 + アニーリング実行
- ``pip install "qudas[gate]"`` … Qiskit ベースのゲート実行
- ``pip install "qudas[pennylane]"`` … PennyLane 相互運用
- ``pip install "qudas[all]"`` … 上記をまとめて（全 Python×SDK 組合せが無条件成立するとは限らない）

境界（やらないこと）
--------------------

- 既存 SDK の置換や、論文アルゴリズムの完全自動移植
- Gate と Annealing の任意相互変換（問題レベル翻訳以外は unsupported）
- Prefect 級の分散 Scheduler（論理 Parallel まで）
- 実クラウド QPU へのジョブ送信を前提にした価値証明

下位レイヤ（実行と変換の土台）
------------------------------

3 階層の下では、次の実装が動きます。初見は上の「できること」から入り、必要になったらここを読んでください。

1. パイプライン（:class:`~qudas.pipeline.QdPipeline`）
   名前付きステップと ``set_context`` で古典ステップ列を記述し、量子／アニーリング Executor へ委譲します。
   3 階層仕様の組み立ては ``build_pipeline_model``、永続化の正は :class:`~qudas.pipeline.QdPipelineModel` です。

2. 形式変換（:class:`~qudas.qudata.QuData`）
   QUBO まわりの変換専用 Public 入口。実装の正は :class:`~qudas.annealing.QdAnnealingIR`。
   Executor は不要です。回路変換はゲートスタック側です。

3. ゲート／アニーリング実行（オプション）
   ``qudas[gate]`` / ``qudas[annealing]`` の Input / IR / Executor / Output。
   変換 API と実行 API は別経路です。

.. figure:: ./img/fmqa_pipeline.png
   :align: center
   :width: 85%

   QdPipeline（下位レイヤ）。ランタイムコンテキスト、古典ステップ、Executor への委譲、最適化ループのイメージ。

.. figure:: ./img/data_abstract.png
   :align: center
   :width: 95%

   変換と実行（下位レイヤ）。QuData / QdAnnealingIR が QUBO 系の相互変換。青・紫はゲート／アニーリングの実行スタック。

まずは :doc:`guides/index` から用途を選ぶか、:doc:`guides/install` で最短実行を確認してください。
各ページへの導線は左のサイドバーにまとめています。

.. toctree::
   :maxdepth: 2
   :caption: はじめに
   :hidden:

   guides/index

.. toctree::
   :maxdepth: 2
   :caption: Application
   :hidden:

   application/index

.. toctree::
   :maxdepth: 2
   :caption: Algorithm
   :hidden:

   algorithm/index

.. toctree::
   :maxdepth: 2
   :caption: Framework・相互運用
   :hidden:

   framework/index

.. toctree::
   :maxdepth: 2
   :caption: Pipeline・Model Exchange
   :hidden:

   pipeline/index

.. toctree::
   :maxdepth: 2
   :caption: Result・Metrics・可視化
   :hidden:

   result/index

.. toctree::
   :maxdepth: 2
   :caption: リリースノート
   :hidden:

   whatsnew

.. toctree::
   :maxdepth: 2
   :caption: 参照
   :hidden:

   references

「本ライブラリは、国立研究開発法人新エネルギー・産業技術総合開発機構（ＮＥＤＯ）の委託業務の結果得られたものです。」
