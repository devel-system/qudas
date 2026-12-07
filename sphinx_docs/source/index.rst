.. Qudas documentation master file

Qudas
=====

Qudas は、量子・アニーリング・古典をまたぐ
**ハイブリッドアプリケーションを統一的に開発・検証・移植・再利用する**
ための Python ライブラリです。
既存の SDK（Qiskit、PennyLane、dimod、Amplify など）を置き換えません。
ハブとして各 SDK をつなぎます。

目的は「短いコードで量子計算を一回実行すること」ではありません。
Application / Algorithm / Framework の 3 階層 I/O と Pipeline で、
入力検証・Algorithm 切替・共通 Result・必要なら仕様の保存までを扱います。
単純な Exact ソルバの一発実行だけなら、各 SDK を直接使う方が向く場合があります
（:doc:`guides/when_to_use` / :doc:`guides/when_direct_sdk`）。

最初に試す例（Application）
----------------------------

同じ業務入力のまま Algorithm だけを切り替えます。

.. code-block:: python

   from qudas.application import MaxCutNetworkPartitionAdapter
   from qudas.algorithms import ClassicalExact, DimodExact

   app_input = {
       "nodes": ["a", "b", "c"],
       "edges": [
           {"u": "a", "v": "b"},
           {"u": "b", "v": "c"},
           {"u": "c", "v": "a"},
       ],
   }
   adapter = MaxCutNetworkPartitionAdapter()
   classical = adapter.execute(app_input, ClassicalExact())
   dimod_out = adapter.execute(app_input, DimodExact())
   print(classical["cut_value"], dimod_out["cut_value"])

実行結果の例::

   2.0 2.0

``DimodExact`` には annealing 向け extra（dimod）が必要です。
コアだけなら ClassicalExact のみで構いません。

できること
----------

- 同じ業務入力のまま Classical / Annealing / QAOA などの Algorithm を切り替える
- SDK の切替を利用者コードの小さな差分（例: ``backend=``）で行う
- 型・形状・意味・制約を Contract で検証し、不正入力や非互換な変換を拒否する
- 共通の Result / Metrics で実験を比較・可視化する
- Pipeline を組み立てて実行し、必要なら JSON として保存・再現性を検査する

評価で確認できたこと（注意つき）
--------------------------------

v0.3.x の価値評価（別実験の実測）では、例えば次が報告されています。

- 同等 App 機能の利用者コード: 約 31% 削減（行数。実際の作業時間の削減と同義ではない）
- 2 Gate SDK 対応コード: 約 61% 削減（行数）
- SDK 切替の変更量: 約 1 行（書き方）。有限ショット最適化の数値一致は別問題
- 用意した異常系の検出: 6/6

詳細と限界は評価資料（リポジトリ ``docs/evaluation/``）と
:doc:`guides/roadmap_v04` を参照してください。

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

- いつ使うか / Direct SDK: :doc:`guides/when_to_use` / :doc:`guides/when_direct_sdk`
- 位置づけ（既存 SDK を置き換えない）: :doc:`guides/positioning`
- インストール: :doc:`guides/install`
- 実問題から / SDK 切替 / 比較: :doc:`guides/start_from_problem` /
  :doc:`guides/switch_sdk` / :doc:`guides/compare_algorithms`
- Application / Algorithm / Problem / Framework / Pipeline / Result:
  :doc:`application/index` / :doc:`algorithm/index` / :doc:`problem/index` /
  :doc:`framework/index` / :doc:`pipeline/index` / :doc:`result/index`
- v0.4 の方針（今後）: :doc:`guides/roadmap_v04`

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

3 階層の下では、次の実装が動きます。まずは上の「最初に試す例」から入り、
必要になったらここを読んでください。

1. パイプライン（:class:`~qudas.pipeline.QdPipeline`）
   名前付きステップと ``set_context`` で古典ステップ列を記述し、量子／アニーリング Executor へ委譲します。
   3 階層仕様の組み立ては ``build_pipeline_model`` / ``TypedPipeline``、
   永続化の正は :class:`~qudas.pipeline.QdPipelineModel` です。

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

まずは :doc:`guides/when_to_use` で使うべきか判断し、:doc:`guides/install` で導入してください。
各ページへの案内は左のサイドバーにまとめています。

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
   :caption: Problem
   :hidden:

   problem/index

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
