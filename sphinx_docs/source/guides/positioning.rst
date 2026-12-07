位置づけ（既存 SDK を置き換えない）
====================================

Qudas は Qiskit・PennyLane・dimod・Amplify などを置き換えません。
Gate / Annealing / Classical をまたぐハブとして、
Application / Algorithm / Framework の 3 階層と Pipeline でつなぎます。

何を抽象化しているか
--------------------

抽象化の対象はゲート記法だけではありません。
問題定義から実行結果までの計算プロセス全体（入力検証、Problem 変換、
Algorithm 実行、Result 正規化、業務出力への復元、必要なら仕様の保存）です。

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - 観点
     - Direct SDK
     - Qudas
   * - 主な操作対象
     - 回路 / QNode / BQM など
     - Problem・Algorithm・Pipeline
   * - SDK 間移植
     - 実装を書き換える
     - 対応 Algorithm では引数変更
   * - 業務入力
     - 別途実装
     - Application Adapter
   * - 結果の統一
     - アプリ側で設計
     - 共通 Result / Metrics

意図的に対応しないこと
----------------------

- Gate ↔ Annealing の任意相互変換（意味が異なる計算を無条件に変換しない）
- Prefect 級の分散 Scheduler
- 実クラウド QPU へのジョブ送信を価値証明の前提にすること
- 既存 SDK の機能網羅や論文アルゴリズムの完全自動移植

詳細な相互運用はリポジトリの ``docs/architecture/interoperability.md`` と
``docs/competitive-comparison.md`` を参照してください。

関連: :doc:`when_to_use` / :doc:`when_direct_sdk` / :doc:`../framework/index`
