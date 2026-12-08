これから（v0.4 の方針）
========================

ここは **今後の方針** です。まだ実装していない API を、いまの使い方の説明として扱いません。
v0.3.x は 3 階層 I/O と Pipeline の中核を動かした段階です。

優先度
------

.. list-table::
   :header-rows: 1
   :widths: 12 40 48

   * - 優先
     - 対象
     - 理由
   * - P0
     - SDK 横断の数値・統計的再現 Contract
     - 書き方をほとんど変えずに移植できるだけでなく、結果の意味も保証する
   * - P0
     - もっと短い入り口の API
     - 単純実行では Qudas の利点が小さい
   * - P1
     - Pipeline 記法の簡素化
     - 反復・保存・比較に必要な利用者コードを削減
   * - P1
     - Algorithm ID と Backend の責務整理
     - API・Catalog・Provenance の一貫性
   * - P1
     - 利用者側の作業時間測定
     - 行数の削減から、実際の開発工数の確認へ
   * - P2
     - 保守性の改善
     - 拡大したコード資産を維持しやすくする

再現 Contract の分け方（予告）
------------------------------

v0.4 では次を分けて扱う方針です（実装は今後）。

- **意味保存 Contract**: 同じ問題・Algorithm・パラメータで数学的に等しい計算ができること
- **統計的再現 Contract**: 有限 shots で分布・統計量が許容範囲内で一致すること
- **実行再現 Contract**: SDK・版・最適化器・seed・shots・環境を記録し、一致条件を明示すること

同じ seed でも有限ショット最適化の最終値が一致しない場合、どの層の差かを追えるようにします。
インストール時の Declared / Hazard / Verified の分け方は :doc:`install` と
リポジトリの ``docs/compatibility/optional-sdk-versions.md`` を参照してください。

対応しないこと（v0.4）
----------------------

- 新機能の大量追加を最優先にすること
- Gate ↔ Annealing 万能変換
- 未測定の ROI を理由にした大規模 API 破壊
- 実 QPU 統合を価値証明の前提にすること

現行の使い方は :doc:`when_to_use` / :doc:`start_from_problem` /
:doc:`switch_sdk` を参照してください。
