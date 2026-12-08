はじめに
========

Qudas の説明は、用途ごとの短いガイドに分かれています。
**使い方の案内は、この Sphinx ガイド群を優先してください。**
リポジトリの ``docs/guides/v0.3.*`` や ``docs/evaluation/`` は詳細・履歴・価値評価の根拠です。
実行サンプルの優先順位（Application 本線など）はリポジトリの ``examples/README.md`` を参照してください。

目的別の案内
------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 知りたいこと
     - 参照先
   * - Qudas を使うべきか
     - :doc:`when_to_use` / :doc:`when_direct_sdk` / :doc:`positioning`
   * - インストールして動かしたい
     - :doc:`install` → :doc:`start_from_problem`
   * - Optional SDK の版・既知の衝突
     - :doc:`install` （Declared / Hazard / Verified。詳細は ``docs/compatibility/``）
   * - Problem を直接扱いたい（副線）
     - :doc:`../problem/index`
   * - Algorithm / SDK を切り替えたい
     - :doc:`switch_sdk` / :doc:`compare_algorithms`
   * - Pipeline を組む・保存する
     - :doc:`build_pipeline` / :doc:`save_pipeline`
   * - v0.4 で何をする予定か
     - :doc:`roadmap_v04`

版ごとの変更点は :doc:`../whatsnew` を参照してください。

.. toctree::
   :maxdepth: 1

   when_to_use
   when_direct_sdk
   positioning
   install
   three_layer
   catalog
   start_from_problem
   compare_algorithms
   switch_sdk
   build_pipeline
   save_pipeline
   extend
   roadmap_v04
   api_examples
