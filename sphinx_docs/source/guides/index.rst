はじめに
========

Qudas の学び方は、用途に合わせて短いガイドを選ぶ形にしています。
**利用者向け How-to の正本はこの Sphinx ガイド群です。**
リポジトリの ``docs/guides/v0.3.*`` や ``docs/evaluation/`` は詳細・履歴・価値評価の証拠です。

まず分岐
--------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 知りたいこと
     - 行く先
   * - Qudas を使うべきか
     - :doc:`when_to_use` / :doc:`when_direct_sdk` / :doc:`positioning`
   * - 入れて動かしたい
     - :doc:`install` → :doc:`start_from_problem`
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
