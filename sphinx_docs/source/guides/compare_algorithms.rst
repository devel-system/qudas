Algorithm を比較する
====================

目的
----

同じ Problem に対して、複数 Algorithm の目的値や時間を共通 Result で比べます。

流れ
----

1. ``compare_experiments(problem, algorithms=[...])`` で型付き比較結果を得る
2. ``best`` / ``summary_table`` で指標ごとの最良解と一覧を見る
3. 必要なら ``benchmark`` で seed・サイズを変えた統計比較へ進む

文字列 ID とクラスインスタンスは混在できます。呼び出し例は
``qudas.api.compare_experiments`` と ``QdComparisonResult`` の docstring を正本とします。

注意
----

- 指標の意味が違うものは比較できません（Metrics 側で拒否します）
- ショット付き変分手法は、同一 seed でも SDK 間で数値が一致するとは限りません

関連: :doc:`../algorithm/index` / :doc:`../result/index` / :doc:`../result/compare_visualize` / :doc:`api_examples`
