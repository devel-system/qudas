Direct SDK の方が向く場合
==========================

目的
----

Qudas を使わない方が速い・簡単な場面を明示します。
価値評価でも、最小の Exact 一発実行では Direct SDK と同等か不利でした。

向く場面
--------

- 単一 SDK の短い実験ノート
- Exact ソルバを一回呼ぶだけ
- 学習コストを払わずに動くスクリプトが欲しいとき
- Qudas の検証・保存・比較が不要なとき

Qudas が向く場面
----------------

- 同じ業務入力で Algorithm / backend を切り替える
- 入力検証と非互換変換の拒否が欲しい
- Pipeline を JSON で渡して再実行したい
- 共通 Result / Metrics で比較したい

場面別の表は :doc:`when_to_use`、Hub としての位置づけは :doc:`positioning` を参照してください。
迷ったら :doc:`three_layer` と :doc:`../result/index` も確認してください。
