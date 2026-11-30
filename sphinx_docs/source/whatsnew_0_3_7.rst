What's New in Qudas 0.3.7
=========================

**Qudas 0.3.7** （ローカル開発チェックポイント・審査完了まで未公開）は、多段変換の損失伝搬整合と TSP 問題評価の統一を行ったリリースです。

主な変更点
----------

- **多段変換グラフにおける損失伝搬修正** (``qudas.model.graph``, ``qudas.exchange``):
  - ``ConversionGraph`` / ``ArtifactConverter`` による多段経路のどこかに ``APPROXIMATE`` 変換（定数項欠落等）が含まれる場合、全体変換結果が誤って ``LOSSLESS`` として報告されないよう伝搬ロジックを修正
- **TSP 問題評価の統一** (``qudas.problem.tsp``, ``qudas.application.tsp``):
  - ``TSPProblem`` 評価時のタイミング情報・資源メトリクス計測と Phase A 回帰テストを統一
