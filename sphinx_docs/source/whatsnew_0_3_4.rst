.. _whatsnew-0-3-4:

Qudas 0.3.4 の変更点
================================

入出力契約、定数項の意味保存、Pipeline の状態隔離を強化。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.4 節を参照。

追加
----

- ``DataContract`` で ``NaN`` / ``Inf`` を拒否。単位、変数順、由来も検証
- 定数項を落とす QUBO 変換を近似変換に分類。``safe_convert`` は既定で拒否
- ``TypedPipeline.add_step()`` が ``QdAlgorithm`` を直接受け取る
- 大規模問題では、必要条件だけでは実行不可能や最適を断定しない（``structurally_feasible=None``）

修正
----

- ``QdAnnealingIR`` のべき乗と配列入力、``QdGateExecutor`` の複数測定配線を修正
- ``TSPProblem`` の one-hot 定数項の累積（``2*n*P``）を修正
- Pipeline 実行時の並列入力、未選択ブランチ、``context`` のコピー、ループとサブパイプラインの検証を修正
