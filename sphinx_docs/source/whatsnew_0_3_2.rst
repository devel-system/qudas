.. _whatsnew-0-3-2:

Qudas 0.3.2 の変更点
================================

Application、Algorithm、Framework の 3 階層を型付き Pipeline で接続。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.2 節を参照。

追加
----

- ``DataContract`` に形状、dtype、単位、変数順、ビット順を追加。JSON Schema から復元できる
- ``TypedPipeline`` で構築時と実行時の型、DAG、Branch / Join / Loop / Parallel の入出力を検証
- ``safe_convert`` は、近似変換と問題レベルの変換を明示しない限り適用しない。非互換な変換は ``ContractViolationError`` で拒否
- ``MaxCutNetworkPartitionAdapter`` を追加。同じ入力で ``ClassicalExact`` / ``DimodExact`` / ``QAOA`` を切り替えられる
- ``QdAnnealingIR.offset`` で QUBO の定数項を保持し、ビット順・変数順・shots を検証
- ``QdPipelineModel`` に依存関係、実行要件、バックエンド能力、環境互換検査を保存。秘密情報と未登録コードの保存・実行は拒否

互換性
------

- Contract 未指定の既存 Pipeline、文字列 ID の ``solve()`` / ``compare()``、既存の ``visualize()`` は維持
