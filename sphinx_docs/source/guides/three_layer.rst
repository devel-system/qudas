3 階層 I/O の考え方
===================

目的
----

Qudas が何を統一し、何を統一しないかを把握します。
トップページの図（:doc:`../index`）と同じ流れです。

要点
----

単一の中間形式へ無理に潰すのではなく、次の境界を Contract でつなぎます。

1. **Application** … 業務データと、SDK 非依存の業務出力
2. **Algorithm / Pipeline** … Problem を解き、共通の ``QdExperimentResult`` を返す
3. **Framework** … Gate / Annealing / 各 SDK の入出力と変換

価値の中心は、検証・Algorithm 切替・SDK 切替・Pipeline の保存交換・Result の正規化です。
「一行で最速に解く」こと自体は目標ではありません。

やらないこと（境界）
--------------------

- 既存 SDK の置換
- Gate と Annealing の任意相互変換（問題レベル翻訳以外は unsupported）
- Prefect 級の分散 Scheduler
- 実クラウド QPU 送信を前提にした価値証明

関連
----

- 設計の詳細はリポジトリ内 ``docs/architecture/io-contract.md``
- 対応表は ``docs/architecture/algorithm-application-sdk-matrix-v0327.md``
- API 側: :doc:`../application/index` / :doc:`../algorithm/index` / :doc:`../framework/index`
