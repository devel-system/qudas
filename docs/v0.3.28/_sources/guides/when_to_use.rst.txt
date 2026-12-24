いつ Qudas を使うか
====================

Qudas の価値は「短いコードで量子計算を一回実行すること」ではなく、
**量子・古典ハイブリッドアプリケーションを統一的に開発・検証・移植・再利用すること**
にあります。既存 SDK（dimod / Qiskit / PennyLane など）の上位互換ではありません。

判断表
------

.. list-table::
   :header-rows: 1
   :widths: 46 18 36

   * - 利用場面
     - 利用価値
     - 理由
   * - QUBO を 1 回解くだけ
     - 低い
     - Direct dimod で十分
   * - Qiskit で回路を 1 つ作る
     - 低〜中
     - Qiskit 直接の方が柔軟
   * - 複数 Algorithm で同一 Problem を比較
     - 高い
     - Problem / Result を再利用
   * - Qiskit / PennyLane を切り替える
     - 高い
     - 対応範囲内で変更が少ない
   * - 同一 Algorithm を複数業務へ応用
     - 高い
     - Algorithm と Application を分離
   * - Hybrid Pipeline を反復・保存・共有
     - 高い
     - TypedPipeline と Model Exchange
   * - 企業アプリへ組み込む
     - 高い可能性
     - Schema / Contract / Result が共通
   * - 研究アルゴリズムを別 SDK へ移植
     - 高い可能性
     - 形式変換・再利用基盤（対応範囲次第）

「高い」は、v0.3.x で確認された開発上の有用性です。
企業導入で高い ROI が保証されるという意味ではありません（人時・経済効果は未実測）。

関連
----

- Direct SDK が向く場合の詳細: :doc:`when_direct_sdk`
- 位置づけ（既存 SDK を置き換えない）: :doc:`positioning`
- 実問題から: :doc:`start_from_problem`
- SDK 切替: :doc:`switch_sdk`
