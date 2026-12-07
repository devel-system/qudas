.. _whatsnew-0-3-11:

Qudas 0.3.11 の変更点
================================

分類 Application、IQAE の PennyLane 対応、FMQA Application を追加。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.11 節を参照。

追加
----

- ``QuantumKernelClassification`` （``classification.quantum_kernel``）を追加。既存の ``QuantumKernel`` を再利用
- 学習データだけで前処理を fit し、テストカーネルへの無条件な PSD 射影は行わない
- ``probability=True`` のときだけ確率校正を行う。古典 RBF SVM と比較できる
- ``IterativeAmplitudeEstimation(backend="pennylane")`` を追加。推定ロジックは Qiskit と共通
- ``FeatureSelection`` と ``BinaryDesignOptimization`` を追加。評価関数は宣言的仕様か登録 ID のみ JSON に保存
- 分類精度、カーネルの PSD ずれ、ブラックボックス評価回数などの指標を追加
- 再現性検査と環境互換検査を、各 Application、PennyLane、登録済み評価関数 ID に対応
- FMQA の収束と、Train / Test カーネルを可視化
- Catalog に、パラメータ、保存可否、実装済み / 部分対応 / 未実装の区分を追加

既知の制限
----------

- 学習済み SVM の pickle 保存はしない。Pipeline の再実行で学習し直す
- 任意の Python 関数は JSON Pipeline に保存できない
- VaR / CVaR、CUDA-Q、実クラウド QPU へのジョブ送信は未対応
