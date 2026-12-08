.. _whatsnew-0-3-14:

Qudas 0.3.14 の変更点
================================

IQAE の監査と、SVM の確率校正を更新。3 階層の入出力契約は維持。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.14 節を参照。

変更
----

- IQAE 監査サンプルを、既定の ``ci_method="martingale_cs"`` に合わせた
  （当時の検証用 ``sandbox/`` スクリプトは後に削除。公開サンプルの正は ``examples/``）
- ``SVC(probability=True)`` をやめ、``CalibratedClassifierCV`` （sigmoid、``ensemble=False``）に移行
- ラベルの意味は維持。校正できない小標本では確率を作らず拒否

確認
----

- 信頼区間の端点が独立した再計算と一致すること、Bonferroni の配分、理想回路と実機の区別を再監査

既知の制限
----------

- IQAE の同時被覆は、雑音のない測定モデルに限る。実機雑音の下では未保証
- VaR / CVaR は未対応の指標として明示したまま
