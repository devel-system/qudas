.. _whatsnew-0-3-12:

Qudas 0.3.12 の変更点
================================

IQAE の信頼区間、Kernel / SVM の数値、Catalog の入力検査を強化。詳細はリポジトリ内 ``CHANGELOG.md`` の 0.3.12 節を参照。

追加
----

- IQAE の既定を ``ci_method="martingale_cs"`` に変更。適応的な停止でも同時被覆を保証
- ``epoch_budget`` を追加。``max_k`` の上限は 4096
- カーネルの PSD クリップ前後のずれ、Train / Test の整合、交差検証を追加
- ``DataContract`` で ``anyOf`` と ``minProperties`` を検査。空の入力を拒否
- ``PuLP>=2.7,<4`` を明示。Python 3.10 / 3.11 / 3.12 で回帰テストを確認

変更
----

- 旧方式 ``ci_method="clopper_pearson_bonferroni"`` は残す。同時被覆は保証しないと明示

修正
----

- Grover 角の逆変換で、半周と周期の折り返しを修正
- Sphinx の警告 46 件を解消し、``sphinx-build -W`` を通過

既知の制限
----------

- IQAE の保証は、雑音のない理想的なサンプリングを前提とする。実機の校正誤差は含まない
- ``scikit-learn >= 1.9`` では ``SVC(probability=True)`` の ``FutureWarning`` が出る
