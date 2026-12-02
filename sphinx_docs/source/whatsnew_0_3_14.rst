What's New in Qudas 0.3.14
==========================

**Qudas 0.3.14** （ローカル開発チェックポイント・審査完了まで未公開）は、信頼性強化リリースです。
sandbox 監査仕様の追従、SVM 確率校正の将来互換移行、IQAE 統計保証の独立再監査を行い、
既存の 3 階層 I/O / Pipeline 契約は維持しています。

主な変更点
----------

- **sandbox IQAE 監査追従** (``sandbox/research_07_iqae_backend_parity_and_audit.py``):
  v0.3.12 以降の既定 ``ci_method="martingale_cs"`` に合わせ、
  ``beta_binomial_martingale_cs`` / ``alpha_per_epoch`` / ``epoch_budget`` /
  ``overall_coverage_guaranteed`` を検証するよう更新

- **SVM 確率校正の移行** (``qudas.application.classification``):
  deprecated な ``SVC(probability=True)`` をやめ、
  ``CalibratedClassifierCV(SVC(...), method="sigmoid", ensemble=False)`` を採用。
  Decision Score / ラベル意味は維持し、校正不能な小標本では確率を捏造せず拒否

- **IQAE 統計保証の独立再監査** (``docs/architecture/iqae-statistical-guarantee.md``,
  ``tests/test_v0314_reliability.py``):
  Jeffreys 混合マルチンゲール CS 端点と独立再計算の一致、epoch Bonferroni 恒等式、
  理想無雑音保証と経験被覆・実機未保証の区別を再確認

既知の制限
----------

- IQAE の同時被覆保証は理想無雑音ベルヌーイ測定モデルに限定され、実機雑音下では未保証
- VaR / CVaR は引き続き ``unsupported_metrics`` として明示（同時分位点保証未解決）
