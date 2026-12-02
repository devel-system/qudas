What's New in Qudas 0.3.26
==========================

Resource Reliability Hardening（ローカルチェックポイント・未公開）。

* Measurement status を拡張: ``derived_exact`` / ``proven_upper_bound`` /
  ``proven_lower_bound``（既存 ``upper_bound`` / ``derived`` は互換維持）
* ResourceBudget 判定を数学的に整理: ``budget_exceeded`` と ``resource_unverified`` を区別
* Bounded Decomposition のキャッシュキー強化・ソフトメモリ監視
* Resource Visualization で Measured / Estimated / Bound / N/A を区別
* Python 3.10 / 3.11 / 3.12 フルテスト記録

詳細は ``docs/architecture/resource-contract.md`` と
``docs/architecture/bounded-compilation.md`` を参照。
