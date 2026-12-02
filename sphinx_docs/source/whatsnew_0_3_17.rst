What's New in Qudas 0.3.17
==========================

**Qudas 0.3.17** （ローカル開発チェックポイント・審査完了まで未公開）は、
離散分布上の保証付き VaR / CVaR と BBHT 未知解個数探索を追加します。

主な変更点
----------

- **VaR / CVaR** (``mode="var_cvar"``):
  Rockafellar–Uryasev の最小化表現と、事前固定支持点上の Bonferroni 同時 CDF / $g$ 帯から
  保証付き区間を導出。適応的閾値選択は未対応。

- **BBHT** (``AmplitudeAmplification(solution_count="unknown")``):
  既知 M の最適 $k$ 選択と明示区別。予算内未発見を不可能性の証明としない。
  理想 $O(\sqrt{N/M})$ は Oracle 構築コストを含まない。

- **サンプル**: ``enterprise_20_var_cvar_certified.py``, ``enterprise_21_bbht_unknown_m.py``

既知の制限
----------

- 実ハードウェア雑音下の統計保証は対象外
- Quantum Counting は未実装
- Oracle は古典全列挙で構築するため量子優位性は主張しない
