Amplitude Amplification / Grover
================================

いつ使うか
----------

宣言的 Oracle や業務制約から、既知／未知の解個数で探索したいとき。

制限
----

- 量子優位性は主張しません（古典ベースラインとの比較用）
- Oracle 構築コストは、理想的な問い合わせ回数の議論とは別に扱います

API
---

.. autoclass:: qudas.algorithms.amplitude_amplification.AmplitudeAmplification
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: qudas.algorithms.amplitude_amplification.run_amplitude_amplification
