What's New in Qudas 0.3.12
==========================

**Qudas 0.3.12** （ローカル開発チェックポイント・審査完了まで未公開）は、統計的正当性（IQAE Confidence Sequence）、数値的整合性（QuantumKernel / SVM）、Catalog / Schema 厳密化、Sphinx 警告ゼロ化、Python 3.11 / 3.12 互換性実証を実施した品質強化リリースです。

主な変更点
----------

- **IQAE 統計的保証の厳密化** (``qudas.algorithms.amplitude_estimation``, ``qudas.application.probability``):
  - 適応的 Grover 反復回数 ``k`` 選択および同一 ``k`` 累積プーリングでの任意停止に対し、Jeffreys 混合超マルチンゲールに基づく **Beta-Binomial Martingale Confidence Sequence** (``ci_method="martingale_cs"``) と ``epoch_budget`` 安全ガードを導入（Ville の不等式による同時被覆保証）
  - Grover 角度逆変換の半円周・周期 wrap-around バグを修正し、 ``max_k`` 上限を 4096 へ拡張
  - 旧単一ラウンド Clopper-Pearson 方式（ ``ci_method="clopper_pearson_bonferroni"`` ）は後方互換として残しつつ ``overall_coverage_guaranteed=False`` を明示
- **Quantum Kernel / SVM 数値的監査** (``qudas.algorithms.quantum_kernel``, ``qudas.application.classification``):
  - PSD クリップ前後乖離・ ``K_train`` / ``K_test`` 空間整合フラグ・小サンプル Platt 校正警告・ ``cross_validate()`` （リーク防止 per-fold スケーリング）を追加
- **Catalog / JSON Schema 検証厳格化** (``qudas.core.contract``, ``qudas.application.*``):
  - ``DataContract`` に ``anyOf`` / ``minProperties`` 検証を追加し、全 Catalog Application の空辞書等の不正入力拒否を確認
- **Sphinx 警告 46 件の根本解消** (``sphinx_docs/source/conf.py`` 等):
  - ``napoleon_use_ivar = True`` および全 docstring RST 構文修正により ``sphinx-build -W`` を警告 0 件で通過
- **Python 3.11 / 3.12・PuLP 互換性改善** (``pyproject.toml``, ``qudas/annealing/ir.py``, ``qudas/qudata/qudata_input.py``):
  - ``PuLP>=2.7,<4`` 制約の明記と ``prob.add_variable()`` 両対応により Python 3.10.13 / 3.11.17 / 3.12.11 全環境で回帰テスト通過を実証

既知の制限
----------

- IQAE の信頼区間保証は理想回路シミュレーション（雑音なし二項サンプリングモデル）の下で成立し、実機デバイス雑音下の較正誤差は含まない
- ``scikit-learn >= 1.9`` では ``SVC(probability=True)`` に対する将来の非推奨 ``FutureWarning`` が出力される
