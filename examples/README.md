# Qudas Examples

学習・説明の正は **Sphinx**（`sphinx_docs/source/guides/`）です。  
ここは同じ目的軸の **実行可能な同伴物** です（第三の教程体系ではありません）。

公開ツリーは **v0.3.28 一本**です。CHANGELOG / whatsnew に残る旧パス（`v03x/`・`*_v031.py` 等）は履歴上の表記です。

---

## レイヤ（読み方）

| 層 | 役割 | 場所 |
|----|------|------|
| L0 | 説明・判断 | Sphinx `guides/`（`when_to_use` → `install` → Application） |
| L1 | **必読実行（本線）** | 下表「まずこれ」 |
| L2 | 能力別ショーケース | `showcase/`（網羅デモ） |
| L3 | 価値・計測 | `evaluation/` |
| L4 | 下位スモーク | `manual/` |
| L5 | 旧スタイル／長めデモ | `fmqa/` `vqe/` `qsvm-gate/`（3 階層本線より前の書き方） |

短縮ガイド（コピー実行可）: [`docs/guides/v0.3.27-user-guides.md`](../docs/guides/v0.3.27-user-guides.md)（現行ユーザーガイド。ファイル名の版番号は追加時点の名残）

---

## L1 — まずこれ（本線）

Qudas の価値（同一入力での Algorithm 切替・比較・SDK 移植・Pipeline 保存）に対応する最小セットです。

| 優先 | シナリオ | スクリプト | メモ |
|------|----------|------------|------|
| 1 | 同一業務入力で Algorithm 切替（**Application 本線**） | [`maxcut_application.py`](maxcut_application.py) | Sphinx トップの Application 例の実行版 |
| 2 | 比較・Metrics・Pipeline 保存 | [`maxcut_unified.py`](maxcut_unified.py) | Problem / `compare_experiments` 中心 |
| 3 | Gate SDK 移植（書き方） | [`showcase/enterprise_09_gate_sdk_portability.py`](showcase/enterprise_09_gate_sdk_portability.py) | 必要なら [`enterprise_16_qaoa_sdk_portability.py`](showcase/enterprise_16_qaoa_sdk_portability.py) |
| 4 | Pipeline Model 交換・再現 | [`showcase/enterprise_15_3layer_pipeline_exchange.py`](showcase/enterprise_15_3layer_pipeline_exchange.py) | 保存・復元・再実行 |

副線（本線ではない）:

| シナリオ | スクリプト | メモ |
|----------|------------|------|
| 最小比較（文字列 ID / 旧 API 寄り） | [`maxcut_compare.py`](maxcut_compare.py) | 入門の第一選択にはしない |
| 統合 I/O 受け入れの横断デモ | [`showcase/enterprise_28_unified_io_acceptance.py`](showcase/enterprise_28_unified_io_acceptance.py) | カタログ／3 階層の広い確認 |

```bash
python examples/maxcut_application.py
python examples/maxcut_unified.py
```

---

## L2 — 能力別ショーケース（`showcase/`）

通し番号（`enterprise_NN`）は追加順の履歴です。入口の見出しには使いません。  
分類は Sphinx Application 案内に合わせています。

### combinatorial / boolean-constraint

- `enterprise_18_boolean_feasibility_grover.py`
- `enterprise_22_structural_oracle_search.py`
- `enterprise_23_feature_configuration_search.py`
- `enterprise_24_equipment_selection_constraints.py`
- `enterprise_25_team_equipment_cardinality20.py`
- `enterprise_26_feature_config_cardinality32.py`
- `enterprise_27_cardinality_comparator_resources.py`
- `research_27_bounded_resource_contract.py`

### probability-risk

- `enterprise_05_qae_risk_estimation.py`
- `enterprise_12_iqae_qiskit_vs_pennylane.py`
- `enterprise_17_threshold_risk_estimation.py`
- `enterprise_19_multi_threshold_pipeline.py`
- `enterprise_20_var_cvar_certified.py`
- `enterprise_21_bbht_unknown_m.py`

### kernel / vqe / fmqa

- `enterprise_06_quantum_kernel_clustering.py`
- `enterprise_07_vqe_ground_state.py`
- `enterprise_08_fmqa_blackbox_optimization.py`
- `enterprise_10_quantum_kernel_classification.py`
- `enterprise_13_fmqa_feature_selection.py`
- `enterprise_14_fmqa_design_optimization.py`

### portability / pipeline-exchange / audit

- `enterprise_09_gate_sdk_portability.py`
- `enterprise_11_classification_sdk_portability.py`
- `enterprise_15_3layer_pipeline_exchange.py`
- `enterprise_16_qaoa_sdk_portability.py`
- `enterprise_28_unified_io_acceptance.py`
- `research_05_gate_hybrid_scientific_audit.py`

一括ランナー（サブセット）: `run_showcase.py` / `run_showcase_batch.py`

---

## L3 — 評価・計測（`evaluation/`）

| スクリプト | 内容 |
|------------|------|
| [`evaluation/benchmark_value_comparison.py`](evaluation/benchmark_value_comparison.py) | 企業価値・移植性の比較計測 |
| [`evaluation/benchmark_value_overhead.py`](evaluation/benchmark_value_overhead.py) | サイズ依存・オーバーヘッド分離 |

詳細・限界はリポジトリの `docs/evaluation/` を参照してください。

---

## L4 — 手動スモーク（`manual/`）

pytest 対象外。Executor / 変換の軽い動作確認用です。

---

## L5 — 旧スタイル／長めデモ

| ディレクトリ | 位置づけ |
|--------------|----------|
| [`fmqa/`](fmqa/) | Pipeline 時代の FMQA 長めデモ。3 階層 Application 本線ではない |
| [`vqe/`](vqe/) | 自前 Step + Artifact 変換の VQE デモ。本線の `VQE` / `VQEGroundState` とは別経路 |
| [`qsvm-gate/`](qsvm-gate/) | ゲート上のカーネル SVM 実験ノート。本線の QuantumKernel Application とは別 |

現行の Application / Algorithm 入口は Sphinx の Application / Algorithm 章と L1 / L2 を優先してください。

---

## ドキュメントとの関係

| 用途 | 参照先 |
|------|--------|
| 使い方・判断 | Sphinx `guides/` |
| 現行の短い実行ガイド | `docs/guides/v0.3.27-user-guides.md` |
| 版ごとの詳細・履歴 | `docs/guides/v0.3.1-*.md` 等（Historical。オンボーディングでは使わない） |
| 変更履歴上のパス | `CHANGELOG.md` / Sphinx whatsnew（旧ファイル名のまま残る場合あり） |

### 旧パス対応（Phase B）

| 旧 | 新 |
|----|----|
| `maxcut_application_v032.py` | `maxcut_application.py` |
| `maxcut_unified_v031.py` | `maxcut_unified.py` |
| `benchmark_value_comparison_v033.py` | `evaluation/benchmark_value_comparison.py` |
| `benchmark_value_comparison_v036.py` | `evaluation/benchmark_value_overhead.py` |
| `v03x/` | `showcase/` |
| `run_v03x_samples.py` | `showcase/run_showcase.py` |
| `run_v0311_samples.py` | `showcase/run_showcase_batch.py` |
