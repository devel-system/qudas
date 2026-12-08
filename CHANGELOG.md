# Changelog

## 今後のバージョン（0.3.0 以降）の予定
### Planned for Future Release
- `QuDataInput` / `QuDataOutput` の削除（0.3.0 では維持。次の互換区切りで再計画）
- Executor naive fallback のデフォルト raise / 明示 opt-in
- 変換用 extras と実行用 extras の分離検討
- QIR Adapter 実装（Contract は先行）
- OpenQASM3 classical control / dynamic circuits
- Graph Coloring 等の追加 Problem（必要時）

---

## [Unreleased]

### Changed
- 公開サンプルの情報設計と物理パスを整理:
  - `examples/README.md` … Sphinx を使い方の正、examples を実行同伴物とする地図（L1 Application 本線優先）
  - README / DEVELOPER の入口を Application 本線中心に更新
  - 旧スタイルデモを `examples/legacy/` へ集約（`legacy/README.md`）
  - 旧パス → 新パス:
    - `maxcut_application_v032.py` → `maxcut_application.py`
    - `maxcut_unified_v031.py` → `maxcut_unified.py`
    - `benchmark_value_comparison_v033.py` → `evaluation/benchmark_value_comparison.py`
    - `benchmark_value_comparison_v036.py` → `evaluation/benchmark_value_overhead.py`
    - `examples/v03x/` → `examples/showcase/`
    - `run_v03x_samples.py` → `showcase/run_showcase.py`
    - `run_v0311_samples.py` → `showcase/run_showcase_batch.py`
    - `maxcut_compare.py` → `legacy/maxcut_compare.py`
    - `fmqa/` → `legacy/fmqa/`
    - `vqe/` → `legacy/vqe/`
    - `qsvm-gate/` → `legacy/qsvm-gate/`

### Removed
- 追跡対象だった `sandbox/`（ローカル試行と公開デモが混在していた補助セット）。
  実行デモの正は `examples/`（地図は `examples/README.md`。網羅ショーケースは `examples/showcase/`）。
  ローカル試行は gitignore 対象の `scratch/` を使用する。

---

## [0.3.28] - 2026-12-02 (local checkpoint, unpublished)
### Fixed
- F-01: Algorithm / catalog に `conditional_problems` と `support_conditions` を追加し、
  QAOA の Knapsack/TSP opt-in を無条件 Supported と混同しない
- F-02: `required_dependencies_by_backend` と `dependencies_for_backend()` を追加。
  PennyLane 実行時に Qiskit を必須依存として扱わない
- F-03: `PipelineRuntimeError` が `ValueError` を多重継承し、`materialize()` / `run()` の
  未登録 `type_id` 拒否を統一
- sdist から生成済み HTML 履歴・Sphinx build 成果物を除外（6.9M→1.0M）

### Added
- `tests/test_v0328_catalog_deps_errors.py`（F-01/F-02/F-03 回帰）
- Python / 依存監査 `docs/compatibility/python-support-audit-v0328.md`

### Changed
- VERSION / pyproject を 0.3.28 に更新
- Release Readiness を READY（技術判定・公開操作は未実施）へ更新

---

## [0.3.27] - 2026-12-02 (local checkpoint, unpublished)
### Added
- 3 階層 I/O Acceptance Test（`tests/test_v0327_three_layer_io_acceptance.py`）
- Catalog ベース Algorithm × Application × Framework マトリクス検証
- 代表 E2E-A/B/C（Knapsack 比較 / IQAE / VQE·FMQA）
- 利用者向け短縮ガイド `docs/guides/v0.3.27-user-guides.md`
- マトリクス文書 `docs/architecture/algorithm-application-sdk-matrix-v0327.md`
- サンプル `examples/v03x/enterprise_28_unified_io_acceptance.py`

### Security
- Model Exchange 秘密キー検出を suffix 一致（`*_token` / `*_api_key` 等）へ拡張

---

## [0.3.26] - 2026-12-02 (local checkpoint, unpublished)
### Added
- Measurement status: `derived_exact` / `proven_upper_bound` / `proven_lower_bound`
  （既存 `upper_bound` / `derived` は JSON 互換のため維持）
- `ResourceUnverified`（`ResourceBudgetExceeded` 下位）と `budget_decision` /
  `budget_verified` による判定記録
- `evaluate_limit_against_resources`（安全受理・安全拒否・未検証の数学的規則）
- Atomic 1q/2q の証明済み展開コスト、MCX/Toffoli は heuristic 明示
- Bounded decompose キャッシュキー強化（reps / rule_version / definition fingerprint）
- Soft RSS メモリ監視（ネイティブ強制中断は非保証と明記）
- Visualization: Measured / Estimated / Upper Bound / N/A の区別

### Changed
- ResourceBudget: logical フォールバックを decomposed 検証証拠に使わない
- heuristic upper > B は `budget_exceeded` ではなく `resource_unverified`
- `_score_resources`: 未計測を 0 埋めせず最悪値扱い
- Python 3.10 / 3.11 / 3.12 フルテスト記録

### Docs
- `docs/architecture/resource-contract.md` / `bounded-compilation.md` 更新

---

## [0.3.25] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Bounded Decomposition**: 命令単位キャッシュ展開、上限超過時の partial/skipped
- **Resource Estimation**: `*_estimated` / `*_upper_bound` / `*_lower_bound`（実測と分離）
- **ResourceBudget**: `require_verified_resources` / `reject_unknown_resources` /
  `allow_partial_decompose` / `decompose_max_*`
- `STATUS_UPPER_BOUND`、`decomposition_report`
- サンプル: `enterprise_27_cardinality_comparator_resources.py`,
  `research_27_bounded_resource_contract.py`

### Fixed
- Grover が decomposed=`None` のとき `int(None)` で落ちる問題

### Changed
- 未計測を 0 埋め・予算内成功扱いしない方針を強化

---

## [0.3.24] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Reversible Constant Comparator**（`comparator_strategy`）:
  - `direct`（既定）: 定数 \(k\) との可逆加算キャリー比較（OR-of-Equality から移行）
  - `or_of_equality` / `legacy`: 旧方式を明示選択可能
  - 共有 compare workspace（+1 clean ancilla）
  - `audit_comparator_strategies` / provenance（`synthesis_provenance`）
- 境界値・古典 Hamming 独立検証・Qiskit/PennyLane 意味保存テスト

### Changed
- `at_most_k` / `at_least_k` の論理ゲート数が非自明規模で改善（ancilla +1、depth は規模依存）
- Boolean 意味・探索空間 \(2^n\)・`cardinality_synthesis="reversible_counter"` は維持

---

## [0.3.23] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Cross-SDK Resource Contract** (`resource_contract`):
  - Logical / Decomposed / Compiled の段階区別
  - `measurement_status`（measured / estimated / derived / not_available / unsupported）
  - 比較可能性判定 `are_resources_comparable` / `compare_resource_snapshots`
  - Qiskit transpile による Compiled 実測（Physical QPU 指標は含めない）
- **ResourceBudget 拡張**: `resource_stage`, `target_basis`, `max_total_qubits`,
  `max_decomposed_gates`, `max_compiled_depth`, `max_compilation_time`, `measure_compiled`
- Visualization: `visualize_resource_contract_comparison` / scaling 拡張
- 企業サンプル: `enterprise_25_team_equipment_cardinality20.py`,
  `enterprise_26_feature_config_cardinality32.py`

---

## [0.3.22] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Reversible Cardinality Compilation** (`reversible_cardinality`):
  - Binary Counter による At Most K / At Least K / Exactly K（組合せ二項係数 CNF 非依存）
  - Clean ancilla + Uncompute。探索空間は常に \(2^n\)（業務変数のみ）
  - `cardinality_synthesis="binomial"`（既定・後方互換） / `"reversible_counter"`
  - n=16/20/32 など二項係数上限超過サイズの構造的 Oracle 構築
- Business Constraint DSL / BooleanFeasibilitySearch / Grover・BBHT への統合
- 監査ヘルパ: `audit_binomial_vs_reversible` / `verify_cardinality_oracle_qiskit`

---

## [0.3.21] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Business Constraint DSL** (`business_constraints`): required / forbid / implies / mutex / at_most_k / at_least_k / exactly_k
  - 二項係数エンコーディング（探索補助量子ビット 0）。過大節数は明示拒否
- **BooleanFeasibilitySearch**: `items=` / `from_business()` / `solve({items, constraints})`
- **Visualization**: `visualize_oracle_resources` / `visualize_oracle_scaling`
- **企業サンプル**: `enterprise_23_feature_configuration_search.py`, `enterprise_24_equipment_selection_constraints.py`

---

## [0.3.20] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Resource-Aware Oracle Synthesis**: `synthesis_strategy` ∈ {standard, min_ancilla, min_depth, sdk_hls}
- **ResourceBudget** / `ResourceBudgetExceeded` / `compare_synthesis_strategies` / `select_synthesis_strategy`
- Qiskit BitFlipOracleGate 再利用（min_ancilla）と clean-ancilla MCX（min_depth）
- Grover / BBHT から合成方式・資源予算を指定可能。予算超過は `resource_budget_exceeded`（UNSAT 証明ではない）
- ベースライン監査: `.cursor/docs/v0320-oracle-resource-baseline.md`

---

## [0.3.19] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Practical Constraint Search**: Application 入力の業務制約・古典 Baseline・量子/古典比較メトリクス
- **classical_sat**: brute_force / dpll_like（高度 CDCL とは区別）。同一 BooleanOracleSpec を共有
- **企業サンプル / テスト**: `enterprise_22_structural_oracle_search.py`, `tests/test_v0319_practical_search.py`

---

## [0.3.18] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **Structural Reversible CNF Oracle** (`BooleanOracleSpec`, `reversible_oracle`):
  - CNF 構造から可逆 \(U_f\) を合成（合成時の \(2^n\) 全列挙を禁止・`EnumerationGuard` で検証）
  - Qiskit / PennyLane 相互運用、位相 Oracle、資源メトリクス（ancilla / gate / depth / 構築時間）
- **Grover / BBHT 統合**: `oracle_synthesis="reversible_cnf"`（既定の truth_table は後方互換）
- **文書**: `docs/architecture/structural-reversible-oracle.md`

---

## [0.3.17] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **保証付き VaR / CVaR（離散有限支持）** (`qudas.application.risk_var_cvar`, `mode="var_cvar"`):
  - Rockafellar–Uryasev の $\min g(\eta)$ と CDF 帯反転による区間推定
  - 事前固定支持点上の Bonferroni 同時被覆が成立する場合のみ certified interval を返す
  - 適応的閾値選択は未対応として Catalog に分離
- **BBHT 未知解個数探索** (`AmplitudeAmplification(solution_count="unknown")`):
  - 既知 M 最適 k と明示区別。予算内未発見を不可能性の証明としない
  - 理想 $O(\sqrt{N/M})$ は Oracle 構築コストを含まないことを文書化
- **文書 / サンプル**: `docs/architecture/var-cvar-certified-estimation.md`, `bbht-unknown-solution-count.md`, enterprise samples

---

## [0.3.16] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **multi_threshold の Pipeline / Model Exchange 統合** (`qudas.application.risk_multi_threshold`, `qudas.pipeline.builtins`):
  - 事前固定の有限閾値集合を Parallel Sub-Pipeline + Join Aggregate として `QdPipelineModel` に保存・復元
  - Bonferroni（または none）による失敗確率配分を `simultaneous_coverage` に明示。単一 IQAE 95% を全体 95% とみなさない
  - 閾値ごとの成功/失敗・資源集計（shots / oracle queries と state-prep 回路コストを分離）
- **Optional Dependencies 整備** (`pyproject.toml`):
  - `gate` / `pennylane` に IQAE 用 `scipy` を追加（PennyLane extra は Qiskit 非依存を維持）
  - `ml` / `benchmark` / `transform` extras を追加。`amplify<1.7` 制約と `requires-python>=3.8` は維持
- **サンプル / 文書**: `examples/v03x/enterprise_19_multi_threshold_pipeline.py`, `docs/architecture/multi-threshold-simultaneous-coverage.md`

---

## [0.3.15] - 2026-12-02 (local checkpoint, unpublished)
### Added
- **閾値リスク評価の拡充** (`qudas.application.probability`):
  - `threshold_exceedance` / `multi_threshold` を追加し、既存 `qae.iterative` を再利用
  - 古典厳密値・古典 Monte Carlo・IQAE CI を併記。VaR/CVaR は同時被覆未解決のため公開 API 外（`unsupported_metrics`）
- **Grover / Amplitude Amplification** (`aa.grover`, `search.boolean_feasibility`):
  - 宣言的 Oracle、Qiskit/PennyLane、解析的成功確率検証、Pipeline/Catalog 統合
  - Oracle 構築の古典全列挙コストを明示し、量子優位性は主張しない
- **サンプル / ドキュメント**: `examples/v03x/enterprise_17_*.py`, `enterprise_18_*.py`, Sphinx whatsnew 0.3.15
  （当時併記の `sandbox/research_08_*.py` は後に削除。公開サンプルの正は `examples/`）

---

## [0.3.14] - 2026-12-02 (local checkpoint, unpublished)
### Fixed / Hardened
- **IQAE 監査サンプルの仕様追従**（当時の `sandbox/research_07_*.py`。後に `sandbox/` 削除）:
  - v0.3.12 既定の Beta-Binomial Martingale CS 監査フィールド（`ci_method`, `alpha_per_epoch`, `epoch_budget`, `overall_coverage_guaranteed`）へ移行し、レガシー Clopper-Pearson 前提のアサーションを除去
- **SVM 確率校正の将来互換移行** (`qudas.application.classification`):
  - `SVC(probability=True)` を `CalibratedClassifierCV(..., method="sigmoid", ensemble=False)` へ置換
  - Decision Score / 予測ラベル意味を維持し、校正不能な小標本では確率を捏造せず明示エラー
- **IQAE 統計保証の独立再監査** (`docs/architecture/iqae-statistical-guarantee.md`, `tests/test_v0314_reliability.py`):
  - 混合マルチンゲール CS 端点・epoch Bonferroni 恒等式・保証スコープ（理想無雑音 vs 経験被覆 vs 実機未保証）を独立再確認

---

## [0.3.13] - 2026-11-30 (local checkpoint, unpublished)
### Added / Changed
- **QAOA 複数 Gate SDK（Qiskit / PennyLane）対応** (`qudas.algorithms.qaoa`, `qudas.algorithms.solvers.QAOA`, `qudas.algorithm.runners`, `qudas.algorithm.solvers`):
  - 既存の QUBO $\to$ Ising 厳密変換（定数項 `ising_offset`・線形項 `h_i`・二次項 `J_ij`）と共有 `QdAlgorithmIR` 回路構造（初期 $|+\rangle^{\otimes n}$、各層 $\exp(-i\gamma_\ell H_C)$ 続いて $\exp(-i\beta_\ell H_M)$）を Qiskit と PennyLane で統一
  - `QAOA(backend="qiskit" | "pennylane", expectation_mode="shots" | "exact", optimizer="finite_diff" | "cobyla" | "powell" | "nelder-mead" | "spsa", init_params=..., problem_scope="maxcut" | "general_qubo", max_qubits=12)` をサポート
  - PennyLane 実行時は `dependencies` / `backend` / `conversion_path` / `provenance.framework` から Qiskit 依存を完全に除外し、既存の `algorithm_id="qaoa.qiskit"` および保存済み v0.3.11 / v0.3.12 JSON との後方互換性を維持
- **Application / 3 階層 Pipeline / Model Exchange / Catalog 統合** (`qudas.application.base`, `qudas.pipeline.builtins`, `qudas.pipeline.model`, `qudas.result.visualize`, `qudas.api`):
  - `MaxCutNetworkPartitionAdapter` (`post_hoc` / `constrained`)、`KnapsackResourceAllocationAdapter` (`problem_scope="general_qubo"`, `items + slack <= max_qubits`)、`TSPRouteOptimizationAdapter` (`problem_scope="general_qubo"`, $N \le 3$ の 9 量子ビット) を共通 Application Input / Output Schema のまま Qiskit / PennyLane で切替可能に統合
  - `max_qubits` 超過（$N \ge 4$ TSP 等）や非対応 `problem_scope` は実行前に明示エラーで拒否し、Catalog メタデータへ対応条件と未実装範囲（XY-mixer 等）を正確に記載
  - `QdPipelineModel` 保存・復元・`check_environment_compatibility(available_backends=...)`・`TypedPipeline`・`AlgorithmPackage`・比較指標・可視化（`shots` 時 `QdGateOutput` 委譲、`exact` 時収束プロット）を統合
- **サンプル & ドキュメント**:
  - `examples/v03x/enterprise_16_qaoa_sdk_portability.py`、Sphinx `whatsnew_0_3_13.rst`・`api/gate_algorithms.rst` QAOA セクションを追加

---

## [0.3.12] - 2026-11-30 (local checkpoint, unpublished)
### Fixed / Hardened
- **IQAE 統計的正当性の厳密化** (`qudas.algorithms.amplitude_estimation`, `qudas.application.probability`, `qudas.result.visualize`, `docs/architecture/iqae-statistical-guarantee.md`):
  - 適応的な Grover 反復回数 `k` の切り替えと同一 `k` での逐次プーリングを確率論的に厳密に正当化するため、Jeffreys 事前分布 ($\mathrm{Beta}(0.5, 0.5)$) 混合超マルチンゲールに基づく **Beta-Binomial Martingale Confidence Sequence** (`ci_method="martingale_cs"` を既定化) と `epoch_budget` による任意停止安全ガードを導入（Ville の不等式により $\mathbb{P}(\exists t: a \notin \mathrm{CS}_t) \le \alpha$ が任意の停止規則の下で成立）
  - Grover 角度の半円周・周期逆変換（`_resolve_half_circle_and_base_period`）の wrap-around 不安定性を修正し、`max_k` 上限を 4096 へ引き上げ
  - 旧単一ラウンド Clopper-Pearson + 固定反復割り当て経路を `ci_method="clopper_pearson_bonferroni"` として明示的にオプトイン保持しつつ、適応的停止時の全体被覆保証が成り立たないこと（`overall_coverage_guaranteed=False`）を Result / `statistical_audit` / 可視化ラベル / Catalog で明示区別
- **QuantumKernel / SVM の数値的監査** (`qudas.algorithms.quantum_kernel`, `qudas.application.classification`):
  - `K_train` の PSD クリップ前後の Frobenius ノルム・相対変化率（`psd_projection_relative_delta`）・`[0, 1]` 境界逸脱（`values_in_unit_interval`）・Train/Test カーネル空間の整合性フラグ（`train_test_feature_space_consistent`）を監査記録として追加
  - `QuantumKernelClassification.cross_validate()` によるリーク防止 per-fold 前処理付き CV 評価、`effective_cv_folds` / `small_sample_calibration_warning`、decision score 符号規約、小規模精度から汎用性能を主張しない `scope_note` を明示
- **Catalog / Schema 整合と JSON Schema 検証強化** (`qudas.core.contract`, `qudas.application.*`):
  - `DataContract._validate_json_schema()` に `anyOf` および `minProperties` 検証を追加し、`fmqa.feature_selection`, `fmqa.design_optimization`, `tsp.route_optimization`, `clustering.quantum_kernel` が空辞書等の無効入力を確実に拒否するよう厳格化
- **Sphinx 警告 46 件の完全解消** (`sphinx_docs/source/conf.py`, `qudas/core/contract.py`, `qudas/algorithms/fmqa.py`, `qudas/application/fmqa_evaluators.py`, `qudas/exchange/pennylane_io.py`, `qudas/model/provenance.py`, `qudas/algorithms/amplitude_estimation.py`):
  - `napoleon_use_ivar = True` と docstring RST 構文修正により `sphinx-build -E -a -W` を警告 0 件で通過
- **Python 3.11 / 3.12 および PuLP 3.x / 4.x 互換性実証** (`pyproject.toml`, `qudas/annealing/ir.py`, `qudas/qudata/qudata_input.py`):
  - `pyproject.toml` に `"PuLP>=2.7,<4"` を明記しつつ、`to_pulp()` が PuLP 4.x の `prob.add_variable()` にも両対応するよう改善し、Python 3.10.13 / 3.11.17 / 3.12.11 全環境でフル依存テスト通過を実証

---

## [0.3.11] - 2026-11-30 (local checkpoint, unpublished)
### Added
- **Gate Application 再利用 (`QuantumKernelClassification`)** (`qudas.application.classification`, `qudas.problem.kernel`, `qudas.algorithms.quantum_kernel`):
  - 既存の `QuantumKernel` アルゴリズムを再実装せず教師あり分類（`classification.quantum_kernel`）へ再利用する `QuantumKernelClassification` / `QuantumKernelClassificationAdapter` を追加
  - Train-only 前処理（データリーク防止）、scikit-learn `precomputed` SVC、`K_test` への無条件 PSD 射影禁止、Platt 校正ゲート（`probability=True` 時のみ）、古典 RBF SVM ベースライン比較、再学習ベースの安全な保存方針を実装
- **IQAE PennyLane バックエンドと統計監査** (`qudas.algorithms.amplitude_estimation`, `qudas.problem.amplitude`):
  - 推定ロジックを共有したまま `IterativeAmplitudeEstimation(backend="pennylane")` に対応（Qiskit 非依存の `QdAlgorithmIR` 状態準備・オラクル・Grover 演算子分解と `QdGateExecutor(provider="pennylane")` 実行）
  - 単一ラウンド Clopper-Pearson、Bonferroni 反復予算配分、同一 `k` 累積プーリング境界を記録する `provenance.statistical_audit` を追加
- **FMQA Application 化と安全な評価関数管理** (`qudas.application.fmqa_app`, `qudas.application.fmqa_evaluators`):
  - 共通 `BlackBoxBinaryProblem` / `FMQA` を再利用する `FeatureSelection` (`fmqa.feature_selection`) と `BinaryDesignOptimization` (`fmqa.design_optimization`) を追加
  - 宣言的 `evaluator_spec`、登録済み `evaluator_id`、実行時任意 Callable、非シリアライズ区分を分離し、任意 Python Callable や `pickle` / `eval` / `exec` の JSON 保存を厳格拒否
- **Model Exchange・Metrics・可視化・Catalog・Sphinx・サンプル統合**:
  - `QdPipelineModel._coerce_run_output_to_result()` / `check_environment_compatibility()` を全 v0.3.x Application・PennyLane バックエンド・登録済み評価関数 ID に対応
  - 新規 Metrics（`classification_accuracy`, `classification_f1`, `kernel_psd_delta`, `fm_qubo_mismatch`, `blackbox_evaluations`）、異定義 Metric 比較禁止チェック、FMQA 収束／Kernel Train・Test 可視化、拡張 `catalog()`（`partial_or_unimplemented` 区分明記）を追加
  - Sphinx `whatsnew_0_3_7`〜`0_3_11`・API リファレンス・利用者ガイド、および新規サンプル 6 本（`examples/v03x/enterprise_10_*.py` 〜 `enterprise_15_*.py`）を追加

---

## [0.3.10] - 2026-11-29 (local checkpoint, unpublished)
### Added
- `BlackBoxBinaryProblem` / `FMQA` (`fmqa.hybrid`)、PennyLane Gate SDK アダプタ (`qudas.exchange.pennylane_io`, `QdGateExecutor(provider="pennylane")`)、`VQE` / `QuantumKernel` の PennyLane 切替対応、Catalog メタデータと `examples/v03x/` ショーケース 6 本を追加

## [0.3.9] - 2026-11-29 (local checkpoint, unpublished)
### Added
- Gate Application Library (`qudas.applications`: `ProbabilityEstimation`, `QuantumKernelClustering`, `VQEGroundState`) を追加

## [0.3.8] - 2026-11-29 (local checkpoint, unpublished)
### Added
- `QdProblem` 基底、`HamiltonianProblem` / `VQE`、`AmplitudeEstimationProblem` / `IterativeAmplitudeEstimation`、`QuantumKernelProblem` / `QuantumKernel`、ゲート系 Metrics と可視化を追加

## [0.3.7] - 2026-11-28 (local checkpoint, unpublished)
### Fixed
- `ConversionGraph` / `ArtifactConverter` の多段変換損失伝搬修正および `TSPProblem` 評価タイミング／資源計測を統一

---

## [0.3.6] - 2026-11-28 (local checkpoint, unpublished)
### Added
- **環境・統計 Benchmark 信頼性・サイズ依存性・企業価値計測** (`qudas.metrics`, `qudas.result`, `qudas.exchange`):
  - `qudas.metrics` / `QdComparisonResult` / `QdBenchmarkResult` に `NaN`/`Inf` 有限値フィルタリング、実行環境不整合警告、制約モード混在警告、確率的手法の重複 seed 警告、サイズ重複インスタンス検出、`KnapsackProblem` 自動サイズ推論、`ALGORITHM_REGISTRY` の `seed` パラメータ検出を追加
  - `qudas.exchange.gate_io` の OpenQASM 3 サブセットパーサを純粋 Python AST 操作列 `_parse_openqasm3_to_ops()` へ分離し、`qiskit` 未導入のコアのみ環境でも `import_openqasm(..., version=3)` → `QdAlgorithmIR` 変換が動作するよう改善
  - `examples/benchmark_value_comparison_v036.py` を追加し、MaxCut・Knapsack・TSP の小規模範囲での Qudas オーバーヘッド分離計測（`tracemalloc`・JSON サイズ・保存/読込時間）および docstring/コメント除外 AST 行数と共有ライブラリ側 LOC を併記した企業価値比較を実装
  - 3階層 I/O 総合 Acceptance Suite（D1〜D10: `tests/e2e/test_v036_acceptance_e2e.py`）および環境・統計検証 Suite（`tests/test_v036_benchmark_portability.py`）を追加

### Fixed
- `qudas.application.maxcut` の欠落 `Union` import（`F821`）および `qudas.annealing.ir` の `TYPE_CHECKING` 型注釈参照を修正し、`flake8 --select=E9,F63,F7,F82` をエラー 0 件へ解消

---

## [0.3.5] - 2026-11-28 (local checkpoint, unpublished)
### Added
- **第三の Application Adapter (`TSPRouteOptimizationAdapter`)** (`qudas.application.tsp`, `qudas.problem.tsp`):
  - 既存の `TSPProblem` と共通 `ApplicationAdapter` / `TypedPipeline` 契約を再利用し、都市座標 / 対称・非対称距離行列、`constraint_mode="post_hoc"|"constrained"`（`start_city`, `forbidden_edges`, `max_total_distance`）、巡回路の回転・反転同値判定（`canonicalize_tour`, `tours_equivalent`, `is_symmetric_distances`）、独立総移動距離再評価、構造的実行不可能性分析を実装（`tsp.route_optimization`）
  - `TSPProblem` に `is_valid_tour()`・任意制約（`business_constraints`, `enforce_constraints`）・無効巡回路 `float("inf")` ガードを追加
- **Algorithm ライブラリ拡充 & 安定化 (`SimulatedAnnealing`)** (`qudas.algorithms`, `qudas.algorithm`, `qudas.annealing.executor`):
  - `dwave-neal` (`neal.SimulatedAnnealingSampler`) を用いた型付き `SimulatedAnnealing` (`annealing.simulated_annealing`) を追加（`num_reads`, `num_sweeps`, `beta_range`, `seed` 検証、`QdAnnealingExecutor(provider="neal")`、`stochastic_annealing_heuristic` 分類、JSON 保存/復元、MaxCut/Knapsack/TSP 対応）
  - `run_qaoa_qiskit` の O(1) ノード索引化・パラメータ検証強化、`run_annealing_dimod` の `dimod` 未導入時エラー化、非有限目的値（無効巡回路等）の `None` 安全化を実装
- **SDK 相互運用性拡大** (`qudas.exchange`, `qudas.model.graph`):
  - `qiskit-qasm3-import` 未導入環境向けの厳格な OpenQASM 3 サブセットパーサ（回転角式・古典ビット交差配線・`U`/`p`/`measure` 対応、動的制御 / `reset` の `UNSUPPORTED` 拒否）および `export_openqasm3` を追加
  - `ConversionGraph` に `amplify <-> annealing_ir`, `amplify -> qubo`, `pyqubo <-> annealing_ir`, `sympy <-> annealing_ir`, `pulp <-> annealing_ir` の双方向変換および定数項欠落検出を追加
- **実 Provider メタデータ境界** (`qudas.result.provider`):
  - `ProviderJobMetadata`, `normalize_provider_metadata()`, `apply_provider_metadata()` を追加し、IBM Quantum / Qiskit Runtime・Fixstars Amplify・dimod / neal のローカルオブジェクトや匿名 Fixture から `backend_name`, `job_id`, `execution_status`, 時刻, `queue_time_s`, `qpu_time_s`, `shots`, `num_reads`, `device_info`, `error_info` を秘密情報除外かつ推測補完なし（未提供は `None`）で共通 `QdExperimentResult` へ正規化

---

## [0.3.4] - 2026-11-28 (local checkpoint, unpublished)
### Added
- **統一 I/O Contract・意味保存・実行時ハードニング** (`qudas.core.contract`, `qudas.model.graph`, `qudas.exchange`):
  - `DataContract.allow_nan` と有限値検査（`NaN`/`Inf` 拒否、`QdAnnealingIR` / 配列 / `QdExperimentResult` 対象）および `unit` / `variable_order` / `provenance` 検証を追加
  - `ConversionGraph.safe_convert()` / `qudas.exchange.safe_convert()` に `allow_constant_shift: bool = False` を追加し、QUBO 変換で定数項（offset）が欠落する場合は `ConversionKind.APPROXIMATE`（`semantic_equivalence="constant_shift_only"`）へ降格してデフォルトで拒否
  - `TypedPipeline.add_step()` が `QdAlgorithm` / `AlgorithmStepAdapter` の直接指定をサポートし、非文字列 `type_id` での `TypeError` を明示エラー化
- **制約最適化・意味検査テスト** (`tests/test_v034_hardening.py`): 異常系 I/O Contract、Parallel/Branch/Join/Sub-pipeline/Loop の状態隔離と再現検証、定数項欠落拒否、MaxCut/Knapsack の構造的実行不可能性判定の健全性を検証

### Fixed
- **Pipeline Runtime / Model 状態隔離・整合修正** (`qudas.pipeline`):
  - `AdvancedPipelineRuntime` の Parallel 実行時に単一ブランチが `list` を返しても `_ParallelJoinInput` により正しく識別・集約し、`context` / 入力ペイロードの `deepcopy` 隔離、未選択 Branch の `__skipped_nodes__` 除外、スレッド安全な `conversion_history` 集約を修正
  - `QdPipelineModel.validate()` の `qudas.subpipeline` 再帰検証、`needs_advanced_runtime()` の `loop_feedback` 検出、`check_environment_compatibility()` の依存抽出、`ApplicationAdapter.build_pipeline_model()` の `python >= 3.8` 互換要件を修正
  - `QdPipeline.to_model()` の `ApplicationEncodeStep` / `ApplicationDecodeStep` 直列化および `RegisteredAlgorithmStep.optimize()` の `io_contract` 強制を修正
- **変換・表現の正当性修正** (`qudas.annealing.ir`, `qudas.gate.executor`, `qudas.problem.tsp`):
  - `QdAnnealingIR.__pow__` の 0 乗・負乗・`bool` 指数、および `from_array()` の 2D 正方行列検証を修正
  - `QdGateExecutor._block_to_qiskit` の複数量子ビット測定（`clbits=None`）の古典ビット配線を修正
  - `TSPProblem._build()` の one-hot 制約定数項 `2*n*P` を蓄積し、実行可能巡回路で QUBO エネルギーと巡回路長が一致するよう修正
- **制約最適化の判定健全性** (`qudas.application.maxcut`, `qudas.application.knapsack`):
  - 大規模問題（`n > 14`）や全探索未実施ケースで必要条件のみから誤って `structurally_feasible=True/False` と断定せず `None`（未検証）および `proof_scope` を返すよう修正し、二部成分上界・`max_items` 上界と厳密最適性証明条件を厳格化

---

## [0.3.3] - 2026-11-27 (local checkpoint, unpublished)
### Added
- **意味保存・形式変換の厳格検証** (`qudas.exchange.verify`, `qudas.annealing`, `qudas.gate`):
  - `verify_annealing_equivalence()` による小規模問題全ビット列挙 ($2^n$) での独立エネルギー・定数項等価性検証（`qubo`, `annealing_ir`, `annealing_input`, `dimod_bqm`, `ising`, `amplify`, `pyqubo`, `sympy`, `array`, `pandas`, `pulp`）
  - `verify_measurement_probabilities()` への `measure(q, c)` classical-bit 配線対応および `mode="exact"|"sampled"|"both"`（ショット誤差・TVD 評価）追加
  - `QdAnnealingIR.canonicalize()`, `evaluate()` および `ConversionGraph` 上の `annealing_ir <-> annealing_input`, `qd_algorithm_ir <-> gate_input`, `annealing_ir -> amplify` 無損失エッジ追加
  - `qubo` 辞書（定数項なし）変換時の `constant_offset_dropped` / `normalization_rule` 明示記録
- **Application I/O 制約意味検証 & 第二 Problem** (`qudas.application`, `qudas.problem`):
  - `MaxCutProblem` / `MaxCutNetworkPartitionAdapter` に `constraint_mode="post_hoc"|"constrained"` を追加し、`post_hoc_evaluation_only` と `in_problem_constraints`、さらに「問題自体の構造的実行不可能」と「Solver による実行可能解未発見」を明確に区別
  - 第二 Problem 向け `KnapsackResourceAllocationAdapter`（`knapsack.resource_allocation`）を追加し、同一 `ApplicationAdapter` 契約の汎用性を検証
- **統計 Benchmark・Metrics・Visualization** (`qudas.metrics`, `qudas.result`, `qudas.api`):
  - `compile_time`, `classical_optimize_time`, `anneal_time`, `queue_wait_time`, `num_variables`, `num_reads`, `compute_optimality_gap()` を追加（欠損・失敗を 0 に丸めず、`qpu_s` 推測禁止・計算方式資源分離）
  - `QdComparisonResult.summarize_by_algorithm()` / `statistical_summary()`（平均・標準偏差・best/worst・実行成功率・95%信頼区間・小標本警告・収束保証区分・`problem_fingerprint` 一致強制）
  - `QdBenchmarkResult` と `qudas.api.benchmark()` / `run_benchmark()`（複数試行・スケーリング検証）
  - `visualize_benchmark_distribution()`, `visualize_algorithm_comparison()`, `visualize_scaling()`（PNG 保存・非対話 `Agg` 対応）
- **再現性・Provenance・Model Exchange** (`qudas.model.provenance`, `qudas.pipeline.model`, `qudas.model.envelope`):
  - `collect_execution_environment()` と `QdExperimentResult.provenance` / `QdModelEnvelope.provenance` の拡充（Qudas/Schema/Python/SDK バージョン、Backend Capability、変換経路・区分、失敗情報）
  - `verify_result_reproducibility()` / `QdPipelineModel.verify_reproducibility()`（`exact` / `numerical` / `statistical` / `unreproducible` / `unverified` の 4 区分と環境互換検査の分離）
  - `check_environment_compatibility()` への Backend Capability・量子ビット数要件・依存バージョン差分警告の追加
- **評価・ドキュメント・E2E**: `examples/benchmark_value_comparison_v033.py`, `docs/guides/v0.3.3-semantic-benchmark.md`, `sphinx_docs/source/whatsnew_0_3_3.rst`, `tests/e2e/test_v033_semantic_benchmark_e2e.py`

### Fixed
- **Qiskit 2.x OpenQASM 互換バグ修正** (`qudas.gate.ir`): `QdAlgorithmIR.from_qasm()` が Qiskit 2.x で空となる `inst.parameters` を参照して回転角（`rx`/`ry`/`rz`）が脱落していた問題を `inst.params` 参照へ修正し、`clbits` 配線・ゲートマップ・`loads_openqasm3` 未対応判定（`UNSUPPORTED`）を整備
- **QUBO 定数項・重複キー・QAOA 制約・シード修正**:
  - `QdAnnealingIR`（`from_pulp`, `from_sympy`, `from_dimod_bqm`, `to_amplify`, `to_pyqubo`, `to_sympy`, `to_pulp`, `to_networkx`, `__mul__`, `__pow__`）および `QdAnnealingExecutor` の定数項・Spin/Binary 変換・係数累積を修正
  - `run_qaoa_qiskit` の `feasibility=True` ハードコードを廃止して `problem.reevaluate()` に統一し、全ステップへ `seed_simulator` を伝播

---

## [0.3.2] - 2026-11-27 (local checkpoint, unpublished)
### Added
- **Typed Pipeline / DAG Contract 検証** (`qudas.core.contract`, `qudas.pipeline.typed`):
  - `DataContract` 拡張（`shape`, `ndim`, `dtype`, `role`, `unit`, `required`, `variable_order`, `bit_order`, `schema_version`, `conversion_format`, `artifact_type`, `converter_id`）および `DataContract.from_schema_dict()` / `StepIOContract.from_dict()` / `check_contract_compatibility()` / `ContractCompatibilityReport`
  - `TypedPipeline`, `TypedStep`, `PipelineContractReport`, `validate_pipeline_model_contracts()`, `validate_pipeline_contracts()`（Sequential / DAG / Branch / Join / Sub-Pipeline / Loop / Parallel の入出力・フィードバック検証）
  - `ArtifactConverterRegistry.safe_convert()` と `ConversionGraph.safe_convert()`（`APPROXIMATE` / `PROBLEM_LEVEL` の無条件自動適用禁止・`UNSUPPORTED` 拒否）
- **Application I/O 層** (`qudas.application`, `qudas.pipeline.builtins`):
  - `ApplicationAdapter`, `ApplicationValidationError`, `register_application_adapter`, `get_application_adapter`, `list_application_adapters`
  - `MaxCutNetworkPartitionAdapter`（既存 `MaxCutProblem.from_edge_list()` / `decode()` / `reevaluate()` を再利用し、`ClassicalExact` / `DimodExact` / `QAOA` を同一出力スキーマで切替）
  - 組み込み Step `qudas.application.encode` / `qudas.application.decode`、`qudas.api.catalog()["application_adapters"]`
- **Framework I/O 整合と正規化** (`qudas.exchange.normalize`, `qudas.exchange.verify`, `qudas.annealing`):
  - `bitstring_to_assignment()`, `normalize_framework_output()`, `verify_framework_output_contract()`, `verify_measurement_objective_correspondence()`
  - `QdAnnealingIR.offset` 導入による QUBO 定数項（`KnapsackProblem.constant` 等）の貫通保持と `annealing_ir` ↔ `ising` 定数項保存
  - `QdGateOutput` / `QdAnnealingOutput` / executor への `bit_order`・`shots` / `num_reads` 付与
- **Pipeline Exchange & 異環境互換性** (`qudas.pipeline.model`):
  - 3階層 Contract、`dependencies`、`execution_requirements`、`backend_capabilities` の JSON Round-trip、保存時/ロード時の秘密情報拒否、`check_environment_compatibility()`
- **ドキュメント・サンプル**: `docs/architecture/io-contract.md`（v0.3.2 改訂）、`docs/guides/v0.3.2-typed-io.md`、`examples/maxcut_application_v032.py`

### Fixed / Changed
- `KnapsackProblem.__init__` で親クラスへ `constant=self.constant` を正しく渡すよう修正、`KnapsackProblem.decode()` の辞書アンラップ対応
- `AdvancedPipelineRuntime` のダイヤモンド分岐合流 (`dead_edges` 判定) および `join` カスタムリデューサ実行を修正
- `QdPipelineModel.run()` / `QdPipeline` は Contract 未指定 Step の後方互換を維持

---

## [0.3.1] - 2026-11-27 (local checkpoint, unpublished)
### Added
- **3階層統一 I/O Contract 基礎** (`qudas.core.contract`): `IOLayer`, `DataContract`, `StepIOContract`, `ContractViolationError` および設計仕様書 `docs/architecture/io-contract.md`
- **Algorithm クラス API** (`qudas.algorithms`): 型注釈・パラメータ検証・設定/状態分離・JSON 互換を備えた `QdAlgorithm`, `ClassicalExact`, `DimodExact`, `QAOA`, `register_custom_algorithm`
- **共通 Metrics** (`qudas.metrics`): `MetricSpec`, `MetricDirection`, `register_metric`, `validate_metric_comparison`、組み込み 9 指標（`problem_objective`, `total_time`, `qpu_time`, `feasibility`, `minimized_energy`, `num_qubits`, `gate_count`, `circuit_depth`, `shots`）
- **型付き比較と可視化統合** (`qudas.result`, `qudas.api`): `compare_experiments()` → `QdComparisonResult`、`QdExperimentResult.visualize()`、`QdComparisonResult.visualize()`（既存 `QdGateOutput.visualize()` / `QdAnnealingOutput.visualize()` へ優先委譲）
- **Pipeline 統合**: `AlgorithmStepAdapter`、`QdPipeline([("solver", QAOA(...))])`、`QdPipeline.to_model()`、シリアライズ可能 Step `qudas.algorithm.runner`
- ガイド・サンプル: `docs/guides/v0.3.1-unified-api.md`, `examples/maxcut_unified_v031.py`

### Changed
- `qudas.api.solve` / `solve_many` / `compare` が文字列 ID に加え `QdAlgorithm` インスタンスも受理するよう拡張（既存 API 完全互換）
- `QdGateOutput.visualize()` / `QdAnnealingOutput.visualize()` に任意引数 `show` / `save_path` と Figure 返却を追加（引数なし呼び出し完全互換）
- `qaoa.qiskit` runner が実回路から `gate_count` / `circuit_depth` を算出し、`raw["gate_output"]` と問題 `provenance` を付与するよう改善

---

## [0.3.0] - 2026-11-25
### Added
- **Pipeline Model** (`QdPipelineModel`): Node/Edge/Parameters/ControlFlow の JSON 永続化・検証・`materialize()`→`QdPipeline`
- **Advanced Pipeline Runtime**: Branch / Join / Sub-Pipeline / 論理 Parallel / 安全 Loop
- **Conversion Graph** (`qudas.model.graph`): 経路探索・最弱 kind・Capability 同期
- **意味保存検証** (`qudas.exchange.verify`): ユニタリ（位相込み）/ 測定確率 / QUBO / Ising / Pipeline 型
- **Model Envelope** (`qudas.model`): schema_version / ConversionReport（lossless/approximate/problem_level/unsupported）
- **Problem Library**: `MaxCutProblem`, `KnapsackProblem`, `TSPProblem`, `BinaryOptimizationProblem`
- **Algorithm Library / Package**: classical.exact / annealing.dimod_exact / qaoa.qiskit（サンプル）
- **共通 Result** (`QdExperimentResult`) と比較 (`compare_results`)
- **Exchange**: Qiskit/OpenQASM2/OpenQASM3（部分）Import、Capability Check、QIR Contract、Gate↔Annealing 拒否
- 高レベル API `qudas.api.solve` / `compare` / `catalog`
- 位置づけと比較: `docs/competitive-comparison.md`、ベンチマーク: `docs/benchmarks/`
- 相互運用仕様: `docs/architecture/interoperability.md`
- ガイド: `docs/guides/*.md`、サンプル `examples/maxcut_compare.py`

### Security
- レガシー FMQA サンプルから Amplify トークンのハードコードを除去し、`AMPLIFY_TOKEN` 環境変数を必須化

### Changed
- `annealing` / `all` extra の Amplify 依存を `amplify>=1.0,<1.7` に制約（後述の既知制限のため）

### Notes
- 既存 Stable API（`QdPipeline` / `QuData` / Gate・Annealing）は維持（Additive リリース）
- `QdPipeline.models`（学習格納）と `QdPipelineModel`（仕様）は別概念
- QAOA 実装は論文の完全再現ではない（Adapt 実証用）
- 分散 Scheduler / 独自 QASM・QIR コンパイラは非目標
- OpenQASM3 は部分対応、QIR は Adapter Contract のみ、Gate↔Annealing 任意変換は unsupported
- QPLAT 専用実装は本公開ツリーに含まない

### Known Limitations
- **Amplify 1.7.2+ × Qiskit 同一プロセス:** macOS arm64 / Python 3.10・3.12 で、Qudas を介さずとも `import amplify` と `import qiskit` の併用で segfault を確認。原因は Amplify ネイティブ拡張側（Qudas ロジックではない）。ゲートとアニーリングを同一プロセスで使う場合は `amplify<1.7`（例: 1.6.3）を使用するか、プロセスを分離すること
- Amplify 単体（qiskit 非ロード）の 1.7.3 は同環境で動作確認済み。qiskit なしで 1.7.x が必要な場合は個別に上書きインストール可能（自己責任）

---

## [0.2.6] - 2026-09-18
### Added
- `QuData` facade 向け契約テスト（`tests/qudata/test_qudata_facade.py`）
- Sphinx whatsnew（0.2.3 / 0.2.4 / 0.2.5 / 0.2.6）と `docs/v0.2.6` スナップショット

### Changed
- **QuData 責務の明確化:** 変換専用 Public 入口として維持。実装の正は `QdAnnealingIR` / `QdAnnealingOutput`。実行は Executor 別経路
- `QuData.input(mode="gate")` を `NotImplementedError` に変更（回路は `qudas.gate` を使用）
- Pipeline の公式サポート API を現行実装に合わせて文書化（未サポートを明示）
- packaging: `find_packages` 化、`__version__` は開発ツリーで `VERSION` 優先
- README / Sphinx / DEVELOPER.md を上記方針に合わせて更新

### Deprecated
- `QuDataInput` / `QuDataOutput`（`DeprecationWarning`。移行先は `QuData` または annealing 側クラス。削除は v0.3 目標）

### Fixed
- `qudas.core` の新名（`QdInputBase` 等）が `__all__` と一致しない問題を修正
- Executor の naive fallback 時に警告を出すよう変更（黙った成功を回避）
- CI の存在しない `requirements.txt` 参照を削除

---

## [0.2.5] - 2026-08-27
### Fixed
- 量子ゲート Executor（`QdGateExecutor`）の qiskit 実行時、測定ゲートありの回路で `measure_all()` による二重測定が起きる問題を修正。

---

## [0.2.4] - 2026-08-27
### Fixed
- Amplify SDK のバージョン差による実行バグを修正（`from_amplify` が v0 / v1 両対応）。

---

## [0.2.3] - 2026-08-27
### Fixed
- 量子ゲートの qiskit による実行のバグ修正。

---

## [0.2.2] - 2026-05-15
### Changed
- Sphinx ドキュメントの構成整理、概念図の更新、`README.md` の整備（全体像・インストール例・パイプライン節など）。ライブラリの公開 API に関する機能追加はありません。

### Fixed
- 既存動作を変えない範囲の軽微な修正（後方互換を維持）。

---

## [0.2.1] - 2026-03-13
### Added
- パイプラインを拡張: `artifacts`、`base`、`blocks`（`base_block` / `classical_block` / `quantum_block`）、`converter` を追加し、パイプライン基盤を整備。
- アニーリング・ゲート両方の出力（`QdAnnealingOutput` / ゲート出力）に統計情報を追加。`qudas.core.statistics` を新設。
- VQE 用サンプルコードを追加（`examples/vqe/run_vqe.py`、`examples/vqe/vqe_steps.py`）。

### Changed
- パイプライン構造を更新（`pipeline.py` の拡張、ステップ関連の整理）。
- `README.md` およびドキュメントを修正。
- import 周りを整理（`qudas/__init__.py`、`qudas/annealing/ir.py`、`qudata_input.py`、`qudata_output.py`、`pyproject.toml` の依存定義など）。

### Fixed
- バージョン表記の修正（`pyproject.toml`）。
- `.gitignore` に必要な無視パターンを追加。

---

## [0.2.0] - 2025-07-18
### Added
- 量子ゲート方式に対応する `qudas.gate` パッケージを追加し、`QdGateExecutor` などの主要 API を実装。
- `README.md` を「利用者向け」「開発者向け」に分割し、クイックスタート & API 遷移ガイドを追加。
- `run_split()` によるブロック並列実行機能を Gate Executor に実装。

### Changed
- アニーリング API を刷新: `AnnealingExecutor.execute()` → `QdAnnealingExecutor.run()`、戻り値を dict から `QdAnnealingOutput` へ変更。
- `VERSION` を `0.1.5` → `0.2.0` に更新。

### Deprecated / Removed
- 旧 `AnnealingExecutor` クラスは非推奨。v0.3 で削除予定。

### Fixed
- 小規模なバグ修正および型ヒントの改善。

---

## [0.1.0] - 2024-10-16
### Added
- パッケージの基本的な構成を作成（`qudas`ディレクトリにメインコードを配置）。
- `examples`ディレクトリにサンプルコードを追加。
- ドキュメントを`docs`ディレクトリに配置。
- ユニットテストを`test`ディレクトリに追加。
- パッケージメタデータの定義を`pyproject.toml`に追加。
- ライセンス情報を`LICENSE`ファイルに記載。
- パッケージの概要を`README.md`に記載。

### Fixed
- 初期セットアップ時のディレクトリ構造とファイル配置に関する修正。

### Changed
- 初期リリース。
