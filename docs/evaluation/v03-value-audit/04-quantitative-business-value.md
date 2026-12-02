# 04. 定量的な利用価値

図: `results/figures/loc_maxcut_comparison.png`, `timing_maxcut_exact.png`  
生データ: `results/code-metrics.csv`, `loc-reduction.csv`, `sdk-switch-diff.csv`, `benchmark-results.csv`

## D1. コード量削減

\[
R_{\mathrm{LOC}}=\frac{L_{\mathrm{baseline}}-L_{\mathrm{Qudas}}}{L_{\mathrm{baseline}}}\times100\%
\]

| 比較（同等機能か明示） | baseline | Qudas | R_LOC |
|------------------------|----------|-------|-------|
| App相当（validate+convert+solve+decode+保存の手書き） vs App実行例 | 64 | 44 | **31.2%** |
| 最小 Exact（dimod） vs Qudas App例 | 44 | 44 | **0%**（優位なし） |
| SDK両実装合計 vs Qudas切替スクリプト | 99 | 39 | **60.6%** |

注: v0.2.6 style MaxCut（36）は機能が少なく、v0.3.28 App（44）より短いが **同等機能ではない**ため削減率に使わない。

### ライブラリ内部規模（参考・利用者LOCと別）

| 版 | qudas/ ファイル数 | py行数概算 |
|----|-------------------|------------|
| v0.2.6 | 37 | 3,931 |
| v0.3.0 | 70 | 8,237 |
| v0.3.6 | 90 | 22,593 |
| v0.3.28 | 120 | 44,817 |

利用者コード削減と、基盤保守コスト増大は同時に起きている。

## D2. SDK移植負担（QAOA Qiskit→PennyLane）

| | Direct | Qudas |
|--|--------|-------|
| 変更ファイル | 2（別実装） | 1 |
| 変更行（unified概算） | ≈55 | ≈1（`backend=`） |
| Result処理変更 | ビット順・counts APIが別 | 共通 Result |
| 保存モデル変更 | なし（元々無し） | 通常不要 |
| 移植後の出力一致 | **本設定では不一致**（5.0 vs 2.5） | 同様に不一致 |

移植の「書きやすさ」は実証。移植の「数値同一性」は未達（要 expectation_mode 等の契約）。

## D3. Algorithm再利用

| 共有実装 | App固有 | 実証 |
|----------|---------|------|
| QuantumKernel 1クラス | Classification / Clustering の入出力 | 同一ファイル import、両App実行PASS |
| IterativeAmplitudeEstimation | ProbabilityEstimation | p≈0.22 = 解析解 |
| FMQA | FeatureSelection / Design | 同一クラス。FSはヒューリスティック |
| AmplitudeAmplification | BooleanFeasibilitySearch | found=True |

重複削減の実態: Application は Algorithm を再実装せず `adapter.execute(..., algorithm)` に委譲。

## D4. 検証・安全性

`e_validation_cases.py`: **検出 6 / 対象不整合 6**

| ケース | 検出 |
|--------|------|
| 不正型 | ApplicationValidationError |
| 自己ループ | ApplicationValidationError |
| 未知頂点 | ApplicationValidationError |
| NaN weight | ApplicationValidationError |
| 非対応 Algorithm×Problem | ContractViolationError |
| 秘密混入モデル | 拒否（本スクリプトでは load 時例外） |

自動検出しにくい例: SDK間のショット最適化ゆらぎ、bit-endian の暗黙差、FMQA の局所解。

## D5. 開発工数とROI

| 項目 | 状態 |
|------|------|
| LOC削減 | **実測** |
| SDK変更量 | **実測** |
| 検証コード削減 | **実測**（手書き validation が Adapter に内包） |
| 開発工数（人時） | **未実測** |
| ROI | **未実測** |

### 定性的な企業価値

- **メリット**: アプリとソルバの境界固定、監査可能な入力検証、モデル交換、マルチSDK戦略の実装コスト低減。
- **デメリット**: 学習曲線、内部肥大、単純作業でのオーバーヘッド、ドキュメントの厚み。

人時を測っていないため、「何人月削減」は主張しない。
