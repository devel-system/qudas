# IQAE の統計的保証と信頼列設計（v0.3.12）

## 1. 課題の背景（v0.3.11 からの問題点）

Iterative Quantum Amplitude Estimation (IQAE; Grinko et al., 2021) では、量子状態準備回路 $A$ に対して

$$A|0\rangle = \sqrt{1-a}\,|\psi_0\rangle|0\rangle + \sqrt{a}\,|\psi_1\rangle|1\rangle, \quad a = \sin^2(\theta_a) \in [0, 1]$$

を準備し、Grover 演算子 $Q = A S_0 A^\dagger S_\chi$ を $k$ 回作用させた $Q^k A|0\rangle$ の目的量子ビットを測定すると、$\{0, 1\}$ 値ベルヌーイ試行列が成功確率

$$p_k = \sin^2\!\big((2k + 1)\theta_a\big) = \frac{1 - \cos\!\big((4k + 2)\theta_a\big)}{2}$$

に従って得られる。

従来の実装（`ci_method="clopper_pearson_bonferroni"`）は、以下の 2 つの点で適応的停止・プーリング下の全体信頼水準 $1 - \alpha$ を厳密に保証できていなかった：

1. **同一 $k$ での適応的追加測定と逐次プーリング（Sequential Peeking）**  
   $k$ が前進しない場合に同一 $k$ の観測を合算 $(S_{m}, N_m)$ し、各ステップ $m$ で固定標本 Clopper-Pearson 区間を繰り返すと、停止時刻や追加回数 $m$ が過去データに依存するため、第 1 種の過誤確率が固定標本水準 $\alpha_{\text{step}}$ を超過する（一般にステップあたり名目 $\alpha$ をそのまま使うと被覆率は $1 - \alpha$ より大幅に崩壊する）。
2. **データ依存 $k$ 選択下での全反復の和事象**  
   各ステップ $t$ で前回の確率区間から次回 $k_t$ を選択し、かつ半幅 $\frac{1}{2}(a_{\max,t} - a_{\min,t}) \le \varepsilon$ でデータ依存早期停止を行う場合、単一固定標本区間の単純適用では全体の同時被覆率 $\Pr(\exists t : a \notin [a_{\min,t}, a_{\max,t}]) \le \alpha$ は導けない。

---

## 2. Qudas v0.3.12 の採用方式：`Beta-Binomial Martingale CS + Distinct-k Epoch Bonferroni`

Qudas v0.3.12 では、`IterativeAmplitudeEstimation` の既定値（`ci_method="martingale_cs"`）として、**Jeffreys 混合超マルチンゲールによる有限標本信頼列（Confidence Sequence）**と、**distinct-$k$ エポック数の確定的上限 $E_{\text{budget}}$ 上での Bonferroni 配分**を組み合わせた厳密方式を採用する。

### 2.1 数学的前提

1. **理想回路・無バイアス・独立性（条件付きベルヌーイ過程）**  
   各ステップ $t = 0, 1, \dots$ において、`k_t` がフィルトレーション $\mathcal{F}_{t-1}$ に関して可測（過去の観測のみから決定）であり、与えられた $k_t$ のもとでの $M$ ショット測定結果 $X_{t,1}, \dots, X_{t,M} \mid \mathcal{F}_{t-1}$ が条件付き独立同分布な $\mathrm{Bernoulli}(p_{k_t})$ に従うこと。
   - 無バイアス理想シミュレータ（Qiskit `AerSimulator` / `Statevector`、PennyLane `default.qubit`）では厳密に成立する。
   - **ハードウェア雑音・ゲート誤り・読み出しバイアスを含む実量子デバイスは本モデルの仮定外**である。
2. **単調半円条件の保存**  
   `FindNextK` は $K_t = 4k_t + 2$ に対して角度区間 $K_t[\theta_{\min,t-1}, \theta_{\max,t-1}]$ が単一の半円 $[m\pi, (m+1)\pi]$ 内に収まる $k_t$ のみを選択し（幾何比 $K_t \ge r K_{t-1},\; r=2.0$）、逆変換の単調性・単射性を保証する。

### 2.2 エポック内マルチンゲール信頼列（Jeffreys Mixture Supermartingale）

Grover 反復回数 $k$ が一定の連続区間を **epoch $e$** と呼び、そのエポック内の累積観測数を $n$、累積ヒット数（`1` の回数）を $S_n = \sum_{i=1}^n X_i$ とする。事前分布として Jeffreys 事前分布 $\mathrm{Beta}(a_0, b_0)$（$a_0 = b_0 = 0.5$）を取ると、任意の候補パラメータ $p \in (0, 1)$ に対する確率比過程は

$$M_n(p; S_n) = \int_0^1 \frac{q^{S_n}(1-q)^{n-S_n}}{p^{S_n}(1-p)^{n-S_n}} \, \mathrm{d}\mathrm{Beta}(q; a_0, b_0) = \frac{B(S_n + a_0,\, n - S_n + b_0)}{B(a_0, b_0)\, p^{S_n} (1-p)^{n-S_n}}$$

で与えられる（ただし $M_0(p) = 1$）。$B(\cdot,\cdot)$ はベータ関数であり、実装ではオーバーフロー防止のため対数ベータ関数 $\mathrm{betaln}$ を用いて $\log M_n(p; S_n)$ を評価する。

真の成功確率 $p = p_{k^{(e)}}$ に対して、$\{M_n(p_{k^{(e)}})\}_{n \ge 0}$ は条件付き期待値が $\mathbb{E}[M_n(p) \mid \mathcal{F}_{n-1}] = M_{n-1}(p)$ を満たす**非負マルチンゲール**（$M_0 = 1$）である。したがって **Ville の不等式（Ville, 1939）** より、任意の停止時刻・適応的追加測定回数 $m \ge 1$ に対して

$$\Pr\!\left(\exists n \ge 1 : M_n(p_{k^{(e)}}) \ge \frac{1}{\alpha_e} \,\middle|\, \mathcal{F}_{T_e - 1}\right) \le \alpha_e$$

が**非漸近・有限標本で厳密に**成立する。各ステップで構築される信頼列

$$\mathrm{CS}^{(e)}_n(\alpha_e) = \left\{ p \in [0, 1] : M_n(p; S_n) < \frac{1}{\alpha_e} \right\}$$

は、$0 < S_n < n$ で厳密凸な対数尤度比の下位集合であるため単一の閉区間 $[p_{\mathrm{lo}}, p_{\mathrm{hi}}]$ となり、端点 $S_n = 0$（$p_{\mathrm{lo}} = 0$）および $S_n = n$（$p_{\mathrm{hi}} = 1$）を含めて閉形式／高精度二分法で厳密に求められる。

### 2.3 Distinct-$k$ エポック数の確定的上限と全体同時被覆の証明

未終了の任意の時刻において、$\text{half\_width} = \frac{1}{2}(\sin^2\theta_{\max} - \sin^2\theta_{\min}) > \varepsilon$ であるから、平均値の定理（$|\frac{\mathrm{d}}{\mathrm{d}\theta}\sin^2\theta| = |\sin 2\theta| \le 1$）より

$$\Delta\theta = \theta_{\max} - \theta_{\min} \ge 2\,\text{half\_width} > 2\varepsilon.$$

また `FindNextK` は探索条件として $K_e \le \frac{\pi}{2\Delta\theta} < \frac{\pi}{4\varepsilon}$ のみを許可し、かつ $k$ が前進するたびに $K_0 = 2,\; K_1 \ge 6,\; K_e \ge r K_{e-1}\; (r=2.0)$ で増加する。したがって異なる $k$ を訪問するエポック総数 $E_{\text{used}}$ は、常に確定的な上限

$$E_{\text{budget}} = \min\!\left(\text{max\_iterations},\; 2 + \max\!\left(0,\, \left\lfloor \log_r\!\left(\max\!\left(\frac{\pi}{8\varepsilon},\, 1\right)\right) \right\rfloor\right)\right)$$

以下に抑えられ、実行時にも `distinct_k_epochs_used >= epoch_budget` 以降は新規 $k$ 遷移を禁止して現在エポックでプールを継続するハードガードを設けることで $E_{\text{used}} \le E_{\text{budget}}$ が不変条件として保証される。

各エポックに $\alpha_e = \alpha / E_{\text{budget}}$ を配分すると、停止時刻 $\tau \le \text{max\_iterations}$（早期停止・予算打ち切りを含む任意のデータ依存停止時刻）に対し、和事象の不等式と反復期待値の法則から：

$$\begin{aligned}
\Pr\!\big(\exists t \le \tau : a \notin [a_{\min,t}, a_{\max,t}]\big)
&\le \Pr\!\big(\exists e \in \{1, \dots, E_{\text{used}}\},\; \exists n \ge 1 : p_{k^{(e)}} \notin \mathrm{CS}^{(e)}_n(\alpha_e)\big) \\
&\le \sum_{e=1}^{E_{\text{budget}}} \mathbb{E}\!\left[\Pr\!\left(\exists n \ge 1 : p_{k^{(e)}} \notin \mathrm{CS}^{(e)}_n(\alpha_e) \,\middle|\, \mathcal{F}_{T_e - 1}\right)\right] \\
&\le \sum_{e=1}^{E_{\text{budget}}} \alpha_e = \alpha.
\end{aligned}$$

ゆえに、

$$\Pr\!\big(\forall t \le \tau,\; a \in [a_{\min,t}, a_{\max,t}]\big) \ge 1 - \alpha$$

が **すべての $a \in [0, 1]$、すべての `shots >= 1`、すべての適応的 $k$ 選択・同一 $k$ プーリング・停止規則のもとで厳密に保証**される。

---

## 3. 保証範囲と限界の明確な区別

| 項目 | `ci_method="martingale_cs"`（既定） | `ci_method="clopper_pearson_bonferroni"`（レガシー互換） | `execution_mode="exact"` |
|---|---|---|---|
| **全体同時被覆率 $\ge 1 - \alpha$** | **厳密保証（有限標本）** | **非保証**（同一 $k$ プール・早期停止により近似） | 決定論的（数値誤差 $10^{-12}$） |
| **対応振幅範囲** | 任意の $a \in [0, 1]$（$a=0, 1$ 含む） | 任意（ただし境界での保証は未補正） | 任意の $a \in [0, 1]$ |
| **最小ショット数要件** | `shots >= 1`（少数ショットでも被覆維持） | 漸近的ではなく単発固定標本のみ厳密 | N/A |
| **目標幅 `half_width <= epsilon` の到達性** | **予算依存（非保証）**：`max_iterations * shots` が小さすぎると未到達のまま打ち切られ得る（`target_epsilon_achieved=False` として明示、CI の被覆自体は有効） | 予算依存（非保証） | 到達（有限 `max_iterations` で指数収束） |
| **実機雑音（NISQ ノイズ）** | **モデル対象外**（無バイアス回路が前提） | モデル対象外 | モデル対象外 |

---

## 4. Qiskit / PennyLane での共通化と出力スキーマ

- 両バックエンドとも同一の統計モジュール（`_beta_binomial_martingale_cs`, `_compute_epoch_budget`, `_resolve_half_circle_and_base_period`, `_find_next_k`）を共有する。
- `QdExperimentResult.provenance["statistical_audit"]` および `ApplicationOutput["statistical_audit"]` に以下が記録される：
  - `ci_method`: `"beta_binomial_martingale_cs"` / `"clopper_pearson_exact_binomial"` / `"exact_statevector_numerical_tolerance"`
  - `alpha_allocation_policy`: `"ville_martingale_cs_plus_epoch_bonferroni"` / `"bonferroni_max_iterations"` / `"exact_no_sampling"`
  - `epoch_budget`, `distinct_k_epochs_used`, `alpha_per_epoch`
  - `overall_coverage_guaranteed`: `True` / `False`
  - `target_epsilon_achieved`: `True` / `False`
  - `mathematical_guarantee_scope`, `overall_adaptive_ci_caveat`
- `qudas.result.visualize.visualize_experiment_result()` は `overall_coverage_guaranteed == False` の場合、凡例に `"Unadjusted sequential CI (... NOT strictly guaranteed)"` を明示し、保証できない信頼水準を主張しない。

---

## 5. v0.3.14 独立再監査（実装 ↔ 主張の一致）

v0.3.14 では、既存テストが通ること自体ではなく、**主張する被覆保証と更新規則の一致**を独立に再確認した。

### 5.1 確認できたこと（理想無雑音回路モデル）

1. Jeffreys 混合超マルチンゲール \(M_n(p)\) の対数評価と、CS 端点の二分法が、独立再計算した \(\log M_n(p) < \log(1/\alpha)\) と一致する。
2. \(S_n=0\) / \(S_n=n\) 境界で \(p_{\mathrm{lo}}=0\) / \(p_{\mathrm{hi}}=1\) を含み、Ville の不等式の適用前提（非負マルチンゲール）を破らない。
3. `epoch_budget` の実装式が §2.3 の確定的上限と一致し、`alpha_per_epoch * epoch_budget = alpha` が実行時に保存される。
4. `distinct_k_epochs_used >= epoch_budget` 以降の新規 \(k\) 遷移禁止により、Bonferroni 和事象の前提 \(E_{\mathrm{used}} \le E_{\mathrm{budget}}\) が実行時不変条件として維持される。
5. `overall_coverage_guaranteed=True` は `martingale_cs` または `execution_mode="exact"` に限り、レガシー CP では `False` のまま。
6. `target_epsilon_achieved=False`（予算不足）でも被覆保証フラグを落とさない設計は、§3 の「精度到達は非保証」と一致する。

### 5.2 区別して扱うべき主張

| 種別 | 内容 |
|---|---|
| 理想無雑音で証明できる保証 | 上記の同時被覆 \(\ge 1-\alpha\)（条件付きベルヌーイ独立性前提） |
| 独立数値で確認できる性質 | CS 端点と \(\log M_n\) の一致、epoch 予算式、alpha 配分恒等式 |
| Monte Carlo の経験被覆 | 有限試行の経験値であり、証明の代替ではない |
| 実ハードウェアでは未保証 | ゲート誤り・読み出しバイアス・相関ノイズ下の Bernoulli モデル破綻 |

### 5.3 今回の結論

実装された更新規則と文書化された証明スケッチは一致しており、v0.3.14 時点で信頼区間計算の根本修正は不要と判断した。
追加の回帰は `tests/test_v0314_reliability.py` に配置する。

---

## 6. 参考文献

1. Grinko, D., Gacon, J., Zoufal, C., & Woerner, S. (2021). *Iterative Quantum Amplitude Estimation*. npj Quantum Information, 7, 52.
2. Ville, J. (1939). *Étude critique de la notion de collectif*. Gauthier-Villars, Paris.
3. Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). *Time-uniform, nonparametric, nonasymptotic confidence sequences*. The Annals of Statistics, 49(2), 1055–1080.
4. Waudby-Smith, I., & Ramdas, A. (2024). *Estimating means of bounded random variables by betting*. Journal of the Royal Statistical Society Series B, 86(1), 1–27.
