# 複数閾値リスク評価の同時被覆（v0.3.16）

## 設定

離散損失分布上の閾値超過確率 $p(t) = \Pr(L \ge t)$ を、事前に確定した有限集合
$\{t_1,\dots,t_n\}$ について独立な IQAE で推定する。

各単一振幅推定は v0.3.12 以降の Beta-Binomial Martingale CS + epoch Bonferroni により、
理想無雑音回路モデルの下で名目失敗確率 $\alpha_i$ を有限標本で保証する
（詳細は `iqae-statistical-guarantee.md`）。

## Bonferroni 配分（既定）

全体の名目信頼水準を $1-\alpha$（例: 0.95）とし、

\[
\alpha_i = \frac{\alpha}{n},\qquad
1-\alpha_i = 1 - \frac{\alpha}{n}
\]

を各閾値 IQAE に渡す。和事象の不等式より、任意の従属構造の下で

\[
\Pr\!\left(\exists i:\; p(t_i)\notin \mathrm{CI}_i\right)
\le \sum_{i=1}^{n}\alpha_i = \alpha
\]

が成り立つ。したがって **事前固定の有限閾値ベクトル** に対する同時被覆
$\Pr(\forall i:\, p(t_i)\in\mathrm{CI}_i)\ge 1-\alpha$ を主張できる。

## 主張してはいけないこと

1. 各閾値を名目 95% のまま走らせ、集合全体も 95% であると主張すること（`alpha_allocation="none"`）。
2. 上記の同時被覆を、そのまま **VaR / CVaR の分位点保証** と解釈すること。
   分位点逆変換・適応的閾値選択には追加の同時被覆設計が必要であり、v0.3.16 では
   `unsupported_metrics` に明示する。
3. State Preparation の gate count を閾値数で足し合わせて「実行回数」とみなすこと。
   回路生成コストと shots / oracle queries は別軸で集計する。

## Pipeline 表現

`ProbabilityEstimation(... thresholds=...).build_pipeline_model(alg)` は
各閾値の 3 階層 Sub-Pipeline（project → encode → solve → decode）を
`control_flow.kind="parallel"` で束ね、Join ノードで
`qudas.application.multi_threshold_aggregate` により共通 Result を構築する。
任意コードは保存せず、閾値・配分・IQAE 設定は宣言的 JSON として Model Exchange 可能。
