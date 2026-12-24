# 離散分布上の保証付き VaR / CVaR（v0.3.17）

## 定義

損失確率変数 $L$ とリスク水準 $\alpha\in(0,1)$ に対し、

\[
\mathrm{VaR}_{\alpha}(L)=\inf\{\ell:F_L(\ell)\ge\alpha\},\qquad
F_L(\ell)=\Pr(L\le\ell).
\]

CVaR は Rockafellar–Uryasev の最小化表現

\[
\mathrm{CVaR}_{\alpha}(L)=\min_{\eta}\; g(\eta),\qquad
g(\eta)=\eta+\frac{1}{1-\alpha}\mathbb{E}[(L-\eta)_+]
\]

を採用する。これは一般に $\mathbb{E}[L\mid L>\mathrm{VaR}]$ とは一致しない。

統計的失敗確率 $\delta$（信頼水準 $1-\delta$）は $\alpha$ と独立なパラメータである。

## 離散有限支持での端点

支持を昇順に $\ell_1<\cdots<\ell_m$、質量 $p_j=\Pr(L=\ell_j)$ とする。

- $F(\ell_j)=\sum_{i\le j}p_i$（右連続 CDF）。
- $\mathrm{VaR}_{\alpha}$ は必ずある支持点 $\ell_{j^*}$ に一致する
  （$j^*=\min\{j:F(\ell_j)\ge\alpha\}$）。
- 原子（原子質量）上では、$F(\ell_{j^*-1})<\alpha\le F(\ell_{j^*})$ となり、
  $\alpha$ が質量区間の内部にあっても VaR は $\ell_{j^*}$ のままである。
- 離散分布では最適 $\eta^*=\mathrm{VaR}_{\alpha}$ が $g$ を最小化するため、
  候補集合 $H=\{\ell_1,\dots,\ell_m\}$ 上の $\min g$ は真の CVaR に一致する。

## 保証付き VaR（固定格子上の同時 CDF 帯の反転）

事前固定の有限格子 $T=\{\ell_1,\dots,\ell_m\}$（支持点）上で
$F(t)=\Pr(L\le t)$ を各 $t$ について独立 IQAE し、全体失敗確率 $\delta$ を
Bonferroni で $\delta/|T|$ に配分する。同時に

\[
\Pr\!\big(\forall t\in T:\; F(t)\in[L(t),U(t)]\big)\ge 1-\delta
\]

が成立するとする。このとき

\[
\widehat{\mathrm{VaR}}^{\mathrm{lo}}
=\inf\{t\in T: U(t)\ge\alpha\},\qquad
\widehat{\mathrm{VaR}}^{\mathrm{hi}}
=\inf\{t\in T: L(t)\ge\alpha\}
\]

（空のときはそれぞれ $-\infty$/ $+\infty$ 相当で「未達」）と置くと、
同時帯が成立する事象の下で

\[
\widehat{\mathrm{VaR}}^{\mathrm{lo}}
\le \mathrm{VaR}_{\alpha}(L)
\le \widehat{\mathrm{VaR}}^{\mathrm{hi}}.
\]

理由: $U(t)<\alpha\Rightarrow F(t)<\alpha\Rightarrow\mathrm{VaR}>t$。
よってすべての $t<\widehat{\mathrm{VaR}}^{\mathrm{lo}}$ で $\mathrm{VaR}>t$。
また $L(t)\ge\alpha\Rightarrow F(t)\ge\alpha\Rightarrow\mathrm{VaR}\le t$ より
$\mathrm{VaR}\le\widehat{\mathrm{VaR}}^{\mathrm{hi}}$。

区間が縮まらない・端点が欠ける場合は保証付き区間を主張せず
`precision_insufficient` とする。適応的閾値選択はこの文書の保証外。

## 保証付き CVaR（有限候補上の同時 $g$ 帯）

各 $\eta\in H=T$ について $\mathbb{E}[(L-\eta)_+]$ を IQAE 期待値推定し、
正規化と逆変換で $g(\eta)$ の同時信頼区間 $[g^{\mathrm{lo}}(\eta),g^{\mathrm{hi}}(\eta)]$ を得る。
$H$ が最適 $\eta^*$ を含む離散支持であれば

\[
\min_{\eta}g^{\mathrm{lo}}(\eta)
\le \mathrm{CVaR}_{\alpha}
\le \min_{\eta}g^{\mathrm{hi}}(\eta)
\]

が同時被覆事象の下で成立する。

## 主張しないこと

- 入力として分布全体を与える小規模問題での量子計算量優位性
- 適応的閾値選択・停止規則付きの VaR 保証（未対応）
- 実ハードウェア雑音下での保証
- $\mathbb{E}[L\mid L>\mathrm{VaR}]$ を CVaR として表示すること
