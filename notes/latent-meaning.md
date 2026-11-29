# What gives a latent belief meaning?

A probability for an observable gets its meaning from a proper scoring rule
applied to the outcome. A belief about a latent variable never meets an
outcome. So what makes one latent structure for observables $Y_1,\dots,Y_n$
better than another, and how can latent beliefs be elicited or traded?

## Summary

- **A latent means what it does to predictions of observables.** A scoring rule
  can reward nothing else. Latent beliefs are pinned down exactly as far as the
  observable distribution pins them down (§1, §5).
- **Two quantities grade a latent.** *Unexplained dependence*: how far the
  observables are from being independent given the latent. *Information cost*:
  how much the latent knows about the observables. Total correlation alone
  accepts $X=Y$. The cost term is what rules that out (§2).
- **The latent bottleneck** trades the two off. The information bottleneck is
  the special case where the latent must be computable from one observable
  (§3).
- **What you get from it (§4):**
  - **An algorithm.** Tempered EM fits any latent DAG to $P(Y)$.
  - **An elicitation rule.** The *tempered log score*
    $S_\tau(\theta;y)=\log\sum_h \prod_{v\in H}p_\theta(v|\mathrm{pa}_v)\prod_{v\in Y}p_\theta(v|\mathrm{pa}_v)^{\tau}$
    is a scoring rule on one realized outcome. Its expected value is maximized
    exactly by the bottleneck-optimal latent model. At $\tau=1$ it is the
    ordinary log score.
- **$S_\tau$ is the latent bottleneck with the encoder optimized out**,
  written per observation (§4b).
- **Continuous latents** (IRT, factor analysis, mixed indicators, several
  factors) use the same score and algorithm (§4c).
- **Underdetermination comes in two kinds (§1).** *Gauge* is the same latent in
  different coordinates (relabelings, sign flips, rotations); it is harmless.
  *Genuine* underdetermination is different latents with the same predictions.
  It is real but structured, and it vanishes with enough structure or
  indicators.
- **The LVPM proposal** (log market scoring rule on the implied joint) is the
  $\tau=1$ case (§6). It is incentive-compatible, and it prices latent beliefs
  exactly when the market's model family identifies them up to gauge. It
  fails for free-form latent distributions and user-proposed classes.
  $\tau<1$ pins both, but only by compressing the latent (§5).
- **No score on the reported indicators asks for a latent at all (§7).** For
  $\tau<1$ a table with direct edges among the observables beats every latent
  model, by $(1-\tau)I(X;Y)$ or more. What a latent adds is a rule for
  indicators *outside* the report: its posterior is a sufficient statistic of
  the resolved indicators for any new one, and a new indicator costs $k$
  numbers instead of one per history. The part of a latent belief that the
  current indicators leave open is exactly a forecast of indicators not yet
  posed.
- **Natural latents (Wentworth & Lorell) are the case where no convention is
  needed (§8).** If each observable alone determines the latent, it is the
  bottleneck optimum for *every* $\tau\in(1/n,1)$, with no loss of forecast
  accuracy. With errors $\epsilon_{med},\epsilon_{red}$ it is within
  $\epsilon_{med}+(1+n\tau)\epsilon_{red}$ of optimal. Their theory does not
  replace this one: it gives no scoring rule, and for a few noisy indicators no
  natural latent exists.

Code: [`lvpm/dag.py`](../lvpm/dag.py) (discrete latent DAGs),
[`lvpm/continuous.py`](../lvpm/continuous.py) (continuous latents) and
[`lvpm/latent_bottleneck.py`](../lvpm/latent_bottleneck.py). Every number below
is reproduced by `experiments/*.py`, with outputs in
[`elicitation.txt`](elicitation.txt), [`continuous.txt`](continuous.txt),
[`results.txt`](results.txt), [`wyner_vs_true.txt`](wyner_vs_true.txt),
[`generalisation.txt`](generalisation.txt) and
[`natural_latents.txt`](natural_latents.txt).

---

## 1. Setup: scoring sees only the implied distribution of $Y$

A latent structure is a DAG $G$ over hidden nodes $H$ and observed nodes $Y$. A
latent model $\theta$ is one conditional table $p_\theta(v\mid\mathrm{pa}_v)$ per
node. Examples:
- $X\to Y_i$: latent class analysis, or IRT when $X$ is continuous.
- $X\to Z_j\to Y_i$: a hierarchical model.

The model predicts $m_\theta(y)=\sum_h p_\theta(h,y)$. Under any proper scoring
rule, the expected score of $\theta$ depends only on $m_\theta$. Two kinds of
slack follow, and they differ in kind (question 2a).

**What a latent model says: its mixing measure.** For each latent state $x$,
write down its *profile*, the list of what each indicator would do in that
state:
$$\pi(x)=\big(P(Y_1|X{=}x),\dots,P(Y_n|X{=}x)\big).$$
With binary indicators, a profile is a point in the cube $[0,1]^n$.

A latent model is then a cloud of such points with weights: put mass $P(X{=}x)$
on the point $\pi(x)$. That weighted cloud is the *mixing measure* $\mu$, a
probability distribution over profiles. The model's prediction is the
$\mu$-weighted average of the corresponding independent distributions:
$P(Y)=\int\pi_1\otimes\dots\otimes\pi_n\,d\mu(\pi)$.

Examples:
- **Two-state latent class model:** two points in the cube, with weights
  0.4 and 0.6.
- **One-factor IRT:** as $z$ runs over $\mathbb R$, the profile
  $\big(\sigma(a_1z+b_1),\dots,\sigma(a_nz+b_n)\big)$ traces a curve in the
  cube, and $N(0,1)$ spreads the mass along it.

The *name* of a state ($x$, or the value of $z$) never appears in $\mu$; only
its profile does. That is why $\mu$ is the latent's coordinate-free content.

**Gauge: same $\mu$, different coordinates.** Relabeling discrete states only
changes which name goes with which point. $z\mapsto -z$, or any
reparametrization of $z$, slides along the same curve and carries the mass
with it. The cloud does not change.

Declaring the prior to be $N(0,I)$ with linear predictors $a\cdot z+b$ cuts the
freedom down to rotations $O(k)$, i.e. a sign flip for one factor. Check:
rotating a 2-factor IRT model by 0.7 rad changes no pattern probability by more
than $2\times10^{-8}$ (quadrature error).

Gauge is harmless and expected. Every gauge-invariant latent statement is a
statement about $\mu$, and it is *relational*. Example: "with probability 0.3
the world is in a state where indicator 1 has probability above 0.8". A
coordinate statement like "$Z>1$" means something only after the gauge is
fixed.

Your inverted-spectrum intuition fits exactly. A gauge transformation preserves
every relation to observables, including the agent's own reports. So whatever
a label carries beyond its relational role is something no score can reach.

**Genuine underdetermination: a different $\mu$ with the same average.** Two
different clouds can average to the same $P(Y)$. They are different claims
about the world, not relabelings: a relational question such as "how often is
the world in a state where indicator 1 is likely?" gets different answers.
Two examples:
- **Same curve, different mass along it.** In the free-form IRT example of
  §5, the clouds that fit put anywhere from 0.035 to 0.317 of their mass in a
  given region of the curve, yet all predict the same $P(Y)$.
- **Different curves.** Two Gaussian indicators with correlation 0.5 and one
  factor: loadings $(0.6, 0.833)$, $(0.707, 0.707)$ and $(0.9, 0.556)$ all
  reproduce $P(Y)$ exactly and score identically. They still disagree:
  $I(Z;Y)$ is 0.97, 0.79 and 1.26 bits, and $E[Z\mid y=(1,1)]$ is 0.956, 0.943
  and 0.970.

**Why "how often is indicator 1 likely?" is not the question "what is
$P(Y_1)$?"** Write $\pi_1(x)=P(Y_1{=}1\mid x)$. Then $P(Y_1{=}1)=\mathbb
E_\mu[\pi_1]$ is the *mean* of $\pi_1$, while "how often is the world in a
state where indicator 1 is likely" is the tail $\mu(\pi_1>0.8)$. Two worlds
with $P(Y_1{=}1)=0.5$:
- **(a)** $\pi_1=0.5$ always: the outcome is a genuine coin flip.
- **(b)** $\pi_1=0.9$ half the time and $0.1$ otherwise: the world is in a
  decisive state, and we just don't know which.

The tail is 0 in (a) and 0.5 in (b).

For binary indicators, $P(Y)$ is equivalent to the products over *distinct*
indicators, $\mathbb E_\mu\big[\prod_{i\in S}\pi_i\big]$ for every subset $S$.
No power of a single coordinate, such as $\mathbb E_\mu[\pi_1^2]$, ever
appears, because each indicator resolves once per world. Correlations with
other indicators reveal part of the spread of $\pi_1$, and the rest is exactly
what stays underdetermined.

This is also why more indicators help. With $n$ exchangeable indicators that
share one profile $\pi$, $P(\text{all } n=1)=\mathbb E_\mu[\pi^n]$. So the
moments up to order $n$ are observed, and as $n\to\infty$ they determine $\mu$:
de Finetti's theorem seen as a moment problem.

A physics analogy: a density matrix can be written as an ensemble of pure
states in many ways. The density matrix plays the role of $P(Y)$, the ensemble
plays $\mu$, and measurement statistics fix only the former. With infinitely
many exchangeable indicators, the decomposition becomes unique: the set of
such laws is a simplex whose extreme points are the i.i.d. laws (de Finetti).
With finitely many indicators, Kruskal-type conditions make it unique among
decompositions with few states.

How bad is this? It is not "undetermined to the point of useless". The valid
$\mu$ form a convex set, and every statement that holds across the whole set
is determined. What is left depends on the structure:

| structure | what scoring leaves free |
|---|---|
| one latent with at least 3 indicators and the fewest states; a 1-factor parametric model (IRT/FA) with at least 3 indicators; latent trees with every hidden node of degree at least 3 | gauge only |
| 2 indicators | a continuum (the free loading above) |
| latents larger than necessary | genuine alternatives; a convention picks one (fewest states or fewest bits, §5) |
| free-form latent distribution | an infinite-dimensional set that shrinks as indicators are added (§5) |

## 2. Unexplained dependence and information cost

Let a latent be coupled to the observables, $p(h,y)=p(y)\,q(h\mid y)$, where
$q$ is any "encoder". Two quantities matter.

**Unexplained dependence** is the gap to the best model with structure $G$:
$$D_G=\mathrm{KL}\Big(p(h,y)\,\Big\|\,\textstyle\prod_v p(v\mid\mathrm{pa}_v)\Big)\;\ge 0,$$
where the conditionals are those of $p(h,y)$. For one latent $X$ with
$Y_1,\dots,Y_n$ as children, this is the conditional total correlation
$\mathrm{TC}(Y|X)=\sum_i H(Y_i|X)-H(Y|X)$. It is zero iff the $Y_i$ are
independent given $X$. It equals the log-score regret, on the complete data
$(h,y)$, of the best model with structure $G$, and it upper-bounds the regret
on $Y$ alone. This is the scoring rule's half of the answer.

**Information cost** is $I(H;Y)$: how many bits the latent carries about the
observables.

On your question 1a: $D_G=0$ admits trivial latents. $X=(Y_1,\dots,Y_n)$
explains every dependence perfectly, because each $Y_i$ is a deterministic
function of it. Total correlation alone therefore cannot prefer a real
latent. The cost $I(H;Y)$ is what penalizes such a latent: it costs $H(Y)$ bits,
the maximum. A good latent explains a lot of dependence with few bits.

My earlier phrase "choosing among fits" was imprecise. It describes only the
limiting case: require $D_G=0$ exactly, then minimize cost. That is Wyner's
common information. The general criterion below is a *trade-off*. Its optimum
usually leaves a little dependence unexplained, in exchange for a much cheaper
latent. In the hierarchical example of §4, $\tau=0.8$ keeps 55% of the true
latents' information and loses only 0.076 bits of log score.

## 3. The latent bottleneck

Trade the two off with a weight $\tau\in[0,1)$. For a single latent:

$$\mathcal L_\tau(X)=I(X;Y)-\tau\sum_i I(X;Y_i)\;\;\equiv\;\;\frac{I(X;Y)+\beta\,\mathrm{TC}(Y|X)}{1+\beta},\qquad \beta=\tfrac{\tau}{1-\tau},$$

where $\equiv$ means equal up to a constant. In words: compress all the
observables jointly, while staying informative about each one separately.

For a general DAG, the objective that §4's scoring rule elicits is
$I(H;Y)+(D_H+\tau D_Y)/(1-\tau)$. Here $D_G=D_H+D_Y$ splits the violation into
the part among hidden nodes and the rest.

Known special cases:

| Special case | Known as |
|---|---|
| $\tau\to1$: exact fit ($D_G=0$), then least information | Wyner's common information |
| $\tau=1$, number of latent states fixed | maximum likelihood (EM), CorEx |
| two observables, encoder restricted to read only $Y_1$ | the information bottleneck |

### How it differs from the information bottleneck (question 1b)

In the information bottleneck you are handed $Y_1$ and want to predict $Y_2$.
You build a summary $T$ of $Y_1$: a (possibly randomized) function of $Y_1$
alone, an encoder $p(t\mid y_1)$. "$T - Y_1 - Y_2$" is shorthand for exactly
this: $T$ is computed by looking only at $Y_1$. So once you know $Y_1$, $T$
adds nothing about $Y_2$. Example: $Y_1$ is an image, $Y_2$ its label, and $T$
is a feature vector extracted from the image.

A latent is not computed from any one observable. It is a hidden common cause,
and you only ever infer it. Example: $X$ is whether a patient has a disease,
and $Y_1,Y_2$ are two noisy tests. Test 1 alone does not determine $X$, and
test 2 carries independent evidence about it. The encoder $q(x\mid y_1,y_2)$
must look at both.

The precise relation: take the latent bottleneck and allow only encoders that
ignore $Y_2$, i.e. $q(x\mid y_1,y_2)=q(x\mid y_1)$. Under that restriction,
$I(X;Y_1,Y_2)=I(X;Y_1)$ and $\mathrm{TC}(Y|X)=I(Y_1;Y_2)-I(X;Y_2)$. The objective
becomes, up to a constant, $I(Y_1;X)-\beta I(X;Y_2)$, which is exactly the
information-bottleneck objective. **The information bottleneck is the latent
bottleneck restricted to latents readable from one side.** Lifting that
restriction makes the latent strictly cheaper.

In the example below, the observables are two bits that agree 90% of the time,
each one a noisy copy of a hidden bit. The cheapest exact explanation computable
from $Y_1$ is $Y_1$ itself (1 bit). A free latent needs only 0.873 bits, which
is Wyner's closed form, reproduced numerically. The free curve is below the
information-bottleneck curve everywhere.

![bottleneck](figures/bottleneck_dsbs.png)

## 4. What this gives you

### 4a. An algorithm (question 3a)

**Input:** $P(Y)$ (or an empirical distribution from data), a DAG, and a
cardinality for each hidden node.
**Output:** all conditional tables.

The method is tempered EM. Alternate:
1. **E-step:** $q(h\mid y)\propto\prod_{v\in H}p(v\mid\mathrm{pa}_v)\prod_{v\in Y}p(v\mid\mathrm{pa}_v)^{\tau}$.
2. **M-step:** set every table to the conditionals of $p(y)\,q(h\mid y)$.

Each step increases $\mathbb E\,S_\tau$, and its fixed points are the latent
bottleneck's stationary points. At $\tau=1$ this is ordinary EM.
Implementation: `LatentDAG.fit`.

Checks:
- **Single latent:** the maximized $\mathbb E\,S_\tau$ equals
  $-\min\mathcal L_\tau-\tau\sum_i H(Y_i)$ to $5\times10^{-12}$ bits. The
  general-DAG identity holds to $5\times10^{-11}$ bits.
- **Hierarchical model,** $X\to Z_1,Z_2,Z_3$, each with two binary indicators,
  at $\tau=1$: all 20 random starts recover every table to $1.3\times10^{-7}$,
  up to relabeling.
- **Lower $\tau$ compresses:** $I(H;Y)$ falls from 1.46 (the true latents) to
  1.33 at $\tau=0.95$ and to 0.81 at $\tau=0.8$. The log-score regret on $P(Y)$
  is 0.0025 and 0.076 bits.

Limitations:
- The objective is nonconvex, so use restarts.
- `LatentDAG` enumerates the full joint table, so it handles small discrete
  models only. Continuous latents are in §4c.
- "Computes all these distributions" holds only when the structure is
  identified (§5). Otherwise, at $\tau=1$ it returns *a* model that predicts
  $P(Y)$, and at $\tau<1$ the bottleneck-optimal one.

### 4b. Where $S_\tau$ comes from, and eliciting with it (questions 3 and 3b)

Start from the latent bottleneck, written as a minimization over encoders
$q(x\mid y)$. All entropies below are under the coupling $p(y)\,q(x\mid y)$.
The single-latent case is shown; for a DAG, replace each entropy by the
corresponding $H(v\mid\mathrm{pa}_v)$.

$$\mathcal L_\tau(q)=I(X;Y)-\tau\sum_i I(X;Y_i).$$

**Step 1: write it in entropies.** Using $I(X;Y)=H(X)-H(X|Y)$ and
$I(X;Y_i)=H(Y_i)-H(Y_i|X)$:
$$\mathcal L_\tau(q)+\tau\textstyle\sum_iH(Y_i)=H(X)+\tau\sum_iH(Y_i\mid X)-H(X\mid Y).$$

**Step 2: each entropy is the best achievable log loss.** By Gibbs'
inequality, $H(X)=\min_r\mathbb E[-\log r(X)]$ and $H(Y_i|X)=\min_{c_i}\mathbb
E[-\log c_i(Y_i|X)]$. The minimizers, a prior $r$ and indicator conditionals
$c_i$, are exactly a latent model $\theta$. So
$$\mathcal L_\tau(q)+\tau\textstyle\sum_iH(Y_i)=\min_\theta\;\mathbb E\Big[\log q(x|y)-\log r(x)-\tau\sum_i\log c_i(y_i|x)\Big].$$

**Step 3: optimize the encoder out.** Minimize over $q$ as well, and swap the
order of the minimizations. For a fixed $\theta$, the bracket separates over
$y$ into $\sum_x q(x|y)\,[\log q(x|y)-\log a_\theta(x,y)]$, where
$a_\theta(x,y)=r(x)\prod_i c_i(y_i|x)^{\tau}$. This is minimized by the
*tempered posterior* $q\propto a_\theta$, with value
$-\log\sum_x a_\theta(x,y)=-S_\tau(\theta;y)$. Therefore
$$\min_q\mathcal L_\tau(q)=-\max_\theta\;\mathbb E_{y\sim p}\,S_\tau(\theta;y)\;-\;\tau\textstyle\sum_iH(Y_i).$$

So **$S_\tau$ is the latent bottleneck with the encoder optimized out, written
per observation.** It is an average over $y$ of a quantity computable from
$\theta$ and a single $y$, so it is a scoring rule. Its maximizing $\theta$ is
the bottleneck-optimal latent model, and the tempered posterior of that model
is the optimal encoder.

At $\tau=1$, $a_\theta$ is the model's joint and $\sum_xa_\theta=m_\theta(y)$.
Step 3 is then the familiar "log-likelihood = maximized ELBO" identity, and
the bottleneck reduces to maximum likelihood. The exponent $\tau$ on the
indicator factors is where compression comes from. Each indicator's evidence
counts only to the power $\tau$, so posteriors are less sharp and the latent
carries fewer bits. For a DAG the same steps give the objective quoted in
§3.

The tempered posterior $q\propto p(x)\prod_ip(y_i|x)^{\tau}$ is known in
statistics as a *power* (or *fractional*, *tempered*) posterior. That family of
methods is called **generalized Bayes**. It has nothing to do with Jeffreys
priors, which choose a reparametrization-invariant prior. Generalized Bayes
instead changes the *update*: evidence enters as $\text{likelihood}^\eta$, or
more generally as $\exp(-\eta\cdot\text{loss})$, with a learning rate $\eta$.

Its known uses differ from ours:
- **Robustness to misspecification:** Grünwald's SafeBayes picks $\eta<1$.
- **Coherent updating with losses:** Bissiri, Holmes and Walker (2016).
- **PAC-Bayes "Gibbs posteriors"**, which minimize
  $\eta\,\mathbb E_q[\text{loss}]+\mathrm{KL}(q\,\|\,\text{prior})$.

The last is exactly Step 3 above, with $\eta=\tau$. Averaging that
$\mathrm{KL}(q(\cdot|y)\,\|\,p(x))$ over $y$ gives $I(X;Y)$, the bottleneck's
information cost. So "power posterior" and "latent bottleneck" are the same
trade-off seen per observation and on average. Here $\tau$ is a compression
knob, not a robustness knob.

**Elicitation.** Pay an agent who reports a latent model $\theta$ the amount
$S_\tau(\theta;y)$ on the realized observables. If the agent believes
$Y\sim p$, their expected payment is maximized exactly by the
latent-bottleneck optimum for $p$.

Properties:
- It needs one realization and no knowledge of $p$.
- It is gauge-invariant.
- At $\tau=1$ it is the log score of $m_\theta$.
- With discrete indicators $S_\tau\le0$, so a market maker's loss is bounded
  exactly as for the log market scoring rule.

The incentives are visible in a three-binary-indicator case where the true
latent has 2 states but a 3-state latent explains the data with fewer bits.
Expected score is relative to the best report in each column; rows are reports
and columns are scoring rules:

| report | $I(X;Y)$ | $S_1$ | $S_{.999}$ | $S_{.99}$ | $S_{.9}$ |
|---|---|---|---|---|---|
| true 2-state latent | 0.385 | **0** | −0.00016 | −0.0017 | −0.023 |
| optimum at τ=0.999 | 0.229 | **0** | **0** | −0.00018 | −0.007 |
| optimum at τ=0.99 | 0.202 | −0.00007 | −0.00005 | **0** | −0.005 |
| optimum at τ=0.9 | 0.086 | −0.0058 | −0.0056 | −0.0046 | **0** |

Each rule pays most for its own optimum. The plain log score ($S_1$) cannot
tell the true latent from the cheaper 3-state one. Any $\tau<1$ breaks the tie
toward fewer bits.

Trade-offs, all real:
- **Forecasts get lossier.** At $\tau<1$ the reported model is a lossy
  forecast of $Y$ (0.0058 bits of regret at $\tau=0.9$). Its implied indicator
  probabilities are no longer the agent's best forecasts. Using $\tau$ just
  below 1 makes it a tie-breaker only.
- **$\tau$ is a choice.** The designer picks it, and nothing in the
  observables does.
- **The optimum is hard to compute.** It is a nonconvex, possibly set-valued
  property, so agents must solve a hard problem to report it.

**One unit's latent value** ("this patient has the disease") is a posterior
$q(x)$. Score it on a held-out indicator $Y_p$ with agreed likelihood
$L=P(Y_p|X)$, using $\log\sum_x q(x)L(y_p|x)$. This is strictly proper for $q$
iff the rows of $L$ are linearly independent; otherwise some reports score the
same.

![probe](figures/probe_scoring.png)

### 4c. Continuous latents: IRT, factor analysis, mixed indicators

[`lvpm/continuous.py`](../lvpm/continuous.py) implements continuous latents.
- **Latent:** $Z\in\mathbb R^k$, with prior $N(0,I)$ (the gauge choice) or a
  free distribution on a grid.
- **Indicators:** Bernoulli (logit or probit), Normal, or Categorical, mixed
  freely. Unresolved indicators are NaN.
- **Score and fitting:** integrals use Gauss–Hermite quadrature. The score is
  the same, $S_\tau(\theta;y)=\log\int p(z)\prod_ip(y_i|z)^\tau dz$, and so is
  tempered EM. The E-step runs on the grid. The M-step is a weighted maximum
  likelihood fit per indicator (logistic or probit regression, least squares,
  multinomial logit), plus reweighting of the grid when the prior is free.

Checks ([`continuous.txt`](continuous.txt)):
- **Quadrature vs closed form.** For factor analysis,
  $S_\tau=\sum_i[\tfrac{1-\tau}2\log2\pi\psi_i-\tfrac12\log\tau]+\log N(y;b,AA^\top+\Psi/\tau)$.
  Quadrature matches this to $5\times10^{-12}$ bits.
- **IRT recovery.** One-factor logit and probit IRT with 6 items: 5 random
  starts recover all parameters to $3\times10^{-7}$, up to sign. Two-factor
  IRT with 8 items: the rotation-invariant $AA^\top$ and $b$ are recovered to
  $2\times10^{-6}$.
- **Mixed indicators** (logit, probit, normal, 3-category) from 150k samples:
  the parameters come back within sampling error. The error shrinks with the
  sample size, and the fit's log score exceeds the true parameters' on the
  same sample, as a maximum-likelihood fit should.
- **Gaussian indicators, where the bottleneck latent is continuous.** At
  $\tau=1$ the loadings form a continuum (the table in §1). As $\tau\to1$, the
  tempered score selects the symmetric loadings $\sqrt\rho$ from it, and
  $I(Z;Y)$ converges to Wyner's $\tfrac12\log\frac{1+\rho}{1-\rho}=0.7925$ bits
  (0.7923 at $\tau=0.9999$). Compare the information bottleneck: the exact
  sufficient summary of a continuous $Y_1$ is $Y_1$ itself, which carries
  infinitely many bits.

**Scaling to many factors (question 1).** Nothing in the method limits the
number of factors. Only the way integrals are computed does.
- **Gaussian indicators:** everything is closed form for any $k$
  (`fit_factor_analysis`). Each EM step costs $O(Nnk+k^3)$.
  With 6 factors, 20 indicators and 50k samples, $AA^\top$ is recovered within
  sampling error (0.064), the fit beats the true parameters' log score, and
  the trace is monotone.
- **Other indicators:** for $k\le3$ the code uses tensor Gauss–Hermite nodes,
  whose count grows as $m^k$. Above that it switches to scrambled Sobol
  quasi-Monte Carlo nodes, whose cost does not grow with $k$, and builds the
  whole log-likelihood as one matrix product.
  For 4-factor IRT with 10 items, the integration error is 0.004 (total
  variation) at 1,024 nodes and 0.001 at 4,096. Fitting with 2,048 nodes
  recovers $AA^\top$ to 0.05–0.08 and $b$ to 0.004. That is limited by
  integration error and slow EM: two of three starts hit the 3,000-iteration
  cap.
- **Fixed nodes are the simplest choice, not the best.** They degrade when
  many indicators make each posterior sharp. Standard efficient alternatives,
  all of which apply to $S_\tau$ unchanged (the tempered posterior is just a
  posterior with a rescaled likelihood):
  - adaptive Gauss–Hermite or Laplace-centred importance sampling per
    observation, as used in `lme4`/`glmmTMB`;
  - stochastic-approximation EM (Metropolis–Hastings Robbins–Monro, as used
    in the `mirt` package for high-dimensional IRT);
  - amortized variational inference. A VAE is exactly this model class with a
    neural decoder, and its ELBO is Step 3 at $\tau=1$; at $\tau<1$ it is a
    β-VAE-style objective;
  - for identifiable models, polynomial-time spectral/tensor methods
    (Anandkumar et al. 2014). These exploit the same three-view structure
    that gives identifiability.
- **Hardness.** Exact inference and maximum likelihood are hard in the worst
  case for general latent DAGs, so the guarantees are for structured or
  identifiable cases.
- **Settlement.** Scoring one realized outcome needs only one log-integral,
  which is cheap to compute accurately even when fitting is expensive.
- **Remaining limitation:** EM converges slowly near $\tau=1$ with a free
  prior, and with several factors; acceleration (e.g. SQUAREM) would help.

## 5. When latent beliefs need no convention

Scoring pins a latent model exactly to the extent that $m_\theta$ determines
$\theta$.

- **Identifiable structures.** For one latent with three or more conditionally
  independent indicators, the decomposition with the fewest latent states is
  generically unique up to relabeling (Kruskal 1977; Allman, Matias & Rhodes
  2009). The same holds for latent trees in which every hidden node has at
  least three neighbours. Here $\tau=1$ already elicits the true latent, and EM
  recovers it (to $1.4\times10^{-8}$ for one latent and three binary
  indicators, and to $1.3\times10^{-7}$ in the hierarchy above).
- **Parsimony is still a convention.** Uniqueness is among the *fewest-state*
  models. Larger latents fit too, and the fewest-*bits* latent can differ.
  Exact constrained solves (local search, so "cheaper" is certified and
  "equal" means no cheaper one was found):

| setting | least-information latent vs true latent |
|---|---|
| 2 indicators (10 random models) | cheaper in 10/10: the latent is not identified |
| 3 ternary indicators (6) | equal in 6/6 |
| 3 binary indicators, 2-state truth (4) | cheaper in 4/4, using 3–4 states |
| two of those, plus a 4th indicator | equal |

- **The trend.** More indicators shrink the set of exact fits until
  conventions stop mattering. With infinitely many exchangeable indicators, the
  latent is a function of the observables (de Finetti). §6 shows the same
  trend for a continuous latent. That conventions agree in general once the
  indicators are rich enough was my conjecture from these runs. §8 proves it
  in one precise sense: once the indicators can be grouped into batches that
  each nearly determine the latent, the fewest-states latent, the fewest-bits
  latent and the optimum at every $\tau\in(1/n,1)$ coincide, up to an explicit
  error. Whether they agree under weaker conditions is still open.

### Free-form latent distributions with $\tau<1$ (question 2b)

Setup: three binary IRT indicators whose true latent is $N(0,1)$. The latent
distribution is left free on 161 grid points, and I ran 3 random starts for
each setting. The table shows the spread across starts of gauge-invariant
summaries:

| links | τ | $I(Z;Y)$ | $P\big(P(Y_1{=}1\mid Z)>0.8\big)$ | forecast error (TV) |
|---|---|---|---|---|
| fixed | 1 | 0.552–0.553 | **0.18–0.22** | 0.0001 |
| fixed | 0.95 | 0.488 | 0.06–0.12 | 0.016 |
| fixed | 0.8 | 0.362–0.364 | 0.000 | 0.071 |
| fixed | 0.5 | 0.000 | 0 | 0.202 |
| free | 1 | **0.530–0.569** | **0.15–0.31** | 0.0000 |
| free | 0.95 | 0.474 | 0.001–0.015 | 0.011 |
| free | 0.8 | 0.348 | 0 | 0.065 |

With the links fixed, I also computed the exact range of $P(Z>1)$ over *all*
latent distributions that earn the optimum's score on every outcome:
$[0.035, 0.317]$ at $\tau=1$, $[0, 0.024]$ at $\tau=0.95$, and $[0, 0.002]$ at
$\tau=0.8$.

So: **$\tau<1$ removes the indeterminacy, but "fine" only in that sense.** At
$\tau=1$ the score is flat along an infinite-dimensional set. At $\tau<1$ it
strictly prefers less informative latent states, which breaks the ties. The
price is that the latent you get is the *compressed* one:
- its states' indicator profiles shrink toward uninformative (at $\tau=0.8$,
  no state makes indicator 1 likely);
- its mass collects on a few clusters;
- its implied forecast of the indicators is off (total variation 0.07 at
  $\tau=0.8$);
- at $\tau=0.5$ it disappears altogether ($I=0$).

Near $\tau=1$ the pinning is only partial. This is no accident: with discrete
indicators, the bottleneck optimum always has finite support (standard
cardinality bounds). A smooth continuous latent is never the
fewest-bits explanation of discrete indicators. It is for Gaussian
indicators (§4c).

The real choice is how to pin a free-form latent:
- **by assumption:** a parametric family, which keeps forecasts honest;
- **by data:** more indicators, which works, but slowly;
- **by compression:** $\tau<1$, which costs forecast accuracy.

The score can only distinguish what the observables, or a stated convention,
distinguish.

## 6. Latent-variable prediction markets (question 4)

[tailcalled's proposal](https://www.lesswrong.com/posts/ufW5LvcwDuL6qjdBT/latent-variables-for-prediction-markets-motivation-technical):
the market state is $\theta$, and a trader who moves it from $\phi$ to $\theta$
is paid $\log P(\vec x\mid\theta)-\log P(\vec x\mid\phi)$ on the resolved
indicators. This is Hanson's market scoring rule with $S_1$.

**Does it work?**
- **Incentives:** yes. A myopic trader moves the market to the model in its
  family that best forecasts the indicators under their beliefs, and the market
  maker's loss is bounded.
- **Latent prices:** they mean something exactly when the family identifies the
  latent. The post's own design (one Gaussian latent standardized to
  $N(0,1)$, probit links, at least three indicators) is identified up to sign.
  The loadings follow from the pairwise correlations, as in one-factor analysis.
  Logistic links behave the same in practice. That case works, and the post's "at least 3 indicators" rule is
  the right one.

**Where it does not pin latent prices.** Each of these appears among the
post's design options:
1. **Free-form latent distribution** ("let people freely drag around the
   latent variable distribution"). Payouts depend on $P(Y)$ only through the
   $2^n$ indicator probabilities. For a Gaussian latent, $P(Y>1)=0.156$, but
   every latent distribution giving the same indicator joint earns identical
   payouts. Across those, $P(Y>1)$ ranges over $[0.040, 0.317]$ with 3
   indicators, $[0.078, 0.253]$ with 6, and $[0.087, 0.237]$ with 10. Traders
   can move such beliefs with zero expected cost or reward. Keep the latent
   distribution parametric. $\tau<1$ also pins it, but only by compressing it
   (§5).
2. **Several latent factors: not actually a defect.** Rotating the loadings
   together with the latent changes nothing observable. It is gauge (§1), not
   missing information. "Which axis is *who wins*" is a coordinate choice, not
   a fact, so a market cannot price it and should not. Define such quantities
   relationally instead, e.g. "the latent direction along which
   P(Ukraine holds Crimea) rises fastest". Those are priced whenever the model
   is identified up to rotation.
3. **User-proposed latent classes.** The log score never penalizes an extra
   class, since $k+1$ classes nest $k$. A redundant class ties with the true
   model (the $S_1$ column above), and the latent drifts toward
   $X=$ "the indicators themselves". Settling with $S_\tau$ for $\tau$ slightly
   below 1 makes a proposed class pay for its bits. This answers the post's
   "who chooses the number of outcomes": the class stays iff it raises
   $S_\tau$.
4. **Misspecification.** If the indicators do not truly share one cause, the
   latent the market finds is a best-fit projection. It is meaningful as "the
   best single common cause", not as a ground truth.

**Bottom line.**
- For parametric families identified up to gauge (single- or multi-factor
  IRT/FA with enough indicators), use the post's log market scoring rule as is,
  and phrase latent questions relationally.
- For free latent structure (extra classes, free-form shapes), the plain log
  score leaves genuine latent beliefs unpriced. Either restrict the family, or
  settle with $S_\tau$ and accept the compression that comes with it.

## 7. Why have a latent at all?

Sections 2–5 rank latent explanations against each other. They do not say why
dependence should be explained by a latent in the first place. The scoring
rule cannot say it either.

### 7a. The score never asks for a latent

**Proposition 1.** For discrete observables, any latent DAG model $\theta$ and
any $\tau\in[0,1]$,
$$\mathbb E_{y\sim p}\,S_\tau(\theta;y)\;\le\;-\tau H(Y),$$
and when hidden nodes have only hidden parents,
$$\max_\theta\mathbb E\,S_\tau(\theta;y)=-\tau H(Y)-\min_q\big[(1-\tau)\,I(H;Y)+D_H+\tau D_Y\big].$$
A model with *no* hidden node, in which the observables form a complete DAG,
has $S_\tau(\theta;y)=\tau\log p_\theta(y)$ and reaches the bound.

*Proof.* As in §4b, $\mathbb E\,S_\tau(\theta)=-\min_q\mathbb E[\log q(h|y)-\log
a_\theta(h,y)]$, and by Gibbs' inequality the bracket is at least
$\sum_{v\in H}H(v|\mathrm{pa}_v)+\tau\sum_{v\in Y}H(v|\mathrm{pa}_v)-H(H|Y)$
under the coupling $p(y)q(h|y)$. Write this as
$(1-\tau)\big[\sum_{v\in H}H(v|\mathrm{pa}_v)-H(H|Y)\big]+\tau\big[\sum_vH(v|\mathrm{pa}_v)-H(H|Y)\big]$.
The second bracket is at least $H(H,Y)-H(H|Y)=H(Y)$. The first is
non-negative: order the nodes topologically; then
$H(v|\mathrm{pa}_v)\ge H(v\mid\text{all earlier nodes})\ge H(v\mid Y,\text{earlier hidden nodes})$,
and the last terms sum to $H(H|Y)$. When hidden nodes have only hidden
parents, $\sum_{v\in H}H(v|\mathrm{pa}_v)=H(H)+D_H$ and
$\sum_{v\in Y}H(v|\mathrm{pa}_v)=H(Y|H)+D_Y$, which gives the identity. $\square$

So for $\tau<1$ every structure whose hidden nodes have only hidden parents
and carry information scores strictly below the plain table; by the identity,
the shortfall is at least $(1-\tau)I(H;Y)$. (A hidden node that merely copies
an observed parent carries information at no cost, which is why the
restriction is needed.) At $\tau=1$ all exact fits tie. Checked on three binary indicators (bits):

| $\tau$ | 2-state latent | 8-state latent | two-level latent | latent plus an edge | no latent, all edges | $-\tau H(Y)$ |
|---|---|---|---|---|---|---|
| 1 | −2.6492 | −2.6492 | −2.6492 | −2.6492 | −2.6492 | −2.6492 |
| 0.99 | −2.6287 | −2.6287 | −2.6287 | −2.6282 | **−2.6227** | −2.6227 |
| 0.9 | −2.4410 | −2.4410 | −2.4410 | −2.4360 | **−2.3842** | −2.3842 |
| 0.5 | −1.4469 | −1.4469 | −1.4469 | −1.4017 | **−1.3246** | −1.3246 |

The reason is simple. $\tau$ charges a latent for its bits, and a direct edge
between observables carries dependence at no charge. $S_\tau$ therefore
presupposes that dependence is to be explained through latents, and ranks
those explanations. It is not a criterion for having one.

What, then, does a latent model have that the table lacks? Nothing on the
indicators the table covers. The difference is in what each says about
indicators and units *outside* the report.

### 7b. A latent model is a rule for new indicators

Call a new indicator $Y_{new}$ *attached* to a latent model with *link*
$c(y\mid x)$ if it is independent of the other indicators given the latent.

**Proposition 2.** Let $A$ be the resolved indicators. For every attached
indicator,
$$P(y_{new}\mid y_A)=\sum_x q_\theta(x\mid y_A)\,c(y_{new}\mid x).$$
Hence:
1. **The posterior is a sufficient statistic** of the resolved indicators for
   every attached indicator, whatever their number.
2. **A new indicator costs its link:** $k(d-1)$ numbers for $k$ latent states
   and $d$ outcomes. In a table it costs one conditional distribution for each
   history, $(d-1)\prod_{i\in A}d_i$ numbers.
3. **The forecasts are constrained.** As functions of the history, the
   forecasts of all attached indicators lie in the span of the $k$ posterior
   coordinates. A table constrains nothing.

Check: 3 states, 5 resolved binary indicators, 10 new ones. The posterior
formula matches the exact conditional to $3\times10^{-16}$. Each new indicator
needs 3 numbers rather than 32. The matrix of forecasts (indicator by history)
has rank 2 $=k-1$ after centring.

This is also why the *prices of the indicators* cannot replace the latent as
the market's public state. Take two latent states with equal weights. A
specialist knows its indicator's link is $(0.1, 0.9)$. Another indicator has
price $P(Y_j{=}1)=0.5$ under the link $(0.2,0.8)$ and also under $(0.5,0.5)$.
After $Y_j$ resolves to 1 the specialist's correct forecast is 0.74 in the
first case and 0.50 in the second. The price does not tell them apart; the
posted link does. A latent in a market is an interface: each trader supplies
the link it knows, and the posterior carries everyone else's evidence to it.

### 7c. Latent beliefs are forecasts of indicators not yet posed

§1 separated gauge from genuine underdetermination by the mixing measure
$\mu$. New indicators give that separation an operational meaning.

A link that does not refer to coordinates is a function $g$ from profiles to
distributions: "in a state with profile $\pi$, $Y_{new}$ has distribution
$g(\pi)$". Its simplest case is a *replicate* of indicator $i$, a new
indicator of the same kind, with $g(\pi)=\pi_i$.

**Proposition 3.**
1. Gauge-equivalent models (same $\mu$) agree on the joint law of the
   indicators and every such new indicator.
2. Genuinely different models ($\mu\neq\mu'$ with the same $P(Y)$) disagree on
   some new indicator: there is a continuous $g$ with
   $\int g\,d\mu\neq\int g\,d\mu'$.
3. With $m_i$ copies of indicator $i$ (the original and $m_i-1$ replicates),
   the observable law determines exactly the moments
   $\mathbb E_\mu\big[\prod_i\pi_i^{e_i}\big]$ with $e_i\le m_i$ (binary
   case). As $m_i\to\infty$ these determine $\mu$. A $\mu$ with $k$ atoms on
   one coordinate is determined by $2k$ copies.

*Proof.* (1) The joint law is $\int\prod_i\pi_i(y_i)\,g(\pi)(y_{new})\,d\mu$,
a function of $\mu$. (2) $P(Y_{new}{=}1)=\int g\,d\mu$, and continuous
functions separate Borel measures on the compact profile space. (3) The law of
the copies is the collection of these moments, and polynomials are dense in
the continuous functions. For the last claim let $r$ be the polynomial of
degree $k$ that vanishes at the atoms. $\int r^2d\mu=0$ involves moments up to
order $2k$ only, so any measure with the same moments is supported on the same
atoms, and its weights then follow from the first $k$ moments. $\square$

So gauge is what no indicator could ever tell apart, and genuine
underdetermination is what indicators not yet posed would tell apart. The two
worlds of §1 with $P(Y_1{=}1)=0.5$ disagree at once on a replicate:
$P(\text{replicate}=1\mid Y_1{=}1)$ is 0.50 for the coin flip and 0.82 for the
decisive state. The range of "how often is indicator 1 likely",
$\mu(\pi_1>0.8)$, given the law of $m$ copies:

| $m$ | (a) coin flip (truth 0) | (b) decisive state (truth 0.5) |
|---|---|---|
| 1 | [0, 0.62] | [0, 0.62] |
| 2 | [0, 0] | [0.05, 0.61] |
| 3 | [0, 0] | [0.20, 0.52] |
| 4 | [0, 0] | [0.50, 0.50] |

With two indicators, 197 two-state models reproduce $P(Y_1,Y_2)$ to 0.002.
Their forecasts of a replicate of indicator 1, given $y=(1,1)$, range from
0.65 to 0.99.

This answers the worry that a latent belief beyond the observables is empty.
It is a conditional bet: it pays or loses when further indicators are posed.
Until then it is unpriced, and §5's conventions are ways of filling it in.

### 7d. Paying for it: held-out scoring, and what it does not settle

Since no score on the reported indicators can favour a latent, the reward has
to come from indicators outside the report. Let a model be reported on
indicators $A$, and let indicators $B$ be attached afterwards. Pay
$$\log P_\theta(y_B\mid y_A)=S_1(\theta;y_A,y_B)-S_1(\theta;y_A).$$

**Proposition 4.** Let $T$ be any summary of $y_A$, and forecast $Y_B$ as well
as $T$ allows. The expected gain over pricing $B$ at its marginal is
$I(T;Y_B)\le I(Y_A;Y_B)$, with equality iff $T$ is sufficient for $Y_B$. The
posterior of any latent that mediates between $A$ and $B$ is sufficient.
Under a budget of $R$ bits, the best summary solves
$\max I(T;Y_B)$ subject to $I(T;Y_A)\le R$.

The last problem is the information bottleneck with $Y_A$ as the source and
$Y_B$ as the target. By §3 it is the latent bottleneck with the encoder
restricted to the resolved indicators. So the two objectives have different
jobs: the latent bottleneck grades a latent as an *explanation* of indicators
that are all in hand, and its one-sided restriction grades it as a *forecast*
of those that are not.

Check (3 states, 4 resolved and 2 unresolved binary indicators, bits):

| forecast of $B$ | gain | $I(T;Y_B)$ |
|---|---|---|
| true latent (summary = posterior) | 0.0823 $=I(Y_A;Y_B)$ | 0.0823 |
| most probable state only | 0.0551 | 0.0551 |
| "is state 0 most likely" | 0.0532 | 0.0532 |
| best two-state latent model | 0.0780 | |
| a table over $A$ (no entry for $B$) | 0 | |

Held-out scoring does *not* by itself prefer a latent to direct edges. A table
extended with $P(Y_B\mid y_A)$ for every history also earns $I(Y_A;Y_B)$. What
differs is how many numbers that takes and who can know them (Proposition 2),
and what each number costs (§7f).

### 7e. Agreed links

The cleanest way to give a latent state a meaning that survives new
indicators is to fix, in advance, the link of every indicator that may be
posed. A latent belief is then just a distribution $w$ over states, there is no
gauge left, and it is scored by $\log\sum_x w(x)\prod_iL_i(y_i\mid x)$.

**Proposition 5.** This score is proper for $w$. It is strictly proper iff the
pattern likelihoods $x\mapsto\prod_iL_i(y_i\mid x)$, one vector per outcome
pattern $y$, span $\mathbb R^k$, which holds for generic links as soon as
$\prod_id_i\ge k$.

Properness is that of the log score applied to the mixture; strictness is
injectivity of $w\mapsto m_w$. With 6 states and random binary links, the
rank over 200 draws is 2, 4, 6, 6 for 1, 2, 3, 4 indicators. Three binary
indicators already price every belief about six agreed states. Compare the
unconstrained case, where three indicators identify only the fewest-state
latent. This generalizes the single probe at the end of §4b.

### 7f. New units: what a parameter costs

Indicators are one axis of generalization. The other is units: further
patients, elections, or draws of $Y$. If the model's numbers are learned from
$N$ resolved units rather than known, each free parameter costs about
$1/(2N)$ nats of expected log score on the next unit, and $\tfrac12\log N$
nats in total over the first $N$ (Rissanen 1986; Clarke & Barron 1990). A
latent model with bias $\mathrm{KL}_0$ and $d_L$ parameters beats a table with
$d_T$ parameters while $N<(d_T-d_L)/(2\,\mathrm{KL}_0)$.

Check with 6 binary indicators (63 parameters against 13), 20 replications
each. The entries are expected held-out loss times $2N$, which the theory puts
at the number of parameters. In the first pair of columns the truth is a
two-state latent. In the second it is a two-state latent plus a direct edge,
with $\mathrm{KL}_0=0.0041$ nats:

| $N$ | table | latent | table (edge) | latent (edge) |
|---|---|---|---|---|
| 100 | 33.3 | 17.3 | 34.0 | 18.2 |
| 1,000 | 55.7 | 12.1 | 55.4 | 20.2 |
| 3,000 | 61.8 | 14.0 | 62.4 | 36.7 |
| 10,000 | 60.1 | 12.5 | 62.9 | **92.4** |
| 30,000 | 61.1 | 13.2 | 66.3 | **256.3** |

In the second case the table overtakes between 3,000 and 10,000 units; the
formula gives 6,200. These are the standard asymptotics for regular models.
Latent-class models are singular where a class is redundant, and there the
constant differs (Watanabe 2009).

### 7g. $\tau$ as a price

Nothing in §4b needs the exponent to be the same for every indicator. With
one exponent $\tau_i$ per indicator the derivation is unchanged, and
$$\max_\theta\mathbb E\,S_{\tau}(\theta;y)=-\min_q\Big[I(X;Y)-\sum_i\tau_i\,I(X;Y_i)\Big]-\sum_i\tau_iH(Y_i).$$
Read as an economy, the latent pays one unit for every bit it carries about
the observables and earns $\tau_i$ for every bit it carries about indicator
$i$. So $\tau_i$ is the price of information about indicator $i$ relative to
the price of the latent's own bits. If indicator $i$ trades in a logarithmic
market with subsidy $b_i$, which is the price of a nat of information about
it, then $\tau_i=b_i/b_0$, with $b_0$ the cost of a nat of latent capacity.

Check (three binary indicators, two latent states): the identity holds to six
decimals for $\tau=(0.9,0.9,0.9)$ and $(0.95,0.6,0.3)$. In the second case the
optimal latent carries 0.672 bits about the first indicator and 0.127 and
0.106 about the others, against 0.294, 0.272, 0.259 with equal weights. The
latent goes where the subsidy is.

This does not determine the prices. It says what they are prices of, which is
what a recursion that sets them from downstream value would need.

### 7h. Summary of the section

Three different costs are in play.

| cost | charged by | compares |
|---|---|---|
| bits the latent carries, $I(H;Y)$ | $S_\tau$ with $\tau<1$, on the reported indicators | one latent with another |
| numbers per new indicator | held-out scoring on indicators posed later | a latent with a table |
| parameters per unit of data | scoring on new units | a small model with a large one |

Only the first is settled inside the report. A mechanism that should discover
*whether* a latent is worth having has to score on indicators or units that
the report did not cover.

## 8. Natural latents

Wentworth and Lorell's *natural latents* ask a neighbouring question: when is
a latent guaranteed to be the same for every agent that predicts the
observables equally well?

### 8a. Their definitions and results

For observables $Y_1,\dots,Y_n$ (their $X_i$) and a latent $\Lambda$:
- **Mediation:** the $Y_i$ are independent given $\Lambda$. The error is
  $\epsilon_{med}=\mathrm{TC}(Y\mid\Lambda)$, the unexplained dependence of §2.
- **Redundancy:** *each* $Y_i$ alone determines $\Lambda$, i.e.
  $\Lambda=f_i(Y_i)$ for all $i$. The error is
  $\epsilon_{red}=\max_iH(\Lambda\mid Y_i)$.
- A latent with both properties is **natural**.

Their results (2025 paper, Theorems 1–2 and corollaries):
1. *A mediator determines a redund:* if $\Lambda$ mediates and $\Lambda'$ is a
   redund, then $\Lambda'$ is a function of $\Lambda$. Approximately,
   $H(\Lambda'\mid\Lambda)$ is bounded by a combination of the errors
   ($\epsilon_{med}+2\epsilon_{red}$ in their two-observable example).
2. So a natural latent is a function of every mediator (*minimal mediator*),
   determines every redund (*maximal redund*), and is unique up to
   isomorphism.
3. *Translatability:* if two agents agree on $P(Y)$ and both hold mediators,
   agent A's latent is guaranteed to be a function of agent B's, whatever B's
   is, iff A's latent is natural.
4. *Existence, exact case:* a natural latent exists iff the observables are
   independent given the value of a deterministic constraint among them.

### 8b. How they sit in this note's terms

**Existence is the condition that two classical quantities coincide.** The
largest variable computable from each $Y_i$ separately is the Gács–Körner
common part $G$, with entropy $K$. Wyner's common information $C$ is the
least $I(X;Y)$ over mediators (the $\tau\to1$ limit of §3).

**Proposition 6.** An exact natural latent exists iff $G$ mediates, iff
$K=C$. It is then $G$, up to relabeling.

*Proof.* If $\Lambda$ is natural it is a common function, hence a function of
$G$. Conversely, given $\Lambda$ the $Y_i$ are independent, and $G$ is a
function of $Y_1$ and also of $Y_2$; a variable that is a function of each of
two independent variables is constant, so $G$ is a function of $\Lambda$. Thus
$\Lambda\cong G$ and $G$ mediates. For the second equivalence, $G$ is a
function of every mediator $X$ (result 1), so
$I(X;Y)=H(G)+I(X;Y\mid G)\ge K$. Equality for some mediator means
$X\perp Y\mid G$, and then
$P(y\mid g)=\sum_xP(x\mid g)\prod_iP(y_i\mid g)$, so $G$ mediates. $\square$

In general $K\le C$, and for most distributions $K=0<C$. Exact natural latents
are therefore non-generic. The useful cases are approximate.

**A natural latent is the bottleneck optimum at every $\tau$.**

**Proposition 7.** Let $\Lambda$ be any latent coupled to $Y$, with errors
$\epsilon_{med}$ and $\epsilon_{red}$. For every $\tau\in[1/n,1)$ and every
latent $X$,
$$\mathcal L_\tau(X)\;\ge\;(1-n\tau)H(\Lambda)-\epsilon_{med}-\epsilon_{red},\qquad
\mathcal L_\tau(\Lambda)\;\le\;(1-n\tau)H(\Lambda)+n\tau\,\epsilon_{red}.$$
Hence $\mathcal L_\tau(\Lambda)-\min_X\mathcal L_\tau(X)\le\epsilon_{med}+(1+n\tau)\epsilon_{red}$,
and the model read off from $\Lambda$ loses at most that much expected
$S_\tau$. If $\Lambda$ is exactly natural it is the optimum for every
$\tau\in(1/n,1)$, and every other optimum has the same mixing measure. For
$\tau<1/n$ the optimum is the trivial latent.

*Proof.* Upper bound: $I(\Lambda;Y)\le H(\Lambda)$ and
$I(\Lambda;Y_i)\ge H(\Lambda)-\epsilon_{red}$. Lower bound: for any $X$,
$$I(X;Y)\ge I(X;\Lambda)+I(X;Y\mid\Lambda)-H(\Lambda\mid Y),\qquad I(X;Y_i)\le I(X;\Lambda)+I(X;Y_i\mid\Lambda),$$
and $I(X;Y\mid\Lambda)\ge\sum_iI(X;Y_i\mid\Lambda)-\mathrm{TC}(Y\mid\Lambda)$ by the
chain rule. Therefore
$\mathcal L_\tau(X)\ge(1-n\tau)I(X;\Lambda)+(1-\tau)\sum_iI(X;Y_i\mid\Lambda)-\epsilon_{med}-H(\Lambda\mid Y)$.
For $\tau\ge1/n$ the first term is at least $(1-n\tau)H(\Lambda)$, the second
is non-negative, and $H(\Lambda\mid Y)\le\epsilon_{red}$. In the exact case
equality forces $I(X;\Lambda)=H(\Lambda)$ and $I(X;Y_i\mid\Lambda)=0$, so $X$
determines $\Lambda$ and carries nothing more about $Y$: the same profiles
with the same weights. The loss in $S_\tau$ follows from §4b, since the model
read off from a coupling scores at least $-\mathcal L_\tau$ of that coupling
(up to the constant). $\square$

Checks ([`natural_latents.txt`](natural_latents.txt)):
- **Exact** (three four-valued indicators, $H(\Lambda)=0.971$ bits, $K=0.971$):
  for $\tau=0.4,0.6,0.8,0.95,0.999$ the optimum found with four latent states
  has $\mathcal L_\tau=(1-3\tau)H(\Lambda)$ to five decimals, $I(Z;Y)=0.971$,
  $H(\Lambda\mid Z)=0$ and zero forecast regret. For $\tau=0.2,0.3$ it is the
  trivial latent.
- **Approximate:** the gap stays under the bound in all twelve cases, e.g. gap 0.0045 against bound 0.199 at $\epsilon_{red}=0.080$,
  $\tau=0.5$. The lower bound also holds for 2,000 random latents per case.
  The bound is valid but loose.
- **Batches make a latent natural.** Group $m$ replicates of a noisy binary
  indicator into each of two batches. $\epsilon_{red}$ falls from 0.65 bits at
  $m=1$ to 0.065 at $m=8$ and $5\times10^{-5}$ at $m=32$, and the true
  latent's gap to the optimum at $\tau=0.9$ falls from 0.0042 to 0.

**Consequences.**
- *No convention.* With an exact natural latent, the fewest-states latent,
  the fewest-bits latent and the optimum at every $\tau\in(1/n,1)$ are the
  same, and reporting it costs no forecast accuracy. $\tau$ stops being a
  choice. This is §5's conjecture, proved under their condition.
- *Translatability is the absence of genuine underdetermination.* Result 3
  says that if an agent's mediator is not natural, some other mediator with
  the same predictions does not determine it. Those are the genuinely
  different $\mu$ of §1.
- *The price of the condition.* Redundancy asks each observable alone to
  determine the latent. For the three noisy binary indicators used throughout
  this note, $\epsilon_{red}=0.69$ of the latent's 0.97 bits and $K=0$: no
  natural latent exists, exact or approximate, and the bound is vacuous. That
  is the regime of prediction-market indicators. Their examples reach
  redundancy by making each observable a large batch (1,000 coin flips), which
  is the replicate limit of §7c.

### 8c. Does it supersede this note?

No. The two are complementary, and the overlap is Proposition 7.

| | natural latents | this note |
|---|---|---|
| question | when is the latent the same for all agents? | which latent is best, and how is a report paid? |
| applies to | $P(Y)$ with $K\approx C$: each observable nearly determines the latent | any $P(Y)$ |
| gives | uniqueness, minimality, translation between agents | a graded criterion for each $\tau$, tempered EM, the score $S_\tau$ |
| when its condition fails | nothing | a convention ($\tau$, or a parametric family) and its cost |
| elicitation | none | $S_\tau$ on one outcome |
| gauge vs genuine | not separated (latents up to isomorphism) | separated by the mixing measure |

What their work adds here: a sufficient condition, with error bounds, under
which the conventions of §5 do not matter, and the translatability reading of
that condition. What this note adds to theirs: the identification of exact
existence with $K=C$, the fact that a natural latent is elicited by $S_\tau$
for any $\tau>1/n$, and a criterion that still applies when no natural latent
exists.

## References

- tailcalled, *Latent variables for prediction markets: motivation, technical guide, and design considerations*, LessWrong, 2023.
- R. Hanson, *Combinatorial information market design*, 2003 (market scoring rules).
- A. Wyner, *The common information of two dependent random variables*, IEEE Trans. IT, 1975.
- N. Tishby, F. Pereira, W. Bialek, *The information bottleneck method*, 1999.
- M. Gastpar, E. Sula, *Relaxed Wyner's common information*, ITW 2019.
- G. Ver Steeg, A. Galstyan, *Discovering structure in high-dimensional data through correlation explanation*, NeurIPS 2014.
- J. Kruskal, *Three-way arrays: rank and uniqueness of trilinear decompositions*, 1977.
- E. Allman, C. Matias, J. Rhodes, *Identifiability of parameters in latent structure models with many observed variables*, Ann. Statist., 2009.
- P. Grünwald, *The safe Bayesian*, ALT 2012; P. Bissiri, C. Holmes, S. Walker, *A general framework for updating belief distributions*, JRSS-B, 2016 (power likelihoods).
- L. Cai, *High-dimensional exploratory item factor analysis by a Metropolis–Hastings Robbins–Monro algorithm*, Psychometrika, 2010.
- A. Anandkumar, R. Ge, D. Hsu, S. Kakade, M. Telgarsky, *Tensor decompositions for learning latent variable models*, JMLR, 2014.
- J. Wentworth, D. Lorell, *Natural latents: latent variables stable across ontologies*, arXiv:2509.03780, 2025.
- P. Gács, J. Körner, *Common information is far less than mutual information*, Problems of Control and Information Theory, 1973.
- J. Rissanen, *Stochastic complexity and modeling*, Ann. Statist., 1986; B. Clarke, A. Barron, *Information-theoretic asymptotics of Bayes methods*, IEEE Trans. IT, 1990.
- S. Watanabe, *Algebraic geometry and statistical learning theory*, Cambridge University Press, 2009.
