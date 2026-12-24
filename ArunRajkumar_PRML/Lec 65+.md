> [!NOTE] Conventions and files
> Proofs: *Golden Algebra 6* (§ numbers inline) <br>
> Labels $y \in \{+1, -1\}$, margin $m = y\,G(x)$ with $G(x) = W^\top x$, $\ \text{sign}(0) = +1$

## Ensemble / Meta Classifiers

### Where this sits

| Generative | Discriminative |
|---|---|
| Naive Bayes, Gaussian discriminant analysis. Model $P(X, Y)$ | kNN, decision trees, logistic regression, SVM. Model $P(Y \mid X)$ |

Ensembles are **meta**-classifiers: they take *any* base classifier and combine many copies

> **Core idea:** convert **weak learners** into a **strong learner** by combining them

> **Weak learner:** a classifier that does better than random chance on test data (binary: accuracy $> 50\%$). E.g. a shallow decision tree at $55$–$60\%$

**Goal:** combine many weak learners to get significantly better test performance

### Overfitting vs underfitting

| | Underfitting | Overfitting |
|---|---|---|
| Structure | too simple (linear for nonlinear data) | too complex (high-degree polynomial) |
| Training error | high | very low (often zero) |
| Test error | high | high |
| Problem | misses structure (treats it as noise) | fits noise (treats it as structure) |

### Bias–variance tradeoff

> $\text{Total error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible error}$

- **Bias:** error from wrong model assumptions (structure mismatch)
- **Variance:** error from sensitivity to fluctuations in the training set
- **Irreducible:** noise in the labels, no model can remove it

![](fig_bias_variance.png)

| Model | Bias | Variance | Example |
|---|---|---|---|
| Simple (underfit) | high | low | linear classifier for a quadratic boundary |
| Complex (overfit) | low | high | deep decision tree, high-degree polynomial |

> The decomposition is **exact** for squared loss *(proof: Golden Algebra 6, §1)*. The figure measures it by simulation: bias² + variance + noise reproduces the test MSE <br>
> Two ensemble strategies follow: *bagging* attacks variance of low-bias learners, *boosting* attacks bias of high-bias learners

---

## Bagging (Bootstrap Aggregation)

### Statistical motivation

Estimate the mean $\mu$ of a Gaussian from $X_1, \ldots, X_n \sim \mathcal{N}(\mu, \sigma^2)$ i.i.d.

- Estimators $\hat{\mu}_i = X_i$ (use one sample), or $\hat{\mu}_{\text{ML}} = \dfrac{1}{n}\sum_iX_i$
- **All unbiased:** $\mathbb{E}[\hat{\mu}_i] = \mu$
- **Averaging reduces variance:** $\text{Var}(\hat{\mu}_{\text{ML}}) = \dfrac{\sigma^2}{n} \ll \text{Var}(\hat{\mu}_i) = \sigma^2$

> **Key insight:** averaging **decorrelated** estimators reduces variance without increasing bias

For $M$ estimators with variance $\sigma^2$ and pairwise correlation $\rho$ *(Golden Algebra 6, §2)*

$\text{Var}\left(\dfrac{1}{M}\sum_iH_i\right) = \rho\,\sigma^2 + \dfrac{1-\rho}{M}\,\sigma^2$

![](fig_variance_averaging.png)

- Uncorrelated ($\rho = 0$): variance $\sigma^2/M$, standard deviation $\sigma/\sqrt{M}$
- Correlated: a **floor** $\rho\sigma^2$ that more models can't beat. Only **decorrelation** lowers it
- Bias is unchanged by averaging

### Bootstrap sampling

We only have one dataset $D$ of size $n$, so create diversity by **resampling**: bag $D_i$ = $n$ draws from $D$ **with replacement**

```
Original D = {X1, X2, X3, X4, X5}   (n = 5)
        │  sample with replacement
 Bag D1 = {X3, X4, X5, X3, X5}  → train H1
 Bag D2 = {X1, X1, X5, X4, X1}  → train H2
   ...
 Bag DM = {X2, X3, X4, X1, X2}  → train HM
        └→ aggregate  H*(x) = sign( (1/M) Σ_i H_i(x) )   (majority vote)
```

![](fig_bootstrap.png)

> $P(X \in D_i) = 1 - \left(1 - \tfrac{1}{n}\right)^n \to 1 - \tfrac{1}{e} \approx \mathbf{0.632}$ <br>
> A bag holds about $63\%$ **distinct** samples. The other $\approx 37\%$ of its $n$ slots are repeats. Different bags fit different noise patterns *(Golden Algebra 6, §3)*

> [!NOTE] Correction
> Lecture writes "$\approx 1 - \frac{1}{e} \approx 0.67$" and "$\sim 33\%$ duplicates". $0.67$ and $0.33$ are the exact values for $n = 5$ ($1 - 0.8^5 = 0.672$). For large $n$ the limit is $0.632$ / $0.368$

### Bagging algorithm

> **Input:** $D = \{(X_1, Y_1), \ldots, (X_n, Y_n)\}$, weak learner $L$, number of bags $M$ <br>
> For $i = 1, \ldots, M$: sample $D_i$ ($n$ examples from $D$ with replacement), train $H_i = L(D_i)$ <br>
> **Output:** $H^*(x) = \text{sign}\left(\dfrac{1}{M}\sum_iH_i(x)\right)$

- **Effect:** reduces variance, keeps bias low
- Works best with **high-variance, low-bias** learners (deep decision trees): different bags fit different noise ⇒ averaging cancels it
- **Parallelisable:** $H_1, \ldots, H_M$ are trained independently

---

## Random Forests

The most popular bagging variant = bagging + **feature randomisation**

**Components**

1. **Bootstrap aggregation:** $M$ bags by sampling with replacement
2. **Deep decision trees:** grow each to near-zero training error, no pruning (low bias, high variance)
3. **Feature bagging:** at **each node split**, consider only a random subset of the features

```
All d features  F1 F2 F3 ... F1000
      │  random subsample at EVERY node
 consider only F1, F5, F23, F40, ...   (√d ≈ √1000 ≈ 32 features)
      │
 pick the best split from the subset only
```

> Features per split $\approx \sqrt{d}$ (classification), $\ \approx d/3$ (regression) <br>
> **Rationale:** different feature subsets at each node **decorrelate** the trees ⇒ lower $\rho$ ⇒ lower floor $\rho\sigma^2$ in the formula above

![](fig_bagging_regions.png)

![](fig_forest_vs_trees.png)

> Figure 2 (measured): more trees help and then plateau. Random-forest trees are individually weaker (small $M$ is worse), but the decorrelated ensemble reaches a **lower plateau** than plain bagging on this data (40 features, 15 redundant). On other data the gap can be small

### Why random forests work

| Property | Mechanism |
|---|---|
| Low bias | deep trees can represent complex functions |
| Low variance | bootstrap + feature bagging decorrelate the trees, averaging $M$ trees divides the **variance** by up to $M$ (std. dev. by $\sqrt{M}$) |
| Parallelisable | each tree trains independently |
| Robust | averaging smooths out individual tree errors |

> [!NOTE] Correction
> Lecture says averaging $M$ trees "reduces variance by $\sim\sqrt{M}$"
> - **Variance falls like $1/M$** (at best, uncorrelated) <br>
> - **Standard deviation** falls like $1/\sqrt{M}$

### Takeaways

- Bagging reduces variance by averaging decorrelated models. Bias stays about constant
- Best with high-variance base learners
- Random forests add feature randomisation, typically $\sqrt{d}$ features per split. One of the most widely used ML algorithms

| | Simple model | Complex model | Bagging / RF |
|---|---|---|---|
| Bias | high | low | low |
| Variance | low | high | low |
| Training error | high | very low | low |
| Test error | high | high | low |
| Parallelisable | n/a | no | yes |

**Open questions (→ boosting):** can we do better than uniform sampling with replacement? Than a simple vote?

---

## Boosting & AdaBoost

### Boosting: from weak to strong

> **Principle:** train weak learners **sequentially**, each iteration focusing on the examples the previous learners got **wrong**

| | Bagging | Boosting |
|---|---|---|
| Training | parallel | sequential |
| Sampling | uniform | adaptive |
| Reduces | variance | **bias** |

Boosting works with **underfit (high-bias)** weak learners, not only overfit ones

### AdaBoost (Freund & Schapire, 1996; Gödel Prize)

**Weak learner in practice: decision stumps** (depth 1–2 trees)

- Single question "is feature $f_j < \theta$?" ⇒ one axis-aligned cut of feature space
- High bias, low variance, very fast to train

> **Input:** $S = \{(X_i, Y_i)\}_{i=1}^n$, weak learner $L$, rounds $T$ <br>
> **Init:** $D_1(i) = \frac{1}{n}$ for all $i$ … (all datapoints given same weight initially) <br>
> **For $t = 1, \ldots, T$:** <br>
> 1. Train $H_t = L(S, D_t)$ (pass the weighted data, **or** sample a bag from $S$ according to $D_t$) <br>
> 2. Weighted error $\varepsilon_t = \sum_iD_t(i)\,\mathbf{1}[H_t(X_i) \neq Y_i]$ … (0-1 error by taking mistakes of weighted data points) <br>
> 3. Classifier weight $\alpha_t = \ln\sqrt{\dfrac{1 - \varepsilon_t}{\varepsilon_t}} = \dfrac{1}{2}\ln\dfrac{1 - \varepsilon_t}{\varepsilon_t}$ … (scaled weighted error only) <br>
> 4. Update: $\hat{D}_{t+1}(i) = D_t(i)\cdot\begin{cases}e^{\alpha_t} & H_t(X_i) \neq Y_i\ \text{(mistake)}\\ e^{-\alpha_t} & H_t(X_i) = Y_i\ \text{(correct)}\end{cases}$ <br>
> 5. Normalise: $D_{t+1}(i) = \hat{D}_{t+1}(i)/Z_{t+1}$ so that $\sum_iD_{t+1}(i) = 1$ <br>
> **Output:** $H^*(x) = \text{sign}\left(\sum_{t=1}^T\alpha_tH_t(x)\right)$

Interesting that *datapoints* are weighted by $e^{\alpha_t}$ or $e^{-\alpha_t}$ → but $\alpha_t$ is *classifier* weight

> Also the new weight $\hat{D}_{t+1}$ is effectively $D_t(i) \cdot \sqrt{\dfrac{1 - \varepsilon_t}{\varepsilon_t}}$ isn’t it

> [!NOTE] Indexing
> The lecture initialises $D_0$ but then trains on $D_t$ starting at $t = 1$. Written here with $D_1$ = uniform

![](fig_adaboost_rounds.png)

**Weight update.** Mistakes are multiplied by $e^{\alpha_t} > 1$, correct points by $e^{-\alpha_t} < 1$ ⇒ the next learner focuses on what went wrong

![](fig_adaboost_alpha_weights.png)

> [!NOTE] Correction to the lecture's example
> The lecture's example (weights $0.30, 0.50, 0.20$, wrong on $X_1$ and $X_3$) has $\varepsilon_t = 0.5$ ⇒ $\alpha_t = 0$ ⇒ **no change**, so its updated weights $0.42, 0.35, 0.23$ are not what the algorithm gives. A consistent example is on the right of the figure ($H_t$ wrong on $X_1$ only: $\varepsilon = 0.3$, $\alpha = 0.424$) *(Golden Algebra 6, §4f)*

> **Property:** after the update, the mistakes carry total weight exactly $\frac{1}{2}$ under $D_{t+1}$, so $H_t$ is a coin flip on the new weights and the next learner must find something new *(Golden Algebra 6, §4c)*

### Aggregation: weighted voting

$H^*(x) = \text{sign}\big(\alpha_1H_1(x) + \alpha_2H_2(x) + \cdots + \alpha_TH_T(x)\big)$

| $\varepsilon_t$ | $\alpha_t$ | Meaning |
|---|---|---|
| $\to 0$ | $\to +\infty$ | very trusted |
| $= 0.5$ | $0$ | random, ignored |
| $\to 1$ | $\to -\infty$ | consistently wrong, **flip** its prediction |

### Theoretical guarantee *(Golden Algebra 6, §4e)*

Edge $\gamma$ of the weak learner: $\varepsilon_t \leq \frac{1}{2} - \gamma$ for all $t$

> **Training error $= 0$ once $T > \dfrac{1}{\gamma^2}\ln n$** (lecture's sufficient condition)

Why: training error $\leq \prod_tZ_t$ with $Z_t = 2\sqrt{\varepsilon_t(1-\varepsilon_t)} \leq \sqrt{1 - 4\gamma^2} \leq e^{-2\gamma^2}$ ⇒ training error $\leq e^{-2\gamma^2T}$, which drops below $\frac{1}{n}$ (i.e. $0$ errors) when $T > \frac{\ln n}{2\gamma^2}$

| Weak-learner accuracy | $\gamma$ | Rounds (lecture, $\frac{1}{\gamma^2}\ln n$) |
|---|---|---|
| 51% | $0.01$ | $\sim 10{,}000\ln n$ |
| 60% | $0.10$ | $\sim 100\ln n$ |
| 75% | $0.25$ | $\sim 16\ln n$ |
| 90% | $0.40$ | $\sim 6\ln n$ |

> The proof gives a factor $2$ better ($\frac{\ln n}{2\gamma^2}$), the lecture's count is a safe upper bound

> **Adaptive property:** AdaBoost does **not** need $\gamma$ in advance. $\alpha_t$ uses only the measured $\varepsilon_t$ (earlier boosting methods needed $\gamma$ as an input). Keep adding rounds until the error is acceptable

### Test error: the surprising story

Lecture's claim: after training error reaches $0$ boosting often does **not** overfit, the test error keeps going down. Informal reason: extra rounds increase the **margin** of correct points (their distance from the boundary), improving generalisation

![](fig_adaboost_train_test_margins.png)

Measured on a toy problem (stumps, 20 datasets of $n = 100$):

- **Clean labels:** training error hits $0$ (by $T \approx 50$), test error stays **flat** (about $0.056$), no overfitting. The margins keep growing: the smallest margin goes from $-0.20$ ($T = 5$) to $0.19$ ($T = 300$)
- **Noisy labels (10% flipped):** training error $\to 0$ only after $\sim 300$ rounds, and the test error **rises** ($0.115 \to 0.150$). The exponential loss keeps boosting the weight of the mislabelled points, so AdaBoost chases the noise

> **Practical implication:** don't stop at training error $= 0$ by default. Monitor **validation** error, continue while it doesn't increase, early-stop if it does. "Doesn't overfit" is not a theorem: it fails with label noise

### Bagging vs boosting

| Property | Bagging | Boosting |
|---|---|---|
| Sampling | uniform with replacement | adaptive (focus on mistakes) |
| Training | parallel | sequential, cannot parallelise |
| Aggregation | simple average / majority vote | weighted vote ($\alpha_t$) |
| Weak learner | low bias, high variance (deep trees) | high bias, low variance (stumps) |
| Main benefit | reduces variance | reduces bias |
| Training error | non-zero (base-learner dependent) | $\to 0$ with enough rounds (under the edge assumption) |
| Speed | fast (parallel) | slower |
| Typical performance | very good | excellent, often better |

---

## Loss Function Framework

**Motivation:** why so many classification algorithms but essentially one regression algorithm (linear regression)?

### The fundamental problem

> **Ideal objective:** $\ \min_{W \in \mathbb{R}^d}\ \sum_i\mathbf{1}\big[\text{sign}(W^\top X_i) \neq Y_i\big]$ (number of misclassifications)

**NP-hard in general.** Cannot be solved efficiently unless the data is linearly separable or strong assumptions are made

**0-1 loss as a function of the margin $m = yG(x)$:** $\ m > 0$ correct, $m < 0$ misclassified, $\vert{}m\vert{}$ large = confident

| Property | |
|---|---|
| Discontinuous | abrupt jump $0 \to 1$ at $m = 0$ |
| Non-convex | no convex optimisation |
| Non-differentiable | no gradient information |

> These are what make it hard to optimise. (Hardness itself is a theorem about the problem, not a consequence of discontinuity alone)

**Solution: surrogate losses** that are convex and differentiable (or piecewise linear), used in place of the 0-1 loss

### Squared loss: a bad surrogate

Regression for classification. $y^2 = 1$ ⇒ $\ (G(x) - y)^2 = (yG(x) - 1)^2 = (m - 1)^2$ *(Golden Algebra 6, §5)*

- Vertex at $m = 1$, opens upward. $m = 0$: loss $1$. $m = -2$: loss $9$
- **Penalises correct predictions if the margin is too large:** $m = 5$ (very confident, correct) gives $(5-1)^2 = 16$
- Outliers dominate the loss, poor approximation of the 0-1 loss

### SVM as loss + regularisation

Soft-margin SVM: $\ \min_{W,\xi}\ \frac{1}{2}\Vert{}W\Vert{}^2 + C\sum_i\xi_i$ s.t. $y_iW^\top X_i \geq 1 - \xi_i,\ \xi_i \geq 0$ <br>
$\ \xi_i$ = slack ("bribe") that lets $X_i$ violate the margin


> [!TIP] Yo this is easy!!
> $\xi_i \geq 1 - y_iW^\top X_i$ AND $\xi_i \geq 0$ <br>
> So $\xi_i$ should be greater than both <br>
> Easier way to write $\xi_i \geq \max(0,\ 1 - y_iW^\top X_i)$


1. Combine constraints: $\xi_i \geq \max(0,\ 1 - y_iW^\top X_i)$ ✔️
2. At the optimum $\xi_i$ takes the smallest feasible value: $\xi_i^* = \max(0,\ 1 - y_iW^\top X_i)$ ✔️
3. Substitute (details: *Golden Algebra 5, §9a*):

> $\min_W\ \underbrace{\tfrac{1}{2}\Vert{}W\Vert{}^2}_{\text{regulariser}} + C\sum_i\underbrace{\max\big(0,\ 1 - y_iG(x_i)\big)}_{\text{hinge loss}}$, $\quad G(x) = W^\top x$ (or any function)

**Hinge loss** $L_{\text{hinge}}(m) = \max(0, 1 - m)$: piecewise linear, convex, **margin-aware** (penalises points with $m < 1$ even if correct), zero for $m \geq 1$. It is a convex **upper bound** of the 0-1 loss

> Lecture calls it the "best convex approximation" of the 0-1 loss. Safe version: a convex upper bound that is exact for $m \geq 1$ and equal to $1$ at $m = 0$

### Logistic regression as loss + regularisation

Original: $\max_W\prod_i\sigma(W^\top X_i)^{z_i}\big(1 - \sigma(W^\top X_i)\big)^{1 - z_i}$ with $z_i \in \{0, 1\}$ <br>
Map 
- $z_i = 1 \iff y_i = +1$
- $z_i = 0 \iff y_i = -1$

Negative log-likelihood, per point

- $y_i = +1$: $-\log\sigma(W^\top X_i) = \log(1 + e^{-W^\top X_i}) = \log\big(1 + e^{-y_iW^\top X_i}\big)$
- $y_i = -1$: $-\log(1 - \sigma(W^\top X_i)) = \log(1 + e^{W^\top X_i}) = \log\big(1 + e^{-y_iW^\top X_i}\big)$ (since $-W^\top X_i\cdot(-1) = W^\top X_i$)

> $L_{\text{logistic}}(m) = \log(1 + e^{-m})$, $\quad$ Logistic regression $= \min_W\sum_i\log\big(1 + e^{-y_iG(x_i)}\big)$ (+ optional regulariser)

Convex, smooth, never exactly zero (always still pushing margins up). As is, $\ln(1 + e^{-m})$ equals $\ln 2 < 1$ at $m = 0$, so it is a 0-1 upper bound only after dividing by $\ln 2$

### Visual comparison of all losses

![](fig_losses_surrogates.png)

| Loss | Formula $L(m)$, $m = yG(x)$ | Properties | Algorithm |
|---|---|---|---|
| 0-1 | $\mathbf{1}[m \leq 0]$ | non-convex, discontinuous, NP-hard | ideal (intractable) |
| Hinge | $\max(0,\ 1 - m)$ | convex, piecewise linear, margin-based | SVM |
| Logistic | $\log(1 + e^{-m})$ | convex, smooth, never zero | logistic regression |
| Squared | $(m - 1)^2$ | convex, poor surrogate | linear regression (bad for classification) |
| Exponential | $e^{-m}$ | convex, aggressive, sensitive to outliers | AdaBoost |
| Modified hinge | $\max(0,\ -m)$ | convex, no margin concept | Perceptron (SGD view) |

### Perceptron as modified hinge loss + SGD

Update: $W_{t+1} = W_t + X_tY_t$ if mistake, else $W_t$

Modified hinge $L(m) = \max(0, -m)$: no margin, only correctness ($m < 0$ is penalised, $m > 0$ costs nothing)

Subgradient in $W$ (using $\partial m/\partial W = YX$)

$\nabla_WL = \begin{cases}-XY & m < 0\ \text{(mistake)}\\ 0 & m > 0\ \text{(correct)}\\ \in [-XY,\ 0] & m = 0\ \text{(subgradient)}\end{cases}$

> $W_{t+1} = W_t - \eta_t\nabla_WL = W_t + X_tY_t$ on a mistake, with $\eta = 1$, one sample per step, subgradient $-XY$ chosen at $m = 0$ *(Golden Algebra 5, §10)*

> [!NOTE] Caveat
> A "reverse-fitted" interpretation: the Perceptron was designed differently, but these particular settings reproduce it

### Boosting as exponential loss

$L_{\text{exp}}(m) = e^{-m}$: grows exponentially for misclassified points
- $m = -2$: $e^2 \approx 7.4$; 
- $m = 0$: $1$; 
- $m = 2$: $e^{-2} \approx 0.14$

> AdaBoost = **coordinate descent (stagewise minimisation) on the exponential loss** <br>
> The weights are the current exponential losses: $D_t(i) \propto e^{-y_iF_{t-1}(x_i)}$, and $\alpha_t = \frac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t}$ is the exact minimiser over $\alpha$ *(derived in Golden Algebra 6, §4a; the lecture leaves this out of scope)*

![](fig_loss_gradients.png)

More aggressive than logistic on misclassified points: the pull of a point is $e^{-m}$ (unbounded) vs $\sigma(-m) < 1$. A point at $m = -4$ pulls $55\times$ harder than a borderline one under the exponential loss, $2\times$ under logistic ⇒ boosting is sensitive to outliers / mislabelled data

### What does each loss learn? (extra)

![](fig_population_minimizers.png)

With $p = P(y{=}{+}1 \mid x)$, pointwise minimiser *(Golden Algebra 6, §6)*

| Loss | $F^*(x)$ |
|---|---|
| Logistic | $\ln\frac{p}{1-p}$ (log-odds) |
| Exponential | $\frac{1}{2}\ln\frac{p}{1-p}$ |
| Squared | $2p - 1 = \mathbb{E}[y \mid x]$ |
| Hinge | $\text{sign}(2p - 1)$ |

All four have the **Bayes sign**. Only logistic / exponential let you recover probabilities, hinge doesn't (why the SVM has no calibrated probabilities)

### Unified framework: loss + regularisation

> $\min_W\ R(W) + C\sum_iL\big(y_iG(x_i; W)\big)$ <br>
> $R(W)$ regulariser ($\Vert{}W\Vert{}^2$ for L2, $\Vert{}W\Vert{}_1$ for L1), $L(\cdot)$ convex surrogate, $G(x; W)$ prediction function (e.g. $W^\top x$), $C$ trade-off

$C$ is **inversely related** to the $\lambda$ of Ridge/Lasso: dividing by $C$ gives $\sum L + \frac{1}{C}R$ *(Golden Algebra 6, §7)*

| Algorithm | Loss $L$ | Regulariser $R(W)$ | Notes |
|---|---|---|---|
| Ridge regression | $(G(x) - y)^2$ | $\frac{\lambda}{2}\Vert{}W\Vert{}^2$ | squared loss, L2 |
| Lasso | $(G(x) - y)^2$ | $\lambda\Vert{}W\Vert{}_1$ | squared loss, L1 |
| SVM | $\max(0,\ 1 - yG(x))$ | $\frac{1}{2}\Vert{}W\Vert{}^2$ | hinge loss, L2 |
| Logistic regression | $\log(1 + e^{-yG(x)})$ | often $\frac{\lambda}{2}\Vert{}W\Vert{}^2$ | logistic loss, optional L2 |
| Elastic Net | $(G(x) - y)^2$ | $\lambda_1\Vert{}W\Vert{}_1 + \lambda_2\Vert{}W\Vert{}^2$ | squared loss, L1 + L2 |

(Ridge, Lasso, Elastic Net: regression with $y \in \mathbb{R}$.)

### Why so many classification algorithms?

| Regression | Classification |
|---|---|
| natural loss $(y - \hat{y})^2$ is already convex | natural loss $\mathbf{1}[\hat{y} \neq y]$ is non-convex, discontinuous, NP-hard |
| easy to optimise, closed form | need convex surrogates |
| **one** main algorithm (variations through regularisation) | **many** surrogates ⇒ many algorithms |

Each surrogate has different properties (smoothness, margin, robustness) ⇒ different algorithms

### Beyond convexity: neural networks

Alternative: **give up on convexity**. Neural networks use non-convex loss landscapes, accept local minima, use gradient descent from random initialisation. Despite non-convexity they work extremely well in practice. Inspired by the Perceptron ⇒ deep learning

### Key takeaways

- **0-1 loss** is the ideal but NP-hard to minimise
- **Convex surrogates** (hinge, logistic, exponential) are tractable
- Different surrogates ⇒ different algorithms: **SVM** = hinge + L2, **logistic regression** = logistic loss (+ regulariser), **AdaBoost** ≈ exponential loss, **Perceptron** ≈ modified hinge + SGD ($\eta = 1$)
- All fit the loss + regularisation framework

**Practical guidance**

- **SVM:** good margin properties, works with kernels, robust
- **Logistic regression:** probabilistic outputs, smooth gradients, interpretable
- **Boosting:** strong performance, handles weak learners, can overweight outliers. Typically beats bagging but takes longer. Decision stumps are the standard weak learner. Don't boost already strong learners (e.g. an SVM), diminishing returns. Boosted stumps are often competitive with SVMs
- **Neural networks:** non-convex but highly expressive, state of the art for complex problems

**Mathematical summary**

Ideal but intractable: $\ \min_W\sum_i\mathbf{1}[\text{sign}(W^\top X_i) \neq Y_i]$ (NP-hard) <br>
Practical: $\ \min_W\ R(W) + C\sum_iL(Y_i\cdot W^\top X_i)$ (convex surrogate), with $L$ = hinge $\max(0, 1-z)$, logistic $\log(1 + e^{-z})$, exponential $e^{-z}$, or squared $(z - 1)^2$ (poor choice)
