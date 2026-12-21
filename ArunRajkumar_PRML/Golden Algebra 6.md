> Tips for understanding the math — Part 6 (Bias–variance, Bagging, AdaBoost, Surrogate losses)

> [!NOTE] Conventions
> Labels $y \in \{+1, -1\}$, margin $m = y\,G(x)$, $\ \text{sign}(0) = +1$ <br>
> Weak learner $H_t: \mathcal{X} \to \{\pm 1\}$, ensemble score $F_T(x) = \sum_{t=1}^T\alpha_tH_t(x)$, prediction $\text{sign}(F_T(x))$ <br>
> Reused: Jensen (Golden Algebra 2, §7), hinge/slack (Golden Algebra 5, §9a), perceptron subgradient (Golden Algebra 5, §10), logistic loss in $\pm 1$ form (Golden Algebra 5, §4a)

---

## 1. Bias–variance decomposition (squared loss)

Setup: $y = f(x) + \varepsilon$ with $\mathbb{E}\varepsilon = 0$, $\text{Var}(\varepsilon) = \sigma^2$. The predictor $\hat{f}$ depends on a random training set, **independent** of the test noise $\varepsilon$

$\mathbb{E}\left[(y - \hat{f})^2\right] = \mathbb{E}\left[(f - \hat{f} + \varepsilon)^2\right] = \mathbb{E}\left[(f - \hat{f})^2\right] + 2\,\mathbb{E}[\varepsilon]\,\mathbb{E}[f - \hat{f}] + \mathbb{E}[\varepsilon^2]$

Cross term $= 0$ ($\mathbb{E}\varepsilon = 0$, independence), $\ \mathbb{E}\varepsilon^2 = \sigma^2$

$⇒ \mathbb{E}\left[(y - \hat{f})^2\right] = \mathbb{E}\left[(f - \hat{f})^2\right] + \sigma^2$

Add and subtract $\bar{f} = \mathbb{E}[\hat{f}]$ inside the first term

$(f - \hat{f})^2 = (f - \bar{f})^2 + 2(f - \bar{f})(\bar{f} - \hat{f}) + (\bar{f} - \hat{f})^2$

$\mathbb{E}[\bar{f} - \hat{f}] = 0$ ⇒ the middle term vanishes

$\boxed{\mathbb{E}\left[(y - \hat{f})^2\right] = \underbrace{(f - \bar{f})^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\left[(\hat{f} - \bar{f})^2\right]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{irreducible}}}$

> Exact for squared loss (lecture calls it "informal"). Checked by simulation: bias² + variance + $\sigma^2$ matches the simulated test MSE to $\approx 0.001$ for degrees $\leq 6$ (figure)

---

## 2. Variance of an average of correlated estimators

$H_1, \ldots, H_M$ with equal variance $\sigma^2$, pairwise correlation $\rho$, $\ \bar{H} = \dfrac{1}{M}\sum_iH_i$

$\text{Var}(\bar{H}) = \dfrac{1}{M^2}\Big[\underbrace{\sum_i\text{Var}(H_i)}_{M\sigma^2} + \underbrace{\sum_{i \neq j}\text{Cov}(H_i, H_j)}_{M(M-1)\rho\sigma^2}\Big] = \dfrac{\sigma^2}{M} + \dfrac{(M-1)\rho\sigma^2}{M}$

$\boxed{\text{Var}(\bar{H}) = \rho\,\sigma^2 + \dfrac{1-\rho}{M}\,\sigma^2}$ (since $\frac{(M-1)\rho}{M} = \rho - \frac{\rho}{M}$)

- $\rho = 0$ (uncorrelated): $\sigma^2/M$. Standard deviation $\sigma/\sqrt{M}$
- $M \to \infty$: floor $\rho\sigma^2$ ⇒ **only decorrelation lowers it** (this is what feature bagging is for)
- Lecture's mean example: $X_i$ i.i.d., $\bar{X} = \frac{1}{n}\sum X_i$ ⇒ $\text{Var}(\bar{X}) = \sigma^2/n$ ($\rho = 0$) ✓

> Lecture: "averaging $M$ trees reduces variance by $\sim\sqrt{M}$". The **variance** falls by $M$ (at best), the **standard deviation** by $\sqrt{M}$

**Bias is unchanged.** $\mathbb{E}[\bar{H}] = \frac{1}{M}\sum_i\mathbb{E}[H_i]$ = the common mean if the $H_i$ are identically distributed ⇒ same bias as one model

**Averaging never hurts under squared loss (extra).** $(\cdot)^2$ is convex, so by Jensen

$\left(\dfrac{1}{M}\sum_iH_i(x) - y\right)^2 \leq \dfrac{1}{M}\sum_i\left(H_i(x) - y\right)^2$

⇒ the averaged predictor is at least as good as the average member

---

## 3. Bootstrap: how much of the data is in a bag?

One draw picks sample $j$ with probability $\frac{1}{n}$, so misses it with $1 - \frac{1}{n}$. The $n$ draws are independent

$P(j \notin D_i) = \left(1 - \dfrac{1}{n}\right)^n ⇒ P(j \in D_i) = 1 - \left(1 - \dfrac{1}{n}\right)^n$

**Limit.** $\ln(1 - x) = -x - \frac{x^2}{2} - \cdots$ with $x = \frac{1}{n}$

$n\ln\left(1 - \dfrac{1}{n}\right) = -1 - \dfrac{1}{2n} - \cdots \to -1 ⇒ \left(1 - \dfrac{1}{n}\right)^n \to e^{-1}$

$⇒ P(j \in D_i) \to 1 - \dfrac{1}{e} \approx \mathbf{0.632}$

| $n$ | $1 - (1 - \frac{1}{n})^n$ |
|---|---|
| $5$ | $1 - 0.8^5 = 0.672$ |
| $20$ | $0.642$ |
| $100$ | $0.634$ |
| $\to\infty$ | $0.632$ |

> The lecture writes "$\approx 1 - \frac{1}{e} \approx 0.67$". $0.67$ is the $n = 5$ value, $1 - \frac{1}{e}$ is $0.632$

**Distinct samples per bag.** Indicator $I_j = \mathbf{1}[j \in D_i]$, linearity of expectation

$\mathbb{E}[\#\text{distinct}] = \sum_j\mathbb{E}[I_j] = n\left[1 - \left(1 - \tfrac{1}{n}\right)^n\right] \approx 0.632\,n$

The remaining $\approx 0.368\,n$ of the $n$ slots are **repeats** (about $37\%$, lecture says $33\%$, again the $n = 5$ value $0.328$)

---

## 4. AdaBoost

### 4a. The update is stagewise minimisation of the exponential loss

$F_t = F_{t-1} + \alpha_tH_t$, $\quad J(F) = \sum_ie^{-y_iF(x_i)}$

**Weights are the current exponential losses.** Claim: $D_t(i) = \dfrac{e^{-y_iF_{t-1}(x_i)}}{\sum_je^{-y_jF_{t-1}(x_j)}}$

- $t = 1$: $F_0 = 0$ ⇒ uniform ✓
- Step: AdaBoost multiplies by $e^{+\alpha}$ on mistakes and $e^{-\alpha}$ on correct points. Since $y_iH_t(x_i) = -1$ on a mistake and $+1$ when correct, this is $e^{-\alpha_t\,y_iH_t(x_i)}$ for all $i$

$D_{t+1}(i) \propto D_t(i)\,e^{-\alpha_ty_iH_t(x_i)} \propto e^{-y_iF_{t-1}(x_i)}\,e^{-\alpha_ty_iH_t(x_i)} = e^{-y_iF_t(x_i)}$ ✓

**Choose $\alpha$ to minimise $J(F_{t-1} + \alpha H_t)$.** Let $W = \sum_je^{-y_jF_{t-1}(x_j)}$ and $\varepsilon_t = \sum_iD_t(i)\,\mathbf{1}[H_t(x_i) \neq y_i]$

$J(F_{t-1} + \alpha H_t) = \sum_ie^{-y_iF_{t-1}}\,e^{-\alpha y_iH_t} = W\left[(1 - \varepsilon_t)\,e^{-\alpha} + \varepsilon_t\,e^{\alpha}\right]$

$\dfrac{d}{d\alpha}: \quad -(1 - \varepsilon_t)\,e^{-\alpha} + \varepsilon_t\,e^{\alpha} = 0 ⇒ e^{2\alpha} = \dfrac{1 - \varepsilon_t}{\varepsilon_t}$

$\boxed{\alpha_t = \dfrac{1}{2}\ln\dfrac{1 - \varepsilon_t}{\varepsilon_t} = \ln\sqrt{\dfrac{1 - \varepsilon_t}{\varepsilon_t}}}$ ✓ (second derivative $>0$ ⇒ minimum)

> So AdaBoost = **greedy coordinate-wise descent on the exponential loss**: the weak learner picks the direction (small weighted error), $\alpha_t$ is the exact line search

### 4b. Normaliser $Z_t$

$Z_t = \sum_iD_t(i)\,e^{-\alpha_ty_iH_t(x_i)} = (1 - \varepsilon_t)\,e^{-\alpha_t} + \varepsilon_t\,e^{\alpha_t}$

With $e^{\alpha_t} = \sqrt{\frac{1-\varepsilon_t}{\varepsilon_t}}$

$Z_t = (1 - \varepsilon_t)\sqrt{\dfrac{\varepsilon_t}{1 - \varepsilon_t}} + \varepsilon_t\sqrt{\dfrac{1 - \varepsilon_t}{\varepsilon_t}} = \sqrt{\varepsilon_t(1 - \varepsilon_t)} + \sqrt{\varepsilon_t(1 - \varepsilon_t)}$

$\boxed{Z_t = 2\sqrt{\varepsilon_t(1 - \varepsilon_t)}}$

### 4c. After the update $H_t$ is a coin flip

Weight of the mistakes under $D_{t+1}$

$\dfrac{\varepsilon_t\,e^{\alpha_t}}{Z_t} = \dfrac{\sqrt{\varepsilon_t(1 - \varepsilon_t)}}{2\sqrt{\varepsilon_t(1 - \varepsilon_t)}} = \dfrac{1}{2}$ ✓

⇒ under the new weights $H_t$ has error exactly $\frac{1}{2}$ ⇒ the next learner must find something **new**

### 4d. Interpretation of $\alpha_t$

| $\varepsilon_t$ | $\alpha_t$ | Meaning |
|---|---|---|
| $\to 0$ | $\to +\infty$ | almost perfect, huge vote |
| $= \frac{1}{2}$ | $0$ | coin flip, ignored |
| $\to 1$ | $\to -\infty$ | systematically wrong, vote **flipped** |

### 4e. Training error bound

Unroll $D_{T+1}(i) = \dfrac{D_T(i)\,e^{-\alpha_Ty_iH_T(x_i)}}{Z_T} = \cdots = \dfrac{1}{n}\,\dfrac{e^{-y_iF_T(x_i)}}{\prod_{t=1}^TZ_t}$

Sum over $i$ (the $D$'s sum to 1)

$\dfrac{1}{n}\sum_ie^{-y_iF_T(x_i)} = \prod_{t=1}^TZ_t$

Since $\mathbf{1}[y\,F \leq 0] \leq e^{-yF}$ (for $yF \leq 0$ the right side is $\geq 1$)

$\boxed{\text{train error} \leq \dfrac{1}{n}\sum_ie^{-y_iF_T(x_i)} = \prod_{t=1}^TZ_t}$

**Edge $\gamma$.** Assume $\varepsilon_t \leq \frac{1}{2} - \gamma$. $\ Z(\varepsilon) = 2\sqrt{\varepsilon(1-\varepsilon)}$ increases on $[0, \frac{1}{2}]$ ⇒

$Z_t \leq 2\sqrt{(\tfrac{1}{2} - \gamma)(\tfrac{1}{2} + \gamma)} = \sqrt{1 - 4\gamma^2} \leq e^{-2\gamma^2}$ (using $1 - x \leq e^{-x}$)

$⇒ \text{train error} \leq e^{-2\gamma^2T}$

Training error is a multiple of $\frac{1}{n}$. It is $< \frac{1}{n}$, hence $= 0$, once

$e^{-2\gamma^2T} < \dfrac{1}{n} \iff \boxed{T > \dfrac{\ln n}{2\gamma^2}}$

> Lecture's $T > \frac{\ln n}{\gamma^2}$ is also sufficient (twice as many rounds as needed). Needed rounds for $\gamma = 0.01$: $5000\ln n$ (lecture's table: $10{,}000\ln n$) <br>
> Requires the weak-learner assumption $\varepsilon_t \leq \frac{1}{2} - \gamma$ at **every** round, and identical points with different labels are not allowed

**Adaptive:** $\alpha_t$ and $Z_t$ use only the **measured** $\varepsilon_t$. $\gamma$ is never an input

### 4f. The lecture's weight example, checked

Weights $(0.30, 0.50, 0.20)$. $H_t$ wrong on $X_1$ and $X_3$ ⇒ $\varepsilon_t = 0.30 + 0.20 = 0.50$ ⇒ $\alpha_t = 0$ ⇒ **weights do not change**. The figure's $(0.42, 0.35, 0.23)$ matches no consistent $\varepsilon_t$

**Consistent example:** wrong only on $X_1$ ⇒ $\varepsilon = 0.3$

$\alpha = \tfrac{1}{2}\ln\tfrac{0.7}{0.3} = 0.424$, $\quad e^{\alpha} = 1.528$, $\ e^{-\alpha} = 0.655$

$\hat{D} = (0.3·1.528,\ 0.5·0.655,\ 0.2·0.655) = (0.458,\ 0.327,\ 0.131)$, $\quad Z = 0.917 = 2\sqrt{0.3·0.7}$ ✓

$D_{t+1} = \hat{D}/Z = (0.500,\ 0.357,\ 0.143)$ ⇒ mistake weight $= 0.5$ ✓ (§4c)

---

## 5. Surrogate losses in margin form

**Squared loss.** $y^2 = 1$ ⇒ $G - y = y(yG - 1)$ (since $y\cdot yG = G$)

$(G - y)^2 = y^2(yG - 1)^2 = (m - 1)^2$ ✓

**Upper bounds of the 0-1 loss $\mathbf{1}[m \leq 0]$.** Need $\geq 1$ for $m \leq 0$ and $\geq 0$ for $m > 0$ (all losses below are $\geq 0$)

| Loss | At $m \leq 0$ | Upper bound? |
|---|---|---|
| hinge $\max(0, 1-m)$ | $1 - m \geq 1$ | ✓ |
| exponential $e^{-m}$ | $e^{-m} \geq e^0 = 1$ | ✓ |
| squared $(m-1)^2$ | $(m-1)^2 \geq 1$ | ✓ |
| logistic $\ln(1 + e^{-m})$ | at $m = 0$: $\ln 2 \approx 0.69 < 1$ | ✗ |
| logistic $/\ln 2$ | at $m = 0$: $1$, larger for $m < 0$ | ✓ |

> The logistic loss needs the factor $\frac{1}{\ln 2}$ to sit above the 0-1 loss. Minimisers are unaffected by a positive constant factor

**Convexity.**

- hinge, perceptron $\max(0, -m)$: maximum of affine functions ⇒ convex
- squared: second derivative $2 > 0$
- exponential: second derivative $e^{-m} > 0$
- logistic: $\dfrac{d}{dm}\ln(1 + e^{-m}) = -\sigma(-m)$, $\ \dfrac{d^2}{dm^2} = \sigma'(-m) = \sigma(-m)\,\sigma(m) > 0$

**Slopes at $m = 0$:** hinge $-1$, logistic $-\frac{1}{2}$, exponential $-1$, squared $-2$ (all negative ⇒ they push margins up)

**Gradient size** $\vert{}L'(m)\vert{}$ (how hard a point pulls on $w$)

| Loss | $\vert{}L'(m)\vert{}$ | at $m = -4$ vs $m = 0$ |
|---|---|---|
| hinge | $1$ for $m < 1$ | $1 / 1 = 1$ |
| logistic | $\sigma(-m)$ | $\sigma(4)/\sigma(0) = 1.96$ |
| exponential | $e^{-m}$ | $e^4/1 = 54.6$ |
| squared | $2\vert{}m - 1\vert{}$ | $10/2 = 5$ |

⇒ the exponential loss lets one badly mislabelled point dominate the fit (why boosting is sensitive to label noise)

---

## 6. What does each loss learn? Population minimisers (extra)

Pointwise: $p = P(y{=}{+}1 \mid x)$, minimise $\mathbb{E}[L(yF)\mid x] = p\,L(F) + (1-p)\,L(-F)$ over $F \in \mathbb{R}$

**Exponential:** $p\,e^{-F} + (1-p)\,e^{F}$

$-p\,e^{-F} + (1-p)\,e^{F} = 0 ⇒ e^{2F} = \dfrac{p}{1-p} ⇒ F^* = \dfrac{1}{2}\ln\dfrac{p}{1-p}$

**Logistic:** $p\ln(1 + e^{-F}) + (1-p)\ln(1 + e^{F})$

$-p\,\sigma(-F) + (1-p)\,\sigma(F) = 0 ⇒ \sigma(F) = p ⇒ F^* = \ln\dfrac{p}{1-p}$

**Squared:** $p(F-1)^2 + (1-p)(F+1)^2$, derivative $2p(F-1) + 2(1-p)(F+1) = 0 ⇒ F^* = 2p - 1 = \mathbb{E}[y \mid x]$

**Hinge:** for $F \in [-1, 1]$: $p(1 - F) + (1-p)(1 + F) = 1 + (1 - 2p)F$, linear in $F$ with slope $1 - 2p$. Outside $[-1, 1]$ the loss only grows ⇒

$F^* = +1$ if $p > \frac{1}{2}$, $\ F^* = -1$ if $p < \frac{1}{2}$ $\ \Rightarrow\ F^* = \text{sign}(2p - 1)$

> All four have the **Bayes sign** ($F^* > 0 \iff p > \frac{1}{2}$). Only logistic and exponential let you read $p$ back from $F^*$. Hinge returns just $\pm 1$ ⇒ no probabilities (SVM)

---

## 7. Loss + regularisation bookkeeping

$\min_W\ R(W) + C\sum_iL(y_iG(x_i)) = C\left[\sum_iL(y_iG(x_i)) + \dfrac{1}{C}R(W)\right]$

Dividing by $C > 0$ doesn't change the minimiser ⇒ penalty weight $\lambda = \dfrac{1}{C}$ (**inversely related** to $C$)

- SVM: $R = \frac{1}{2}\Vert{}W\Vert{}^2$, hinge loss. Slack form $\to$ hinge form: Golden Algebra 5, §9a
- Perceptron: SGD with step $1$ on $\max(0, -m)$: Golden Algebra 5, §10
- Logistic: $-\log$-likelihood in $\pm 1$ labels $= \sum_i\ln(1 + e^{-m_i})$: Golden Algebra 5, §4a
- Ridge: $\sum_i(G - y_i)^2 + \frac{\lambda}{2}\Vert{}W\Vert{}^2$, Lasso: $+\lambda\Vert{}W\Vert{}_1$ (regression, $y \in \mathbb{R}$, squared loss in $G - y$ not in $m$)
