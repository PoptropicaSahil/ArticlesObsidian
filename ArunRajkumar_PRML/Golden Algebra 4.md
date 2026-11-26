> Tips for understanding the math — Part 4 (Classification, Decision Trees, Naive Bayes, Gaussian classifiers)

> [!NOTE] Rules reused from earlier parts
> Bernoulli MLE = fraction (Golden Algebra 2, §3) <br>
> Mean minimises squared distance (Golden Algebra 2, §1) <br>
> Jensen for concave $f$ (Golden Algebra 2, §7) <br>
> Beta posterior mean (Golden Algebra 2, §6)

---

## 1. Regression-for-classification fails: a worked example

Fit a line $\hat{y} = ax + b$ by least squares to labels $\pm 1$, classify by $\text{sign}(ax + b)$ (1-D feature + intercept)

**Clean data:** $x = -4, -3, -2, -1$ with $y = -1$, and $x = 1, 2, 3, 4$ with $y = +1$

$\bar{x} = 0,\ \bar{y} = 0,\ \sum xy = 20,\ \sum x^2 = 60$ <br>
$⇒ a = \dfrac{\sum xy}{\sum x^2} = \dfrac{1}{3},\ b = 0$

Threshold at $x = 0$ ⇒ all 8 points correct ✓

**Add 4 correct, far-away points:** $x = 20, 22, 24, 26$ with $y = +1$ ($n = 12$)

$\sum x = 92,\ \sum y = 4,\ \sum xy = 112,\ \sum x^2 = 2196$

$a = \dfrac{n\sum xy - \sum x\sum y}{n\sum x^2 - (\sum x)^2} = \dfrac{12·112 - 92·4}{12·2196 - 92^2} = \dfrac{976}{17888} = \dfrac{61}{1118}$ <br>
$b = \dfrac{\sum y - a\sum x}{n} = -\dfrac{95}{1118}$

Threshold: $ax + b = 0 ⇒ x = \dfrac{95}{61} \approx 1.56$

Point $x = 1$, $y = +1$: $a·1 + b = -\dfrac{34}{1118} < 0$ ⇒ predicted $-1$ ✗ **misclassified**

> The new points were already on the correct side. Squared loss still wanted the line to get *close to $+1$* out there, so it flattened and slid the threshold into the $+$ cluster

---

## 2. Entropy facts (log base 2)

$H(p) = -p\log_2 p - (1-p)\log_2(1-p)$

- **Ends:** $p\log p \to 0$ as $p \to 0$ ⇒ $H(0) = H(1) = 0$ (the convention $0\log 0 = 0$)
- **Symmetric:** swap $p \leftrightarrow 1-p$, the expression is unchanged ⇒ $H(p) = H(1-p)$
- **Maximum at $\frac{1}{2}$:** derivative (the $\pm\frac{1}{\ln 2}$ terms cancel)

$H'(p) = -\log_2 p + \log_2(1-p) = \log_2\dfrac{1-p}{p}$ <br>
$= 0 ⇔ \dfrac{1-p}{p} = 1 ⇔ p = \dfrac{1}{2}$

- **Concave:** $H''(p) = -\dfrac{1}{\ln 2}\cdot\dfrac{1}{p(1-p)} < 0$ on $(0, 1)$ ⇒ the critical point is a maximum

$H(\tfrac{1}{2}) = -2·\tfrac{1}{2}\log_2\tfrac{1}{2} = 1$ bit

> With natural log the maximum is $\ln 2 \approx 0.693$. The shape is identical

---

## 3. Information gain is never negative

Notation: $D$ splits into $D_{\text{yes}}$, $D_{\text{no}}$ with fractions of 1s $p_{\text{yes}}$, $p_{\text{no}}$, and $\gamma = \dfrac{\vert{}D_{\text{yes}}\vert{}}{\vert{}D\vert{}}$

**Step 1: proportions mix linearly**

$p_D = \dfrac{\#\text{ones in } D}{\vert{}D\vert{}} = \dfrac{\vert{}D_{\text{yes}}\vert{}\,p_{\text{yes}} + \vert{}D_{\text{no}}\vert{}\,p_{\text{no}}}{\vert{}D\vert{}} = \gamma\,p_{\text{yes}} + (1-\gamma)\,p_{\text{no}}$

**Step 2: concavity of $H$ (Jensen, §2 + Golden Algebra 2 §7)**

$H(p_D) = H\left(\gamma\,p_{\text{yes}} + (1-\gamma)\,p_{\text{no}}\right) \geq \gamma\,H(p_{\text{yes}}) + (1-\gamma)\,H(p_{\text{no}})$

$⇒ \text{IG}(q) = H(D) - \left[\gamma H(D_{\text{yes}}) + (1-\gamma)H(D_{\text{no}})\right] \geq 0$ ✓

- Equality only if $p_{\text{yes}} = p_{\text{no}}$ ($H$ strictly concave) ⇒ a question that leaves the class proportions unchanged gains nothing
- **Upper bound:** $H \geq 0$ ⇒ bracket $\geq 0$ ⇒ $\text{IG}(q) \leq H(D)$, reached when both halves are pure (bracket $= 0$)

---

## 4. Parameter counts

- A die with $m$ faces has $m$ probabilities that must sum to 1 ⇒ $m - 1$ free parameters
- **Full model, binary $x \in \{0,1\}^d$:** each class has a $2^d$-faced die ⇒ $2(2^d - 1)$, plus the label coin $1$ ⇒ $2^{d+1} - 1$
- **Naive Bayes:** $d$ coins per class + label coin ⇒ $2d + 1$
- **Symmetric $d × d$ matrix:** diagonal $d$ + strictly-upper triangle $\dfrac{d(d-1)}{2}$ ⇒ $\dfrac{d(d+1)}{2}$ free entries

| Model | Parameters |
|---|---|
| Gaussian, shared full $\Sigma$ | $1 + 2d + \dfrac{d(d+1)}{2}$ |
| Gaussian, class-specific full $\Sigma_y$ | $1 + 2d + d(d+1)$ |
| Gaussian, diagonal $\Sigma_y$ (true Gaussian NB) | $1 + 2d + 2d$ |

---

## 5. Naive Bayes MLE = counting

One training pair under the NB story: $P(x_i, y_i) = P(y_i)\prod_j P(x_{ij} \mid y_i)$

$\log\prod_i P(x_i, y_i) = \underbrace{\sum_i\left[y_i\log p + (1-y_i)\log(1-p)\right]}_{\text{only } p}$ <br>
$\quad + \sum_{j=1}^d\ \sum_i\left[x_{ij}\log p_{y_i,j} + (1-x_{ij})\log(1-p_{y_i,j})\right]$

Each parameter appears in its **own** group of terms, so they can be maximised separately

- **$p$:** Bernoulli MLE over all $n$ labels ⇒ $\hat{p} = \dfrac{1}{n}\sum_i y_i$
- **$p_{y,j}$:** only the points with $y_i = y$ contain it ⇒ Bernoulli MLE over that subset

$\hat{p}_{y,j} = \dfrac{\sum_i \mathbf{1}[x_{ij} = 1,\ y_i = y]}{\sum_i \mathbf{1}[y_i = y]}$ ✓

---

## 6. Naive Bayes decision function is linear

Predict $1$ iff $\log\dfrac{P(y{=}1 \mid x)}{P(y{=}0 \mid x)} \geq 0$. Bayes rule, $P(x)$ cancels

$\log\dfrac{P(x \mid y{=}1)P(y{=}1)}{P(x \mid y{=}0)P(y{=}0)} = \log\dfrac{\hat{p}}{1-\hat{p}} + \log P(x \mid y{=}1) - \log P(x \mid y{=}0)$

Expand with $f_j \in \{0, 1\}$

$\log P(x \mid y) = \sum_j\left[f_j\log\hat{p}_{y,j} + (1-f_j)\log(1-\hat{p}_{y,j})\right]$

Difference of the two classes, **group the terms with $f_j$**

$\sum_j f_j\left[\log\hat{p}_{1,j} - \log(1-\hat{p}_{1,j}) - \log\hat{p}_{0,j} + \log(1-\hat{p}_{0,j})\right] + \sum_j\left[\log(1-\hat{p}_{1,j}) - \log(1-\hat{p}_{0,j})\right]$

$= \sum_j f_j\underbrace{\log\dfrac{\hat{p}_{1,j}(1-\hat{p}_{0,j})}{\hat{p}_{0,j}(1-\hat{p}_{1,j})}}_{w_j} + \sum_j\log\dfrac{1-\hat{p}_{1,j}}{1-\hat{p}_{0,j}}$

$⇒ w^\top f + b \geq 0$ with $b = \sum_j\log\dfrac{1-\hat{p}_{1,j}}{1-\hat{p}_{0,j}} + \log\dfrac{\hat{p}}{1-\hat{p}}$ ✓

**Check with the lecture's word "lottery"** ($\hat{p}_1 = 0.8$, $\hat{p}_0 = 0.05$)

$w = \ln\dfrac{0.8·0.95}{0.05·0.2} = \ln 76 \approx 4.33$

> $w_j > 0$ when the word is more likely in spam, $w_j = 0$ when equally likely, $w_j < 0$ when more likely in not-spam

---

## 7. Gaussian generative classifier: MLE

Each point $(x_i, y_i)$ has density $P(y_i)\,\mathcal{N}(x_i; \mu_{y_i}, \Sigma)$

$\log\mathcal{L} = \underbrace{\sum_i\left[y_i\log p + (1-y_i)\log(1-p)\right]}_{\text{only }p} - \dfrac{n}{2}\log\vert{}\Sigma\vert{} - \dfrac{1}{2}\sum_i(x_i - \mu_{y_i})^\top\Sigma^{-1}(x_i - \mu_{y_i}) + \text{const}$

- **$p$:** $\hat{p} = \dfrac{1}{n}\sum_i y_i$ (§5)
- **$\mu_1$:** only the class-1 points involve it ⇒ minimise $\sum_{i:\,y_i=1}\Vert{}x_i - \mu_1\Vert{}^2_{\Sigma^{-1}}$ ⇒ gradient $\sum_{i:\,y_i=1}\Sigma^{-1}(x_i - \mu_1) = 0$ ⇒ $\hat{\mu}_1$ = class-1 sample mean (same for $\mu_0$)

**$\Sigma$ (pooled).** Plug in $\hat{\mu}$'s. Let $S = \sum_i(x_i - \hat{\mu}_{y_i})(x_i - \hat{\mu}_{y_i})^\top$

Trace trick: $(x - \mu)^\top\Sigma^{-1}(x - \mu) = \text{tr}\left(\Sigma^{-1}(x - \mu)(x - \mu)^\top\right)$ ⇒ sum over $i$ gives $\text{tr}(\Sigma^{-1}S)$

With $\Lambda = \Sigma^{-1}$ (so $\log\vert{}\Sigma\vert{} = -\log\vert{}\Lambda\vert{}$)

$f(\Lambda) = \dfrac{n}{2}\log\vert{}\Lambda\vert{} - \dfrac{1}{2}\text{tr}(\Lambda S)$

Matrix-calculus rules (symmetric $\Lambda$): $\dfrac{\partial\log\vert{}\Lambda\vert{}}{\partial\Lambda} = \Lambda^{-1}$, $\ \dfrac{\partial\,\text{tr}(\Lambda S)}{\partial\Lambda} = S$

$⇒ \dfrac{n}{2}\Lambda^{-1} - \dfrac{1}{2}S = 0 ⇒ \Sigma = \Lambda^{-1} = \dfrac{S}{n}$

$\hat{\Sigma} = \dfrac{1}{n}\sum_i(x_i - \hat{\mu}_{y_i})(x_i - \hat{\mu}_{y_i})^\top$ ✓

> **Sanity check, $d = 1$:** $\Lambda = 1/\sigma^2$, $f = \frac{n}{2}\log\Lambda - \frac{1}{2}\Lambda S$ ⇒ $\frac{n}{2\Lambda} = \frac{S}{2}$ ⇒ $\sigma^2 = S/n$ ✓ (Golden Algebra 2, §4) <br>
> Each point is centred by **its own class mean**, because the means differ but the shape is shared

---

## 8. Gaussian classifier: decision function (shared $\Sigma$)

Predict $1$ iff $\log p + \log\mathcal{N}(x; \mu_1, \Sigma) \geq \log(1-p) + \log\mathcal{N}(x; \mu_0, \Sigma)$

The normaliser $-\frac{1}{2}\log\vert{}2\pi\Sigma\vert{}$ is the same on both sides ⇒ cancels

$\log p - \dfrac{1}{2}(x - \mu_1)^\top\Sigma^{-1}(x - \mu_1) \geq \log(1-p) - \dfrac{1}{2}(x - \mu_0)^\top\Sigma^{-1}(x - \mu_0)$

Expand ($\Sigma^{-1}$ symmetric): $(x - \mu)^\top\Sigma^{-1}(x - \mu) = x^\top\Sigma^{-1}x - 2\mu^\top\Sigma^{-1}x + \mu^\top\Sigma^{-1}\mu$

$x^\top\Sigma^{-1}x$ is **the same in both** ⇒ cancels (this is why it's linear)

$\mu_1^\top\Sigma^{-1}x - \dfrac{1}{2}\mu_1^\top\Sigma^{-1}\mu_1 + \log p \geq \mu_0^\top\Sigma^{-1}x - \dfrac{1}{2}\mu_0^\top\Sigma^{-1}\mu_0 + \log(1-p)$

Collect everything on the left

$\underbrace{(\mu_1 - \mu_0)^\top\Sigma^{-1}}_{w^\top}x + \underbrace{\dfrac{1}{2}\left(\mu_0^\top\Sigma^{-1}\mu_0 - \mu_1^\top\Sigma^{-1}\mu_1\right) + \log\dfrac{p}{1-p}}_{b} \geq 0$

> [!NOTE] Sign of the prior term
> It is $\log\dfrac{p}{1-p}$ (class-1 prior over class-0 prior). The lecture wrote $\log\dfrac{1-p}{p}$, which has the wrong sign: with $p \to 1$ class 1 must become *easier* to predict, i.e. $b \to +\infty$. Same form as the NB bias in §6 ✓

**Geometry**

- Normal vector $w = \Sigma^{-1}(\mu_1 - \mu_0)$ ⇒ the mean-difference direction **whitened** by $\Sigma^{-1}$. Parallel to $\mu_1 - \mu_0$ only if $\Sigma \propto I$ (or $\mu_1 - \mu_0$ is an eigenvector of $\Sigma$)
- $p = \frac{1}{2}$ ⇒ $b = \frac{1}{2}(\mu_0^\top\Sigma^{-1}\mu_0 - \mu_1^\top\Sigma^{-1}\mu_1)$. At the midpoint $x = \frac{\mu_0 + \mu_1}{2}$

$w^\top x + b = \dfrac{1}{2}\left[\mu_1^\top\Sigma^{-1}\mu_0 - \mu_0^\top\Sigma^{-1}\mu_1\right] = 0$ ($\Sigma^{-1}$ symmetric)

⇒ boundary **passes through the midpoint** but is generally tilted, not the perpendicular bisector
- $p \neq \frac{1}{2}$ ⇒ boundary shifts toward the **rarer** class's mean (the commoner class gets more room)

**Different covariances ($\Sigma_1 \neq \Sigma_0$)**

The $x^\top(\cdot)x$ terms no longer cancel

$\dfrac{1}{2}x^\top\left(\Sigma_0^{-1} - \Sigma_1^{-1}\right)x + (\ \text{linear in } x\ ) + (\ \text{constants incl. } \tfrac{1}{2}\log\tfrac{\vert{}\Sigma_0\vert{}}{\vert{}\Sigma_1\vert{}}\ ) \geq 0$

⇒ **quadratic** boundary (QDA). Also the determinants no longer cancel

---

## 9. Laplace smoothing = Beta posterior mean

Class $y$ has $N$ emails, word $j$ appears in $c$ of them. MLE: $\hat{p} = c/N$

**Lecture's fix:** add one pseudo-email $[1, \ldots, 1]$ to the class ⇒ count $c+1$, size $N+1$

$\hat{p}_{\text{lecture}} = \dfrac{c+1}{N+1}$

- Unseen word ($c = 0$): $\dfrac{1}{N+1} > 0$ ✓ (the problem it was designed for)
- Word in **every** class-$y$ email ($c = N$): $\hat{p} = 1$ ⇒ $1 - \hat{p} = 0$ ⇒ a test email **without** that word gets probability $0$ (same zero-product problem from the other side)

**Two-sided version** (standard Laplace / add-one): also add an all-zeros pseudo-email ⇒ count $c+1$, size $N+2$

$\hat{p} = \dfrac{c+1}{N+2} \in (0, 1)$ always ✓

**Bayesian reading** (Golden Algebra 2, §6, posterior mean $\dfrac{\alpha + c}{\alpha + \beta + N}$)

- $\alpha = \beta = 1$ (uniform prior on $p$) ⇒ $\dfrac{c+1}{N+2}$ = two-sided Laplace
- $\alpha = 1,\ \beta = 0$ ⇒ $\dfrac{c+1}{N+1}$ = the lecture's version

---

## 10. Log trick for underflow

Product of $d$ numbers in $(0, 1)$ shrinks exponentially (e.g. $d = 10{,}000$ factors of $0.1$ gives $10^{-10000}$, below floating-point range $\approx 10^{-308}$)

$\log$ is strictly increasing ⇒ $A \geq B ⇔ \log A \geq \log B$

$\log\prod_j a_j = \sum_j\log a_j$ ⇒ a sum of moderate numbers (each $\log 0.1 \approx -2.3$, total $\approx -23{,}000$, no problem) ✓
