
## Supervised Learning: Introduction & Linear Regression

### Types of supervised learning

Given data ${(x_1, y_1), \ldots, (x_n, y_n)}$ with $x_i \in \mathbb{R}^d$:

|Problem type|$y_i$ takes values in|Example|
|---|---|---|
|Binary classification|${+1, -1}$ or ${0,1}$|Spam detection|
|Multi-class classification|${0, 1, \ldots, K}$|Digit recognition|
|Regression|$\mathbb{R}$|Rainfall prediction|

---

### Linear Regression

**Goal:** learn $h: \mathbb{R}^d \to \mathbb{R}$ that predicts $y$ from $x$.

**Error measure:** squared error over training set:

$$\text{err}(h) = \sum_{i=1}^n (h(x_i) - y_i)^2$$

**Why not just minimise this over all functions?** Setting $h(x_i) = y_i$ for all $i$ achieves zero training error — but this is pure memorisation. It overfits: good on training data, useless on new inputs.

**Fix: restrict the search space.** Assume a linear relationship:

$$\mathcal{H}_{\text{linear}} = {h_w : x \mapsto w^\top x \mid w \in \mathbb{R}^d}$$

The problem becomes:

$$\min_{w \in \mathbb{R}^d} \sum_{i=1}^n (w^\top x_i - y_i)^2$$

This is **linear regression**.

---

### Closed-form solution

Stack data into matrix form: $X^\top \in \mathbb{R}^{n \times d}$ (rows = data points), $y \in \mathbb{R}^n$ (labels). Then:

$$\min_w |X^\top w - y|^2 = \min_w (X^\top w - y)^\top(X^\top w - y)$$

Take gradient and set to zero:

$$\nabla_w = 2XX^\top w - 2Xy = 0 \implies XX^\top w = Xy$$

$$\boxed{w^* = (XX^\top)^+ Xy}$$

where $(XX^\top)^+$ is the **pseudoinverse** (reduces to regular inverse when $XX^\top$ is full rank; otherwise gives the minimum-norm solution).

---

### Geometric interpretation

![](Pasted%20image%2020261109151037.png)

Think of each feature (e.g. height of all $n$ people) as an $n$-dimensional vector $F_k$. The label vector $y \in \mathbb{R}^n$ may not lie in the subspace spanned by the features.

**$w^_$ is the solution because $X^\top w^_$ is the orthogonal projection of $y$ onto $\text{span}{F_1, \ldots, F_d}$.**

The residual $y - X^\top w^*$ is perpendicular to every feature vector:

$$(y - X^\top w^_)^\top X^\top w^_ = 0$$

You can verify $w^* = (XX^\top)^+ Xy$ satisfies this. Special case: if $y$ already lies in the feature subspace, the projection is $y$ itself and training error is 0 — but this is _not_ overfitting, it means the data is perfectly linearly explainable.

---

### Four open questions

|Question|Status|
|---|---|
|Geometric meaning of $w^*$?|Answered — projection of labels onto feature subspace|
|Computational considerations?|Up next|
|Nonlinear feature-label relationships?|Up next|
|Probabilistic view / noise model?|Up next|

# Linear Regression — Computational & Kernelized Extensions

## 1. Computational Considerations

### Closed-Form Solution

$$w^* = (XX^\top)^+ Xy$$

The bottleneck is the matrix inversion/pseudo-inverse of $XX^\top \in \mathbb{R}^{d \times d}$, which costs $\mathcal{O}(d^3)$ — same complexity as eigendecomposition. Prohibitive when $d$ is in the millions.

---

### Gradient Descent (solves the large-$d$ problem)

Since $w^*$ is the minimizer of an unconstrained convex objective:

$$f(w) = |Xw - y|^2 = \sum_{i=1}^n (w^\top x_i - y_i)^2$$

The gradient is:

$$\nabla_w f = 2XX^\top w - 2Xy$$

**Update rule:**

$$w_{t+1} = w_t - \eta_t \cdot \nabla_w f(w_t)$$

No matrix inversion needed — just matrix-vector products. Since $f$ is quadratic (convex), gradient descent converges to the **global** minimum regardless of initialization.

> Still a problem when $n$ is huge: computing $XX^\top$ itself requires $\mathcal{O}(nd^2)$ and stores $n$ data points per step.

---

### Stochastic Gradient Descent (solves the large-$n$ problem)

At each step $t$, sample a **mini-batch** $\tilde{X}$ of $k$ points uniformly at random from the full dataset. Treat it as the entire dataset for that step:

$$w_{t+1} = w_t - \eta_t \left(2\tilde{X}\tilde{X}^\top w_t - 2\tilde{X}\tilde{y}\right)$$

where $\tilde{X} \in \mathbb{R}^{d \times k}$ — cost per step is $\mathcal{O}(dk^2)$, independent of $n$.

**Key detail — output:** Don't use the final $w_T$; use the running average to smooth out noisy gradient steps:

$$\bar{w}_T = \frac{1}{T}\sum_{t=1}^T w_t$$

**Guarantees:** $\bar{w}_T \to w^*$ with high probability. Smaller $k$ → more rounds needed, but each round is cheaper. $k$ is the **batch size** hyperparameter.

|Problem|Fix|Cost|
|---|---|---|
|Large $d$ (inversion)|Gradient descent|No inverse needed|
|Large $n$ (computing $XX^\top$)|SGD|Per-step cost $\mathcal{O}(dk^2)$, $k \ll n$|

---

## 2. Kernel Regression (Non-Linear Regression)

### Motivation

Linear regression can't capture interactions like $x_1^2,\ x_1 x_2$, etc. Idea: implicitly map $x \mapsto \phi(x)$ into a high-dimensional feature space and fit a linear model there — without ever computing $\phi(x)$ explicitly.

### Key Lemma: $w^*$ Lies in the Span of the Data

**Claim:** WLOG, $w^* = X\alpha^_$ for some $\alpha^_ \in \mathbb{R}^n$.

**Why:** If $w^_$ has a component perpendicular to the span of ${x_i}$, projecting it onto that span gives $\tilde{w}$ with $\tilde{w}^\top x_i = w^{_\top} x_i$ for all $i$ — identical predictions, identical loss. So we can always work with a $w$ in the data span.

### Deriving the Kernelized Form

Substitute $w^* = X\alpha^_$ into the normal equations $XX^\top w^_ = Xy$:

$$XX^\top X\alpha^* = Xy$$

Pre-multiply by $X^\top$:

$$\underbrace{(X^\top X)}_{K} \underbrace{(X^\top X)}_{K} \alpha^* = \underbrace{X^\top X}_{K} y$$

$$K^2 \alpha^* = Ky \implies \boxed{\alpha^* = K^{-1}y}$$

where $K \in \mathbb{R}^{n \times n}$ is the **kernel matrix** with $K_{ij} = x_i^\top x_j$ (or $\phi(x_i)^\top\phi(x_j) = \kappa(x_i, x_j)$ in high-dim).

### Prediction

For a test point $x_\text{test}$:

$$\hat{y} = w^{_\top}\phi(x_\text{test}) = \sum_{i=1}^n \alpha_i^_ \underbrace{\phi(x_i)^\top \phi(x_\text{test})}_{\kappa(x_i,, x_\text{test})}$$

Never need $\phi$ explicitly — only kernel evaluations.

> Intuition: $\alpha_i^_$ = how important training point $i$ is to $w^_$; $\kappa(x_i, x_\text{test})$ = how similar the test point is to $x_i$. Prediction is a weighted sum of these two.

### Algorithm

1. Compute $K \in \mathbb{R}^{n \times n}$ where $K_{ij} = \kappa(x_i, x_j)$
2. Solve $\alpha^* = K^{-1}y$
3. Predict: $\hat{y} = \sum_i \alpha_i^* \kappa(x_i, x_\text{test})$

Choose any kernel: polynomial ($(\kappa(x,z) = (x^\top z + c)^p$), Gaussian RBF ($e^{-|x-z|^2/2\sigma^2}$), etc. Each corresponds to a different implicit feature space.

> **Note:** This inverts $K \in \mathbb{R}^{n \times n}$, so cost is $\mathcal{O}(n^3)$. There's a trade-off: kernel regression avoids large $d$ but becomes expensive for large $n$.

---

## Summary of Views on Linear Regression

|Perspective|Key Insight|
|---|---|
|Geometric|$w^*$ is the projection of $y$ onto the column space of $X$|
|Computational|Gradient / stochastic gradient descent avoids $\mathcal{O}(d^3)$ inversion|
|Kernelized|Represent $w^* = X\alpha^*$; prediction via kernel function, no explicit $\phi$|
|Probabilistic|_(Coming next)_|


## 3. Probabilistic View of Linear Regression

**Model assumption:** Labels are generated as:

$$y = w^\top x + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2)$$

$w$ is unknown but fixed. $\sigma^2$ is assumed known. This makes $y \mid x \sim \mathcal{N}(w^\top x,\ \sigma^2)$.

### MLE → Squared Error (they're equivalent)

The log-likelihood under i.i.d. assumption:

$$\log \mathcal{L}(w) = \sum_{i=1}^n \left[ -\frac{(w^\top x_i - y_i)^2}{2\sigma^2} - \log\sqrt{2\pi}\sigma \right]$$

Maximizing over $w$: the constants drop out, and **maximizing** the log-likelihood is equivalent to **minimizing** $\sum_i (w^\top x_i - y_i)^2$.

$$\therefore \quad \hat{w}_\text{ML} = (XX^\top)^{-1}Xy = w^*$$

**Key takeaway:** Assuming 0-mean Gaussian noise ↔ using squared error loss. Different noise → different loss:

|Noise assumption|Equivalent loss|
|---|---|
|Gaussian $\mathcal{N}(0, \sigma^2)$|Squared error $\sum(w^\top x_i - y_i)^2$|
|Laplacian|Absolute error $\sum\|w^\top x_i - y_i\|$|

---

## 4. Properties of $\hat{w}_\text{ML}$ — and Ridge Regression

### Mean Squared Error of the estimator

Since $y$ is random, so is $\hat{w}_\text{ML}$. A natural quality measure:

$$\text{MSE}(\hat{w}_\text{ML}) = \mathbb{E}\left[|\hat{w}_\text{ML} - w|^2\right] = \sigma^2 \cdot \text{tr}\left((XX^\top)^{-1}\right)$$

Writing this in terms of eigenvalues $\lambda_1, \ldots, \lambda_d$ of $XX^\top$:

$$\text{MSE} = \sigma^2 \sum_{i=1}^d \frac{1}{\lambda_i}$$

Two factors: $\sigma^2$ (noise — you can't touch this), and the eigenvalue sum (depends on features — potentially improvable). MSE blows up when any $\lambda_i$ is small (near-singular feature matrix).

### Ridge Regression — a better estimator

Introduce a new estimator:

$$\hat{w}_\text{ridge} = (XX^\top + \lambda I)^{-1} Xy, \qquad \lambda > 0$$

Since eigenvalues of $XX^\top + \lambda I$ are ${\lambda_i + \lambda}$:

$$\text{MSE}(\hat{w}_\text{ridge}) \propto \sum_{i=1}^d \frac{1}{\lambda_i + \lambda} < \sum_{i=1}^d \frac{1}{\lambda_i}$$

Adding $\lambda I$ pushes small eigenvalues away from zero → smaller MSE.

**Existence theorem (informal):** $\exists\ \lambda > 0$ such that $\text{MSE}(\hat{w}_\text{ridge}) < \text{MSE}(\hat{w}_\text{ML})$. But it only guarantees existence — it doesn't tell you which $\lambda$ to use.

### Finding $\lambda$: Cross-Validation

Since the optimal $\lambda$ depends on the data, use **$k$-fold cross-validation**:

1. Split data into $k$ equal folds $F_1, \ldots, F_k$
2. For each candidate $\lambda$: train on $k-1$ folds, validate on the held-out fold — repeat for all $k$ choices of held-out fold
3. Average the validation errors across folds → pick $\lambda$ with lowest average error

**Leave-one-out CV** is the extreme case ($k = n$): most accurate but $\mathcal{O}(n)$ train/validate cycles — impractical for large $n$. In practice, $k = 5$ or $10$ is standard.

> Next lecture: a more principled derivation of the ridge estimator — spoiler, it's MAP estimation (Bayesian view), which we've already seen in unsupervised learning.


## 5. Bayesian Linear Regression → Ridge Regression

**Setup:** Apply MAP estimation with a Gaussian prior on $w$.

**Prior:** $w \sim \mathcal{N}(0,\ \gamma^2 I)$ — each component of $w$ is i.i.d. $\mathcal{N}(0, \gamma^2)$, independent of others. This is the **conjugate prior** for a Gaussian likelihood (Gaussian × Gaussian → Gaussian posterior).

**Posterior** (up to constants, with $\sigma^2 = 1$ for clarity):

$$p(w \mid \text{data}) \propto \underbrace{\prod_{i=1}^n e^{-(y_i - w^\top x_i)^2/2}}_{\text{likelihood}} \cdot \underbrace{e^{-|w|^2 / 2\gamma^2}}_{\text{prior}}$$

**MAP estimate** — take log, flip sign, minimize:

$$\hat{w}_\text{MAP} = \arg\min_w \left[ \sum_{i=1}^n (y_i - w^\top x_i)^2 + \frac{1}{\gamma^2}|w|^2 \right]$$

Setting gradient to zero gives the closed form:

$$\boxed{\hat{w}_\text{MAP} = (XX^\top + \lambda I)^{-1} Xy, \qquad \lambda = \frac{1}{\gamma^2}}$$

This is exactly $\hat{w}_\text{ridge}$ from before — the estimator "pulled from a hat" now has a principled derivation.

**Summary of equivalences so far:**

|Approach|Leads to|
|---|---|
|MLE with Gaussian noise|Squared error / $\hat{w}_\text{ML}$|
|MAP with Gaussian prior|Ridge regression / $\hat{w}_\text{ridge}$|

---

## 6. Ridge Regression — Full Picture

The ridge objective is:

$$\hat{w}_R = \arg\min_w \underbrace{\sum_{i=1}^n (w^\top x_i - y_i)^2}_{\text{loss}} + \underbrace{\lambda |w|^2}_{\text{regularizer}}$$

**What does the regularizer do?** It penalizes the $\ell_2$ norm of $w$, pulling components toward zero. The two terms are in tension:

- Loss term: fit the data well
- Regularizer: prefer small weights (sparse-ish, handles redundant features)

**Interpreting $\lambda$:**

- Large $\lambda$ ($\leftrightarrow$ small $\gamma^2$): strong belief most features are redundant → heavy penalty on large weights
- Small $\lambda$: almost no regularization → approaches $\hat{w}_\text{ML}$

**Redundancy intuition:** If features $f_1, f_2, f_3$ are linearly dependent (e.g. $f_3 = 2f_1 + 3f_2$), many weight vectors explain $y$ equally well. Ridge picks the one with smallest $|w|^2$ — avoids arbitrarily large weights on redundant features.

Ridge solution = the point where the smallest loss contour first **touches** the $\ell_2$ ball. It's always strictly inside the ball (never at an axis), so ridge shrinks weights but doesn't zero them out.

> **Next:** this geometric view motivates LASSO — replace $|w|^2$ with $|w|_1$. The $\ell_1$ ball has corners sitting on axes, so the tangency point often lands exactly on an axis → **sparse solutions** (some $w_i = 0$ exactly).


## 7. Geometry of Ridge: Why It Doesn't Zero Out Weights

Ridge regression is equivalent to a **constrained** optimization problem:

$$\hat{w}_R = \arg\min_w \sum_{i=1}^n (w^\top x_i - y_i)^2 \quad \text{s.t.} \quad |w|^2 \leq \theta$$

For every $\lambda > 0$, there exists a $\theta(\lambda)$ such that the penalized and constrained problems give the same solution. The constraint defines a **circle** (in 2D) centered at the origin.

The loss contours around $\hat{w}_\text{ML}$ are **ellipses** (from the quadratic form $(w - \hat{w}_\text{ML})^\top XX^\top (w - \hat{w}_\text{ML}) = C'$). Ridge solution = the point where expanding ellipses **first touch** the $\ell_2$ ball.

Because the circle has no corners, the tangency point is generically at a non-axis location → weights get **small but not exactly zero**.

---

## 8. LASSO — $\ell_1$ Regularization

Replace the $\ell_2$ penalty with $\ell_1$:

$$\hat{w}_L = \arg\min_w \sum_{i=1}^n (w^\top x_i - y_i)^2 + \lambda |w|_1, \qquad |w|_1 = \sum_{j=1}^d |w_j|$$

Equivalently constrained as $|w|_1 \leq \theta$. The $\ell_1$ ball is a **diamond** (in 2D) — it has corners sitting on the axes.

Expanding loss ellipses are likely to hit a **corner** of the diamond first → one or more $w_j = 0$ exactly → **sparse solutions**.

**LASSO = Least Absolute Shrinkage and Selection Operator.** Each word earns its place:

- **Least** — minimizing a loss
- **Absolute** — $\ell_1$ uses absolute values
- **Shrinkage** — $|w|$ is reduced (same as ridge)
- **Selection** — some $w_j$ go to exactly 0, selecting important features
- **Operator** — it's a regularizer

---

## Summary: Ridge vs LASSO

||Ridge|LASSO|
|---|---|---|
|Penalty|$\lambda\|w\|_2^2$|$\lambda\|w\|_1$|
|Constraint region|$\ell_2$ ball (circle/sphere)|$\ell_1$ ball (diamond/simplex)|
|Effect on weights|Shrinks toward 0|Sets some to **exactly** 0|
|Sparsity|No|Yes|
|Bayesian view|Gaussian prior on $w$|Laplace prior on $w$|
|Solution|Closed form $(XX^\top + \lambda I)^{-1}Xy$|No closed form (non-smooth at 0)|
|Use when|All features likely relevant|Many features likely irrelevant|

> **Note:** LASSO has no closed-form solution because $|w|_1$ is non-differentiable at $w_j = 0$. It requires subgradient methods or coordinate descent — covered in more advanced treatment.


## 9. Solving LASSO — Subgradients

LASSO has no closed-form solution because $|w|_1$ is non-differentiable at $w_j = 0$. The fix is **subgradient descent**.

**Subgradient definition:** A vector $g \in \mathbb{R}^d$ is a subgradient of $f$ at $x$ if for all $z$:

$$f(z) \geq f(x) + g^\top(z - x)$$

i.e., the linear approximation using $g$ globally lower-bounds $f$. At differentiable points, the unique subgradient is just the gradient. At non-smooth points (like $|w|$ at 0), multiple subgradients exist.

**Example — $f(w) = |w|$ at $w=0$:** Any slope $g \in [-1, 1]$ lower-bounds $|w|$ everywhere, so the subgradient set at 0 is the entire interval $[-1, 1]$.

**Why it's useful:** If $f$ is convex (even if non-smooth), subgradient descent — pick any subgradient, step in its negative direction — converges to the minimum. LASSO is convex (quadratic loss + convex $\ell_1$ penalty), so this applies directly.

**Other solvers for LASSO:**

- **IRLS** (Iteratively Reweighted Least Squares) — exploits the linear-regression structure as a subroutine; more specialized and often faster in practice
- Standard subgradient/proximal gradient descent works generally

---

## Full Regression Summary

|Method|Objective|Solution|Sparsity|
|---|---|---|---|
|Linear regression (MLE)|$\sum(w^\top x_i - y_i)^2$|$(XX^\top)^{-1}Xy$|No|
|Ridge (MAP, Gaussian prior)|$+\lambda\|w\|_2^2$|$(XX^\top + \lambda I)^{-1}Xy$|No (shrinks)|
|LASSO ($\ell_1$ regularizer)|$+\lambda\|w\|_1$|No closed form|**Yes**|
|Elastic Net|$+\lambda_1\|w\|_1 + \lambda_2\|w\|_2^2$|No closed form|Yes|

The chain of reasoning: squared loss → MLE with Gaussian noise → add Bayesian prior → MAP with Gaussian prior = Ridge → geometric insight → $\ell_1$ ball has corners → LASSO gives exact zeros.

> **Up next:** Classification — same supervised learning setup, but $y \in {0, 1}$ (or ${-1, +1}$) instead of $\mathbb{R}$.