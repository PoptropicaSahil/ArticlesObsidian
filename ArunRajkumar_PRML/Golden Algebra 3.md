> Tips for understanding the math — Part 3 (Regression, Kernel regression, Ridge, LASSO)

> [!NOTE] Convention used throughout
> Column convention: $X \in \mathbb{R}^{d × n}$ (columns = data points), $y \in \mathbb{R}^n$, $w \in \mathbb{R}^d$ <br>
> Row convention (Golden Algebra 1) uses $X_{\text{row}} = X^\top$ ⇒ $X_{\text{row}}^\top X_{\text{row}}$ there $= XX^\top$ here <br>
> Eigenvalues of $A = XX^\top$ are $\lambda_i$ (with index). Ridge strength is $\lambda$ (no index)

> Row convention → $\Vert{}X w - y\Vert{}^2$
---

## 1. Loss, gradient, normal equations (column convention)

$L = \Vert{}X^\top w - y\Vert{}^2 = (X^\top w - y)^\top(X^\top w - y)$ <br>
$= w^\top XX^\top w - w^\top Xy - y^\top X^\top w + y^\top y$ <br>
$= w^\top XX^\top w - 2(Xy)^\top w + y^\top y$ (scalar ⇒ $w^\top Xy = y^\top X^\top w$)

Gradient wrt $w$. Rules: $\dfrac{\partial}{\partial w}(w^\top A w) = 2Aw$ ($A = XX^\top$ symmetric), $\dfrac{\partial}{\partial w}(a^\top w) = a$ ($a = Xy$)

$⇒ \nabla_w L = 2XX^\top w - 2Xy = 2X(X^\top w - y)$

> Shape check: $X$ is $d × n$, $y$ is $n × 1$ ⇒ $Xy$ is $d × 1$, same shape as $w$ ✓

Set to zero ⇒ **normal equations** $XX^\top w = Xy$

---

## 2. Geometry: $X^\top w^*$ is the projection of $y$

Better diagram
![](Pasted%20image%2020261125055833.jpg)

> $w^*$ is just a specific set of weights that produce this projections from the column span of $X^\top$ (all features) <br>
> Shape seems **unintuitive**! Feature span should have been $\in \mathbb{R}^d$ but since $X \in \mathbb{R}^{d×n}$ then $X^\top \in \mathbb{R}^{n×d}$ <br>
> **NOT** the column span of $X$ (all data points)


When you take its transpose, $X^T \in \mathbb{R}^{n \times d}$ flips orientation: 
- The $d$ columns of $X^T$ are your $d$ feature vectors, each living in $\mathbb{R}^n$ (one entry per data point)
- The plane $\text{col}(X^T) \subseteq \mathbb{R}^n$ is the span of those $d$ feature vectors

Residual $r = y - X^\top w^*$

Normal equations $XX^\top w^* = Xy$ rearranged

$⇒ X(y - X^\top w^*) = 0 ⇒ Xr = 0$

> yo this is by design too isn’t it. This is just the reverse way to look at it <br>
> We know $r = y - X^\top w^*$ and then $Xr$ evaluates to 0 BECAUSE of how Linear regression solution says $XX^\top w = Xy$


Rows of $X$ are the feature vectors $F_k^\top$ ⇒ $F_k^\top r = 0$ for every $k$ ⇒ **$r$ is perpendicular to every feature vector**, hence to their whole span

Then

$r^\top(X^\top w^*) = (Xr)^\top w^* = 0$ ✓ (the lecture's check)

$y = \underbrace{X^\top w^*}_{\in\ \text{span}\{F_k\}} + \underbrace{r}_{\perp\ \text{span}}$ ⇒ $X^\top w^*$ is the **orthogonal projection** of $y$ onto the span


> **ALL THIS IS JUST ONE DIAGRAM**- similar as PCA. PCA was on the feature subspace, linear regression is on the data points subspace

> $w^*$ = weights ($\in \mathbb{R}^d$), $X^\top w^*$ = the projection ($\in \mathbb{R}^n$)

**With the pseudoinverse** (singular $XX^\top$): $XX^\top(XX^\top)^+Xy = Xy$ because $Xy$ lies in the column space of $X$, which equals the column space of $XX^\top$ ⇒ normal equations still hold ✓

---

## 3. Lemma: $w^*$ can be taken inside the span of the data

Split any $w = w_\parallel + w_\perp$ <br>
$w_\parallel \in \text{span}\{x_1, \ldots, x_n\}$ (so $w_\parallel = X\alpha$ for some $\alpha \in \mathbb{R}^n$) <br>
$w_\perp \perp$ every $x_i$

$w^\top x_i = w_\parallel^\top x_i + \underbrace{w_\perp^\top x_i}_{=\,0} = w_\parallel^\top x_i$

⇒ identical predictions on all training points ⇒ identical loss ⇒ replace $w$ by $w_\parallel = X\alpha$ for free

> The pseudoinverse (min-norm) solution is the one with $w_\perp = 0$ exactly. Any $w_\perp \neq 0$ only adds norm

---

## 4. Kernel regression: $\alpha^* = K^{-1}y$

$w^* = X\alpha$ into the normal equations $XX^\top w = Xy$

> Best vector $w^*$ is still just a linear combination of columns of $X$ (datapoints)

$XX^\top X\alpha = Xy$

Pre-multiply by $X^\top$

$(X^\top X)(X^\top X)\alpha = (X^\top X)y$ <br>
$⇒ K^2\alpha = Ky$ <br>
$⇒ K\alpha = y$ (multiply by $K^{-1}$, needs $K$ invertible) <br>
$⇒ \alpha = K^{-1}y$ (multiply by $K^{-1}$ again)

If $K$ is singular (e.g. linear kernel with $n > d$ ⇒ $\text{rank}\,K \leq d < n$) use $\alpha = K^+y$ ⇒ $X K^+ y = (XX^\top)^+Xy = w^*$ ✓

**Training predictions** (all $n$ at once) $= K\alpha$ (kernel version of $X^\top w$, entry $i$ is $\sum_j\alpha_j\kappa(x_j, x_i)$)

$K\alpha^* = KK^{-1}y = y$ ⇒ **zero training error** when $K$ is invertible (the model interpolates the labels)

> Not an issue for noise-free data. With noisy labels it fits the noise ⇒ regularise

**Kernel ridge** (extra, ties to the ridge sections). Ridge normal equations $(XX^\top + \lambda I)w = Xy$ with $w = X\alpha$

$XX^\top X\alpha + \lambda X\alpha = Xy$ <br>
$⇒ X(K\alpha + \lambda\alpha - y) = 0$ <br>
Sufficient: $(K + \lambda I)\alpha = y ⇒ \alpha = (K + \lambda I)^{-1}y$ (always invertible for $\lambda > 0$, $K$ is PSD)

**Prediction** (feature map $\phi$, $w^* = \sum_i\alpha_i\phi(x_i)$)

$\hat{y} = w^{*\top}\phi(x_{\text{test}}) = \sum_i\alpha_i\,\phi(x_i)^\top\phi(x_{\text{test}}) = \sum_i\alpha_i\,\kappa(x_i, x_{\text{test}})$

---

## 5. MLE = least squares

Model: $y_i = w^\top x_i + \varepsilon_i$, $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ ⇒ $y_i \mid x_i \sim \mathcal{N}(w^\top x_i, \sigma^2)$ ($x_i$ fixed, only $y_i$ random)

> Comes from linear regression assumptions that errors are normally distributed

$\log f(y_i \mid x_i, w) = -\dfrac{(w^\top x_i - y_i)^2}{2\sigma^2} - \log\left(\sqrt{2\pi}\,\sigma\right)$

$\log\mathcal{L}(w) = -\dfrac{1}{2\sigma^2}\sum_i (w^\top x_i - y_i)^2 - n\log\left(\sqrt{2\pi}\,\sigma\right)$

Second term has no $w$. First term = $-\dfrac{1}{2\sigma^2} ×$ (sum of squares), and $\dfrac{1}{2\sigma^2} > 0$

$⇒ \max_w\log\mathcal{L} \equiv \min_w\sum_i (w^\top x_i - y_i)^2$ ✓

**Laplacian noise:** $f(\varepsilon) = \dfrac{1}{2b}e^{-\vert{}\varepsilon\vert{}/b}$

$⇒ \log\mathcal{L}(w) = -n\log(2b) - \dfrac{1}{b}\sum_i\vert{}y_i - w^\top x_i\vert{}$ <br>
$⇒ \max \equiv \min_w\sum_i\vert{}w^\top x_i - y_i\vert{}$ (absolute error)

> Same story as mean vs median in the estimation notes

---

## 6. MSE of $\hat{w}_{\text{ML}}$

$\hat{w}_{\text{ML}} = (XX^\top)^{-1}Xy$ and $y = X^\top w + \varepsilon$

$⇒ \hat{w}_{\text{ML}} = (XX^\top)^{-1}XX^\top w + (XX^\top)^{-1}X\varepsilon = w + B\varepsilon$, with $B = (XX^\top)^{-1}X$

⇒ $\mathbb{E}[\hat{w}_{\text{ML}}] = w$ (**unbiased**, as $\mathbb{E}\varepsilon = 0$)

$\text{MSE} = \mathbb{E}\Vert{}B\varepsilon\Vert{}^2 = \mathbb{E}[\varepsilon^\top B^\top B\varepsilon]$

**Trace trick:** a scalar equals its trace, and $\mathbb{E}[\varepsilon\varepsilon^\top] = \sigma^2 I$

$\mathbb{E}[\varepsilon^\top M\varepsilon] = \mathbb{E}[\text{tr}(M\varepsilon\varepsilon^\top)] = \text{tr}(M\,\sigma^2 I) = \sigma^2\,\text{tr}(M)$

$⇒ \text{MSE} = \sigma^2\,\text{tr}(B^\top B) = \sigma^2\,\text{tr}(BB^\top)$ (trace is cyclic)

$BB^\top = (XX^\top)^{-1}XX^\top(XX^\top)^{-1} = (XX^\top)^{-1}$

$⇒ \text{MSE}(\hat{w}_{\text{ML}}) = \sigma^2\,\text{tr}\left((XX^\top)^{-1}\right)$ ✓

**In eigenvalues:** $XX^\top = V\Lambda V^\top$ ⇒ $(XX^\top)^{-1} = V\Lambda^{-1}V^\top$, trace $= \sum_i 1/\lambda_i$

$⇒ \text{MSE} = \sigma^2\sum_{i=1}^d\dfrac{1}{\lambda_i}$

---

## 7. MSE of ridge: bias² + variance, and why some $\lambda > 0$ always helps

$\hat{w}_R = (A + \lambda I)^{-1}Xy$, $A = XX^\top$, $y = X^\top w + \varepsilon$

$\hat{w}_R = (A + \lambda I)^{-1}Aw + (A + \lambda I)^{-1}X\varepsilon$

Use $(A + \lambda I)^{-1}A = I - \lambda(A + \lambda I)^{-1}$

$⇒ \hat{w}_R - w = \underbrace{-\lambda(A + \lambda I)^{-1}w}_{\text{bias (not random)}} + \underbrace{(A + \lambda I)^{-1}X\varepsilon}_{\text{noise}}$

Cross term vanishes ($\mathbb{E}\varepsilon = 0$) ⇒ MSE = $\Vert{}\text{bias}\Vert{}^2$ + noise part

**Bias²:** $\lambda^2\Vert{}(A + \lambda I)^{-1}w\Vert{}^2 = \lambda^2\sum_i\dfrac{(v_i^\top w)^2}{(\lambda_i + \lambda)^2}$ ($v_i$ = eigenvector of $\lambda_i$)

**Variance:** trace trick from §6 with $B = (A + \lambda I)^{-1}X$

$\sigma^2\,\text{tr}\left((A + \lambda I)^{-1}A(A + \lambda I)^{-1}\right) = \sigma^2\sum_i\dfrac{\lambda_i}{(\lambda_i + \lambda)^2}$

$\text{MSE}(\hat{w}_R) = \lambda^2\sum_i\dfrac{(v_i^\top w)^2}{(\lambda_i + \lambda)^2} + \sigma^2\sum_i\dfrac{\lambda_i}{(\lambda_i + \lambda)^2}$

- $\lambda = 0$ ⇒ bias $0$, variance $\sigma^2\sum 1/\lambda_i$ = ML ✓
- Variance term $\dfrac{\lambda_i}{(\lambda_i + \lambda)^2} < \dfrac{1}{\lambda_i}$ for $\lambda > 0$ ⇒ variance always drops

**Existence of a better $\lambda$.** Slope at $\lambda = 0$

- Bias² term: $\dfrac{d}{d\lambda}\left[\lambda^2 c_i/(\lambda_i + \lambda)^2\right] = 0$ at $\lambda = 0$ (it starts like $\lambda^2$)
- Variance term: $\dfrac{d}{d\lambda}\dfrac{\lambda_i}{(\lambda_i + \lambda)^2} = \dfrac{-2\lambda_i}{(\lambda_i + \lambda)^3} \to -\dfrac{2}{\lambda_i^2}$

$⇒ \dfrac{d\,\text{MSE}}{d\lambda}\Big\vert_{\lambda=0} = -2\sigma^2\sum_i\dfrac{1}{\lambda_i^2} < 0$

MSE is **strictly decreasing** at $\lambda = 0$ ⇒ small $\lambda > 0$ beats ML ✓. Bias grows only like $\lambda^2$, variance falls linearly in $\lambda$

> Shape: MSE vs $\lambda$ is U-shaped (starts at ML value, dips, rises again as bias dominates). Best $\lambda$ depends on the unknown $w$ ⇒ can't be computed ⇒ cross-validation

---

## 8. MAP = ridge, and Laplace prior = LASSO

Likelihood (from §5) × prior $w \sim \mathcal{N}(0, \gamma^2 I)$ ⇒ density $\propto e^{-\Vert{}w\Vert{}^2/2\gamma^2}$

$-\log p(w \mid \text{data}) = \dfrac{1}{2\sigma^2}\sum_i(y_i - w^\top x_i)^2 + \dfrac{1}{2\gamma^2}\Vert{}w\Vert{}^2 + \text{const}$

Multiply by $2\sigma^2$ (positive, doesn't change the minimiser)

$⇒ \hat{w}_{\text{MAP}} = \arg\min_w\ \sum_i(y_i - w^\top x_i)^2 + \dfrac{\sigma^2}{\gamma^2}\Vert{}w\Vert{}^2$

$⇒ \lambda = \dfrac{\sigma^2}{\gamma^2}$ ($\sigma^2 = 1$ gives the lecture's $\lambda = 1/\gamma^2$)

Gradient (rules from §1, $\partial_w\Vert{}w\Vert{}^2 = 2w$)

$2XX^\top w - 2Xy + 2\lambda w = 0$ <br>
$⇒ (XX^\top + \lambda I)w = Xy$ <br>
$⇒ \hat{w}_{\text{MAP}} = (XX^\top + \lambda I)^{-1}Xy$ ✓

**Laplace prior** $p(w_j) = \dfrac{1}{2b}e^{-\vert{}w_j\vert{}/b}$ (independent components), $\sigma^2 = 1$

$-\log p(w \mid \text{data}) = \dfrac{1}{2}\sum_i(y_i - w^\top x_i)^2 + \dfrac{1}{b}\Vert{}w\Vert{}_1 + \text{const}$ <br>
$⇒ \text{(×2)}\ \ \sum_i(y_i - w^\top x_i)^2 + \dfrac{2}{b}\Vert{}w\Vert{}_1$

⇒ LASSO with $\lambda = 2/b$ ✓ (Gaussian prior ⇒ $\ell_2$ penalty, Laplace prior ⇒ $\ell_1$ penalty)

---

## 9. Loss contours are ellipses centred at $\hat{w}_{\text{ML}}$

Write $w = \hat{w} + (w - \hat{w})$ with $\hat{w} = \hat{w}_{\text{ML}}$

$\Vert{}X^\top w - y\Vert{}^2 = \Vert{}X^\top(w - \hat{w}) + (X^\top\hat{w} - y)\Vert{}^2$ <br>
$= \Vert{}X^\top(w - \hat{w})\Vert{}^2 + 2(w - \hat{w})^\top\underbrace{X(X^\top\hat{w} - y)}_{=\,0\ \text{(normal eq.)}} + \Vert{}X^\top\hat{w} - y\Vert{}^2$

$⇒ L(w) = (w - \hat{w})^\top XX^\top(w - \hat{w}) + L(\hat{w})$

$L(w) = \text{const}$ ⇔ $(w - \hat{w})^\top XX^\top(w - \hat{w}) = C'$ ⇒ ellipse (since $XX^\top$ is PSD), axes along eigenvectors of $XX^\top$

---

## 10. Penalised ⇒ constrained (same solution)

Let $\hat{w}_\lambda$ minimise $L(w) + \lambda R(w)$ ($R = \Vert{}\cdot\Vert{}^2$ or $\Vert{}\cdot\Vert{}_1$), and set $\theta = R(\hat{w}_\lambda)$

Any $w$ with $R(w) \leq \theta$

$L(w) + \lambda R(w) \geq L(\hat{w}_\lambda) + \lambda R(\hat{w}_\lambda)$ ($\hat{w}_\lambda$ is the minimiser)

$⇒ L(w) \geq L(\hat{w}_\lambda) + \lambda\underbrace{\left(R(\hat{w}_\lambda) - R(w)\right)}_{\geq\,0} \geq L(\hat{w}_\lambda)$

⇒ $\hat{w}_\lambda$ also minimises $L$ over $\{R(w) \leq \theta\}$ ✓

> If $\hat{w}_{\text{ML}}$ is already inside the ball the constraint is inactive (that's $\lambda = 0$). For $\lambda > 0$ the solution sits **on the boundary** of the ball

---

## 11. Subgradients

$g$ is a subgradient of $f$ at $x$ if $f(z) \geq f(x) + g^\top(z - x)$ for **all** $z$ (a line through $(x, f(x))$ that stays below $f$ everywhere)

**$f(w) = \vert{}w\vert{}$ at $0$:** need $\vert{}z\vert{} \geq g\,z$ for all $z$

- $\vert{}g\vert{} \leq 1$ ⇒ $\vert{}z\vert{} \geq \vert{}g\vert{}\vert{}z\vert{} \geq g\,z$ ✓
- $\vert{}g\vert{} > 1$ ⇒ fails for $z$ of the same sign as $g$ (e.g. $g = 1.2$, $z > 0$: $z < 1.2z$ ✗)

⇒ subgradient set at $0$ is exactly $[-1, 1]$. At $w \neq 0$ it is the single slope $\text{sign}(w)$

**Subgradient of the LASSO objective** ($\text{smooth} + \text{convex}$ ⇒ gradient of the smooth part + subgradient of the penalty)

$g = 2XX^\top w - 2Xy + \lambda s$, $\quad s_j = \begin{cases}\text{sign}(w_j) & w_j \neq 0\\ \text{any value in } [-1, 1] & w_j = 0\end{cases}$

Update $w \leftarrow w - \eta_t\,g$ (any valid choice of $s$)
