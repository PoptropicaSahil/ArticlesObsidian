> Tips for understanding the math — Part 5 (Perceptron, Logistic Regression, SVM, Duality, Soft margin)

> [!NOTE] Conventions
> Perceptron and SVM: labels $y_i \in \{+1, -1\}$, $\ \text{sign}(0) = +1$ (lecture: $w^\top x \geq 0 ⇒ +1$) <br>
> Logistic regression: labels $y_i \in \{0, 1\}$ <br>
> Margin of point $i$: $m_i = y_i\,w^\top x_i$ (positive = correct side) <br>
> $X = [x_1 \mid \cdots \mid x_n] \in \mathbb{R}^{d × n}$, $Y = \text{diag}(y_1, \ldots, y_n)$, no offset $b$ (hyperplanes through the origin)

---

## 1. Perceptron update algebra

On a mistake at $(x_i, y_i)$: $w_{t+1} = w_t + y_ix_i$

$w_{t+1}^\top x_i = w_t^\top x_i + y_i\,x_i^\top x_i = w_t^\top x_i + y_i\Vert{}x_i\Vert{}^2$

- Type 1 ($y_i = -1$, had $w_t^\top x_i \geq 0$): subtracts $\Vert{}x_i\Vert{}^2$ ⇒ dot product pushed **down**
- Type 2 ($y_i = +1$, had $w_t^\top x_i < 0$): adds $\Vert{}x_i\Vert{}^2$ ⇒ pushed **up**

In **margin** terms: $m_i^{\text{new}} = y_i\,w_{t+1}^\top x_i = m_i^{\text{old}} + \Vert{}x_i\Vert{}^2$ (always increases by exactly $\Vert{}x_i\Vert{}^2$, since $y_i^2 = 1$)

> Not necessarily enough: $m_i^{\text{old}} = -5$, $\Vert{}x_i\Vert{}^2 = 1.25$ ⇒ still $-3.75$. Also a step along $y_ix_i$ changes **every other** $w^\top x_j$ by $y_i\,x_i^\top x_j$, which can be negative for a point $j$ that was correct

**Mistake means $m_i \leq 0$:** predicted $\text{sign}(w^\top x_i) \neq y_i$. For $y_i = -1$ a mistake is $w^\top x_i \geq 0$ so $m_i = -w^\top x_i \leq 0$. For $y_i = +1$ it is $w^\top x_i < 0$ so $m_i < 0$ ✓ (used in §2)

---

## 2. Perceptron convergence (Novikoff), clean version

**Assumptions**

- **A1** $\exists\,w^*$: $y_i\,w^{*\top}x_i \geq \gamma > 0$ for all $i$
- **A2** $\Vert{}x_i\Vert{} \leq R$ for all $i$
- **A3** $\Vert{}w^*\Vert{} = 1$ (WLOG, see below)

**Indexing:** $w^0 = 0$ and $w^L$ = the vector **after $L$ mistakes**. The $(L+1)$-th mistake turns $w^L$ into $w^{L+1}$

**Upper bound** (from A2). Expand the update

$\Vert{}w^{L+1}\Vert{}^2 = \Vert{}w^L\Vert{}^2 + 2\underbrace{y_i\,w^{L\top}x_i}_{\leq\,0\ \text{(mistake, §1)}} + \underbrace{y_i^2}_{1}\Vert{}x_i\Vert{}^2 \ \leq\ \Vert{}w^L\Vert{}^2 + R^2$

Induction from $w^0 = 0$

$\boxed{\Vert{}w^L\Vert{}^2 \leq L\,R^2}$

**Lower bound** (from A1). Dot the update with $w^*$

$w^{L+1\top}w^* = w^{L\top}w^* + \underbrace{y_i\,w^{*\top}x_i}_{\geq\,\gamma} \ \geq\ w^{L\top}w^* + \gamma ⇒ w^{L\top}w^* \geq L\gamma$

Right side $L\gamma \geq 0$, so squaring keeps the direction

$(w^{L\top}w^*)^2 \geq L^2\gamma^2$

Cauchy–Schwarz and A3

$(w^{L\top}w^*)^2 \leq \Vert{}w^L\Vert{}^2\,\underbrace{\Vert{}w^*\Vert{}^2}_{1}$ <br>
$\boxed{\Vert{}w^L\Vert{}^2 \geq L^2\gamma^2}$

**Squeeze**

$L^2\gamma^2 \ \leq\ \Vert{}w^L\Vert{}^2 \ \leq\ L\,R^2 ⇒ L \leq \dfrac{R^2}{\gamma^2}$ (divide by $L\gamma^2$, $L \geq 1$) ✓

> Lecture wrote the bounds for $w^{L+1}$ as $L\,R^2$ and $L\gamma$. With $w^{L+1}$ they should read $(L+1)R^2$ and $(L+1)\gamma$. Relabelled as above, the argument and the final bound are unchanged

**Why A3 is WLOG.** If $\tilde{w}$ has $y_i\tilde{w}^\top x_i \geq \tilde\gamma$, then $w^* = \tilde{w}/\Vert{}\tilde{w}\Vert{}$ has $y_i\,w^{*\top}x_i \geq \tilde\gamma/\Vert{}\tilde{w}\Vert{} =: \gamma$. Same hyperplane, $\gamma$ = **geometric** margin

**Scale invariance of the bound:** scale all points $x \to cx$ ⇒ $R \to cR$, $\gamma \to c\gamma$ ⇒ $R^2/\gamma^2$ unchanged

**Link to the SVM:** if $y_i\,\tilde{w}^\top x_i \geq 1$ for all $i$ (margin normalised to 1) then $\gamma = 1/\Vert{}\tilde{w}\Vert{}$ and the bound reads $R^2\Vert{}\tilde{w}\Vert{}^2$. The best possible bound uses the **smallest** such $\Vert{}\tilde{w}\Vert{}$ = the SVM solution

---

## 3. The cycling example, checked

$x_1 = (0, 1),\ y_1 = +1$ <br>
$x_2 = (0, -1),\ y_2 = +1$ <br>
$x_3 = (-\tfrac{1}{2}, -\tfrac{1}{2}),\ y_3 = -1$

**Not $\gamma$-separable:** $x_2 = -x_1$ ⇒ $w^\top x_2 = -w^\top x_1$ for every $w$ ⇒ $y_1w^\top x_1$ and $y_2w^\top x_2$ are $a$ and $-a$ ⇒ $\min \leq 0$ for every $w$ ⇒ no $w$ with $\gamma > 0$

It is "separable" only in the weak sense ($\geq 0 ⇒ +1$): $w = (1, 0)$ puts $x_1, x_2$ exactly **on** the boundary

**A genuine cycle** (no point on the boundary, so the sign convention is irrelevant)

| At | $w\cdot x_1$ | $w\cdot x_2$ | $w\cdot x_3$ | Mistake | New $w$ |
|---|---|---|---|---|---|
| $(1, \frac{1}{2})$ | $\frac{1}{2}$ ✓ | $-\frac{1}{2}$ ✗ | $-\frac{3}{4}$ ✓ | $x_2$ | $(1, \frac{1}{2}) + (0, -1) = (1, -\frac{1}{2})$ |
| $(1, -\frac{1}{2})$ | $-\frac{1}{2}$ ✗ | $\frac{1}{2}$ ✓ | $-\frac{1}{4}$ ✓ | $x_1$ | $(1, -\frac{1}{2}) + (0, 1) = (1, \frac{1}{2})$ |

> Once at either vector the updates on $x_1$ and $x_2$ undo each other forever. What *causes* it is $x_2 = -x_1$ with the same label ($\gamma = 0$), not the zero-valued dot products

**Trajectories from $w_0 = 0$ (cyclic order $x_1, x_2, x_3$)** depend on the convention at $0$

- $\text{sign}(0) = +1$: $0 \to (\frac{1}{2}, \frac{1}{2}) \to (\frac{1}{2}, -\frac{1}{2}) \to (1, 0)$, **converges** (to the weak separator)
- $\text{sign}(0) = -1$: $0 \to (0, 1) \to 0 \to (0, 1) \to \cdots$, **cycles**

---

## 4. Logistic regression

### 4a. Log-likelihood simplification

$\sigma(z) = \dfrac{1}{1 + e^{-z}}$, $\quad 1 - \sigma(z) = \dfrac{e^{-z}}{1 + e^{-z}} = \sigma(-z)$

$\log\sigma(z) = -\log(1 + e^{-z})$, $\quad \log(1 - \sigma(z)) = -z - \log(1 + e^{-z})$

$y\log\sigma(z) + (1-y)\log(1 - \sigma(z)) = -y\log(1+e^{-z}) - (1-y)z - (1-y)\log(1+e^{-z})$ <br>
$= -(1-y)\,z - \log(1 + e^{-z})$ ✓ (the lecture's form)

**With $\pm 1$ labels:** let $t = (2y - 1)z$. For $y = 1$: $t = z$ and the term is $-\log(1+e^{-t})$. For $y = 0$: $t = -z$ and $-z - \log(1 + e^{-z}) = -\log(e^{z} + 1) = -\log(1 + e^{-t})$ ✓

$⇒ \ell(w) = -\sum_i\log\left(1 + e^{-m_i}\right)$, $\quad m_i = (2y_i - 1)\,w^\top x_i$


### Derivative Gemini easier


---

(Continue with usual golden algebra)
### 4b. Derivative of $\sigma$ and the gradient

$\sigma'(z) = \dfrac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\cdot\dfrac{e^{-z}}{1 + e^{-z}} = \sigma(z)(1 - \sigma(z))$ (max $\frac{1}{4}$ at $z = 0$)

Per point, with $z = w^\top x$

$\dfrac{d}{dz}\left[-(1-y)z - \log(1 + e^{-z})\right] = -(1-y) + \dfrac{e^{-z}}{1 + e^{-z}} = -(1-y) + (1 - \sigma(z)) = y - \sigma(z)$

Chain rule ($\partial z/\partial w = x$)

$\nabla_w\ell = \sum_i x_i\,(y_i - \sigma(w^\top x_i))$ ✓

### 4c. Concavity

$\nabla^2\ell = -\sum_i\sigma_i(1 - \sigma_i)\,x_ix_i^\top$ (derivative of $x_i(y_i - \sigma_i)$ wrt $w$ uses $\sigma' = \sigma(1-\sigma)$)

For any $v$: $v^\top\nabla^2\ell\,v = -\sum_i\sigma_i(1-\sigma_i)(v^\top x_i)^2 \leq 0$ ⇒ **concave** (strictly, if the $x_i$ span $\mathbb{R}^d$) ⇒ every stationary point is a global max

### 4d. Separable data: no finite MLE (extra)

If some $w$ has $m_i = (2y_i - 1)w^\top x_i > 0$ for all $i$, then

$\ell(cw) = -\sum_i\log(1 + e^{-c\,m_i})$

is strictly increasing in $c > 0$ and tends to $0$ (its supremum), but $\ell < 0$ for every finite $w$ ⇒ the sup is **not attained**. Gradient ascent keeps growing $\Vert{}w\Vert{}$ (direction converges). The $\lambda\Vert{}w\Vert{}^2$ penalty fixes this

### 4e. L2-regularised = MAP

Prior $w \sim \mathcal{N}(0, \tau^2 I)$ ⇒ $-\log p(w \mid \text{data}) = -\ell(w) + \dfrac{\Vert{}w\Vert{}^2}{2\tau^2} + \text{const}$

$⇒ \min_w\ -\ell(w) + \lambda\Vert{}w\Vert{}^2$ with $\lambda = \dfrac{1}{2\tau^2}$. Gradient of the penalty $= 2\lambda w$

### 4f. Why $w^*$ lies in the span of the data

The loss depends on $w$ only through $z_i = w^\top x_i$. Split $w = w_\parallel + w_\perp$ with $w_\perp \perp$ all $x_i$ ⇒ $z_i$ unchanged ⇒ loss unchanged

- Unregularised: the optimum can be taken with $w_\perp = 0$ (without loss of generality)
- With $\lambda\Vert{}w\Vert{}^2$: $\Vert{}w\Vert{}^2 = \Vert{}w_\parallel\Vert{}^2 + \Vert{}w_\perp\Vert{}^2$ ⇒ $w_\perp \neq 0$ only adds cost ⇒ the optimum **must** have $w_\perp = 0$
- Gradient ascent from $w_0 = 0$ adds combinations of the $x_i$ at every step ⇒ never leaves the span

---

## 5. SVM geometry

**Distance from a point to a hyperplane.** Hyperplane $\{x : w^\top x = c\}$, point $p$ with $w^\top p = c'$

$\text{dist} = \dfrac{\vert{}c' - c\vert{}}{\Vert{}w\Vert{}}$ (project $p - x_0$ onto the unit normal $w/\Vert{}w\Vert{}$)

**Width.** Planes $w^\top x = +1$ and $w^\top x = -1$: take $p$ on the first ($c' = 1$), $c = -1$

$\text{width} = \dfrac{\vert{}1 - (-1)\vert{}}{\Vert{}w\Vert{}} = \dfrac{2}{\Vert{}w\Vert{}}$ ✓

**The two groundings are equivalent.**

- Grounding 1: $\max\gamma$ s.t. $y_iw^\top x_i \geq \gamma$, $\Vert{}w\Vert{} = 1$. Given a feasible $(w, \gamma)$, $\gamma > 0$, set $w' = w/\gamma$ ⇒ $y_iw'^\top x_i \geq 1$ and $\Vert{}w'\Vert{} = 1/\gamma$
- Conversely from a feasible $w'$ (grounding 2) set $w = w'/\Vert{}w'\Vert{}$, $\gamma = 1/\Vert{}w'\Vert{}$
- So maximising $\gamma$ ⇔ minimising $\Vert{}w'\Vert{}$ ⇔ minimising $\frac{1}{2}\Vert{}w'\Vert{}^2$

**Uniqueness:** objective $\frac{1}{2}\Vert{}w\Vert{}^2$ is strictly convex, constraints define a convex set ⇒ at most one minimiser

---

## 6. Duality: min-max and weak duality

**Single constraint** $g(w) \leq 0$, $\ \mathcal{L}(w, \alpha) = f(w) + \alpha g(w)$, $\alpha \geq 0$

$\max_{\alpha \geq 0}\mathcal{L}(w, \alpha) = \begin{cases} f(w) & g(w) \leq 0\ \ (\text{best } \alpha = 0)\\ +\infty & g(w) > 0\ \ (\alpha \to \infty)\end{cases}$

$⇒ \min_w\max_{\alpha \geq 0}\mathcal{L} = \min\{f(w) : g(w) \leq 0\}$ (same for $n$ constraints, sum of $\alpha_ig_i$)

**Weak duality** (always true). For any $w'$ and any $\alpha' \geq 0$

$\max_\alpha\mathcal{L}(w', \alpha) \geq \mathcal{L}(w', \alpha') \geq \min_w\mathcal{L}(w, \alpha')$

Minimise the left over $w'$, maximise the right over $\alpha'$

$\min_w\max_\alpha\mathcal{L} \geq \max_\alpha\min_w\mathcal{L}$ ✓

**Strong duality** (equality): holds for convex $f$, convex $g_i$ and a feasible (strictly feasible, or affine $g_i$) problem. The SVM qualifies: $f = \frac{1}{2}\Vert{}w\Vert{}^2$, constraints linear, and for separable data scaling a separator up makes all constraints strict

---

## 7. Hard-margin dual derivation

$\mathcal{L}(w, \alpha) = \dfrac{1}{2}w^\top w + \sum_i\alpha_i\left(1 - y_iw^\top x_i\right) = \dfrac{1}{2}w^\top w + \mathbf{1}^\top\alpha - w^\top\underbrace{\sum_i\alpha_iy_ix_i}_{v\,=\,XY\alpha}$

**Inner minimisation over $w$** (unconstrained)

$\nabla_w\mathcal{L} = w - v = 0 ⇒ w^*(\alpha) = v = XY\alpha$

Hessian of $\mathcal{L}$ in $w$ is $I \succ 0$ ⇒ this stationary point is the minimum ✓

**Substitute**

$\mathcal{L}(w^*(\alpha), \alpha) = \dfrac{1}{2}v^\top v + \mathbf{1}^\top\alpha - v^\top v = \mathbf{1}^\top\alpha - \dfrac{1}{2}\Vert{}v\Vert{}^2$

$\Vert{}v\Vert{}^2 = \alpha^\top Y X^\top X Y\alpha = \sum_i\sum_j\alpha_i\alpha_jy_iy_j\,x_i^\top x_j$

$\boxed{\max_{\alpha \geq 0}\ \mathbf{1}^\top\alpha - \dfrac{1}{2}\alpha^\top YX^\top XY\alpha}$ ✓

> No equality constraint because the model has **no offset $b$**. With $y_i(w^\top x_i + b) \geq 1$ the $b$-derivative would add $\sum_i\alpha_iy_i = 0$

**Gram matrix:** $(X^\top X)_{ij} = x_i^\top x_j$ ⇒ the dual touches the data only through dot products ⇒ replace by $K(x_i, x_j)$

**Quadratic form is PSD:** $\alpha^\top YX^\top XY\alpha = \Vert{}XY\alpha\Vert{}^2 \geq 0$ ⇒ the dual is a concave maximisation (convex QP)

---

## 8. Complementary slackness (CS)

Let $w^*$, $\alpha^*$ be primal / dual optima with **zero duality gap** (strong duality)

$f(w^*) = \min_w\mathcal{L}(w, \alpha^*) \ \leq\ \mathcal{L}(w^*, \alpha^*) = f(w^*) + \sum_i\alpha_i^*g_i(w^*) \ \leq\ f(w^*)$

- First $\leq$: minimum is below the value at $w^*$
- Last $\leq$: $\alpha_i^* \geq 0$ and $g_i(w^*) \leq 0$ (primal feasible) ⇒ every term $\leq 0$

So everything is equal ⇒ $\sum_i\alpha_i^*g_i(w^*) = 0$ with every term $\leq 0$ ⇒ **each term is $0$**

$\boxed{\alpha_i^*\,g_i(w^*) = 0\ \ \forall i}$

**Hard-margin meaning** ($g_i = 1 - m_i$)

- $\alpha_i^* > 0 ⇒ m_i = 1$: the point sits **exactly on** the support hyperplane (support vector)
- $m_i > 1 ⇒ \alpha_i^* = 0$: the point is strictly **outside** the margin slab (beyond the support hyperplane, on its own side). Contributes nothing to $w^* = \sum\alpha_i^*y_ix_i$
- $m_i = 1$ is **inconclusive**: such a point may still have $\alpha_i^* = 0$ (degenerate case)

> Lecture's "Case A: $\alpha_i^* = 0$ ⇒ strictly inside the margin" mixes this up: $m_i > 1$ is *outside* the slab $\vert{}w^\top x\vert{} < 1$. And $\alpha_i^* = 0$ does not force $m_i > 1$, it only allows $m_i \geq 1$

---

## 9. Soft-margin SVM

### 9a. Optimal slack = hinge loss

For fixed $w$ the constraints are $\xi_i \geq 1 - m_i$ and $\xi_i \geq 0$. With $C > 0$ minimising $C\sum\xi_i$ picks the smallest allowed value

$\xi_i^* = \max(0,\ 1 - m_i)$ (**hinge loss**)

$⇒ \min_w\ \dfrac{1}{2}\Vert{}w\Vert{}^2 + C\sum_i\max(0,\ 1 - y_iw^\top x_i)$ (regularised hinge loss)

- $m_i \geq 1$: $\xi = 0$. $\ m_i = 0$: $\xi = 1$. $\ m_i < 0$: $\xi > 1$ (a misclassification)

**Without a slack penalty** $w = 0$, $\xi_i = 1$ is feasible at cost $0$ ⇒ trivial solution

### 9b. Dual and the box constraint

$\mathcal{L} = \dfrac{1}{2}\Vert{}w\Vert{}^2 + C\sum\xi_i + \sum\alpha_i(1 - y_iw^\top x_i - \xi_i) - \sum\beta_i\xi_i$

Collect the $\xi$ terms: $\sum_i\xi_i\,(C - \alpha_i - \beta_i)$

- **Linear in $\xi_i$.** If $C - \alpha_i - \beta_i \neq 0$ then $\min_{\xi_i}\mathcal{L} = -\infty$ (push $\xi_i$ to $\pm\infty$), so such $(\alpha, \beta)$ give a useless dual value
- Finite only when $\alpha_i + \beta_i = C$. With $\beta_i \geq 0$: $\ \boxed{0 \leq \alpha_i \leq C}$

With $C - \alpha_i - \beta_i = 0$ the $\xi$ terms vanish, and the $w$ part is **identical** to §7 ⇒ same dual objective, only the constraint on $\alpha$ changes

**Sanity checks:** $C = 0$ ⇒ only $\alpha = 0$ ⇒ $w = 0$. $\ C \to \infty$ ⇒ box becomes $\alpha \geq 0$ = hard-margin dual

### 9c. Complementary slackness, both views

$\text{CS1: } \alpha_i^*(1 - m_i - \xi_i^*) = 0, \qquad \text{CS2: } \beta_i^*\xi_i^* = 0 \equiv (C - \alpha_i^*)\xi_i^* = 0$

**Dual view (fix $\alpha_i^*$)**

| $\alpha_i^*$ | Reasoning | Conclusion |
|---|---|---|
| $0$ | $\beta = C > 0$ ⇒ CS2: $\xi = 0$ ⇒ feasibility $m_i \geq 1$ | $m_i \geq 1$, no contribution |
| $(0, C)$ | $\beta > 0$ ⇒ $\xi = 0$. $\alpha > 0$ ⇒ CS1: $1 - m_i = 0$ | $m_i = 1$ exactly, $\xi = 0$ |
| $C$ | $\beta = 0$ (CS2 silent). $\alpha > 0$ ⇒ CS1: $\xi = 1 - m_i \geq 0$ | $m_i \leq 1$ |

**Primal view (fix $m_i$)**, using $\xi^* = \max(0, 1 - m_i)$

- $m_i > 1$: $\xi^* = 0$, bracket $1 - m_i - 0 < 0$ ⇒ CS1 ⇒ $\alpha_i^* = 0$
- $m_i = 1$: $\xi^* = 0$, bracket $= 0$ ⇒ CS1 silent ⇒ $\alpha_i^* \in [0, C]$ (inconclusive)
- $m_i < 1$: $\xi^* > 0$ ⇒ CS2 ⇒ $\beta = 0$ ⇒ $\alpha_i^* = C - \beta = C$

> One-way implications only. $\alpha \in (0, C) ⇒ m = 1$ but a point on the margin can have any $\alpha \in [0, C]$ <br>
> Points with $\alpha = C$ and $m = 1$ exactly are possible (degenerate)

---

## 10. Loss comparison (extra, ties the three algorithms together)

With margin $m = y\,w^\top x$ ($\pm 1$ labels)

| Loss | Formula | Algorithm |
|---|---|---|
| 0-1 | $\mathbf{1}[m \leq 0]$ | what we want, NP-hard |
| Perceptron | $\max(0, -m)$ | Perceptron |
| Hinge | $\max(0, 1 - m)$ | SVM (§9a) |
| Logistic | $\log(1 + e^{-m})$ | Logistic regression (§4a) |

**Perceptron = SGD on $\max(0, -y\,w^\top x)$.** A subgradient is $-y\,x$ when $m < 0$ (mistake) and $0$ when $m > 0$. Step size $1$ on a mistake gives $w \leftarrow w + y\,x$ ✓ (zero when correct)

**Logistic gradient in margin form:** $\dfrac{\partial}{\partial w}\log(1 + e^{-m}) = -\dfrac{e^{-m}}{1 + e^{-m}}\,y\,x = -\sigma(-m)\,y\,x$ ⇒ a soft version of the perceptron's "$-yx$ on a mistake", with weight $\sigma(-m) \in (0, 1)$ instead of $\{0, 1\}$
