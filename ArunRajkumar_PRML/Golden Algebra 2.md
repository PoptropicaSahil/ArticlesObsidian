> Tips for understanding the math — Part 2 (Clustering, MLE, Bayes, GMM, EM)

---

## 1. Mean minimises sum of squared distances (Fact 1 of Lloyd's proof)

Claim: $\arg\min_v \sum_{i=1}^l \Vert{}x_i - v\Vert{}^2 = \bar{x} = \dfrac{1}{l}\sum_{i=1}^l x_i$

Expand one term (norm is a dot product, same trick as the PCA derivation)

$\Vert{}x_i - v\Vert{}^2 = x_i^\top x_i - 2x_i^\top v + v^\top v$

Sum over $i$

$S(v) = \sum_i x_i^\top x_i - 2\left(\sum_i x_i\right)^\top v + l\,v^\top v$

Gradient wrt $v$ (shape matching ⇒ result is a vector like $v$). Rules used: $\dfrac{\partial}{\partial v}(a^\top v) = a$ and $\dfrac{\partial}{\partial v}(v^\top v) = 2v$

$⇒ -2\sum_i x_i + 2l\,v = 0$ <br>
$⇒ v = \dfrac{1}{l}\sum_i x_i$ ✓

> Curvature is $2l > 0$ (positive in every direction) ⇒ it's a minimum, not a maximum

**Bonus (no calculus):** add and subtract $\bar{x}$

$\sum_i \Vert{}x_i - v\Vert{}^2 = \sum_i \Vert{}(x_i - \bar{x}) + (\bar{x} - v)\Vert{}^2$ <br>
$= \sum_i \Vert{}x_i - \bar{x}\Vert{}^2 + 2(\bar{x} - v)^\top \underbrace{\sum_i (x_i - \bar{x})}_{=\,0} + l\,\Vert{}\bar{x} - v\Vert{}^2$ <br>
$= \sum_i \Vert{}x_i - \bar{x}\Vert{}^2 + l\,\Vert{}\bar{x} - v\Vert{}^2$

First term doesn't depend on $v$, second is $\geq 0$ and is $0$ only at $v = \bar{x}$ ✓

---

## 2. Voronoi: cluster boundaries are linear

Point $x$ stays in cluster $k$ ⇒ $\Vert{}x - \mu_k\Vert{}^2 \leq \Vert{}x - \mu_j\Vert{}^2$

Expand both sides

$\Vert{}x\Vert{}^2 - 2x^\top\mu_k + \Vert{}\mu_k\Vert{}^2 \leq \Vert{}x\Vert{}^2 - 2x^\top\mu_j + \Vert{}\mu_j\Vert{}^2$

$\Vert{}x\Vert{}^2$ cancels (this is why it becomes **linear** in $x$)

$⇒ 2x^\top\mu_j - 2x^\top\mu_k \leq \Vert{}\mu_j\Vert{}^2 - \Vert{}\mu_k\Vert{}^2$ <br>
$⇒ x^\top(\mu_j - \mu_k) \leq \dfrac{\Vert{}\mu_j\Vert{}^2 - \Vert{}\mu_k\Vert{}^2}{2}$

> Form $a^\top x \leq b$ = a **half-space**. One for each $j \neq k$ ⇒ $K-1$ half-spaces ⇒ cluster $k$ = their intersection

---

## 3. Bernoulli MLE

Data: $n_H$ heads, $n_T$ tails, $n = n_H + n_T$

> Likelihood of this data ⇒

$\mathcal{L}(p) = \prod_i p^{x_i}(1-p)^{1-x_i} = p^{n_H}(1-p)^{n_T}$ <br>
(each head contributes a factor $p$, each tail a factor $1-p$)

$\log\mathcal{L}(p) = n_H \log p + n_T \log(1-p)$

Derivative wrt $p$, set to zero

$⇒ \dfrac{n_H}{p} - \dfrac{n_T}{1-p} = 0$ <br>
$⇒ n_H(1-p) = n_T\,p$ <br>
$⇒ n_H = p\,(n_H + n_T) = p\,n$ <br>
$⇒ \hat{p}_{\text{ML}} = \dfrac{n_H}{n}$ ✓

Check with the lecture's data $(1,0,1,1)$: $n_H = 3$, $n = 4$ ⇒ $\hat{p} = 0.75$ ✓ (peak of $p^3(1-p)$)

---

## 4. Gaussian MLE


$f(x \mid \mu, \sigma^2) = \dfrac{1}{ \sqrt{2\pi \sigma^2}} \exp\left( -\dfrac{(x - \mu)^2}{2\sigma^2} \right)$


$\log f(x_i \mid \mu, \sigma^2) = -\dfrac{1}{2}\log(2\pi) - \dfrac{1}{2}\log\sigma^2 - \dfrac{(x_i - \mu)^2}{2\sigma^2}$

Sum over the data
> ***(we do MLE because products becomes sum)***

$\log\mathcal{L}(\mu, \sigma^2) = -\dfrac{n}{2}\log(2\pi) - \dfrac{n}{2}\log\sigma^2 - \dfrac{1}{2\sigma^2}\sum_i (x_i - \mu)^2$

**Unknown $\mu$ (known $\sigma^2$):** only the last term depends on $\mu$

$⇒ \max_\mu \log\mathcal{L} \equiv \min_\mu \sum_i (x_i - \mu)^2$ <br>
$⇒ \hat{\mu}_{\text{ML}} = \dfrac{1}{n}\sum_i x_i$ (Fact 1 from §1)

**Unknown $\sigma^2$:** write $s = \sigma^2$, plug in $\hat{\mu}$, derivative wrt $s$

> Can take derivative wrt $\sigma$ directly too

$⇒ -\dfrac{n}{2s} + \dfrac{1}{2s^2}\sum_i (x_i - \hat{\mu})^2 = 0$ <br>
$⇒ -n\,s + \sum_i (x_i - \hat{\mu})^2 = 0$ (multiply by $2s^2$) <br>
$⇒ \hat{\sigma}^2_{\text{ML}} = \dfrac{1}{n}\sum_i (x_i - \hat{\mu})^2$

> Divides by $n$, **not** $n-1$ (the "sample variance" with $n-1$ is a different, unbiased estimator). MLE = average squared distance from the sample mean

---

## 5. Laplacian MLE ⇒ median

Laplace density: $f(x \mid \mu, b) = \dfrac{1}{2b}\exp\left(-\dfrac{\vert{}x - \mu\vert{}}{b}\right)$

$\log\mathcal{L}(\mu) = -n\log(2b) - \dfrac{1}{b}\sum_i \vert{}x_i - \mu\vert{}$

$⇒ \max_\mu \log\mathcal{L} \equiv \min_\mu \sum_i \vert{}x_i - \mu\vert{}$ (absolute distance, not squared)

Slope of $\vert{}x_i - \mu\vert{}$ wrt $\mu$: $+1$ if $\mu > x_i$, $-1$ if $\mu < x_i$

$⇒ \dfrac{d}{d\mu}\sum_i \vert{}x_i - \mu\vert{} = \#\{x_i < \mu\} - \#\{x_i > \mu\}$

> Oh yes nice! We want same number of points above and below

Zero when equally many points lie on each side ⇒ $\mu$ = **median** ✓

> Squared distance ⇒ mean. Absolute distance ⇒ median. The assumed model decides the estimator

---

## 6. Beta prior ⇒ Beta posterior (conjugacy), MAP, posterior mean

- Bernoulli Likelihood $\propto p^{n_H}(1-p)^{n_T}$
- Beta prior $\propto p^{\alpha-1}(1-p)^{\beta-1}$ … beta is very flexible → good candidate for prior

⇒ Posterior $\propto$ likelihood × prior … **Bayes theorem**

$⇒ p^{n_H}(1-p)^{n_T} \cdot p^{\alpha-1}(1-p)^{\beta-1}$ <br>
$= p^{\alpha + n_H - 1}(1-p)^{\beta + n_T - 1}$

This is the shape of $\text{Beta}(\alpha + n_H,\ \beta + n_T)$ ✓ (the normaliser is whatever makes it integrate to 1, we never need to compute it)

**MAP** = maximise the posterior. For $\text{Beta}(a, b)$ with $a = \alpha + n_H$, $b = \beta + n_T$

$\log(\text{posterior}) = (a-1)\log p + (b-1)\log(1-p) + \text{const}$ <br>
$⇒ \dfrac{a-1}{p} - \dfrac{b-1}{1-p} = 0$ (same algebra as §3) <br>
$⇒ \hat{p}_{\text{MAP}} = \dfrac{a-1}{a+b-2} = \dfrac{\alpha + n_H - 1}{\alpha + \beta + n - 2}$

- $\alpha = \beta = 1$ (uniform prior) ⇒ $\dfrac{n_H}{n}$ = MLE ✓

**Posterior mean** of $\text{Beta}(a, b)$ is $\dfrac{a}{a+b}$ … Beta function property

$⇒ \dfrac{\alpha + n_H}{\alpha + \beta + n}$

- $\alpha = \beta = 0$ ⇒ $\dfrac{n_H}{n}$ = MLE ✓ (limit)

**Why "shrinks toward the prior":** it is a weighted average of the prior mean and the MLE

$\dfrac{\alpha + n_H}{\alpha + \beta + n} = \underbrace{\dfrac{\alpha + \beta}{\alpha + \beta + n}}_{\text{weight on prior}} \cdot \dfrac{\alpha}{\alpha + \beta} + \underbrace{\dfrac{n}{\alpha + \beta + n}}_{\text{weight on data}} \cdot \dfrac{n_H}{n}$

$n \to \infty$ ⇒ weight on data $\to 1$ ⇒ estimate $\to$ MLE

---
### ***Some explanation***

1. What is "Ghost Data" (Pseudo-counts)?

Look at how the exponents change when you multiply the prior and the likelihood:

$\text{Prior: } p^{\alpha - 1}(1-p)^{\beta - 1} \quad \times \quad \text{Likelihood: } p^{n_H}(1-p)^{n_T} \quad = \quad \text{Posterior: } p^{(\alpha + n_H) - 1}(1-p)^{(\beta + n_T) - 1}$

Notice how $\alpha$ simply adds onto $n_H$ (actual heads), and $\beta$ adds onto $n_T$ (actual tails).

Because of this, you can interpret the Beta prior parameters as pseudo-counts or "ghost data" as if you had already flipped the coin before the experiment even started and observed:

- $\alpha$ ghost heads
- $\beta$ ghost tails
- $\alpha$ + $\beta$ total ghost flips

Example: Suppose you start with a $\text{Beta}(2, 2)$ prior before flipping a coin. That acts like 4 ghost flips (2 heads, 2 tails). If you then actually flip the coin 10 times (n=10) and get 8 heads ($n_H$=8) and 2 tails ($n_T$=2), your posterior is $\text{Beta}(2+8, 2+2) = \text{Beta}(10, 4)$. Your math treats the situation as if you observed 10 heads and 4 tails in total.

2. MAP (The Peak of the Posterior)

> *Your intuition here is spot-on (ofc it is :D):* MAP (Maximum A Posteriori) is the exact same calculus trick as MLE, except instead of finding the peak of the *likelihood* curve, you are finding the **peak (the mode) of the posterior curve**.

> Peak = mode 
> $\text{Beta}(a, b)$ distribution → peak at $\frac{a-1}{a+b-2}$

 Plugging in our updated parameters $a = \alpha + n_H$ and $b = \beta + n_T$ (where total real flips $n = n_H + n_T$):

$\hat{p}_{\text{MAP}} = \frac{\alpha + n_H - 1}{\alpha + \beta + n - 2}$

- Special case ($\alpha = 1, \beta = 1$): A $\text{Beta}(1, 1)$ prior is a completely flat horizontal line (Uniform prior ie every value of $p$ is equally likely). Plugging 1 and 1 into the MAP formula → $\frac{n_H}{n}$ i .e. standard MLE

3. How is the Posterior Mean calculated?

> Posterior mean = mean
> $\text{Beta}(a, b)$ distribution → mean $\mathbb{E}[p] = \frac{a}{a + b}$

Since our posterior is $\text{Beta}(\alpha + n_H, \beta + n_T)$

$\text{Posterior Mean} = \frac{\alpha + n_H}{\alpha + \beta + n}$

> (Notice how intuitive this is with the ghost data idea: it is literally $\frac{\text{ghost heads + real heads}}{\text{total ghost flips + total real flips}}$!)


4. Why it "Shrinks Toward the Prior"

$\frac{\alpha + n_H}{\alpha + \beta + n} = \underbrace{\left(\frac{\alpha + \beta}{\alpha + \beta + n}\right)}_{\text{Weight on Prior}} \cdot \underbrace{\left(\frac{\alpha}{\alpha + \beta}\right)}_{\text{Prior Mean}} + \underbrace{\left(\frac{n}{\alpha + \beta + n}\right)}_{\text{Weight on Data}} \cdot \underbrace{\left(\frac{n_H}{n}\right)}_{\text{MLE}}$

- Small data ($n$ is small): The prior weight $\frac{\alpha + \beta}{\alpha + \beta + n}$ is large, pulling ("shrinking") your estimate away from the noisy sample average $\frac{n_H}{n}$ and toward your initial belief $\frac{\alpha}{\alpha + \beta}$.
- Huge data ($n \to \infty$): As you collect thousands of flips, $n$ completely dominates $\alpha + \beta$. The weight on the prior drops to 0, the weight on the data approaches 1, and the posterior mean becomes identical to the MLE ($\frac{n_H}{n}$).


---

## 7. Jensen's inequality (concave version)

![](Pasted%20image%2020261117061401.png) credits Gemini !

> Concave $f$ ⇒ for $\lambda_k \geq 0$, $\sum_k \lambda_k = 1$: $f\left(\sum_k \lambda_k a_k\right) \geq \sum_k \lambda_k f(a_k)$

**$K = 2$:** this is the definition of concave ⇒ $f(\lambda a + (1-\lambda)b) \geq \lambda f(a) + (1-\lambda)f(b)$ (chord lies below the curve)

**Induction:** assume true for $K-1$ points. If $\lambda_K = 1$ it's trivial, else

$\sum_{k=1}^K \lambda_k a_k = (1 - \lambda_K)\underbrace{\sum_{k=1}^{K-1}\dfrac{\lambda_k}{1 - \lambda_K}\,a_k}_{=\,\bar{a}} + \lambda_K\,a_K$

The weights $\lambda'_k = \dfrac{\lambda_k}{1-\lambda_K}$ are $\geq 0$ and sum to $1$ ⇒ valid weights

$f\left(\sum_{k=1}^K \lambda_k a_k\right) \geq (1-\lambda_K)\,f(\bar{a}) + \lambda_K f(a_K)$ ($K=2$ case) <br>
$\geq (1-\lambda_K)\sum_{k=1}^{K-1}\lambda'_k f(a_k) + \lambda_K f(a_K)$ (induction hypothesis) <br>
$= \sum_{k=1}^{K}\lambda_k f(a_k)$ ✓

**$\log$ is concave:** $\dfrac{d^2}{dx^2}\log x = -\dfrac{1}{x^2} < 0$ for $x > 0$

> Inequality flips for convex $f$

---

## 8. EM for GMM

Notation: $\mathcal{N}_{ik} = \mathcal{N}(x_i; \mu_k, \sigma_k^2)$ <br>
Log-likelihood: $\log\mathcal{L}(\theta) = \sum_i \log\sum_k \pi_k\mathcal{N}_{ik}$

### 8a. The lower bound

Multiply and divide by $\lambda_{ik} > 0$ (with $\sum_k \lambda_{ik} = 1$) inside the sum. Nothing changes

$\log\sum_k \pi_k\mathcal{N}_{ik} = \log\sum_k \lambda_{ik}\cdot\dfrac{\pi_k\mathcal{N}_{ik}}{\lambda_{ik}}$

This is $\log\left(\sum_k \lambda_{ik}\,a_k\right)$ with $a_k = \dfrac{\pi_k\mathcal{N}_{ik}}{\lambda_{ik}}$ ⇒ Jensen (§7)

$\geq \sum_k \lambda_{ik}\log\dfrac{\pi_k\mathcal{N}_{ik}}{\lambda_{ik}}$

Sum over $i$

$\log\mathcal{L}(\theta) \geq \tilde{\mathcal{L}}(\theta, \lambda) = \sum_i\sum_k \lambda_{ik}\left[\log\pi_k + \log\mathcal{N}_{ik} - \log\lambda_{ik}\right]$

### 8b. M-step (fix $\lambda$, maximise over $\theta$)

$-\log\lambda_{ik}$ doesn't involve $\theta$ ⇒ ignore it. Remaining

$\sum_i\sum_k \lambda_{ik}\left[\log\pi_k - \tfrac{1}{2}\log\sigma_k^2 - \dfrac{(x_i - \mu_k)^2}{2\sigma_k^2}\right] + \text{const}$

> Compare with §4: this is the Gaussian log-likelihood where point $i$ counts with weight $\lambda_{ik}$ in cluster $k$. So the answers are just §4 with weights

**$\mu_k$:** <br>
$\sum_i \lambda_{ik}\dfrac{(x_i - \mu_k)}{\sigma_k^2} = 0$ <br>
$⇒ \hat{\mu}_k = \dfrac{\sum_i \lambda_{ik}x_i}{\sum_i \lambda_{ik}}$ ✓

**$\sigma_k^2$:** write $s = \sigma_k^2$ <br>
$-\dfrac{\sum_i\lambda_{ik}}{2s} + \dfrac{\sum_i\lambda_{ik}(x_i - \mu_k)^2}{2s^2} = 0$ <br>
$⇒ \hat{\sigma}_k^2 = \dfrac{\sum_i\lambda_{ik}(x_i - \hat{\mu}_k)^2}{\sum_i\lambda_{ik}}$ ✓

**$\pi_k$:** only $\sum_k\left(\sum_i\lambda_{ik}\right)\log\pi_k$ involves $\pi$, with the constraint $\sum_k\pi_k = 1$ ⇒ Lagrange multipliers

$\mathcal{J} = \sum_k\left(\sum_i\lambda_{ik}\right)\log\pi_k - \nu\left(\sum_k\pi_k - 1\right)$

$\dfrac{\partial\mathcal{J}}{\partial\pi_k} = \dfrac{\sum_i\lambda_{ik}}{\pi_k} - \nu = 0 ⇒ \pi_k = \dfrac{\sum_i\lambda_{ik}}{\nu}$

Sum over $k$, use $\sum_k\pi_k = 1$ and $\sum_k\lambda_{ik} = 1$ for each $i$

$1 = \dfrac{\sum_k\sum_i\lambda_{ik}}{\nu} = \dfrac{n}{\nu} ⇒ \nu = n$

$⇒ \hat{\pi}_k = \dfrac{\sum_i\lambda_{ik}}{n}$ ✓

### 8c. E-step (fix $\theta$, maximise over $\lambda$)

Each point $i$ separately. Write $a_k = \pi_k\mathcal{N}_{ik}$ (fixed numbers now), maximise over $\lambda_k$ ($\lambda_k \geq 0$, $\sum_k\lambda_k = 1$)

$\sum_k\lambda_k\left[\log a_k - \log\lambda_k\right]$

Lagrange multiplier $\nu$ for $\sum_k\lambda_k = 1$

$\log a_k - \log\lambda_k - 1 - \nu = 0$ <br>
$⇒ \lambda_k = a_k\,e^{-(1+\nu)} \propto a_k$

Normalise so they sum to $1$

$⇒ \hat{\lambda}_{ik} = \dfrac{\pi_k\mathcal{N}_{ik}}{\sum_l \pi_l\mathcal{N}_{il}}$ ✓ = $P(z_i = k \mid x_i)$ by Bayes

**The bound becomes tight.** Plug $\hat{\lambda}$ back: $\log\dfrac{a_k}{\hat{\lambda}_{ik}} = \log\sum_l a_l$ for every $k$ ⇒ same constant for every $k$, so

$\tilde{\mathcal{L}}(\theta, \hat{\lambda}) = \sum_i\sum_k\hat{\lambda}_{ik}\log\sum_l a_l = \sum_i\log\sum_l\pi_l\mathcal{N}_{il} = \log\mathcal{L}(\theta)$

(used $\sum_k\hat{\lambda}_{ik} = 1$) ✓ ⇒ after an E-step, bound = true log-likelihood at the current $\theta$

### 8d. Log-likelihood never decreases

Iteration $t$: E-step at $\theta^{(t)}$ gives $\lambda^{(t)}$. M-step gives $\theta^{(t+1)} = \arg\max_\theta\tilde{\mathcal{L}}(\theta, \lambda^{(t)})$

$\log\mathcal{L}(\theta^{(t+1)}) \geq \tilde{\mathcal{L}}(\theta^{(t+1)}, \lambda^{(t)})$ (8a: bound holds for any $\lambda$) <br>
$\geq \tilde{\mathcal{L}}(\theta^{(t)}, \lambda^{(t)})$ (M-step maximises over $\theta$, $\theta^{(t)}$ was one candidate) <br>
$= \log\mathcal{L}(\theta^{(t)})$ (8c: tight after E-step)

$⇒ \log\mathcal{L}(\theta^{(t+1)}) \geq \log\mathcal{L}(\theta^{(t)})$ ✓

> Bounded above + non-decreasing ⇒ the values settle. Says nothing about *global* max ⇒ initialisation matters


---
## EMM INTUITION (Gemini)

### 1. Decoding the Symbols: $i$, $k$, $\theta$, and "Where is $\theta$ on the RHS?"

- **$i$ = Individual data point** ($i = 1, 2, \dots, n$). If you have heights of $n = 100$ people, $x_i$ is the $i$-th person's height.
    
- **$k$ = Kluster / Component** ($k = 1, 2, \dots, K$). If you are fitting $K = 2$ bell curves (men and women), $k$ tells you _which_ bell curve you are talking about.
    
- **What is $\theta$?** $\theta$ is not a separate variable—it is just a **suitcase** holding all the unknown parameters of all $K$ bell curves bundled into one symbol:
    
    $$\theta = \big\{\underbrace{\pi_1, \dots, \pi_K}_{\text{cluster sizes}},\ \underbrace{\mu_1, \dots, \mu_K}_{\text{cluster centres}},\ \underbrace{\sigma_1^2, \dots, \sigma_K^2}_{\text{cluster widths}}\big\}$$
    
- **Why is there no $\theta$ on the RHS of $\mathcal{L}(\theta)$?** Because the RHS _unpacked the suitcase_! Writing $\mathcal{L}(\theta)$ on the left is just shorthand for $\mathcal{L}(\pi_1, \dots, \pi_K, \mu_1, \dots, \mu_K, \sigma_1^2, \dots, \sigma_K^2)$. When you look at the RHS and see $\pi_k$, $\mu_k$, and $\sigma_k^2$, you are looking directly at the pieces inside $\theta$.
    

### 2. Why $\pi_k$ has ONE index, while $\lambda_{ik}$ is a MATRIX ($n \times K$)

Both $\pi_k$ and $\lambda_{ik}$ are probabilities, which is why they feel redundant at first. The difference is **when** you ask the question:

  

1. **$\pi_k$ (Global cluster weight — 1 index):** Before you measure a person's height, what is the probability they belong to group $k$? For example, $\pi_1 = 0.5$ (50% men) and $\pi_2 = 0.5$ (50% women). This is a property of the **whole population**, not any individual person, so it only needs $k$.
    
2. **$\lambda_{ik}$ (Personal responsibility — 2 indices):** _After_ you look at person $i$'s actual data value $x_i$ (say, $185\text{ cm}$), what is the probability that **this specific person $i$** came from **cluster $k$**? Because the answer changes for every person $i$ and every cluster $k$, it needs both indices $(i, k)$.
    

> [!NOTE] most important
> for intuition

**Visualising the $\lambda$ Matrix ($n$ rows $\times$ $K$ columns):**

Using the exact mini-example from your notes ($n = 3$ points, $K = 2$ clusters):

  

|**Data Point (Row i)**|**Cluster 1 (λi1​)**|**Cluster 2 (λi2​)**|**Row Sum (∑k​λik​)**|
|---|---|---|---|
|**$i = 1$** ($x_1 = 0$)|$1.0$|$0.0$|**$1.0$**|
|**$i = 2$** ($x_2 = 1$)|$0.9$|$0.1$|**$1.0$**|
|**$i = 3$** ($x_3 = 5$)|$0.1$|$0.9$|**$1.0$**|
|**Column Sum ($\sum_i \lambda_{ik}$)**|**$2.0$** _(effective points in Cluster 1)_|**$1.0$** _(effective points in Cluster 2)_|Total $= 3 = n$|

- **Read across a row ($\sum_{k=1}^K \lambda_{ik} = 1$):** Every person $i$ has 100% of their identity split across the $K$ clusters.
    
- **Read down a column ($\sum_{i=1}^n \lambda_{ik}$):** Adding down column $k$ tells you the **effective number of data points** that belong to cluster $k$. Keep this picture in mind—it solves the summation confusion below.
    

### 3. The Chicken-and-Egg Intuition & Telling E-step vs. M-step Apart

In a GMM, there are two unknowns:

  

- **The Chicken ($\theta$):** Where are the bell curves ($\mu_k, \sigma_k^2, \pi_k$)?
    
- **The Egg ($\lambda_{ik}$):** Which bell curve did each point $x_i$ come from?
    

If you knew the **Egg** (who belongs to which group), finding the **Chicken** is trivial: just take the average of group 1 to get $\mu_1$, and group 2 to get $\mu_2$. Conversely, if you knew the **Chicken** (the exact bell curves), finding the **Egg** is trivial: check which curve is higher above point $x_i$.

  

EM alternates between freezing one and solving for the other:

  

|**Step**|**What is Frozen?**|**What do we Solve For?**|**Why it has that name & formula**|
|---|---|---|---|
|**E-step**|**$\theta$** (Bell curves are fixed)|**$\lambda_{ik}$**(Soft cluster assignments)|**E**xpectation: We calculate $P(z_i = k \mid x_i, \theta)$. Computing the probability of a hidden cause ($z_i = k$) given an observed effect ($x_i$) is literally **Bayes' Theorem**.|
|**M-step**|**$\lambda_{ik}$**(Soft assignments are fixed)|**$\theta$**(Updated bell curves)|**M**aximization: We maximize the lower bound $\tilde{\mathcal{L}}(\theta, \lambda)$ with respect to $\theta$. Because each point has a fractional weight $\lambda_{ik}$, this becomes **weighted MLE**.|

#### Clearing up the "Why is everything over $k$ vs. $i$?" confusion:

Look closely at your notes—the two steps sum over **different** letters, corresponding to rows vs. columns of the matrix above:

  

- **In the E-step**, you look at **one person $i$** (one row) and normalize across all clusters:
    
    $$\hat{\lambda}_{ik} = \frac{\pi_k\,\mathcal{N}(x_i; \mu_k, \sigma_k^2)}{\sum_{l=1}^K \pi_l\,\mathcal{N}(x_i; \mu_l, \sigma_l^2)}$$
    
    Here, the denominator sums over **$l = 1 \dots K$** (across the row) so that person $i$'s probabilities add up to 1. _(Why the letter $l$ instead of $k$? Only because $k$ is already taken in the numerator! $l$ is just a dummy counter running from $1$ to $K$)._
    
- **In the M-step**, you look at **one cluster $k$** (one column) and average across all people:
    
    $$\hat{\mu}_k = \frac{\sum_{i=1}^n \lambda_{ik}\,x_i}{\sum_{i=1}^n \lambda_{ik}}$$
    
    Here, the sums are over **$i = 1 \dots n$** (down column $k$), because every person $i$ contributes to cluster $k$'s average in proportion to their weight $\lambda_{ik}$.
    

### 4. How Double Summations & Derivatives Work

Let's unpack the lower-bound objective function $\tilde{\mathcal{L}}(\theta, \lambda)$ using $\log(A/B) = \log A - \log B$ and $\log(AB) = \log A + \log B$:

  

$$\tilde{\mathcal{L}}(\theta, \lambda) = \sum_{i=1}^n \sum_{k=1}^K \lambda_{ik} \left[ \log \pi_k + \log \mathcal{N}(x_i; \mu_k, \sigma_k^2) - \log \lambda_{ik} \right]$$

For a 1D Gaussian, $\log \mathcal{N}(x_i; \mu_k, \sigma_k^2) = -\frac{1}{2}\log(2\pi) - \frac{1}{2}\log(\sigma_k^2) - \frac{(x_i - \mu_k)^2}{2\sigma_k^2}$.

  

#### The Golden Rule for Differentiating a Double Sum

Suppose you want to find the derivative with respect to **one specific parameter**, say $\mu_1$ (the mean of Cluster 1).

Inside the inner sum $\sum_{k=1}^K$, there are $K$ separate terms:

  

$$\text{Term}_{k=1}(\text{uses }\mu_1) + \text{Term}_{k=2}(\text{uses }\mu_2) + \dots + \text{Term}_{k=K}(\text{uses }\mu_K)$$

When you differentiate with respect to $\mu_1$, **every term where $k \neq 1$ is treated as a constant and differentiates to $0$!**

So the entire $\sum_{k=1}^K$ vanishes, leaving **only the single slice for $k=1$**, while $\sum_{i=1}^n$remains because $\mu_1$ appears in every data point's term.

  

### 5. Step-by-Step Proofs (Zero Skipped Steps)

#### Proof A: M-Step Updates (Fixing $\lambda$, Maximizing over $\theta$)

**1. Solving for $\hat{\mu}_k$:**

Take $\frac{\partial \tilde{\mathcal{L}}}{\partial \mu_k}$ for a specific cluster $k$. As just shown, $\sum_{k'=1}^K$ collapses to the single index $k$, and any term without $\mu_k$ vanishes:

  

$$\frac{\partial \tilde{\mathcal{L}}}{\partial \mu_k} = \frac{\partial}{\partial \mu_k} \sum_{i=1}^n \lambda_{ik} \left( -\frac{(x_i - \mu_k)^2}{2\sigma_k^2} \right)$$

Apply the chain rule: $\frac{\partial}{\partial \mu_k}\left[-\frac{(x_i - \mu_k)^2}{2\sigma_k^2}\right] = -\frac{2(x_i - \mu_k)(-1)}{2\sigma_k^2} = \frac{x_i - \mu_k}{\sigma_k^2}$.

  

$$\frac{\partial \tilde{\mathcal{L}}}{\partial \mu_k} = \sum_{i=1}^n \lambda_{ik} \frac{x_i - \mu_k}{\sigma_k^2} = 0$$

Multiply both sides by $\sigma_k^2$ and split the sum:

  

$$\sum_{i=1}^n \lambda_{ik} x_i - \mu_k \sum_{i=1}^n \lambda_{ik} = 0 \implies \hat{\mu}_k = \frac{\sum_{i=1}^n \lambda_{ik} x_i}{\sum_{i=1}^n \lambda_{ik}}$$

**2. Solving for $\hat{\sigma}_k^2$:**

Let $v_k = \sigma_k^2$ (treating variance as a single variable makes differentiation effortless). Keep only terms containing $v_k$ for cluster $k$:

  

$$\frac{\partial \tilde{\mathcal{L}}}{\partial v_k} = \frac{\partial}{\partial v_k} \sum_{i=1}^n \lambda_{ik} \left( -\frac{1}{2}\log v_k - \frac{(x_i - \mu_k)^2}{2v_k} \right)$$

Using $\frac{d}{dv_k}(\log v_k) = \frac{1}{v_k}$ and $\frac{d}{dv_k}\left(\frac{1}{v_k}\right) = -\frac{1}{v_k^2}$:

  

$$\sum_{i=1}^n \lambda_{ik} \left( -\frac{1}{2v_k} + \frac{(x_i - \mu_k)^2}{2v_k^2} \right) = 0$$

Multiply both sides by $2v_k^2$:

  

$$-v_k \sum_{i=1}^n \lambda_{ik} + \sum_{i=1}^n \lambda_{ik}(x_i - \mu_k)^2 = 0 \implies \hat{\sigma}_k^2 = \frac{\sum_{i=1}^n \lambda_{ik}(x_i - \hat{\mu}_k)^2}{\sum_{i=1}^n \lambda_{ik}}$$

**3. Solving for $\hat{\pi}_k$ (with the constraint $\sum_{k=1}^K \pi_k = 1$):**

Because the $\pi_k$'s cannot be chosen freely (they must sum to 1), we use a Lagrange multiplier $\eta$:

  

$$\mathcal{J}(\pi, \eta) = \sum_{i=1}^n \sum_{k=1}^K \lambda_{ik} \log \pi_k - \eta \left(\sum_{k=1}^K \pi_k - 1\right)$$

Differentiate with respect to one specific $\pi_k$ (both sums over $k$ collapse to the single $k$ term) and set to $0$:

  

$$\frac{\partial \mathcal{J}}{\partial \pi_k} = \frac{\sum_{i=1}^n \lambda_{ik}}{\pi_k} - \eta = 0 \implies \sum_{i=1}^n \lambda_{ik} = \eta \pi_k \quad \text{--- (Equation 1)}$$

To find $\eta$, sum Equation 1 over all clusters $k = 1 \dots K$:

  

$$\sum_{k=1}^K \sum_{i=1}^n \lambda_{ik} = \eta \sum_{k=1}^K \pi_k$$

Swap the sums on the left (recall each row sums to 1: $\sum_{k=1}^K \lambda_{ik} = 1$), and use $\sum_{k=1}^K \pi_k = 1$ on the right:

  

$$\sum_{i=1}^n \underbrace{\left(\sum_{k=1}^K \lambda_{ik}\right)}_{= 1} = \eta \underbrace{\left(\sum_{k=1}^K \pi_k\right)}_{= 1} \implies n = \eta$$

Plug $\eta = n$ back into Equation 1:

  

$$\hat{\pi}_k = \frac{\sum_{i=1}^n \lambda_{ik}}{n}$$

#### Proof B: E-Step Derivation (Why Lagrange Multipliers = Bayes' Theorem)

Now freeze $\theta$, and maximize $\tilde{\mathcal{L}}(\theta, \lambda)$ over $\lambda_{ik}$, subject to the row constraint $\sum_{k=1}^K \lambda_{ik} = 1$ for every point $i$.

  

To make the algebra clean, define the constant $c_{ik} = \pi_k\,\mathcal{N}(x_i; \mu_k, \sigma_k^2)$ (since $\theta$ and $x_i$ are fixed, $c_{ik}$ is just a known number). Form the Lagrangian with multipliers $\gamma_i$ (one per row $i$):

  

$$\mathcal{J}(\lambda, \gamma) = \sum_{i=1}^n \sum_{k=1}^K \lambda_{ik} (\log c_{ik} - \log \lambda_{ik}) - \sum_{i=1}^n \gamma_i \left(\sum_{k=1}^K \lambda_{ik} - 1\right)$$

Differentiate with respect to a single matrix entry $\lambda_{ik}$. Both sums collapse to that single $(i, k)$entry. Using the product rule $\frac{d}{dx}(x \log x) = \log x + 1$:

  

$$\frac{\partial \mathcal{J}}{\partial \lambda_{ik}} = \log c_{ik} - (\log \lambda_{ik} + 1) - \gamma_i = 0$$

Rearrange for $\log \lambda_{ik}$ and exponentiate both sides:

  

$$\log \lambda_{ik} = \log c_{ik} - 1 - \gamma_i \implies \lambda_{ik} = c_{ik} \cdot e^{-1 - \gamma_i}$$

Notice that $e^{-1 - \gamma_i}$ does not depend on $k$—it is just a scaling constant for row $i$. Enforce the row constraint $\sum_{l=1}^K \lambda_{il} = 1$ to find it:

  

$$1 = \sum_{l=1}^K c_{il} \cdot e^{-1 - \gamma_i} = e^{-1 - \gamma_i} \sum_{l=1}^K c_{il} \implies e^{-1 - \gamma_i} = \frac{1}{\sum_{l=1}^K c_{il}}$$

Substitute this back into $\lambda_{ik} = c_{ik} \cdot e^{-1 - \gamma_i}$ and replace $c_{ik}$ with its definition:

  

$$\hat{\lambda}_{ik} = \frac{c_{ik}}{\sum_{l=1}^K c_{il}} = \frac{\pi_k\,\mathcal{N}(x_i; \mu_k, \sigma_k^2)}{\sum_{l=1}^K \pi_l\,\mathcal{N}(x_i; \mu_l, \sigma_l^2)}$$

And look at what happens when you plug this $\hat{\lambda}_{ik}$ back into $\tilde{\mathcal{L}}(\theta, \lambda)$: inside the logarithm, $\frac{c_{ik}}{\hat{\lambda}_{ik}}$ becomes $\sum_{l=1}^K c_{il}$ (which no longer depends on $k$), so $\sum_k \hat{\lambda}_{ik} = 1$ pulls right out and $\tilde{\mathcal{L}}(\theta, \hat{\lambda})$ equals $\log \mathcal{L}(\theta)$ with **zero gap**—which is why your notes say the lower bound becomes **tight** at the current $\theta$.

  

---

## 9. Paste into: Ordinary Least Squares section (Golden_Algebra_1.md)

> [!NOTE] Projection vs weight vector
> $X^\top w^*$ is the **projection** ⇒ lives in $\mathbb{R}^n$, the same space as $y$ <br>
> $w^*$ itself is the **weight vector** ($\in \mathbb{R}^d$) that *parameterises* that projection <br>
> Saying "$w^*$ is the projection" is sloppy shorthand, technically wrong

> Column convention here ($X \in \mathbb{R}^{d × n}$, $L = \Vert{}X^\top w - y\Vert{}^2$). In the row convention used in the OLS derivation above it is $Xw^*$
