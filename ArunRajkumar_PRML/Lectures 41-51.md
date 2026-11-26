
# Binary Classification & K-Nearest Neighbors

---

## 1. Binary Classification — Problem Setup

**Data:** $\{(x_1, y_1), \ldots, (x_n, y_n)\}$ where $x_i \in \mathbb{R}^d$, $y_i \in \{0,1\}$ or $\{-1,+1\}$

**Goal:** Learn $h: \mathbb{R}^d \to \{0, 1\}$ from training data such that it generalises to unseen points.

Label encoding ($0/1$ vs $\pm 1$) is arbitrary — chosen for mathematical convenience per algorithm.

---

## 2. The 0-1 Loss

The natural loss for classification:

$$\mathcal{L}(h) = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}[h(x_i) \neq y_i]$$

where $\mathbf{1}[\cdot]$ is the indicator function (1 if the condition is true, 0 otherwise).

This measures the **fraction of misclassified training points** — directly what we care about.

**Problem:** Minimising the 0-1 loss over all linear classifiers is **NP-hard** in general. The loss is discrete → non-differentiable → no gradient trick like in regression.

---

## 3. Linear Classifiers

Restrict $\mathcal{H}$ to linear functions:

$$\mathcal{H}_{\text{linear}} = \left\{ h_w \mid h_w(x) = \text{sign}(w^\top x),\ w \in \mathbb{R}^d \right\}$$

where $\text{sign}(z) = +1$ if $z > 0$, else $-1$ (or $0$).

The decision boundary is the **hyperplane** $\{x : w^\top x = 0\}$.

```
      ↑ x₂
      |       + + +
  ----+------------ → x₁    ← hyperplane w᷊x = 0
  − − |
      |
```

- $w^\top x > 0$ → predict $+1$
- $w^\top x < 0$ → predict $-1$
- On the hyperplane: tie-break arbitrarily (irrelevant in practice)

---

## 4. Why Not Just Use Linear Regression for Classification?

Idea: run linear regression on labels (treat $y_i \in \{-1,+1\}$ as real numbers), get $\hat{w}$, then threshold:

$$h_w(x) = \text{sign}(\hat{w}^\top x)$$

**Why this fails:**

Regression minimises $\sum_i (w^\top x_i - y_i)^2$, which penalises **how far** $w^\top x_i$ is from the label — not just **which side** of the separator the point is on.

```
Before adding far-away points:        After adding far-away points:

   − − | + + + + +                      − − | + + + + + + + +
       |                                      \
     w = good separator               w tilts  \  ← regression pulls w
                                               bad separator, makes errors
```

Adding a cluster of correctly-classified points far from the boundary causes regression to tilt $w$ to reduce their large residuals, potentially misclassifying previously correct points.

**Conclusion:** Regression is sensitive to the *location* of points, not just their side w.r.t. the separator. It optimises the wrong objective for classification.

---

## 5. K-Nearest Neighbors (KNN)

### 1-NN (motivation)

Given $x_{\text{test}}$:
1. Find $x^* = \arg\min_{x_i \in \text{train}} \|x_i - x_{\text{test}}\|$
2. Predict $\hat{y}_{\text{test}} = y^*$

**Issue:** if $x^*$ is an outlier or mislabelled, the prediction is wrong.

### K-NN Algorithm

Given $x_{\text{test}}$:
1. Find the $k$ closest training points $x_1^*, \ldots, x_k^*$
2. Predict via majority vote:

$$\hat{y}_{\text{test}} = \text{majority}\{y_1^*, y_2^*, \ldots, y_k^*\}$$

Larger $k$ → smoother decision boundary → less sensitive to individual outliers.

---

## 6. Effect of $k$ on the Decision Boundary

### $k = 1$ — Voronoi partition
- Each training point owns a region of space
- Outliers / mislabelled points create "islands" with wrong label

```
  ● ● ○ ○
  ● ● ○ ○
  ● ○ ○ ○  ← stray ● creates a small ●-island inside ○ territory
  ○ ○ ○ ○
```

### $k = n$ — majority class everywhere
- Every test point polls all $n$ training points → same answer for all $x_{\text{test}}$
- The whole space is predicted as the majority class → no discrimination

### $k = k^*$ (optimal)
- Outlier islands disappear; true class boundaries emerge
- Cross-validate to find $k^*$

```
k = 1          k = k*          k = n
┌──────┐       ┌──────┐       ┌──────┐
│●●○○○○│       │●●│○○○│       │○○○○○○│
│●●○●○○│  →   │●●│○○○│  →   │○○○○○○│
│●●○○○○│       │●●│○○○│       │○○○○○○│
└──────┘       └──────┘       └──────┘
 jagged         clean          flat
```

---

## 7. Choosing $k$ — Hyperparameter Tuning

$k$ is a **hyperparameter**: smaller $k$ → more complex boundary; larger $k$ → smoother.

**Solution:** Cross-validate over a grid of $k$ values; pick $k^*$ = best validation accuracy.

---

## 8. Issues with KNN

### (a) Distance metric
Euclidean distance may not suit all feature types. Domain knowledge required to design an appropriate metric. Generally solvable.

### (b) Prediction cost — the fundamental flaw

To predict $x_{\text{test}}$, compute distance to all $n$ training points and sort:

$$\text{cost per query} = O(n \log n)$$

Scales badly with $n$ (e.g., $n = 10^9$).

**Root cause:** KNN **learns no model**. The entire training set must be retained and consulted at prediction time — there is no compression of information.

> True learning = extract a compact model from data, discard the raw data. KNN never does this.

All subsequent algorithms learn an explicit model (e.g., a weight vector $w$) that summarises the data and makes prediction $O(d)$.


---

# Decision Trees

---

## 1. Motivation

KNN learns no model — it needs the entire dataset at prediction time. Decision trees fix this: **the tree is the model**. Once learned, the dataset can be discarded. Prediction is just a fast tree traversal.

---

## 2. Structure

A decision tree is a **binary tree** with:

- **Internal nodes** (red) — each holds a yes/no question
- **Leaf nodes** (green) — each holds a prediction: $+1$ or $0$

```
              [Q1: f_k ≤ θ?]
             /              \
           YES               NO
           /                  \
    [Q2: f_l ≤ θ?]       [Q3: f_r ≤ θ?]
      /       \              /        \
    YES        NO          YES         NO
     |          |           |           |
    +1          0          +1           0
  (leaf)     (leaf)      (leaf)       (leaf)
```

**Prediction:** given $x_{\text{test}}$, traverse from root to a leaf by answering each question. The leaf's label is $\hat{y}_{\text{test}}$.

- Prediction cost = $O(\text{depth})$ — far faster than KNN's $O(n \log n)$

---

## 3. What Are the Questions?

Each question is a **feature-threshold pair**:

$$f_k \leq \theta \quad \text{(e.g., "is height} \leq 180\text{cm?")}$$

To enumerate candidate questions: for each feature $k$, discretise its $[\min, \max]$ range into a grid of $\theta$ values. All combinations form the candidate question pool.

---

## 4. What Makes a Good Question?

**Ideal question:** splits dataset $D$ into $D_{\text{yes}}$ and $D_{\text{no}}$ where each subset has **pure** labels (all $+1$ or all $0$).

In practice, perfect purity rarely exists — so we need a measure of **impurity**.

### Impurity of a label set

Let $p$ = fraction of $1$s in the label set.

| $p$ | Impurity |
|-----|----------|
| 0   | None — all $0$s, certain prediction |
| 1   | None — all $1$s, certain prediction |
| 0.5 | Maximum — total uncertainty |

Requirements for a good impurity measure $I(p)$:
- $I(0) = I(1) = 0$
- $I(0.5)$ is maximal
- Symmetric: $I(p) = I(1-p)$

### Entropy (most common choice)

$$H(p) = -p \log p - (1-p) \log(1-p), \quad \text{with convention } 0 \log 0 = 0$$

```
H(p)
 1 ┤         ╭───╮
   ┤       ╭─╯   ╰─╮
   ┤     ╭─╯       ╰─╮
 0 ┼─────╯             ╰─────
   0    0.25   0.5   0.75    1
                 p
```

Peaks at $p = 0.5$, zero at the endpoints, symmetric about $\frac{1}{2}$.

*(Alternate: **Gini Index** — similar shape and properties, also commonly used.)*

---

## 5. Information Gain

Given a question $q = (f_k \leq \theta)$ that splits $D$ into $D_{\text{yes}}$ and $D_{\text{no}}$:

Let $\gamma = \frac{|D_{\text{yes}}|}{|D|}$ (fraction of points going to $D_{\text{yes}}$).

$$\text{IG}(q) = H(D) - \left[\, \gamma \cdot H(D_{\text{yes}}) + (1 - \gamma) \cdot H(D_{\text{no}}) \,\right]$$

- $H(D)$ = impurity before the split
- Bracketed term = **weighted average** impurity after the split (weighted by how many points go each way)
- $\text{IG}(q)$ = how much impurity is **removed** by asking question $q$

**Why weight by $\gamma$?** Entropy is oblivious to set size — 9,900 out of 10,000 being $1$s vs 99 out of 100 have the same $p$, but the larger set gives more confident predictions. $\gamma$ accounts for this.

**Best case:** both $D_{\text{yes}}$ and $D_{\text{no}}$ are pure $\Rightarrow$ $H(D_{\text{yes}}) = H(D_{\text{no}}) = 0$ $\Rightarrow$ $\text{IG}(q) = H(D)$ (maximum possible gain).

---

## 6. The Algorithm (Greedy Tree Building)

```
BuildTree(D):
  1. Enumerate all candidate questions (f_k ≤ θ) over discretised feature ranges
  2. Pick question q* = argmax IG(q)
  3. Split D → D_yes, D_no
  4. Recursively BuildTree(D_yes) and BuildTree(D_no)
     (pruning questions already made irrelevant by prior splits)
  5. Stop when a node is sufficiently pure OR max depth is reached
```

At each recursive call, questions already ruled out by the path (e.g., $f_k \leq 3$ is redundant if we already branched on $f_k \leq 5$) can be pruned from the candidate pool.

---

## 7. Stopping Criteria & Hyperparameters

**Stop growing a branch when:**
- Node is sufficiently pure: $p > 0.9$ → predict $+1$; $p < 0.1$ → predict $0$ (thresholds are heuristic)
- Maximum depth is reached

**Key hyperparameter: tree depth $d$**

Analogous to $k$ in KNN:

| Depth | Effect |
|-------|--------|
| Too deep | Overfits — boxes in outliers, fits noise |
| Too shallow | Underfits — misses real structure |
| $d^*$ (optimal) | Captures true class boundaries |

**Choose $d^*$ via cross-validation** — try multiple depths, pick the one with best validation accuracy.

---

## 8. Decision Boundaries

Each question $f_k \leq \theta$ draws a line **parallel to an axis** in feature space. The tree partitions the space into **axis-aligned rectangles**.

```
f2 (weight)
 ↑
 |   GREEN  |         RED          |
 |          |                      |
7┼──────────┤                      |
 |          |       GREEN          |
 |          |                      |
 └──────────┴──────────────────────→ f1 (height)
            5
```

- First split: $f_1 \leq 5$ (vertical line)
- Second split: $f_2 \leq 7$ (horizontal line, left side only)

No matter how interleaved the classes are, sufficiently small rectangles can isolate any point — but growing the tree to achieve this guarantees **overfitting**.

---

## 9. Why Decision Trees Are Popular

- **Model is learned** — unlike KNN, the dataset can be discarded post-training
- **Fast prediction** — $O(\text{depth})$ per query
- **Interpretable** — the path from root to leaf is a human-readable explanation

  > *"Patient predicted positive because temperature $> 38°C$ AND blood pressure $< 80$mmHg"*

  Useful in high-stakes domains (medicine, law) where explanations are required. Shallow trees (depth $\leq 10$) are especially interpretable.

---

## 10. Limitation & What's Next

Decision trees make **no probabilistic assumptions** about how the data is generated — they work on any data, but can't exploit structure even when it exists.

Next: probabilistic generative models for classification — reasoning about **how data is generated** to derive better-suited algorithms.


---
# Types of Modeling: Generative vs. Discriminative & Naive Bayes Setup

---

## 1. The Fundamental Assumption Linking Train and Test

For learning to be meaningful, train and test data must share structure. The standard assumption:

> There exists an **unknown, fixed distribution** $\mathcal{D}$ over $\mathcal{X} \times \mathcal{Y}$

Every training pair $(x_i, y_i) \overset{\text{i.i.d.}}{\sim} \mathcal{D}$, and test points come from the **same** $\mathcal{D}$.

```
         Unknown Distribution  𝒟  over  (X, Y)
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
  Training data            Test data
  (x₁,y₁),...,(xₙ,yₙ)     (x_test, ?)
        │                       │
   Learn model  ──────────►  Predict y_test
```

No assumptions on the *form* of $\mathcal{D}$ yet — just that it exists and is shared.

---

## 2. Two Schools of Thought

To build an algorithm, we need to make further structural assumptions on $\mathcal{D}$. There are two fundamentally different ways to do this:

| | **Generative Model** | **Discriminative Model** |
|---|---|---|
| **Models** | Joint $p(x, y)$ | Conditional $p(y \mid x)$ |
| **Asks** | How is the data $(x, y)$ generated? | Given $x$, what is the probability of each label $y$? |
| **Requires** | Assumptions on how features $x$ are generated | No assumption on feature generation |

Using the chain rule, both routes reach $p(x, y)$:

$$p(x, y) = \underbrace{p(x)}_{\text{feature model}} \cdot p(y \mid x) \quad \text{(discriminative route)}$$

$$p(x, y) = \underbrace{p(y)}_{\text{label prior}} \cdot \underbrace{p(x \mid y)}_{\text{feature likelihood}} \quad \text{(generative route)}$$

Generative models take the **second decomposition** — modelling how features are generated *for each class*.

---

## 3. Intuition: Bengali Classification Example

Task: given an audio signal, classify it as Bengali or not.

- **Discriminative approach:** learn a boundary between Bengali and non-Bengali signals directly from data. No need to understand how Bengali sentences are produced. Can still discriminate reasonably well.

- **Generative approach:** build a mental model of *how Bengali sentences are generated* — their phonetics, grammar, etc. If you truly understand the generative process, classification becomes trivial.

**Key takeaway:**

> If you *know* (or can reasonably model) how features are generated per class → **generative modeling** will be better.
> If you have no reliable model of feature generation → **discriminative modeling** is safer. A wrong generative assumption hurts discrimination too.

---

## 4. Where KNN and Decision Trees Sit

Both are **discriminative** — they make no assumption about how $x$ is generated:

- **KNN:** $p(y=1 \mid x) = 1$ if majority of $k$ neighbors are $1$, else $0$
- **Decision Tree:** $p(y=1 \mid x) = 1$ if tree predicts $1$, else $0$

Both are deterministic mappings $x \mapsto y$, which are trivially special cases of $p(y \mid x) \in \{0,1\}$.

---

## 5. A Generative Model: Setup for Naive Bayes

### Problem: Binary features, binary labels

- $x_i \in \{0,1\}^d$ (each feature is binary)
- $y_i \in \{0, 1\}$ (spam / not spam)

**Running example — Spam classification:**

Represent each email as a $d$-dimensional binary vector (bag-of-words):

$$x = [\underbrace{0}_{\text{are}}, \underbrace{1}_{\text{hello}}, \underbrace{1}_{\text{how}}, \ldots, \underbrace{0}_{\text{zebra}}] \in \{0,1\}^d$$

where $d$ = dictionary size (e.g., $10{,}000$), and $x_j = 1$ iff word $j$ appears in the email.

---

### The Generative Story

Data is generated via a two-step process:

**Step 1 — Sample the label (toss a biased coin):**

$$y_i \sim \text{Bernoulli}(p), \quad p = P(y=1)$$

**Step 2 — Sample the features given the label (roll a class-specific die):**

$$x_i \sim P(x \mid y_i)$$

If $y_i = 1$ (spam): roll the "spam die" — a $2^d$-faced die where each face is one possible binary vector $x \in \{0,1\}^d$.  
If $y_i = 0$ (not spam): roll the "non-spam die" — same $2^d$ faces but *different probabilities* on each face.

```
        Toss coin
       /          \
   Heads (spam)   Tails (not-spam)
       |                |
  Roll blue die    Roll green die
  (2^d faces)      (2^d faces, diff. probs)
       |                |
   feature x_i      feature x_i
```

**Example intuition:** An email containing {"lottery", "money", "reply immediately"} has high probability on the spam die and low probability on the non-spam die — but *not* zero on either.

---

### Parameter Count (Why This Model Fails)

| Parameter | Count |
|-----------|-------|
| Coin bias $p$ | $1$ |
| Spam die ($2^d$ faces, sum-to-one constraint) | $2^d - 1$ |
| Non-spam die | $2^d - 1$ |
| **Total** | $2^{d+1} - 1$ |

For $d = 10{,}000$: we need $\sim 2^{10{,}000}$ parameters — **astronomically large**, impossible to learn.

$$\text{Parameters} = 1 + 2(2^d - 1) = 2^{d+1} - 1$$

**Conclusion:** This is a valid generative story, but it is *not learnable* in practice. We need a simpler model with far fewer parameters — leading to the **Naive Bayes** assumption (next lecture).

---

## 6. Summary

```
              Algorithms seen so far
              ┌─────────────────────────────────┐
              │  KNN          Decision Tree      │
              │  (discriminative, no model)      │
              └─────────────────────────────────┘

              Coming up
              ┌─────────────────────────────────┐
              │  Naive Bayes                     │
              │  (generative, explicit model)    │
              └─────────────────────────────────┘
```

The need for many algorithms in classification comes directly from the fact that different structural assumptions on $\mathcal{D}$ lead to different algorithms — and choosing the right assumption for your data is a core skill.



---

# Naïve Bayes & Gaussian Naïve Bayes

---

## 1. Recap: The Generative Story

From last lecture: binary features $x \in \{0,1\}^d$, labels $y \in \{0,1\}$. Data is generated as:

1. **Toss a biased coin** with $P(y=1) = p$ → get label $y_i$
2. **Generate features** by tossing $d$ independent coins, one per feature

The two sets of per-feature coin biases are:
- $p_{1,1}, p_{1,2}, \ldots, p_{1,d}$ — for the spam world ($y=1$)
- $p_{0,1}, p_{0,2}, \ldots, p_{0,d}$ — for the not-spam world ($y=0$)

![](Pasted%20image%2020261126172150.png)

**Class-conditional independence assumption** (the "naïve" part):

$$P(x \mid y) = \prod_{j=1}^{d} P(x_j \mid y)$$

Given the label, features are independent of each other. In practice this may not hold (e.g., knowing $y=\text{spam}$ and seeing "lottery" raises the chance of seeing "money") — but the algorithm still works well empirically.

This assumption reduces parameters from $2^{d+1}-1$ to $\mathbf{2d+1}$.

---

## 2. Maximum Likelihood Estimates

All estimates have closed-form, **counting-based** solutions.

![](Pasted%20image%2020261126172349.png)

**Label prior** — fraction of spam emails:

$$\hat{p} = \frac{1}{n}\sum_{i=1}^{n} y_i$$

**Feature likelihoods** — for each word $j$ and class $y \in \{0,1\}$:

$$\hat{p}_{y,j} = \frac{\displaystyle\sum_{i=1}^{n} \mathbf{1}[x_{i,j}=1,\ y_i = y]}{\displaystyle\sum_{i=1}^{n} \mathbf{1}[y_i = y]}$$

In words: fraction of class-$y$ emails that contain word $j$.

> **Example:** If 600 of 1000 emails are spam, and word "lottery" appears in 420 of those 600, then $\hat{p}_{1,\text{lottery}} = 420/600 = 0.7$.

Total: $2d + 1$ parameters, all in closed form. No gradient descent needed.

---

## 3. Prediction via Bayes Rule

We modelled $p(y)$ and $p(x \mid y)$, but prediction requires $p(y \mid x)$. Use Bayes rule to flip:

$$P(y=1 \mid x_\text{test}) = \frac{P(x_\text{test} \mid y=1)\cdot P(y=1)}{P(x_\text{test})}$$

$$P(y=0 \mid x_\text{test}) = \frac{P(x_\text{test} \mid y=0)\cdot P(y=0)}{P(x_\text{test})}$$

Since $P(x_\text{test})$ is the **same denominator** for both, we only need to compare numerators:

![](Pasted%20image%2020261126172435.png)

Plugging in the independence assumption and MLE estimates:

$$\hat{y}_\text{test} = 1 \quad \text{if} \quad \prod_{j=1}^{d} \hat{p}_{1,j}^{f_j}(1-\hat{p}_{1,j})^{1-f_j} \cdot \hat{p} \;\geq\; \prod_{j=1}^{d} \hat{p}_{0,j}^{f_j}(1-\hat{p}_{0,j})^{1-f_j} \cdot (1-\hat{p})$$

where $f_j$ are the binary feature values of the test email.

---

## 4. Why It's Called "Naïve Bayes"

| Part of name | Reason |
|---|---|
| **Naïve** | The class-conditional independence assumption is a simplification that may not hold in practice |
| **Bayes** | Uses Bayes' theorem to convert $p(x \mid y)$ and $p(y)$ into $p(y \mid x)$ for prediction |

---

## 5. Extension to Real-Valued Features: Gaussian Naïve Bayes

Binary features are limiting. More generally, $x_i \in \mathbb{R}^d$.

**Same two-step generative story**, but now:

- Step 1: toss coin → get label $y_i \sim \text{Bernoulli}(p)$ (unchanged)
- Step 2: generate feature from a **Gaussian**, conditioned on label:

$$x \mid y=1 \;\sim\; \mathcal{N}(\mu_1,\, \Sigma)$$
$$x \mid y=0 \;\sim\; \mathcal{N}(\mu_0,\, \Sigma)$$

Key assumption: **same covariance matrix $\Sigma$ for both classes** (means differ, shapes are the same).

### Parameters to estimate

| Parameter | Meaning |
|---|---|
| $p$ | Prior probability of class 1 |
| $\mu_1 \in \mathbb{R}^d$ | Mean of class-1 features |
| $\mu_0 \in \mathbb{R}^d$ | Mean of class-0 features |
| $\Sigma \in \mathbb{R}^{d \times d}$ | Shared covariance matrix |

### MLE Estimates

$$\hat{p} = \frac{1}{n}\sum_{i=1}^{n} y_i \qquad \text{(same as before)}$$

$$\hat{\mu}_1 = \frac{\displaystyle\sum_{i=1}^{n} \mathbf{1}[y_i=1]\, x_i}{\displaystyle\sum_{i=1}^{n} \mathbf{1}[y_i=1]} \qquad \text{(sample mean of class-1 points)}$$

$$\hat{\mu}_0 = \frac{\displaystyle\sum_{i=1}^{n} \mathbf{1}[y_i=0]\, x_i}{\displaystyle\sum_{i=1}^{n} \mathbf{1}[y_i=0]} \qquad \text{(sample mean of class-0 points)}$$

$$\hat{\Sigma} = \frac{1}{n}\sum_{i=1}^{n} (x_i - \hat{\mu}_{y_i})(x_i - \hat{\mu}_{y_i})^\top$$

Note: each point is centred by **its own class mean** $\hat{\mu}_{y_i}$, since the means differ.

---

## 6. Prediction for Gaussian NB

Apply Bayes rule again. For Gaussian densities:

$$P(x_\text{test} \mid y=1) \propto \exp\!\left(-\tfrac{1}{2}(x_\text{test} - \hat{\mu}_1)^\top \hat{\Sigma}^{-1} (x_\text{test} - \hat{\mu}_1)\right)$$

Predict $\hat{y}_\text{test} = 1$ if:

$$\exp(\cdots)_1 \cdot \hat{p} \;\geq\; \exp(\cdots)_0 \cdot (1-\hat{p})$$

Taking log and simplifying (the normalisation constants cancel because $\Sigma$ is shared):

$$\underbrace{(\hat{\mu}_1 - \hat{\mu}_0)^\top \hat{\Sigma}^{-1}}_{\displaystyle w^\top} x_\text{test} + \underbrace{\tfrac{1}{2}(\hat{\mu}_0^\top \hat{\Sigma}^{-1}\hat{\mu}_0 - \hat{\mu}_1^\top \hat{\Sigma}^{-1}\hat{\mu}_1) + \log\frac{1-\hat{p}}{\hat{p}}}_{\displaystyle b} \;\geq\; 0$$

This is $w^\top x_\text{test} + b \geq 0$ — a **linear decision function**.

---

## 7. Decision Boundary: Same vs. Different $\Sigma$

![](Pasted%20image%2020261126172533.png)

| Covariance assumption | Decision boundary | Algorithm name |
|---|---|---|
| $\Sigma_1 = \Sigma_0 = \Sigma$ (shared) | **Linear** — hyperplane $w^\top x + b = 0$ | LDA / Gaussian NB |
| $\Sigma_1 \neq \Sigma_0$ (different) | **Quadratic** — involves $x^\top W x$ term | QDA |

**Geometric intuition (shared $\Sigma$):** Both class densities have the same ellipse shape, just centred at different means. The decision boundary is roughly the perpendicular bisector of $\hat{\mu}_0$ to $\hat{\mu}_1$, biased toward the less common class by the $\log\frac{1-\hat{p}}{\hat{p}}$ term.

**Different $\Sigma$:** the ellipses have different orientations and sizes — the boundary where densities are equal becomes a quadratic curve.

---

## 8. Parameter Count Summary

![](Pasted%20image%2020261126172612.png)

---

## 9. What's Next

The generative Gaussian NB model yields a **linear decision boundary** under the shared-$\Sigma$ assumption. This raises a natural question:

> If we're going to end up with a linear boundary anyway, why not **directly model** $P(y \mid x)$ in a linear fashion — without modelling the feature generation at all?

That's the discriminative route → **logistic regression** and related linear classifiers, coming next.



---

# Naïve Bayes — Full Lecture Notes

---

## 1. The Generative Story

The original model from the previous lecture had $2^{d+1}-1$ parameters — intractable for any realistic dictionary. The fix is a simplifying assumption that collapses this to $2d+1$.

### Two-step story

**Step 1 — decide the label:**

$$P(y=1) = p, \qquad P(y=0) = 1-p$$

**Step 2 — generate features given the label:**

Instead of a single $2^d$-faced die per class, use **$d$ independent coins** — one per word — each with its own bias:

- In the spam room ($y=1$): coins with biases $p_{1,1}, p_{1,2}, \ldots, p_{1,d}$
- In the not-spam room ($y=0$): coins with biases $p_{0,1}, p_{0,2}, \ldots, p_{0,d}$

Toss all $d$ coins independently; each coin head/tail determines whether the word is present or absent.

![Coin story](nb2_fig1_coins.png)

**Example** (3 words, $y=1$, email = $[0,1,0]$):

$$P(x=[0,1,0] \mid y=1) = (1-p_{1,1}) \cdot p_{1,2} \cdot (1-p_{1,3})$$

Word 1 coin fell tails $(1-p_{1,1})$, word 2 heads $(p_{1,2})$, word 3 tails $(1-p_{1,3})$.

---

## 2. Class-Conditional Independence Assumption

The multiplication above is only valid because we assume:

$$P(x \mid y) = \prod_{j=1}^{d} P(x_j \mid y)$$

> **In words:** Given the class label, each feature is independent of every other feature.

**Why it's "naïve":** Knowing it's spam *and* that "Lottery" appears probably raises the chance that "Money" also appears — real-world words are correlated. But we assume otherwise (independent coins). Despite this, the algorithm works well empirically, especially in high dimensions.

### Formal likelihood

$$P(x = [f_1, \ldots, f_d] \mid y) = \prod_{j=1}^{d} p_{y,j}^{f_j} (1-p_{y,j})^{1-f_j}$$

If $f_j=1$ (word present): multiply by $p_{y,j}$. If $f_j=0$: multiply by $(1-p_{y,j})$.

### Parameter count

| Model | Parameters | $d=10{,}000$ |
|---|---|---|
| Full (no independence) | $2^{d+1}-1$ | $\approx 2^{10001}$ — impossible |
| **Naïve Bayes** | $2d+1$ | $20{,}001$ — easy |

The $2d+1$ breaks down as: $d$ coins in the spam room + $d$ coins in the not-spam room + $1$ label coin.

---

## 3. Maximum Likelihood Estimates

All estimates are simple **counting-based**:

$$\hat{p} = \frac{1}{n}\sum_{i=1}^{n} y_i \qquad \text{(fraction of spam emails)}$$

$$\hat{p}_{y,j} = \frac{\displaystyle\sum_{i=1}^{n} \mathbf{1}[x_{i,j}=1,\; y_i=y]}{\displaystyle\sum_{i=1}^{n} \mathbf{1}[y_i=y]} \qquad \text{(fraction of class-}y\text{ emails containing word }j\text{)}$$

No gradient descent. Just fractions over your training set — $2d+1$ closed-form estimates.

---

## 4. Pitfalls & Fixes

### Pitfall 1: Zero probability (unseen words)

If word $j$ never appears in the training set, then $\hat{p}_{1,j} = \hat{p}_{0,j} = 0$.

For a test email containing word $j$ ($f_j = 1$):

$$\hat{p}_{y,j}^{f_j} = 0^1 = 0 \implies \prod_{j=1}^{d}(\cdots) = 0$$

Both $P(x \mid y=1)$ and $P(x \mid y=0)$ collapse to zero — all information from other words is destroyed.

### Fix: Laplace Smoothing

Add two pseudo-emails to the training set before computing MLE:

$$x_{\text{pseudo}} = [1, 1, \ldots, 1], \quad y=1$$
$$x_{\text{pseudo}} = [1, 1, \ldots, 1], \quad y=0$$

Every word now appears at least once in each class → all $\hat{p}_{y,j} > 0$.

This is equivalent to placing a weak Bayesian prior that says "no word has zero probability."

![Laplace smoothing](nb2_fig2_laplace.png)

### Pitfall 2: Numerical underflow

The prediction requires multiplying many small probabilities:

$$\prod_{j=1}^{d} \hat{p}_{y,j}^{f_j}(1-\hat{p}_{y,j})^{1-f_j} \quad \longrightarrow \text{ extremely small for large } d$$

**Fix: take logarithm.** Since log is monotone, comparison is preserved:

$$A \geq B \iff \log A \geq \log B$$

Converts the product to a sum — numerically stable:

$$\log P(x \mid y) = \sum_{j=1}^{d} \left[ f_j \log \hat{p}_{y,j} + (1-f_j)\log(1-\hat{p}_{y,j}) \right]$$

> Both fixes (Laplace smoothing + log) should always be applied together in practice.

---

## 5. Decision Function

### Prediction rule

Predict $y=1$ if $P(y=1 \mid x) \geq P(y=0 \mid x)$, equivalently:

$$\log \frac{P(y=1 \mid x)}{P(y=0 \mid x)} \geq 0$$

### Derivation via Bayes rule

$$\log \frac{P(y=1 \mid x)}{P(y=0 \mid x)} = \log \frac{P(x \mid y=1) \cdot P(y=1)}{P(x \mid y=0) \cdot P(y=0)}$$

$P(x)$ cancels. Expand the class-conditional probabilities using the independence assumption, then collect $f_j$ terms:

$$\sum_{j=1}^{d} f_j \underbrace{\log \frac{\hat{p}_{1j}(1-\hat{p}_{0j})}{\hat{p}_{0j}(1-\hat{p}_{1j})}}_{w_j} + \underbrace{\sum_j \log \frac{1-\hat{p}_{1j}}{1-\hat{p}_{0j}} + \log \frac{\hat{p}}{1-\hat{p}}}_{b} \geq 0$$

![Decision function derivation](nb2_fig3_linear.png)

### Result

$$\hat{y} = 1 \iff w^\top x + b \geq 0$$

where:

$$w_j = \log \frac{\hat{p}_{1j}(1-\hat{p}_{0j})}{\hat{p}_{0j}(1-\hat{p}_{1j})}, \qquad b = \sum_j \log \frac{1-\hat{p}_{1j}}{1-\hat{p}_{0j}} + \log \frac{\hat{p}}{1-\hat{p}}$$

**The decision function of Naïve Bayes is linear.** Despite the probabilistic generative machinery, the final classifier draws a hyperplane $w^\top x + b = 0$ in feature space.

![Decision boundary](nb2_fig4_boundary.png)

The weight $w_j$ is large and positive when word $j$ is much more likely in spam than not-spam (e.g., "Lottery": $\hat{p}_{1j}=0.8$ vs $\hat{p}_{0j}=0.05$). The bias $b$ shifts the boundary based on class imbalance.

---

## 6. Summary

| Component | Description |
|---|---|
| **Model** | Generative: coin for label, $d$ coins per class for features |
| **Key assumption** | Class-conditional independence: $P(x \mid y) = \prod_j P(x_j \mid y)$ |
| **Parameters** | $2d+1$, all estimated by counting |
| **Pitfall 1** | Unseen words → zero products → use **Laplace smoothing** |
| **Pitfall 2** | Numerical underflow → use **log** before comparing |
| **Decision boundary** | **Linear** hyperplane $w^\top x + b = 0$ |
| **Algorithm type** | Generative model, uses Bayes rule for prediction |

---

## 7. What's Next

Naïve Bayes (with binary features) gives a linear decision boundary via a generative model. A natural follow-up: can we directly model $P(y \mid x)$ as a linear function without modelling the features at all? That's the discriminative route → **logistic regression**.



