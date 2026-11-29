
The trick to surviving it is seeing that **all four algorithms are just one continuous story**—each one fixes a flaw in the previous one.

## 1. Linear Classifiers & The Perceptron

### How one vector $w \in \mathbb{R}^d$ classifies every point

Think of a single data point $x$ as a list of $d$ numbers (features)—say, $d = 2$ features like height and weight, so $x$ is just a point on a 2D graph. The vector $w \in \mathbb{R}^d$ is a single arrow of the same length $d$ pointing out from the origin.

  

When you take the dot product $w^\top x$, you are measuring **which side of a flat wall (hyperplane) the point $x$ sits on**—the wall is perpendicular to $w$ and passes through the origin.

  

- If $x$ is on the side $w$ points toward, $w^\top x > 0$.
    
- If $x$ is on the opposite side, $w^\top x < 0$.
    
- If $x$ is right on the wall, $w^\top x = 0$.
    

So **one single $w$ defines one wall** that slices the entire space in half, which is why that single $w$ can classify every point in your dataset.

  

And why is $\text{sign}(w^\top x)$ okay? In binary classification, you only have two classes. The Perceptron calls them $+1$ and $-1$ (so $\text{sign}$ outputs $+1$ or $-1$), and the note writes $P(y=1 \mid x) \in \{0, 1\}$ to mean "the model is either 100% sure it's $+1$, or 0% sure". That hard yes/no output is completely fine _if_ a straight wall can cleanly separate the two classes.

  

### What in the world is "NP-hard"?

In plain English: **no fast algorithm is known to solve it; finding the exact best answer basically requires brute-forcing an astronomical number of possibilities.**

  

If your data is messy (the two classes overlap and no straight line separates them cleanly), finding the straight line that makes the _absolute minimum number of mistakes_ (0-1 loss) is NP-hard. You can't do it efficiently. **However**, if the data _is_ cleanly separable by a straight line, the problem becomes easy—and the Perceptron can find a working line fast.

  

### Why the Perceptron update is $w_{\text{new}} = w_{\text{old}} + y_i x_i$

You spotted something sharp: normally an update looks like $w_{\text{new}} = w_{\text{old}} + \eta \cdot (\text{gradient})$. Here, two things happened:

  

1. **Is $y_i x_i$ the gradient?** Yes! Imagine the loss on a misclassified point is $\max(0, -y_i w^\top x_i)$. If the point is right, loss is $0$ (do nothing). If it's wrong, the negative gradient with respect to $w$ is literally $+y_i x_i$.
    
2. **Where did the learning rate $\eta$ go?** Because we only care about the **sign** of $w^\top x$, scaling $w$by any positive number $\eta$ doesn't change the wall at all ($2w$ and $w$ give the exact same predictions). Setting $\eta = 1$ gives the exact same sequence of walls, just cleaner.
    

**How to remember it:** If a $+1$ point got misclassified, $w$ is pointing too far _away_ from $x_i$, so **add** $x_i$to pull $w$ toward it ($+1 \cdot x_i$). If a $-1$ point got misclassified, $w$ is pointing too close _to_ $x_i$, so **subtract** $x_i$ to push $w$ away ($-1 \cdot x_i$). Both cases collapse into one rule: $w \leftarrow w + y_i x_i$.

  

### Why the notes multiply by $x_i$ everywhere ($w_{t+1}^\top x_i = w_t^\top x_i + y_i \Vert{}x_i\Vert{}^2$)

That step is just a **sanity check** to prove our update actually improved things on point $x_i$.

  

Remember: the raw score for point $x_i$ is the dot product $w^\top x_i$. To see how the raw score changed after updating $w_t$ to $w_{t+1}$, take the dot product of both sides of the update rule with $x_i$:

  

$$w_{t+1}^\top x_i = w_t^\top x_i + y_i (x_i^\top x_i) = w_t^\top x_i + y_i \Vert{}x_i\Vert{}^2$$

Since $\Vert{}x_i\Vert{}^2$ is always positive, the table in the notes is just reading off the two cases:

  

- **Dot product ($w_t^\top x_i$):** The raw score.
    
- **Prediction ($\text{sign}(w_t^\top x_i)$):** Just the $+$ or $-$ sign of that score.
    
- **Label ($y_i$):** The true answer ($+1$ or $-1$).
    

If the true label was $-1$ ($y_i = -1$) and we mistakenly predicted $+1$ (score was too high/positive), adding $y_i \Vert{}x_i\Vert{}^2$ **subtracts** $\Vert{}x_i\Vert{}^2$, pushing the score down toward negative. If the true label was $+1$ and we predicted $-1$ (score was negative), it **adds** $\Vert{}x_i\Vert{}^2$, pushing the score up toward positive.

> Still slightly unclear lol

### Point-by-point learning

Because the Perceptron updates $w$ using one misclassified point at a time, tilting the wall to fix point $i$ changes $w^\top x_j$ for every other point $j$—so fixing one mistake can break points you already got right earlier.


### Why $\gamma$ suddenly shows up 

**$\gamma$ is NOT an acceptable error range.** It is the exact opposite—it is a **strict safety buffer (A NO-MAN'S-LAND)** around the wall.

  

When a point is correctly classified, the true label $y_i$ and the score $w^\top x_i$ have the same sign, so their product $y_i (w^\top x_i)$ is positive. Saying $y_i (w^{*\top} x_i) \ge \gamma > 0$ means: _"There exists some ideal wall $w^{*}$ that doesn't just barely separate the points—it leaves a clear, empty gap of at least $\gamma$ on both sides, with zero points sitting on the wall."*

  

**Why can the Perceptron cycle forever between $w_1$ and $w_2$?** When $\gamma = 0$, points are allowed to sit razor-close to (or right on) the boundary. In the lecture's counterexample, $x_1 = (0, 1)$ and $x_2 = (0, -1)$ are exact opposites of each other, yet both have label $+1$. For any tilted wall $w$, if $w^\top x_1$ is positive, $w^\top x_2$ _must_ be negative. So fixing $x_1$ breaks $x_2$, and fixing $x_2$ breaks $x_1$—the wall bounces back and forth forever.

  

### Convergence of Perceptron (Novikoff's Theorem): What is $R$, why $\Vert{}w^*\Vert{} = 1$, and why do we care about bounds?

Because Perceptron plays whack-a-mole, a natural fear is: _"Will this loop forever even on clean data?"_ **That is why we prove a mistake bound.** We want a mathematical guarantee that the total number of mistakes $L$ is finite, meaning the algorithm _must_ stop.

  

The bound says: $L \le \dfrac{R^2}{\gamma^2}$. Here is where the pieces come from:

  

- **Radius $R$:** Just the distance of the furthest data point from the origin ($R = \max_i \Vert{}x_i\Vert{}$). Any finite dataset fits inside some giant circle/sphere of radius $R$. It simply measures how spread out your data is.

- **Why $\Vert{}w^*\Vert{} = 1$?** Remember, multiplying $w^*$ by $100$ doesn't move the wall, yet it multiplies every dot product $y_i w^{*\top} x_i$ by $100$. That would let you fake a huge $\gamma$ just by inflating $w^*$! To stop that cheating, we normalise $w^*$ to have length $1$ ($\Vert{}w^*\Vert{} = 1$).
    
- **Why is $\gamma$ called the "geometric margin"?** Basic geometry: when $\Vert{}w^*\Vert{} = 1$, the number $\vert{}w^{*\top} x_i\vert{}$ is literally the **true physical (perpendicular) distance** from point $x_i$ to the wall. So $\gamma$ is the actual physical width of the empty buffer.
    
- **What the bound tells you:** If the gap $\gamma$ is wide compared to the spread $R$, $R^2/\gamma^2$is small $\Rightarrow$ Perceptron finishes fast. If the gap $\gamma$ is tiny, it can take ages. If $\gamma = 0$, the bound is $\infty$ (it can cycle forever).
    

## 2. Logistic Regression (Softening the Perceptron)

### Why is it linked to the Perceptron?

The Perceptron is brutally black-and-white: it assumes every point is strictly on the right side of the wall ($P(y=1 \mid x)$ is strictly $0$ or $1$). The moment even **one** real-world point is noisy and crosses the line, the Perceptron's world breaks.

  

Logistic Regression keeps the exact same linear score $z = w^\top x$, but instead of slamming it through a hard $\text{sign}(\cdot)$ step function, it passes $z$ through a smooth S-curve called the **sigmoid** $\sigma(z) = \frac{1}{1 + e^{-z}}$.

  

- Far on the positive side ($z \gg 0$) $\Rightarrow$ probability $\approx 0.99$.
    
- Right on the wall ($z = 0$) $\Rightarrow$ probability $= 0.50$ (50-50 unsure).
    
- Far on the negative side ($z \ll 0$) $\Rightarrow$ probability $\approx 0.01$.
    

Now **any** messy dataset is allowed, and you get a real **confidence score** instead of just a hard $+1/-1$.

  

### Why does larger $\Vert{}w\Vert{}$ mean a steeper sigmoid?

Plug in numbers to see it instantly. Suppose a point $x$ is just $0.1$ units across the wall.

  

- If $\Vert{}w\Vert{} = 1$, then $z = w^\top x = 0.1 \implies \sigma(0.1) \approx 0.52$ (gentle slope, cautious).
    
- If $\Vert{}w\Vert{} = 100$, then $z = w^\top x = 10 \implies \sigma(10) \approx 0.99995$ (razor-sharp cliff, instantly 100% confident).
    

Making $\Vert{}w\Vert{}$ bigger stretches the $z$-values out, squishing the S-curve into a steep vertical cliff. (That's also why on perfectly separable data, Logistic Regression tries to push $\Vert{}w\Vert{} \to \infty$ to get 100% probability everywhere—unless we add L2 regularisation.)

  

### How to remember the gradient & link it to Linear Regression

Look at the two gradients side by side—they have the **exact same skeleton**:

  

|**Model**|**Prediction (y^​i​)**|**Residual (Error)**|**Gradient (for moving toward better w)**|
|---|---|---|---|
|**Linear Regression**|$w^\top x_i$|$y_i - w^\top x_i$|$\sum_i x_i (y_i - w^\top x_i)$|
|**Logistic Regression**|$\sigma(w^\top x_i)$|$y_i - \sigma(w^\top x_i)$|$\sum_i x_i (y_i - \sigma(w^\top x_i))$|

**Memory hook:** In _both_ models, the gradient is always **$\sum (\text{feature}) \times (\text{truth} - \text{prediction})$**.

  

- Why does Linear Regression have a closed-form solution while Logistic Regression doesn't? In Linear Regression, setting $\sum x_i (y_i - w^\top x_i) = 0$ is a simple linear equation in $w$, so you can solve for $w$ directly with matrix algebra ($w = (X^\top X)^{-1} X^\top y$). In Logistic Regression, $w$ is trapped inside the nonlinear exponential $\sigma(w^\top x_i)$, so you can't isolate $w$ algebraically—you have to take gradient ascent steps instead.
    
- Bonus link to Perceptron: Look at the update $w \leftarrow w + \eta \sum x_i (y_i - \hat{p}_i)$. If a point is badly wrong ($y_i = 1$, $\hat{p}_i = 0.05$), it pushes $w$ hard along $x_i$. If it's already right ($\hat{p}_i = 0.99$), the residual is nearly $0$ and it barely moves $w$. It's just a **soft Perceptron**.
    

### Why L2 regularisation = MAP with a Gaussian prior

Don't overthink this—it's a one-line log trick:

  

- In **MAP (Maximum A Posteriori)**, you maximise $\text{Likelihood} \times \text{Prior}(w)$.
    
- Take the negative log to turn it into a minimisation problem: $\min_w \; (-\log \text{Likelihood}) + (-\log \text{Prior}(w))$.
    
- A **Gaussian prior** centred at $0$ says $P(w) \propto e^{-\Vert{}w\Vert{}^2 / (2\tau^2)}$ ("before seeing data, I expect weights $w$ to be small").
    
- Take $-\log$ of $e^{-\Vert{}w\Vert{}^2 / (2\tau^2)}$ and the $e$ disappears, leaving literally $+\frac{1}{2\tau^2} \Vert{}w\Vert{}^2$ — which is just $+\lambda \Vert{}w\Vert{}^2$, the **L2 penalty**!
    

### Burning $w = \sum \alpha_i x_i$ (Representer Theorem) into your head—and Kernel Logistic Regression

This shows up _everywhere_ (Perceptron, Linear Regression, Logistic Regression, SVMs) for one ridiculously simple reason:

  

**Start from $w_0 = 0$. Every single update step adds a multiple of some training point $x_i$ to $w$.**

  

- In Perceptron: $w$ is a sum of $y_i x_i$ for points you got wrong.
    
- In Logistic Regression: every gradient step adds $\eta (y_i - \hat{p}_i) x_i$.
    

So after any number of steps, $w$ **must** be a weighted recipe of your training points:

  

$$w^* = \sum_{i=1}^n \alpha_i x_i$$

That's all the Representer Theorem is saying.

  

**Now here is how Kernel Logistic Regression is born in 2 steps:**

  

1. Plug $w = \sum_j \alpha_j x_j$ into any prediction $w^\top x_i$:
    
    $$w^\top x_i = \sum_{j=1}^n \alpha_j (x_j^\top x_i)$$
    
2. Look closely: the raw feature vectors $x_i$ vanished! The entire math now depends **only on pairwise dot products** $x_j^\top x_i$ (which just measure similarity between two points).
    
3. Replace $x_j^\top x_i$ with a **Kernel function** $K(x_j, x_i)$ (like a Gaussian/RBF kernel) that computes dot products in a higher-dimensional space. Suddenly, your linear classifier can draw curved, nonlinear boundaries without ever explicitly computing those high-dimensional coordinates.
    

## 3. Hard-Margin SVM (Building the Widest Road)

### The big idea

Perceptron stops at the _first_ wall that gets 0 mistakes—even if that wall is dangerously close to a data point. **Hard-Margin SVM** says: _"Don't just draw a wall. Build the **widest possible empty road** between the two classes, and put the wall right down the middle."_

  

### Why the objective is $\min \frac{1}{2}\Vert{}w\Vert{}^2$ subject to $y_i w^\top x_i \ge 1$

Remember how scaling $w$ by $2$ fakes a bigger dot product without moving the wall? To stop that, SVM locks down the scale by declaring:

  

> _"We will scale $w$ so that the closest points (the curbs of the road) sit at $w^\top x = +1$ on one side, and $w^\top x = -1$ on the other side."_
> 
>   

That immediately gives our rule for every point: $y_i w^\top x_i \ge 1$ (every point must be at or beyond the curb).

  

Now, how wide is the road between $w^\top x = +1$ and $w^\top x = -1$? By geometry, the physical distance between those two parallel lines is:

  

$$\text{Road width} = \frac{2}{\Vert{}w\Vert{}}$$

_Think about it:_ if the road is super narrow, $x$ is close to the middle, so to make $w^\top x$ reach $1$, $w$ has to be huge ($\Vert{}w\Vert{}$ big). If the road is super wide, $w$ can be tiny ($\Vert{}w\Vert{}$ small).

  

So: **Maximising road width ($2/\Vert{}w\Vert{}$) $\iff$ Minimising $\Vert{}w\Vert{}$ $\iff$ Minimising $\frac{1}{2}\Vert{}w\Vert{}^2$** (we square it and put $\frac{1}{2}$ just so the derivative is a clean $w$).

  

### Primal vs Dual (Lagrangian) without the pain

- **Primal problem:** Find $w$ to minimise $\frac{1}{2}\Vert{}w\Vert{}^2$ while obeying $n$ strict rules ($y_i w^\top x_i \ge 1$)
    
- **Lagrangian trick:** Instead of hard rules, attach a **fine** $\alpha_i \ge 0$ to each point $i$. If point $i$ breaks the rule ($1 - y_i w^\top x_i > 0$), we can crank its fine $\alpha_i \to \infty$ to blow up the cost—forcing $w$ to obey the rules.
    
- **Switching to the Dual:** We solve for the best $w$ in terms of the fines $\alpha_i$ by setting the derivative to $0$. Out pops our old friend:
    
    $$w^* = \sum_{i=1}^n \alpha_i y_i x_i$$
    
    Plug that back in, and $w$ disappears completely! Now you only solve for the fines $\alpha_i \ge 0$.
    

**Why go through all this Dual trouble?** Three massive wins:

  

1. **Simple constraints:** In the dual, the only constraint is $\alpha_i \ge 0$ (super easy to enforce).
    
2. **Kernel trick:** Only dot products $x_i^\top x_j$ appear, so you can swap in $K(x_i, x_j)$ for nonlinear boundaries.
    
3. **Sparsity (Support Vectors):** Because of _Complementary Slackness_ ($\alpha_i^*(1 - y_i w^{*\top} x_i) = 0$), one of those two numbers **must be zero** for every point:
    
    - If a point is safely far beyond the curb ($y_i w^{*\top} x_i > 1$), its fine must be $\alpha_i= 0$. It contributes **nothing** to $w^*$ and can be deleted! 
        
    - Only points with $\alpha_i^* > 0$ sit right on the curb ($y_i w^{*\top} x_i = 1$). They are the **Support Vectors**—the only points holding up the road.
        

## 4. Soft-Margin SVM (Surviving Real, Noisy Data)

### Why Hard-Margin fails—and the two different fixes

If even **one** noisy outlier wanders onto the wrong side, no empty road exists, and Hard-Margin SVM crashes (infeasible).

  

- If the true boundary is curved $\Rightarrow$ use a **Kernel**.
    
- If the boundary is straight but has noisy outliers $\Rightarrow$ use **Soft-Margin SVM** (don't use a complex kernel just to chase noise!).
    

### Slack variables $\xi_i$ and the knob $C$

Soft-Margin SVM gives every point a **hall pass (slack)** $\xi_i \ge 0$ to step into the road or even cross to the wrong side:

  

$$y_i w^\top x_i \ge 1 - \xi_i$$

- $\xi_i = 0$: Point is safely past the curb.
    
- $0 < \xi_i < 1$: Point stepped inside the road, still on the right side.
    
- $\xi_i > 1$: Point crossed the centre line (misclassified).
    

Of course, hall passes aren't free—otherwise $w = 0$ would cheat by giving everyone a free pass. So we charge a fee $C$ per unit of slack:

  

$$\min_{w, \xi} \; \frac{1}{2}\Vert{}w\Vert{}^2 + C \sum_{i=1}^n \xi_i$$

Think of **$C$ as the strictness of the traffic cop**:

  

- **Huge $C$ ($C \to \infty$):** Violations are insanely expensive $\Rightarrow$ narrow road, tries to classify every outlier (becomes Hard-Margin).
    
- **Tiny $C$ ($C \to 0$):** Violations are cheap $\Rightarrow$ super wide, relaxed road that ignores outliers.
    

### The Soft-Margin Dual & "Box Constraints"

When you run the exact same Lagrangian math on Soft-Margin SVM, something magical happens: **the dual objective formula doesn't change at all.** Only one tiny thing changes:

  

- Hard-Margin constraint: $\alpha_i \ge 0$
    
- Soft-Margin constraint: **$0 \le \alpha_i \le C$** (called a "box constraint" because every $\alpha_i$ is trapped inside the interval $[0, C]$).
    

**Intuition for why $\alpha_i$ is capped at $C$:** In Hard-Margin, a single point could scream with infinite weight ($\alpha_i \to \infty$) to force the wall to bend around it. Putting a ceiling $C$ on $\alpha_i$ limits how much **any single outlier** is allowed to pull on the wall.

  

### The 3 types of points in Soft-Margin SVM

Because $\alpha_i^*$ lives in $[0, C]$, every point in your dataset falls into one of three buckets:

  

|**Weight (αi∗​)**|**Where is the point?**|**Slack (ξi∗​)**|**Used in w∗?**|**Name**|
|---|---|---|---|---|
|$\alpha_i^* = 0$|Safely past the curb ($y_i w^\top x_i \ge 1$)|$0$|No (ignored)|Safe / interior point|
|$0 < \alpha_i^* < C$|Standing right on the curb ($y_i w^\top x_i = 1$)|$0$|Yes|**Margin Support Vector**|
|$\alpha_i^* = C$|Inside the road or wrong side ($y_i w^\top x_i \le 1$)|$\ge 0$|Yes (max weight $C$)|**Violated SV / Outlier**|

And because most points in a decent dataset fall in row 1 ($\alpha_i^* = 0$), **Soft-Margin SVM stays sparse**, still works with kernels, and handles both curves and noisy outliers in one shot.

  