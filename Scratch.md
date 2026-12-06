
> [!NOTE] Representer theorem for SVMs
> - Isn’t different from $w^* = \sum_i \tilde{\alpha}_i x_i$ in regression 
> - In SVM we keep $\alpha_i \ge 0$ strictly positive, so $y_i \in \{+1, -1\}$ just supplies the $+$ or $-$ sign (telling $w^*$whether to point toward or away from $x_i$) 
> - Effectively $w^* = \sum_i (\alpha_i y_i) x_i$ 


---


In Hard-Margin SVM, after adding constraints to main equation (Lagrangian):

$\mathcal{L}(w, \alpha) = \frac{1}{2}\Vert{}w\Vert{}^2 + \sum_i \big( \alpha_i (1 - w^\top x_i y_i)\big)$

$⇒\mathcal{L}(w, \alpha) = \frac{1}{2}\Vert{}w\Vert{}^2 + \sum_i \alpha_i - w^\top \left(\sum_i \alpha_i y_i x_i\right)$

This is a minimisation problem over $\mathcal{L}(w, \alpha)$

⇒ The **Dual** problem is $\max_{\alpha \ge 0} \Big(\min_w \mathcal{L}(w, \alpha)\Big)$

**Inner step ($\min_w$):** Take $\nabla_w \mathcal{L} = 0$ <br> 
⇒  $w^* + 0 - \sum_i \alpha_i y_i x_i =0$ <br> 
⇒ $\boxed{w^* = \sum_i \alpha_i y_i x_i}$

**Substitute $w^*$ back into $\mathcal{L}(w, \alpha)$**  <br>
⇒ $\frac{1}{2}\Vert{}w\Vert{}^2 + \sum_i \alpha_i - w^\top \left(\sum_i \alpha_i y_i x_i\right)$ <br>
⇒ $\frac{1}{2}\Vert{}w^* \Vert{}^2 + \sum_i \alpha_i - w^{*\top} w^*$ <br>
⇒ $\frac{1}{2}\Vert{}w^* \Vert{}^2 + \sum_i \alpha_i - \Vert{}w^* \Vert{}^2$ <br>
⇒ $\sum_i \alpha_i -\frac{1}{2}\Vert{}w^* \Vert{}^2$ <br>

Unpack  <br>
$\Vert{}w^*\Vert{}^2 = (w^*)^\top(w^*) = \left(\sum_i \alpha_i y_i x_i\right)^\top \left(\sum_j \alpha_j y_j x_j\right) = \sum_{i,j} \alpha_i \alpha_j y_i y_j (x_i^\top x_j)$

Hard margin Dual problem

$\max_{\alpha \ge 0} \; \sum_i \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j (x_i^\top x_j)$

Matrix version $\alpha^\top \mathbf{1} - \frac{1}{2}\alpha^\top Y X^\top X Y \alpha$ 

Since $w^* = XY\alpha$, <br>
so $\Vert{}w^*\Vert{}^2 = (XY\alpha)^\top(XY\alpha) = \alpha^\top Y X^\top X Y \alpha$

  

## 2. Complementary Slackness 


At the optimal solution $(w^*, \alpha^*)$, **Strong Duality says the Primal objective equals the Dual objective**:

$\underbrace{\frac{1}{2}\Vert{}w^*\Vert{}^2}_{\text{Primal optimum}} = \underbrace{\frac{1}{2}\Vert{}w^*\Vert{}^2 + \sum_{i=1}^n \alpha_i^*\big(1 - y_i w^{*\top} x_i\big)}_{\text{Lagrangian at optimum}}$

$⇒\sum_{i=1}^n \alpha_i^*\big(1 - y_i w^{*\top} x_i\big) = 0$

Recollect
- $\alpha_i^* \ge 0$
- $1 - y_i w^{*\top} x_i \le 0$ 
⇒ **every single term in the sum is $\le 0$** <br>
⇒ But they add to zero <br>
⇒  **every single term is individually $0$** <br>
⇒ $\alpha_i^*\big(1 - y_i w^{*\top} x_i\big) = 0 \quad \text{for every point } i$

**Plain-English meaning ("Either the fine is $0$, or the point is touching the curb"):**

  

- If point $i$ is **strictly past the curb** ($y_i w^{*\top} x_i > 1$), then the bracket $(1 - y_i w^{*\top} x_i)$ is **not zero** $\implies$ its multiplier **must** be $\alpha_i^* = 0$. Think of a fence holding back a crowd: people standing 10 meters behind the fence aren't pushing on it (force $\alpha_i^* = 0$). You could delete them and the fence wouldn't budge.
    
- If a point **is** pushing on the fence ($\alpha_i^* > 0$), then the bracket **must** be $0$ $\implies$ $y_i w^{*\top} x_i = 1$. It is pressed right against the curb—a **Support Vector**.
    

## 3. Soft-Margin SVM

 Hard-Margin crashes if even one noisy point crosses the curb → Soft-Margin gives every point $i$ a **hall pass** $\xi_i$ to violate the curb

|**Symbol**|**Role**|**Intuition**|
|---|---|---|
|**$\xi_i \ge 0$**|**Slack variable**(one per point)|**How big a hall pass** point $i$ needs to satisfy $y_i w^\top x_i \ge 1 - \xi_i$. ($\xi_i = 0$: safe; $0 < \xi_i < 1$: stepped onto the road; $\xi_i > 1$: crossed to the wrong side.)|
|**$C > 0$**|**Hyperparameter**(one number you pick)|**Price per unit of hall pass.** Small $C$ = cheap passes (wide road, ignores outliers). Huge $C$ = super expensive passes (narrow road, acts like Hard-Margin).|
|**$\alpha_i \ge 0$**|**Lagrange multiplier #1**|The **fine** enforcing the relaxed curb rule: $1 - y_i w^\top x_i - \xi_i \le 0$.|
|**$\beta_i \ge 0$**|**Lagrange multiplier #2**|The **guard** enforcing that hall passes can't be negative: $-\xi_i \le 0$. (You need a second multiplier purely because you added a second inequality constraint $\xi_i \ge 0$!)|


> **Will hopefully understand fully with time** <br>
> _(Bonus check: why do the notes say $\xi_i^* = \max(0, 1 - y_i w^\top x_i)$ is the **hinge loss**? Because you are paying $C\xi_i$ to minimize $\xi_i$, you will always buy the **smallest possible** hall pass that satisfies $\xi_i \ge 0$ and $\xi_i \ge 1 - y_i w^\top x_i$. The smallest number that beats both $0$ and $1 - y_i w^\top x_i$ is literally $\max(0, 1 - y_i w^\top x_i)$.)_

  
## 4. Soft-Margin Primal $\to$ Dual 


Soft-Margin Lagrangian (Objective + $\alpha_i \times \text{Rule 1}$ + $\beta_i \times \text{Rule 2}$)

$\mathcal{L}(w, \xi, \alpha, \beta) = \frac{1}{2}\Vert{}w\Vert{}^2 + C\sum_i \xi_i + \sum_i \alpha_i\big(1 - y_i w^\top x_i - \xi_i\big) + \sum_i \beta_i(-\xi_i)$

> $C$ is literally the price for each  $\xi_i$!!

$\mathcal{L}(w, \xi, \alpha, \beta) = \underbrace{\frac{1}{2}\Vert{}w\Vert{}^2 + \sum_i \alpha_i - w^\top\left(\sum_i \alpha_i y_i x_i\right)}_{\text{EXACTLY the Hard-Margin Lagrangian!}} \;+\; \sum_i \big(C - \alpha_i - \beta_i\big)\,\xi_i$

Now do the inner $\min_{w, \xi}$ by taking the derivative with respect to $w$ and $\xi_i$ and setting both to $0$:

1. **$\nabla_w \mathcal{L} = 0$:** Gives $w^* = \sum_i \alpha_i y_i x_i$ (exact same as Hard-Margin!)
2. **$\dfrac{\partial \mathcal{L}}{\partial \xi_i} = 0$:** $C - \alpha_i - \beta_i = 0 \implies \alpha_i + \beta_i = C$

**Substitute back into $\mathcal{L}$**
- Rightmost term disappears**
- Remaining is the Hard-Margin Dual
- Also since $\beta_i \ge 0$ and $\alpha_i + \beta_i = C \implies C - \alpha_i \ge 0 \implies \mathbf{\alpha_i \le C}$
- Also since $\alpha_i \ge 0$ ⇒ **box constraint** $0 \le \alpha_i \le C$

  

$$\max_{\alpha} \; \sum_i \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j (x_i^\top x_j) \qquad \text{s.t.} \quad 0 \le \alpha_i \le C \;\;\forall i$$

> [!TIP] **Intuition**
> In Hard-Margin, a single weird outlier could crank its weight $\alpha_i \to \infty$ to bully the decision boundary <br>
> In Soft-Margin, capping every point at $\alpha_i \le C$ puts a **volume limit** on every data point—no single outlier can scream louder than $C$!

  
## 5. Soft-Margin Complementary Slackness: Reading the 3 Types of Points

Now you have **two** rules, so you have **two** complementary slackness switches (remember $\beta_i^* = C - \alpha_i^*$):

  

- **Switch 1 (`CS1`):** $\alpha_i^* \big(1 - y_i w^{*\top} x_i - \xi_i^*\big) = 0$
    
- **Switch 2 (`CS2`):** $(C - \alpha_i^*)\,\xi_i^* = 0$
    

Think of this as just plugging the 3 possible values of $\alpha_i^* \in [0, C]$ into those two switches:

  

1. **Case A: $\alpha_i^* = 0$ (Safe point — ignored)**
    
    - Since $\alpha_i^* = 0$, $(C - \alpha_i^*) = C > 0$. So **Switch 2** forces $\xi_i^* = 0$ (no hall pass needed).
        
    - Obeying the curb with $\xi_i^* = 0$ means $y_i w^{*\top} x_i \ge 1$. Safely behind the curb, contributes $0$ to $w^*$.
        
2. **Case B: $0 < \alpha_i^* < C$ (Margin Support Vector — sitting right on the curb)**
    
    - Since $\alpha_i^* < C$, $(C - \alpha_i^*) > 0 \implies$ **Switch 2** forces $\xi_i^* = 0$.
        
    - Since $\alpha_i^* > 0 \implies$ **Switch 1** forces $1 - y_i w^{*\top} x_i - 0 = 0 \implies y_i w^{*\top} x_i = 1$ **exactly**.
        
3. **Case C: $\alpha_i^* = C$ (Danger zone — inside the road or misclassified)**
    
    - Here $(C - \alpha_i^*) = 0$, so **Switch 2** turns off ($\xi_i^*$ is free to be $> 0$).
        
    - Since $\alpha_i^* = C > 0 \implies$ **Switch 1** forces $1 - y_i w^{*\top} x_i - \xi_i^* = 0 \implies \xi_i^* = 1 - y_i w^{*\top} x_i$. Since $\xi_i^* \ge 0$, that means $y_i w^{*\top} x_i \le 1$. It is pulling on the boundary at its maximum allowed weight $C$.
        

_(Why the notes say the "Primal view" isn't symmetric: if you ONLY know a point sits right on the curb $y_i w^{*\top} x_i = 1$ with $\xi_i^* = 0$, then BOTH brackets in Switch 1 and Switch 2 are already $0$—so $\alpha_i^*$ could happen to be $0$, strictly between $0$ and $C$, or $C$. It's just a technical edge case called degeneracy.)_

  

## Summary


1. **Pick** a kernel $K(x_i, x_j)$ and a strictness knob **$C$** (via cross-validation)
2. **Solve the Dual** (a convex quadratic program with super simple box constraints $0 \le \alpha_i \le C$ →if you run projected gradient ascent, enforcing the constraint is literally just clipping $\alpha_i$ into $[0, C]$)
3. **Throw away** every training point with $\alpha_i^* = 0$. Keep only the small handful of **Support Vectors**($\alpha_i^* > 0$: points on the curb or in the danger zone)
4. **Predict** on a new point $x_{\text{test}}$ using only those Support Vectors: $\hat{y} = \text{sign}\!\left(\sum_{i \in \text{SV}} \alpha_i^* y_i\, K(x_i, x_{\text{test}})\right)$
