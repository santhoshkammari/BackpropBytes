# Linear Models

*Linear Regression · Logistic Regression · GLMs*

## Idea
A linear model is a weighted sum of features. This section shows how to find the weights, how to stop them from overfitting, and how the same core becomes logistic regression and the wider GLM family.

## Picture
```mermaid
flowchart LR
  A["Features x"] --> B["Linear score w·x + b"]
  B -->|"identity link"| C["Linear regression"]
  B -->|"logit link, sigmoid"| D["Logistic regression"]
  B -->|"log link"| E["Poisson regression"]
  C --> F["Squared loss"]
  D --> G["Log-loss"]
  F --> H["Fit: normal equation or gradient descent"]
  G --> I["Fit: iterate with GD, IRLS, L-BFGS"]
  H --> J["Regularize: Ridge L2, Lasso L1, ElasticNet"]
  I --> J
```

Linear models look too familiar to seem interesting—until someone asks *why* regularization creates sparsity or *what* normal equation does geometrically. Then gap shows. Here deep dive.

Linear models old workhorses in machine learning. Legendre and Gauss argued over least squares around 1805. Two centuries later, linear and logistic regression stay first production choices because interpretable, fast, surprisingly effective. Later models—neural networks, SVMs, tree ensembles—borrow core ideas first worked out here: loss functions, regularization, gradient-based optimization.

## What "Linear" Actually Means

Common stumbling point. "Linear model" sounds like straight line. Partly true. But "linear" in "linear regression" means model linear in *parameters*—weights being learned—not necessarily linear input-output relationship.

Model for predicting coffee shop monthly revenue:

```text
revenue = w₀ + w₁ × foot_traffic + w₂ × foot_traffic²
```

`foot_traffic²` bends curve. Relationship between foot traffic and revenue not straight line. Still linear model because weights—w₀, w₁, w₂—appear once, first power, never multiplied by other weights. Parameters enter linearly. Features can be x², log(x), sin(x), x₁ × x₂. If weights combine linearly, linear-regression toolkit still works. Closed-form solutions. Normal equation. All of it.

Distinction matters. Linear regression is much more flexible than straight line. Polynomial regression, interaction terms, basis expansions—all linear models. Boundary between "linear" and "nonlinear" is not where most people draw it.

## One Feature, One Line, One Coffee Shop

Imagine helping friend decide whether to open coffee shop on one street. We collected 12 existing shops: daily foot traffic and monthly revenue. Plot shows upward trend—noisy, but clear. More people passing by, more money. Job: turn noisy dot cloud into formula.

Simplest formula is line:

```text
revenue = w₀ + w₁ × foot_traffic
```

Two numbers. Enough. w₁ tells monthly revenue per extra pedestrian. w₀ is baseline—what shop earns with zero foot traffic. If w₁ = 15, message to friend: "Each extra person passing your door per day is worth roughly $15 a month in revenue." Hard to match that clarity with gradient-boosted ensemble.

Interpretability is not bonus. Reason linear models survive in healthcare, finance, and any domain where someone with signing authority must understand *why* model says what it says.

## The Loss: Why We Square Things

We have 12 coffee shops, 12 data points. Infinite lines can pass through noisy cloud. Need best one. Need one number measuring how wrong line is. That number is **loss**.

Standard choice: measure vertical distance between actual revenue yᵢ and predicted revenue ŷᵢ, square each distance, add them up:

```text
Loss = Σᵢ (yᵢ - ŷᵢ)²
```

Why square distances instead of absolute values? Three reasons.

First, squaring makes every error positive—over by $100 and under by $100 get same penalty. Absolute values do that too, so not decisive. Second, squaring punishes big errors harder. One prediction off by $200 adds 40,000; four predictions off by $100 add 40,000 total. Squared loss hates wild misses. Third—and main reason—squared loss makes smooth bowl-shaped surface with one bottom. Think valley with one lowest point. Start anywhere, walk downhill, reach it. Bowl shape is **convexity**. Means exactly one best answer. We'll return to bowl analogy.

Deeper reason too. Assume noise follows bell curve—a Gaussian distribution. Then minimizing squared error equals maximizing data likelihood. **Ordinary Least Squares** (OLS) and **Maximum Likelihood Estimation** (MLE) are same calculation with different labels. Legendre and Gauss figured this out around 1805. Still default.

You *could* minimize absolute errors instead—L1 loss or Least Absolute Deviations. Better with wild outliers that drag squared-error line off course. But no closed-form solution, and not differentiable at zero, so optimization gets trickier. Squared errors win for common case.

## The Normal Equation

With one feature, best line is calculus exercise: take derivative of loss with respect to w₀ and w₁, set both to zero, solve two equations. Answer drops out.

Real problems have dozens, hundreds, thousands of features. Coffee shop model might include foot traffic, neighborhood median income, distance to nearest competitor, average rent per square foot, more. With p features, model becomes:

```text
ŷ = Xw     where X is n×(p+1), w is (p+1)×1
```

X is matrix. Each row is one coffee shop. Each column is one feature, plus column of ones for intercept. Matrix-form loss is (y - Xw)ᵀ(y - Xw). Take derivative with respect to whole weight vector, set to zero, get **normal equation**:

```text
w = (XᵀX)⁻¹ Xᵀy
```

One line. Plug in data. Get exact optimal weights. No iteration. No hyperparameters. No learning rate. Elegant. Exact.

Catch: formula needs inverse of XᵀX. Matrix inversion costs O(p³). With 100 features, fine. With 100,000, not fine. Matrix also must be *invertible*. If two features are perfectly correlated—say "temperature in Celsius" and "temperature in Fahrenheit"—XᵀX becomes singular, inverse disappears. Even *near*-perfect correlation makes inversion numerically unstable: tiny data changes cause huge weight changes.

Practical note: production code should never literally compute (XᵀX)⁻¹. Libraries use QR decomposition or SVD; much more stable numerically. Formula still worth knowing because it shows structure: answer depends on XᵀX (feature-feature relationships) and Xᵀy (feature-target relationships). That structure appears everywhere.

## When the Matrix Gets Too Big: Gradient Descent

When feature count makes XᵀX inversion impractical—or data volume makes even building matrix blow memory—you need different approach. Don't solve answer in one shot. Sneak up on it.

Start with random weights. Compute error. Find direction that reduces error. Take small step. Repeat.

```text
w ← w - α · ∇Loss(w)
```

∇Loss(w) is gradient—a vector pointing toward steepest increase. Move opposite direction, downhill. α is **learning rate**, step size. Picture blindfolded in bowl-shaped valley. Feel slope under feet. Step downhill. Feel again. Repeat until bottom.

Learning rate α is first real hyperparameter. Too large: overshoot valley bottom, bounce around, maybe fly off. Too small: crawl forever. Sweet spot depends on problem. Finding it is part of craft.

Three flavors of gradient descent, defined by data used per step. **Batch gradient descent** uses all n points—accurate, expensive when n is huge. **Stochastic gradient descent** (SGD) uses one random point—fast, noisy, downhill on average. **Mini-batch gradient descent** uses random subset, usually 32 to 512 samples—cheap enough to scale, noisy enough to help. Mini-batch wins in practice.

Gradient descent needs something normal equation does not: **feature scaling**. If foot traffic ranges 50 to 3,000 and median income ranges 30,000 to 150,000, loss surface stretches into long narrow valley. Gradient points mostly along narrow axis. Convergence crawls. Standardizing each feature to zero mean and unit variance—(x - mean) / std—makes valley more like round bowl, so convergence speeds up.

## More Features, More Problems: Multicollinearity

Going from one feature to many is conceptually simple. More columns in X, more weights, same formula. But new problem appears only when it bites.

Imagine coffee shop model includes both "total square footage" and "number of seats." Highly correlated—bigger shops have more seats. Model can't decide how to split credit. It might assign w = +500 to square footage and w = -300 to seats, or w = +200 to square footage and w = 0 to seats. Predictions stay similar, but individual coefficients lose meaning. Add one data point, coefficients may flip. Predictions stable. Interpretation breaks.

**Variance Inflation Factor** (VIF) measures damage. For each feature j, regress it on all other features and compute R². Then VIF(j) = 1 / (1 - R²\_j). Above 10: serious problem. Above 5: investigate.

Fixes straightforward: drop one correlated feature, combine them into ratio (square footage per seat), or use regularization, which handles collinearity as side effect. Next build that machinery.

## Regularization: The Budget Constraint

Most important concept in this section. Ideas transfer to every model you'll use. Neural networks, SVMs, tree ensembles—all use versions of this.

Problem: add features, model gets more flexible. Training error falls. Then model starts fitting training noise—random quirks absent in new data. Test error rises. Coefficients grow large, cancel each other in elaborate ways, explain training data perfectly, generalize nowhere.

Analogy: shopping trip with fixed budget. Without budget, buy everything, including junk. With budget, prioritize. Spend on items that matter, skip rest. Regularization is budget. It limits total "weight" model can spread across features, forcing weight only where it truly helps.

Mathematically, add penalty to loss:

```text
Total Loss = Data Loss + λ × Complexity Penalty
```

λ (lambda) controls budget tightness. Large λ: tight budget, aggressive shrinkage, possible underfitting. Small λ: loose budget, weak constraint, overfitting risk. Tune with cross-validation.

### Ridge Regression (L2 Penalty)

L2 penalty charges sum of squared weights:

```text
Loss_ridge = Σ(yᵢ - ŷᵢ)² + λ Σ wⱼ²
```

Every weight gets taxed by its square. Large weights cost more; small weights cost less. Result: all coefficients shrink toward zero, but none hit exactly zero. Every feature stays, just quieter. In shopping analogy, Ridge makes expensive items even more expensive, so you buy smaller amounts of everything instead of cutting anything completely.

Ridge still has closed-form solution. Nice part:

```text
w_ridge = (XᵀX + λI)⁻¹ Xᵀy
```

Compare with original normal equation: w = (XᵀX)⁻¹ Xᵀy. Only difference is λI—lambda times identity matrix. Adding λ to diagonal of XᵀX makes matrix always invertible, even with perfectly correlated features. Regularization does two jobs: prevents overfitting *and* fixes numerical instability. Same disease underneath—model has too much freedom for given data.

### Lasso Regression (L1 Penalty)

L1 penalty charges sum of absolute weights:

```text
Loss_lasso = Σ(yᵢ - ŷᵢ)² + λ Σ |wⱼ|
```

Big difference: Lasso drives coefficients to *exactly zero*. Not approximately zero. Exactly 0.0. If 100 features exist and 8 matter, Lasso can zero out other 92. That is **automatic feature selection** built into optimization.

In shopping analogy, Lasso forces choice: buy few items or none. No "tiny amounts of everything." Commit or leave it on shelf.

Tradeoff: no closed-form solution. No one-line formula like Ridge. Lasso uses **coordinate descent**—optimize one weight at a time, hold others fixed, cycle through all weights, repeat until convergence. Each single-weight step has closed-form solution, so algorithm stays surprisingly fast.

But *why* does L1 create exact zeros while L2 does not? Answer is geometric. Picture makes it clear.

## The Geometry That Explains Sparsity

Think two-weight model. Weight space is flat plane: w₁ on one axis, w₂ on other. Unregularized loss looks like bowl on that plane. Bowl bottom—the unconstrained optimum—sits somewhere off origin.

Now add regularization constraint. Weights must stay inside "budget region" centered at origin.

For L2 (Ridge), budget region is circle. Points where w₁² + w₂² ≤ t form disc. For L1 (Lasso), budget region is diamond—rotated square. Points where |w₁| + |w₂| ≤ t form shape with sharp corners on axes.

Best regularized solution is where loss contour lines—ovals expanding from bowl bottom—first touch constraint region. Picture inflating oval from optimum until it hits shape.

Key point: oval touching circle can land anywhere on smooth boundary. Almost never on axis, so both weights stay nonzero. Oval touching diamond is much more likely to hit sharp corner. Corners sit on axes—where one coordinate is exactly zero.

Full explanation. Diamond has corners; circle does not. Corners sit on axes; axes are where weights are zero. Lasso creates sparsity because constraint geometry funnels solutions into corners. In higher dimensions, diamond becomes cross-polytope with even more corners—2p corners in p dimensions—so hitting one gets even more likely.

Still remarkable: such fundamental behavior—zero versus nonzero—comes down to sharp corners in constraint shape. Formulas alone never gave that intuition. Picture makes it stick.

## The Bayesian Secret Identity

Another way to view regularization. Useful in interviews. Connects to much larger set of ideas.

Ridge regression equals **Maximum A Posteriori** (MAP) estimation with Gaussian prior on weights. Plain language: before data, each weight is probably near zero, following bell curve centered at zero. Data can pull weights away from zero, but only as far as evidence supports. Penalty λ Σ wⱼ² is negative log of that Gaussian prior. Large λ means narrow bell curve—strong belief weights should be small. Small λ means wide bell curve—weak belief, easily moved by data.

Lasso regression is MAP estimation with **Laplace prior**—sharper distribution with more mass at zero and heavier tails. Shape encodes belief that most weights should be exactly zero, but few can be large. L1 penalty λ Σ |wⱼ| is negative log of that Laplace prior.

Choosing between Ridge and Lasso is not arbitrary L1 versus L2 choice. It states prior belief about world before seeing data. "All features contribute a little" → Ridge (Gaussian prior). "Most features irrelevant and few drive everything" → Lasso (Laplace prior).

My intuition for when Bayesian framing is practically useful is still developing. But it appears in many senior-level interviews, so keep it ready.

## ElasticNet: The Compromise

Lasso has flaw. When features are correlated—and real-world features usually are—Lasso behaves erratically. It picks one feature from correlated group, zeros out rest, and chosen feature can change if one data point changes. Ten random splits can yield ten different selected features. Bad for interpretation.

ElasticNet combines both penalties:

```text
Loss = Σ(yᵢ - ŷᵢ)² + λ[ρ Σ|wⱼ| + (1-ρ) Σwⱼ²]
```

Parameter ρ (called l1\_ratio in sklearn) controls mix. ρ = 1 gives pure Lasso. ρ = 0 gives pure Ridge. Between them, you get both benefits: L1 still creates some exact zeros, while L2 encourages correlated features to share coefficients instead of one winning randomly. Zou and Hastie called this the **grouping effect**—correlated features tend to enter or leave together.

Practical guideline: if you don't know feature correlation structure—and usually you don't at start—begin with ElasticNet at ρ = 0.5, then tune with cross-validation. Safer default than pure Ridge or pure Lasso.

## From Numbers to Yes/No: The Sigmoid

Coffee shop model predicts revenue—a number anywhere from −∞ to +∞. But question can change. Instead of "how much revenue," friend asks: "Will this shop survive its first year — yes or no?"

Output must be probability between 0 and 1. Fix is simple: take same linear combination wᵀx + b and pass it through function that squashes any real number into range (0, 1). Like dimmer switch. Linear output says how far dial turns; dimmer converts that into brightness between off (0) and full (1).

Specific function is **sigmoid**:

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

Most tutorials skip key point: sigmoid is not arbitrary pretty curve. It comes from specific assumption. Assume **log-odds** of survival are linear function of features:

```text
log(p / (1 - p)) = wᵀx + b
```

Quantity p / (1 - p) is **odds**. Odds of 3 means "three times more likely to happen than not." Log-odds range from −∞ to +∞, exactly range of linear function. Solve for p, sigmoid drops out. We did not choose shape. Math gave it.

Sigmoid derivative has useful property: σ'(z) = σ(z) · (1 − σ(z)). Derivative comes directly from function output, no extra computation. That made sigmoid popular in early neural networks—backpropagation through sigmoid layer was cheap.

At z = 0, sigmoid outputs 0.5—maximum uncertainty. At z = 5, about 0.993. At z = −5, about 0.007. Interesting transition happens roughly in [−5, 5]. Outside that, function is basically flat. Important for optimization.

That is logistic regression. Same linear core, same weights, same features—plus one extra function call converting linear score into probability. Loss, optimization, regularization—all follow from that choice.

## Log-Loss: A New Measure of Wrongness

In linear regression, we minimized squared error. Can we do same here? Technically yes. Practically terrible. Push squared error through sigmoid, loss surface becomes non-convex—bowl turns into terrain with multiple valleys and flat plateaus. Gradient descent gets lost. Blindfolded hiker can stop in wrong hollow.

Need loss function that stays convex and punishes confident wrong predictions hard. This works:

```text
L = −(1/n) Σ [yᵢ · log(pᵢ) + (1 − yᵢ) · log(1 − pᵢ)]
```

Build intuition with shop that actually survived (y = 1). Predict p = 0.99, sample loss is −log(0.99) ≈ 0.01—confident and right, almost no penalty. Predict p = 0.50, loss is −log(0.50) ≈ 0.69—uncertain, moderate penalty. Predict p = 0.01, loss is −log(0.01) ≈ 4.61—confident and wrong, massive penalty.

Logarithm makes penalty asymptotic. As predicted probability for true class approaches zero, loss shoots toward infinity. Being 99% sure and wrong costs vastly more than being 60% sure and wrong. Exactly what you want.

This loss has two names: **binary cross-entropy** and **negative log-likelihood**. Minimizing it equals maximum likelihood estimation—finding weights that make observed data most probable. Two names. Same math. Same pattern as OLS and Gaussian MLE in linear regression.

## The Decision Boundary and Odds Ratios

Initial surprise: sigmoid is not decision boundary. Decision boundary is set of points where wᵀx + b = 0. That is **hyperplane**—line in 2D, flat plane in 3D, flat surface in higher dimensions. Sigmoid takes signed distance from hyperplane and converts it into probability. Far positive side gives p ≈ 1. Far negative side gives p ≈ 0. Boundary itself gives p = 0.5.

This is why name is logistic *regression*, not logistic classification. Underlying model draws straight cut through feature space. It cannot curve around clusters. If classes are not linearly separable, logistic regression makes best straight cut it can. No more. Add polynomial or interaction features if you need curves.

Real superpower of logistic regression—and reason it dominates in regulated industries—is weight interpretation. Each coefficient has direct, measurable meaning through **odds ratios**.

One-unit increase in feature xⱼ multiplies positive-class odds by e^(wⱼ). If weight for "number of nearby competitors" is −0.4, then e^(−0.4) ≈ 0.67—each extra competitor cuts survival odds about 33%. If weight for "foot traffic (hundreds per day)" is 0.8, then e^(0.8) ≈ 2.23—each extra hundred daily pedestrians more than doubles survival odds.

Banker can understand this. Regulator can audit this. Business owner can act on this. Hard to get same precision from random forest.

Common trap: odds ≠ probability. "Doubles the odds" does NOT mean "doubles the probability." If baseline probability is 5%, doubling odds moves it to about 10%. If baseline is 40%, doubling odds moves it to about 57%. Conversion is nonlinear. Always state baseline when translating odds ratios into probabilities for stakeholders.

## Finding the Weights: Why We Must Iterate

Linear regression gave normal equation—plug in data, get answer. Logistic regression has **no closed-form solution**. Sigmoid makes gradient equations nonlinear. Set derivatives to zero, you get equations that cannot be solved algebraically. Must iterate.

Workhorse algorithms:

**Gradient descent** follows negative gradient of log-loss, stepping downhill each iteration. Scales well to large datasets. Simplest conceptually. Logistic regression loss is convex, so any local minimum is global minimum. No bad-optima worry like neural networks.

**Newton's method** uses gradient and curvature—the Hessian matrix of second derivatives—to take smarter, larger steps. It converges quadratically, so correct digits roughly double each iteration. For logistic regression, Newton's method becomes **Iteratively Reweighted Least Squares** (IRLS): each step builds weighted linear regression problem and solves it. Then weights update from current predictions, and process repeats. This connection—logistic regression optimization reducing to repeated weighted least squares—makes framework feel deeply coherent. Cost is O(p³) per iteration, so large p becomes impractical.

**L-BFGS** approximates Hessian from recent gradient information, giving most of Newton's speed with fraction of memory cost. It is sklearn's default solver. For most problems, right choice.

## The Bigger Picture: Generalized Linear Models

Took me a while to appreciate this: linear regression and logistic regression are not separate models. They are two cases of one framework: **Generalized Linear Models** (GLMs), introduced by Nelder and Wedderburn in 1972.

A GLM has three components. **Random component** specifies response distribution—Gaussian for continuous data, Bernoulli for binary outcomes, Poisson for counts. **Systematic component** is familiar linear predictor η = Xβ—a weighted sum of features. **Link function** connects them: it maps expected response value to linear predictor.

For linear regression, link function is identity: g(μ) = μ. Expected y equals linear predictor directly. For logistic regression, link is logit: g(μ) = log(μ / (1 − μ)). Log-odds equals linear predictor. For Poisson regression (modeling count data like "number of customer complaints per day"), link is log: g(μ) = log(μ).

Same framework. Same estimation machinery—IRLS works for all GLMs. Different distribution assumption, different link function. Once this clicks, meeting new GLM—gamma regression for insurance claims, negative binomial regression for overdispersed counts—is not learning whole new model. It is picking new row from table.

Link functions are not arbitrary. Each distribution in exponential family has **canonical link**—link that falls naturally out of distribution math. Identity for Gaussian, logit for Bernoulli, log for Poisson. Canonical links usually give best mathematical properties, though others are possible if problem needs them.

Favorite part of GLM framework: it took two models I treated as unrelated and showed same engine with different fuel. That changed my modeling question from "which model should I use?" to "what distribution does response follow, and what is natural link?"

## Production Realities

### Feature Scaling Is Non-Negotiable for Regularization

If foot traffic ranges from 50 to 3,000 and rent ranges from $500 to $5,000, regularizer penalizes foot-traffic coefficient unfairly—it looks larger only because units are smaller. Standardize all features before any regularized model. Use sklearn's Pipeline so scaler fits only on training data and applies consistently to test data.

### The C vs. Alpha Confusion

I still occasionally trip on sklearn's parameterization. In Ridge and Lasso, regularization strength is alpha (larger = stronger). In LogisticRegression, it is C—the *inverse* of regularization strength (larger C = weaker regularization). C = 1/λ. Convention comes from SVMs. Memorize this or tune wrong direction and wonder why model gets worse.

### Perfect Separation

If feature or feature combination perfectly predicts outcome—every shop with foot traffic above 500 survived, every one below 500 failed—the MLE does not exist. Optimizer tries to push coefficient to infinity so sigmoid outputs exactly 0 or 1. Symptoms: absurdly large coefficients, convergence warnings, NaN values. Fix: regularization (add L2 penalty to cap weights) or Firth's penalized likelihood in small-sample settings. This bites hard in rare-event production models.

### Calibration: The Hidden Superpower

When logistic regression says "this shop has a 70% chance of surviving," it means that among shops scored around 70%, roughly 70% actually survive. That is **calibration**—predicted probabilities match observed frequencies. Logistic regression gets this almost for free because it optimizes log-loss, a *proper scoring rule*.

Most other classifiers are not naturally calibrated. Random forests push probabilities toward 0.5. SVMs do not output probabilities by default. Naive Bayes gives extreme probabilities. In production—insurance pricing, medical triage, fraud thresholds—probability must mean something. Check calibration with **reliability diagram** (predicted vs. actual positive rate in bins) and **Brier score** (lower is better).

### Class Imbalance

If 95% of shops in dataset survived and 5% failed, model can predict "survives" for everything and score 95% accuracy. Useless. Clean fix is reweighting loss function:

```python
LogisticRegression(class_weight='balanced')
```

This upweights minority class proportionally. Usually better than resampling (SMOTE, etc.) for logistic regression because resampling changes data distribution, while reweighting changes loss function. Similar effect. Less leakage risk.

### Multiclass Extension

Binary logistic regression handles two classes. For K classes, **softmax regression** (multinomial logistic regression) generalizes sigmoid. Each class gets its own weight vector, and softmax converts K raw scores into K probabilities summing to 1: P(class k) = e^(zₖ) / Σⱼ e^(zⱼ). When K = 2, softmax collapses to sigmoid. Loss becomes categorical cross-entropy. Alternative is **One-vs-Rest**: train K separate binary classifiers. Simpler, but probabilities do not sum to 1. Softmax usually wins because it optimizes all decision boundaries jointly.

### Residual Diagnostics

OLS assumes linearity, independent errors, normally distributed residuals, and constant variance—the LINE assumptions. When true, OLS is **Best Linear Unbiased Estimator** (Gauss-Markov theorem). But unbiased is not always best. Small bias from regularization can buy big variance reduction and lower test error. Always plot residuals versus fitted values. Random scatter is good. Curves mean missing nonlinear relationship. Funnels mean variance not constant—use Weighted Least Squares or robust standard errors. **Cook's Distance** flags points with disproportionate influence: D > 4/n deserves investigation.

## Recall
1. Why is `revenue = w₀ + w₁ × foot_traffic + w₂ × foot_traffic²` still a linear model?
2. What does the normal equation give, and why should production code not compute (XᵀX)⁻¹ directly?
3. Why does Lasso (L1) drive weights to exactly zero while Ridge (L2) does not?
4. A logistic regression weight is −0.4. What does e^(−0.4) ≈ 0.67 tell you, and why is this not "33% lower probability"?
5. In sklearn, how does `C` in LogisticRegression differ from `alpha` in Ridge and Lasso?

<details><summary>Answers</summary>

1. "Linear" means linear in the parameters. The weights w₀, w₁, w₂ appear once, at the first power, and are never multiplied by other weights. The features themselves can bend the curve.
2. It gives the exact optimal weights, w = (XᵀX)⁻¹ Xᵀy, with no iteration and no learning rate. But inversion costs O(p³), fails when features are perfectly correlated (XᵀX becomes singular), and is numerically unstable when they are nearly correlated. Libraries use QR decomposition or SVD instead.
3. Geometry. The L1 budget region is a diamond with sharp corners on the axes, where one weight is exactly zero. The loss contours usually touch the diamond at a corner. The L2 region is a smooth circle, so the touch point almost never lies on an axis.
4. Each extra nearby competitor multiplies the survival odds by about 0.67, so it cuts the odds by about 33%. Odds are not probability: the change in probability depends on the baseline, so always state the baseline.
5. `alpha` is regularization strength (larger = stronger). `C` is the inverse of regularization strength, C = 1/λ (larger C = weaker regularization). The convention comes from SVMs.

</details>

## Related on BackpropBytes
- [Linear algebra at scale](../learn/28-linear-algebra-at-scale.html)
- [054 — Solving Systems Without Inverting Matrices](../topics/054-solving-systems-without-inverting-matrices.html)
- [131 — When Matrices Get Too Big](../topics/131-when-matrices-get-too-big.html)
- [143 — prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
