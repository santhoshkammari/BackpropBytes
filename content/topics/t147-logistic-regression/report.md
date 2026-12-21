# 147 — Logistic regression

**Part:** 04 Classical Machine Learning
**Section:** Linear, Probabilistic, Neighbor & Kernel Models
**Status:** done
**Method:** Read the existing long read, then cross-check every formula and claim against the sklearn docs, Wikipedia (logistic regression, logit, IRLS, odds ratio, GLM, cross-entropy, multinomial) and the standard textbooks (Hosmer–Lemeshow–Sturdivant, Bishop, Hastie et al.).

## What we are looking at

Linear regression predicts a number on the whole real line. Many questions do not want a number; they want a yes/no: will this loan default, is this email spam, does this shop survive its first year? The natural output is then a probability in (0, 1), not an arbitrary real.

Logistic regression is the smallest model that does this honestly. It keeps the linear core `z = wᵀx + b` and adds one squash to the interval (0, 1). Everything else (loss, fitting, regularization, interpretation) follows from that choice. It is also the classical example of a generalized linear model, so it teaches the machinery that Poisson, gamma and negative-binomial regression reuse.

## From a line to a probability: the sigmoid

The linear score `z = wᵀx + b` is unbounded: it can be −50 or +50. A probability cannot. The fix is a function that maps ℝ into (0, 1):

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

Basic facts:

- `σ(0) = 0.5`, `σ(5) ≈ 0.993`, `σ(−5) ≈ 0.007`; outside roughly [−5, 5] the curve is almost flat.
- Symmetry: `σ(−z) = 1 − σ(z)`. A score of +2 and a score of −2 give probabilities that add to 1.
- Derivative: `σ'(z) = σ(z)(1 − σ(z))`, so the slope is maximal at 0 and is 0.25 there. The derivative is read straight off the output, which is why it was cheap in early neural networks.

The name "logistic" goes back to Verhulst's work on population growth (1838–1841); the curve is also called the sigmoid or the expit.

The key point most tutorials skip: we do not choose σ because it looks nice. It is forced by an assumption about the log-odds (next section).

## Log-odds: the reason for that shape

For a probability p, the **odds** are `p / (1 − p)` ("3 to 1" means odds 3). Odds live in (0, ∞). Taking the log gives the **logit**:

```text
logit(p) = log(p / (1 − p))       range: (−∞, ∞)
```

That range is exactly the range of a linear function. So assume the log-odds are linear in the features:

```text
log(p / (1 − p)) = wᵀx + b = z
```

Solve for p: exponentiate, `p/(1−p) = eᶻ`, so `p = eᶻ/(1+eᶻ) = 1/(1+e⁻ᶻ) = σ(z)`. The sigmoid is the inverse of the logit, and it drops out of the assumption. This is why the model is called logistic *regression*: it is a regression on log-odds.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="A ruler of probabilities mapped to log-odds: p 0.01 at z about -4.6, p 0.1 at -2.2, p 0.5 at 0, p 0.9 at 2.2 and p 0.99 at 4.6. The scale is symmetric around 0.">
<text class="h" x="20" y="22">The logit ruler: p ↔ z</text>
<line class="ln" x1="60" y1="100" x2="440" y2="100"/>
<path class="ln" d="M75.4,100 V112 M166.5,100 V112 M250,100 V112 M333.5,100 V112 M424.6,100 V112"/>
<rect class="bxa" x="242" y="86" width="16" height="28" rx="2"/>
<text class="s mono" x="75.4" y="84" text-anchor="middle">0.01</text>
<text class="s mono" x="166.5" y="84" text-anchor="middle">0.1</text>
<text class="s mono ac" x="250" y="84" text-anchor="middle">0.5</text>
<text class="s mono" x="333.5" y="84" text-anchor="middle">0.9</text>
<text class="s mono" x="424.6" y="84" text-anchor="middle">0.99</text>
<text class="s m" x="75.4" y="132" text-anchor="middle">−4.6</text>
<text class="s m" x="166.5" y="132" text-anchor="middle">−2.2</text>
<text class="s m" x="250" y="132" text-anchor="middle">0</text>
<text class="s m" x="333.5" y="132" text-anchor="middle">2.2</text>
<text class="s m" x="424.6" y="132" text-anchor="middle">4.6</text>
<text class="s ac" x="250" y="160" text-anchor="middle">z = log(p / (1 − p))  ·  p = σ(z)</text>
<text class="s m" x="250" y="180" text-anchor="middle">equal steps in z are equal steps in log-odds, not in p</text>
</svg>
<figcaption>Log-odds stretch the ends of the probability scale: 0.5 sits at 0 and 0.9 and 0.1 are symmetric at ±2.2.</figcaption>
</figure>

Consequence: a one-unit change in a feature changes z by wⱼ, which changes the *log-odds* by wⱼ, i.e. multiplies the *odds* by e^{wⱼ}. That is the whole interpretation story later.

## Log-loss: a new measure of wrongness

For one example with label y ∈ {0, 1} and predicted p, the Bernoulli likelihood is

```text
P(y | x) = pʸ (1 − p)¹⁻ʸ
```

The negative log-likelihood over n examples is

```text
L = −(1/n) Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
```

This is **binary cross-entropy**, also called **log-loss**. For a true 1: p = 0.99 costs 0.01, p = 0.5 costs 0.69, p = 0.01 costs 4.61. The logarithm makes the penalty unbounded: being sure and wrong is far worse than being unsure and wrong.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="One example with label y splits into two cases: if y is 1 the probability is p and the loss is minus log p; if y is 0 the probability is 1 minus p and the loss is minus log of 1 minus p. The average over examples is binary cross-entropy.">
<defs><marker id="r147a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="20" width="140" height="36" rx="5"/>
<text x="240" y="43" text-anchor="middle">one example (x, y)</text>
<path class="ln" d="M240,56 V72 M110,72 H370"/>
<path class="ln" d="M110,72 V92" marker-end="url(#r147a)"/>
<path class="ln" d="M370,72 V92" marker-end="url(#r147a)"/>
<rect class="bxo" x="30" y="94" width="160" height="38" rx="5"/>
<text x="110" y="118" text-anchor="middle">y = 1</text>
<rect class="bx" x="290" y="94" width="160" height="38" rx="5"/>
<text x="370" y="118" text-anchor="middle">y = 0</text>
<path class="lo" d="M110,132 V156" marker-end="url(#r147a)"/>
<path class="ln" d="M370,132 V156" marker-end="url(#r147a)"/>
<rect class="bx" x="30" y="158" width="160" height="34" rx="5"/>
<text class="s" x="110" y="180" text-anchor="middle">loss = −log p</text>
<rect class="bx" x="290" y="158" width="160" height="34" rx="5"/>
<text class="s" x="370" y="180" text-anchor="middle">loss = −log(1 − p)</text>
<text class="s m" x="240" y="212" text-anchor="middle">mean over n examples = binary cross-entropy = negative log-likelihood</text>
</svg>
<figcaption>Only one term of the sum survives per example: the one that matches its label.</figcaption>
</figure>

Why not squared error? `(y − p)²` through the sigmoid is non-convex in w, and its gradient contains σ′, which vanishes exactly when the model is confidently wrong. Log-loss is the negative log-likelihood of the Bernoulli model, so it is convex: with `p = σ(Xw)`,

```text
∇L = Xᵀ(p − y) / n                 Hessian = Xᵀ W X / n,  W = diag(p(1 − p))
```

W is positive definite for 0 < p < 1, so the Hessian is positive semidefinite and the loss is convex. The gradient does not vanish at saturation: a confident wrong prediction has p − y ≈ ±1. Minimizing log-loss is maximum likelihood, the same pattern as OLS being Gaussian MLE.

Log-loss is also a **proper scoring rule**: it is minimized in expectation only by reporting the true probability. That is the seed of calibration.

## Fitting the weights

There is no closed form (unlike the normal equation). Setting the gradient to zero gives nonlinear equations in w. So we iterate:

- **Gradient descent**: `w ← w − η Xᵀ(p − y)/n`. Simple, scales to large data, needs a learning rate.
- **Newton's method**: uses the Hessian for curvature, `w ← w − (XᵀWX)⁻¹Xᵀ(p − y)`. Quadratic convergence near the optimum.
- **IRLS** (iteratively reweighted least squares) is Newton for this model: each step is a weighted least-squares fit with weights W and working response `z = Xw + W⁻¹(y − p)`. Fisher scoring and Newton coincide for the canonical logit link. Cost is O(p³) per iteration.
- **L-BFGS** approximates the Hessian from recent gradients; it is sklearn's default solver.

In sklearn (`LogisticRegression`): solvers are `lbfgs` (default), `liblinear`, `newton-cg`, `newton-cholesky`, `sag`, `saga` (the last two support L1/ElasticNet); `max_iter` defaults to 100, so a `ConvergenceWarning` usually means "scale your features or raise max_iter". The penalty strength is `C`, the *inverse* of λ: `C = 1/λ`, so larger C means weaker regularization. The convention comes from SVMs. Recent sklearn versions also accept `alpha = 1/C`.

Scaling matters for regularization (a coefficient on a small-unit feature looks big) and for the iterative solvers. Fit the scaler inside a pipeline so it only sees training data.

## The decision boundary

The sigmoid is not the boundary. The boundary is where `p = 0.5`, i.e. `z = wᵀx + b = 0`: a hyperplane (a line in 2D, a plane in 3D). The signed value z measures distance from the plane in the direction of the normal w, and σ turns it into confidence. Far on the positive side p ≈ 1; far on the negative side p ≈ 0. The model is a linear classifier with a soft, probabilistic output.

Two separate objects are often confused:

1. **The boundary** (z = 0) is learned. It is straight unless you add polynomial or interaction features.
2. **The threshold** is chosen. Predicting `ŷ = 1` when `p ≥ t` with t = 0.5 is only the default. If a false negative costs 10× a false positive (cancer screening, fraud), lower t. If a false positive is expensive (spam filter over-blocking), raise it. With 5% positives, 0.5 may be far from the best F1; tune t on validation data with the actual cost matrix.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Points of two classes split by a line. The line is z = 0, where p is 0.5. One unit of distance toward the positive side raises z, and z = 2 gives p about 0.88, z = -2 gives p about 0.12.">
<defs><marker id="r147b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r147c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Boundary z = 0, confidence grows with |z|</text>
<path class="ln" d="M60,250 H440" marker-end="url(#r147c)"/>
<path class="ln" d="M60,250 V40" marker-end="url(#r147c)"/>
<path class="la" d="M60,218.5 L440,92.5"/>
<text class="s ac" x="120" y="196">z = 0 (p = 0.5)</text>
<circle class="fo" cx="136" cy="124" r="5"/>
<circle class="fo" cx="250" cy="82" r="5"/>
<circle class="fo" cx="364" cy="61" r="5"/>
<circle class="fo" cx="212" cy="145" r="5"/>
<circle class="fa" cx="98" cy="229" r="5"/>
<circle class="fa" cx="212" cy="218.5" r="5"/>
<circle class="fa" cx="288" cy="208" r="5"/>
<circle class="fa" cx="364" cy="187" r="5"/>
<path class="la" d="M250,103.5 L231,46" marker-end="url(#r147b)"/>
<text class="s ac" x="228" y="38" text-anchor="end">z = +2 → p ≈ 0.88</text>
<path class="ln dash" d="M250,103.5 L269,161" marker-end="url(#r147c)"/>
<text class="s m" x="276" y="170">z = −2 → p ≈ 0.12</text>
<circle class="fo" cx="70" cy="271" r="4"/>
<text class="s" x="84" y="275">class 1</text>
<circle class="fa" cx="190" cy="271" r="4"/>
<text class="s" x="204" y="275">class 0</text>
<line class="la" x1="300" y1="271" x2="340" y2="271"/>
<text class="s" x="350" y="275">boundary</text>
</svg>
<figcaption>The straight line is fixed by w and b; how far a point sits from it sets the probability, not the raw feature values.</figcaption>
</figure>

Because the boundary is linear, logistic regression cannot wrap around clusters. If the classes are not close to linearly separable, add interaction or spline features, or move to trees/kernels. It will always find the best straight cut it can.

## Coefficients and odds ratios ⭐

This is why logistic regression survives in banking, insurance, medicine and anything a regulator reads.

For feature j, one unit more of xⱼ (other features fixed) adds βⱼ to z, so it multiplies the odds of the positive class by:

```text
odds ratio = ORⱼ = e^βⱼ
```

Examples with the coffee-shop model:

- β = −0.4 for nearby competitors: e^{−0.4} ≈ 0.67. Each extra competitor multiplies survival odds by 0.67, about 33% lower odds.
- β = +0.8 for foot traffic (hundreds/day): e^{0.8} ≈ 2.23. Each extra hundred pedestrians more than doubles the odds.

Three traps:

1. **Odds ≠ probability.** Doubling the odds moves 5% to about 10%, but 40% to about 57%. Always give the baseline when translating for a stakeholder.
2. **Conditional.** The odds ratio holds the *other* features fixed. With correlated features, or when a covariate is omitted, the number changes. Odds ratios are also non-collapsible: the marginal OR differs from the conditional OR even without confounding.
3. **Units.** An OR is "per unit" (or per standard deviation). Standardize features if you want to compare magnitudes across features.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Doubling the odds moves a probability from 5 percent to about 10 percent, but from 40 percent to about 57 percent. The same odds change is not the same probability change.">
<text class="h" x="20" y="24">Same change: odds × 2</text>
<rect class="bx" x="70" y="62" width="380" height="24" rx="3"/>
<rect class="bxa" x="70" y="62" width="19" height="24" rx="3"/>
<rect class="bx" x="70" y="92" width="380" height="24" rx="3"/>
<rect class="bxo" x="70" y="92" width="36.1" height="24" rx="3"/>
<text class="s" x="62" y="79" text-anchor="end">5%</text>
<text class="s ok" x="62" y="109" text-anchor="end">≈10%</text>
<text class="s m" x="444" y="79" text-anchor="end">odds 0.053</text>
<text class="s m" x="444" y="109" text-anchor="end">odds 0.105</text>
<rect class="bx" x="70" y="148" width="380" height="24" rx="3"/>
<rect class="bxa" x="70" y="148" width="152" height="24" rx="3"/>
<rect class="bx" x="70" y="178" width="380" height="24" rx="3"/>
<rect class="bxo" x="70" y="178" width="216.98" height="24" rx="3"/>
<text class="s" x="62" y="165" text-anchor="end">40%</text>
<text class="s ok" x="62" y="195" text-anchor="end">≈57%</text>
<text class="s m" x="444" y="165" text-anchor="end">odds 0.67</text>
<text class="s m" x="444" y="195" text-anchor="end">odds 1.33</text>
<text class="s m" x="70" y="228" text-anchor="middle">0%</text>
<text class="s m" x="450" y="228" text-anchor="middle">100%</text>
<text class="s m" x="260" y="228" text-anchor="middle">probability</text>
</svg>
<figcaption>An odds ratio is multiplicative on odds; its effect on probability depends on where you start.</figcaption>
</figure>

**Inference around the coefficients.** The standard error comes from the inverse of the Hessian, `SE(β) = sqrt(diag((XᵀWX)⁻¹))`. Then:

- Wald test: `z = β / SE`, with a 95% CI `β ± 1.96 SE` (exponentiate for the OR CI).
- Likelihood-ratio test: `G² = −2 log(L₀/L₁) ~ χ²(df difference)`; usually more reliable than Wald for small samples.
- Deviance `D = −2 log L`, and McFadden's pseudo-R² `1 − log L_model / log L_null` (0.2–0.4 is already a good fit, unlike OLS R²).
- AIC for comparing models, with the number of parameters as the complexity charge.

## When the fit breaks

**Perfect separation.** If a feature (or combination) perfectly predicts the label, the likelihood keeps increasing as the coefficient goes to infinity: the model wants p exactly 0 or 1 and never gets there. Symptoms: huge coefficients, giant standard errors, `ConvergenceWarning`, NaNs. This is common with rare events or small samples, and it is not a bug in the optimizer.

Fixes:

- L2 regularization (sklearn does this by default, `C = 1`): the penalty caps the weights, so the fit is finite.
- Firth's penalized likelihood (1993), which adds a Jeffreys-prior penalty `0.5 log|XᵀWX|` and reduces small-sample bias; the standard fix in clinical work.
- Fewer features, or collapsing categories.

**Small samples.** A rule of thumb is at least 10 events per variable (Peduzzi et al., 1996); below that, estimates are unstable and optimism is large.

**Multicollinearity.** Correlated features make individual coefficients and their signs unstable, even though predictions stay fine. Check VIF; drop or combine features if you care about interpretation.

## Calibration: the hidden superpower

A model is calibrated if, among cases scored around 0.7, about 70% are positive. Logistic regression is close to calibrated because it optimizes a proper scoring rule, but not automatically: regularization shrinks toward the base rate, class weights change the effective prior, and misspecified features distort it.

Check with a reliability diagram (bin predictions, plot predicted vs observed rate) and the Brier score `mean((p − y)²)` (lower is better). Fix with Platt scaling (fit a 1-D logistic on held-out scores) or isotonic regression (monotone, more flexible, needs more data) — Niculescu-Mizil and Caruana (2005) compare these. Random forests push probabilities toward the middle, SVMs do not output them by default, naive Bayes gives extreme ones; logistic regression is often the calibration layer for all of them.

## Class imbalance

With 95% positives, predicting 1 for everything gives 95% accuracy and is useless. Options:

- `class_weight='balanced'` in sklearn: it weights class k by `n_samples / (n_classes · count_k)`. This changes the loss, not the data.
- Resampling (undersample/oversample, SMOTE): changes the data distribution and risks leakage if done before the split.
- Move the threshold: often the simplest and most honest, especially when the cost matrix is known.

Careful: reweighting or resampling shifts the implied prior, so the output probabilities are no longer calibrated to the real population without correction. Report PR-AUC and recall at a fixed precision rather than accuracy.

## More than two classes

For K classes, give each class its own weight vector and use **softmax**:

```text
P(y = k | x) = e^(wₖᵀx) / Σⱼ e^(wⱼᵀx)
```

The loss becomes categorical cross-entropy. The parameters are not identifiable (adding the same vector to every wₖ changes nothing), so either fix one class at 0 or add regularization. For K = 2, softmax with w₀ = 0 reduces exactly to the sigmoid. The alternative, one-vs-rest, trains K binary models; it is simpler but its probabilities do not sum to 1 and each boundary ignores the others. In sklearn, `multi_class` is deprecated in recent versions: `lbfgs`/`newton-cg`/`sag`/`saga` use multinomial, `liblinear` uses OvR.

## In production: strengths and limits

Use logistic regression when:

- You need to explain or audit each feature (odds ratios, CIs).
- You need calibrated probabilities, not just a ranking.
- n is small or p is large (text with bag-of-words, sparse one-hot features).
- You want a strong baseline before any tree or neural model.

Do not use it alone when:

- The true signal is interaction-heavy or nonlinear (tabular data with many mixed features): gradient-boosted trees usually win on raw accuracy.
- Classes are not roughly linearly separable and feature engineering is not an option.

Monitor drift and calibration drift, not just accuracy: the coefficients can be stable while the input distribution moves, which changes the predicted probabilities. Watch for new categories, missing values, and label drift; refit on a schedule and keep the calibration check in the pipeline.

## Recall

1. Why is the sigmoid forced by the model assumption rather than chosen?
2. Write the log-loss for one example with y = 1 and explain the three reference values 0.01, 0.69 and 4.61.
3. What are the gradient and Hessian of the mean log-loss, and why does the Hessian prove convexity?
4. A coefficient is 0.8. Give the odds-ratio reading, and why it is not a probability statement.
5. What is perfect separation, and name two fixes.
6. Why is a 0.5 threshold often wrong in production?

<details><summary>Answers</summary>

1. Assume log-odds are linear: log(p/(1−p)) = wᵀx + b. Solving for p gives σ(z) = 1/(1+e⁻ᶻ); the shape is a consequence, and the inverse map is the logit link.
2. −log p. At p = 0.99 it is 0.01 (confident and right), at 0.5 it is 0.69 (max uncertainty), at 0.01 it is 4.61 (confident and wrong). The logarithm makes the last case dominate.
3. ∇L = Xᵀ(p − y)/n and ∇²L = XᵀWX/n with W = diag(p(1−p)). W is positive definite for 0 < p < 1, so the loss is convex and any local minimum is global.
4. Holding other features fixed, +1 in that feature multiplies the odds by e^{0.8} ≈ 2.23. It does not double the probability: the probability change depends on the baseline.
5. A feature or combination predicts the label perfectly, so the likelihood rises as the coefficient goes to infinity: huge coefficients, huge SEs, convergence warnings. Fixes: L2 regularization (sklearn's default) or Firth's penalized likelihood (also fewer features).
6. Because 0.5 ignores costs and prevalence. With imbalanced data or asymmetric error costs, the best threshold is usually elsewhere; tune it on validation data against the real cost matrix.

</details>

## Sources

Primary and textbook:

- Cox, D. R. (1958). The regression analysis of binary sequences. *JRSS B* 20(2), 215–242.
- Nelder, J. A. & Wedderburn, R. W. M. (1972). Generalized linear models. *JRSS A* 135(3), 370–384.
- McCullagh, P. & Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed. Chapman & Hall.
- Hosmer, D. W., Lemeshow, S. & Sturdivant, R. X. (2013). *Applied Logistic Regression*, 3rd ed. Wiley.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §4.3. Springer.
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning*, §4.4. Springer.
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika* 80(1), 27–38.
- Peduzzi, P. et al. (1996). A simulation study of the number of events per variable in logistic regression analysis. *J Clin Epidemiol* 49(12), 1373–1379.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*.
- Niculescu-Mizil, A. & Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML*.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78(1), 1–3.
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In *Frontiers in Econometrics*.

Read online (cross-checks):

- Wikipedia: [Logistic regression](https://en.wikipedia.org/wiki/Logistic_regression), [Logit](https://en.wikipedia.org/wiki/Logit), [Sigmoid function](https://en.wikipedia.org/wiki/Sigmoid_function), [Odds ratio](https://en.wikipedia.org/wiki/Odds_ratio), [Generalized linear model](https://en.wikipedia.org/wiki/Generalized_linear_model), [Cross-entropy](https://en.wikipedia.org/wiki/Cross-entropy), [Multinomial logistic regression](https://en.wikipedia.org/wiki/Multinomial_logistic_regression), [Iteratively reweighted least squares](https://en.wikipedia.org/wiki/Iteratively_reweighted_least_squares)
- scikit-learn: [LogisticRegression API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [Linear models user guide](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- Google Machine Learning Crash Course: [Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression)

## Related on BackpropBytes
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- long read: `content/book/ch05/01-linear-models.md` (logistic regression section)
