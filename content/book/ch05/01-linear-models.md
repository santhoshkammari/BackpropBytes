# Linear Models

*Linear Regression · Logistic Regression · GLMs*

## Idea
A linear model is a weighted sum of features. This section shows how to find the weights, how to stop them from overfitting, and how the same core becomes logistic regression and the wider GLM family.

## Picture
```mermaid
flowchart LR
    accTitle: Linear Models
    accDescr: Flowchart: Features x; Linear score w·x + b; Linear regression; Logistic regression; Poisson regression; Squared loss; ...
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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A noisy cloud of 12 shops with a fitted line and vertical errors. One miss of 200 squared equals four misses of 100 squared: both add 40,000."><title>A noisy cloud of 12 shops with a fitted line and vertical errors. One miss of 200 squared equals four misses of 100 squared: both add 40,000.</title><desc>Loss adds the square of each vertical miss, so one big miss of 200 costs as much as four misses of 100.</desc>
<defs><marker id="b0501an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M44,230 H264" marker-end="url(#b0501an)"/>
<path class="ln" d="M44,230 V30" marker-end="url(#b0501an)"/>
<text class="s m" x="254" y="248" text-anchor="end">foot traffic</text>
<text class="s m" x="40" y="24">revenue</text>
<line class="lw" x1="60.8" y1="188.2" x2="60.8" y2="198.8"/>
<line class="lw" x1="75.5" y1="199.6" x2="75.5" y2="188.2"/>
<line class="lw" x1="90.2" y1="165.4" x2="90.2" y2="177.6"/>
<line class="lw" x1="104.9" y1="182.5" x2="104.9" y2="166.9"/>
<line class="lw" x1="119.6" y1="142.6" x2="119.6" y2="156.3"/>
<line class="lw" x1="134.3" y1="159.7" x2="134.3" y2="145.6"/>
<line class="lw" x1="149" y1="123.6" x2="149" y2="135"/>
<line class="lw" x1="163.7" y1="142.6" x2="163.7" y2="124.4"/>
<line class="lw" x1="178.4" y1="98.9" x2="178.4" y2="113.7"/>
<line class="lw" x1="193.1" y1="117.9" x2="193.1" y2="103.1"/>
<line class="lw" x1="207.8" y1="76.1" x2="207.8" y2="92.4"/>
<line class="lw" x1="224.6" y1="93.2" x2="224.6" y2="80.3"/>
<path class="la" d="M48.2,208 L241.4,68.1"/>
<circle class="fm" cx="60.8" cy="188.2" r="3.5"/>
<circle class="fm" cx="75.5" cy="199.6" r="3.5"/>
<circle class="fm" cx="90.2" cy="165.4" r="3.5"/>
<circle class="fm" cx="104.9" cy="182.5" r="3.5"/>
<circle class="fm" cx="119.6" cy="142.6" r="3.5"/>
<circle class="fm" cx="134.3" cy="159.7" r="3.5"/>
<circle class="fm" cx="149" cy="123.6" r="3.5"/>
<circle class="fm" cx="163.7" cy="142.6" r="3.5"/>
<circle class="fm" cx="178.4" cy="98.9" r="3.5"/>
<circle class="fm" cx="193.1" cy="117.9" r="3.5"/>
<circle class="fm" cx="207.8" cy="76.1" r="3.5"/>
<circle class="fm" cx="224.6" cy="93.2" r="3.5"/>
<text class="s ac" x="241.4" y="60.1" text-anchor="end">ŷ = w₀ + w₁x</text>
<text class="s m" x="44" y="262">Each short bar is one error yᵢ − ŷᵢ.</text>
<text class="s ac" x="44" y="280">Loss = Σ (yᵢ − ŷᵢ)²</text>
<text class="s" x="282" y="30">Squares punish big misses</text>
<rect class="bxw" x="282" y="46" width="60" height="60" rx="0"/>
<text class="s" x="356" y="68">1 miss of 200</text>
<text class="s wa" x="356" y="86">200² = 40,000</text>
<rect class="bx" x="282" y="126" width="30" height="30" rx="0"/>
<rect class="bx" x="314" y="126" width="30" height="30" rx="0"/>
<rect class="bx" x="282" y="158" width="30" height="30" rx="0"/>
<rect class="bx" x="314" y="158" width="30" height="30" rx="0"/>
<text class="s" x="356" y="150">4 misses of 100</text>
<text class="s m" x="356" y="168">4 × 100²</text>
<text class="s m" x="356" y="184">= 40,000</text>
<text class="s m" x="282" y="222">Side = error size,</text>
<text class="s m" x="282" y="238">area = its loss.</text>
</svg>
<figcaption>Loss adds the square of each vertical miss, so one big miss of 200 costs as much as four misses of 100.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Shapes in the normal equation for 12 shops and 4 columns: X transpose times X is 4 by 4, X transpose times y is 4 by 1, and w is 4 by 1."><title>Shapes in the normal equation for 12 shops and 4 columns: X transpose times X is 4 by 4, X transpose times y is 4 by 1, and w is 4 by 1.</title><desc>XᵀX is a small square of feature-feature sums and Xᵀy holds feature-target sums; inverting the square costs O(p³).</desc>
<text class="s m" x="20" y="22">n = 12 shops, p + 1 = 4 columns (ones + 3 features)</text>
<rect class="bxa" x="20" y="80" width="120" height="40" rx="0"/>
<line class="gr" x1="30" y1="80" x2="30" y2="120"/>
<line class="gr" x1="40" y1="80" x2="40" y2="120"/>
<line class="gr" x1="50" y1="80" x2="50" y2="120"/>
<line class="gr" x1="60" y1="80" x2="60" y2="120"/>
<line class="gr" x1="70" y1="80" x2="70" y2="120"/>
<line class="gr" x1="80" y1="80" x2="80" y2="120"/>
<line class="gr" x1="90" y1="80" x2="90" y2="120"/>
<line class="gr" x1="100" y1="80" x2="100" y2="120"/>
<line class="gr" x1="110" y1="80" x2="110" y2="120"/>
<line class="gr" x1="120" y1="80" x2="120" y2="120"/>
<line class="gr" x1="130" y1="80" x2="130" y2="120"/>
<line class="gr" x1="20" y1="90" x2="140" y2="90"/>
<line class="gr" x1="20" y1="100" x2="140" y2="100"/>
<line class="gr" x1="20" y1="110" x2="140" y2="110"/>
<text x="80" y="140" text-anchor="middle">Xᵀ</text>
<text class="s m" x="80" y="156" text-anchor="middle">4 × 12</text>
<text x="156" y="105" text-anchor="middle">×</text>
<rect class="bxa" x="176" y="40" width="40" height="120" rx="0"/>
<rect class="bxo" x="176" y="40" width="10" height="120" rx="0"/>
<line class="gr" x1="186" y1="40" x2="186" y2="160"/>
<line class="gr" x1="196" y1="40" x2="196" y2="160"/>
<line class="gr" x1="206" y1="40" x2="206" y2="160"/>
<line class="gr" x1="176" y1="50" x2="216" y2="50"/>
<line class="gr" x1="176" y1="60" x2="216" y2="60"/>
<line class="gr" x1="176" y1="70" x2="216" y2="70"/>
<line class="gr" x1="176" y1="80" x2="216" y2="80"/>
<line class="gr" x1="176" y1="90" x2="216" y2="90"/>
<line class="gr" x1="176" y1="100" x2="216" y2="100"/>
<line class="gr" x1="176" y1="110" x2="216" y2="110"/>
<line class="gr" x1="176" y1="120" x2="216" y2="120"/>
<line class="gr" x1="176" y1="130" x2="216" y2="130"/>
<line class="gr" x1="176" y1="140" x2="216" y2="140"/>
<line class="gr" x1="176" y1="150" x2="216" y2="150"/>
<text x="196" y="176" text-anchor="middle">X</text>
<text class="s m" x="196" y="192" text-anchor="middle">12 × 4</text>
<text x="236" y="105" text-anchor="middle">=</text>
<rect class="bxo" x="256" y="80" width="40" height="40" rx="0"/>
<line class="gr" x1="266" y1="80" x2="266" y2="120"/>
<line class="gr" x1="276" y1="80" x2="276" y2="120"/>
<line class="gr" x1="286" y1="80" x2="286" y2="120"/>
<line class="gr" x1="256" y1="90" x2="296" y2="90"/>
<line class="gr" x1="256" y1="100" x2="296" y2="100"/>
<line class="gr" x1="256" y1="110" x2="296" y2="110"/>
<text x="276" y="140" text-anchor="middle">XᵀX</text>
<text class="s m" x="276" y="156" text-anchor="middle">4 × 4</text>
<text class="s" x="316" y="92">feature-feature</text>
<text class="s m" x="316" y="108">relationships</text>
<rect class="bxa" x="20" y="268" width="120" height="40" rx="0"/>
<line class="gr" x1="30" y1="268" x2="30" y2="308"/>
<line class="gr" x1="40" y1="268" x2="40" y2="308"/>
<line class="gr" x1="50" y1="268" x2="50" y2="308"/>
<line class="gr" x1="60" y1="268" x2="60" y2="308"/>
<line class="gr" x1="70" y1="268" x2="70" y2="308"/>
<line class="gr" x1="80" y1="268" x2="80" y2="308"/>
<line class="gr" x1="90" y1="268" x2="90" y2="308"/>
<line class="gr" x1="100" y1="268" x2="100" y2="308"/>
<line class="gr" x1="110" y1="268" x2="110" y2="308"/>
<line class="gr" x1="120" y1="268" x2="120" y2="308"/>
<line class="gr" x1="130" y1="268" x2="130" y2="308"/>
<line class="gr" x1="20" y1="278" x2="140" y2="278"/>
<line class="gr" x1="20" y1="288" x2="140" y2="288"/>
<line class="gr" x1="20" y1="298" x2="140" y2="298"/>
<text x="80" y="328" text-anchor="middle">Xᵀ</text>
<text class="s m" x="80" y="344" text-anchor="middle">4 × 12</text>
<text x="156" y="293" text-anchor="middle">×</text>
<rect class="bxa" x="191" y="228" width="10" height="120" rx="0"/>
<line class="gr" x1="191" y1="238" x2="201" y2="238"/>
<line class="gr" x1="191" y1="248" x2="201" y2="248"/>
<line class="gr" x1="191" y1="258" x2="201" y2="258"/>
<line class="gr" x1="191" y1="268" x2="201" y2="268"/>
<line class="gr" x1="191" y1="278" x2="201" y2="278"/>
<line class="gr" x1="191" y1="288" x2="201" y2="288"/>
<line class="gr" x1="191" y1="298" x2="201" y2="298"/>
<line class="gr" x1="191" y1="308" x2="201" y2="308"/>
<line class="gr" x1="191" y1="318" x2="201" y2="318"/>
<line class="gr" x1="191" y1="328" x2="201" y2="328"/>
<line class="gr" x1="191" y1="338" x2="201" y2="338"/>
<text x="196" y="364" text-anchor="middle">y</text>
<text class="s m" x="216" y="364">12 × 1</text>
<text x="236" y="293" text-anchor="middle">=</text>
<rect class="bxo" x="256" y="268" width="10" height="40" rx="0"/>
<line class="gr" x1="256" y1="278" x2="266" y2="278"/>
<line class="gr" x1="256" y1="288" x2="266" y2="288"/>
<line class="gr" x1="256" y1="298" x2="266" y2="298"/>
<text x="276" y="290">Xᵀy</text>
<text class="s m" x="276" y="306">4 × 1</text>
<text class="s" x="326" y="290">feature-target</text>
<text class="s m" x="326" y="306">relationships</text>
<line class="gr" x1="20" y1="216" x2="470" y2="216"/>
<text class="s m" x="20" y="206">Shaded column of X: the ones for the intercept.</text>
<rect class="bxw" x="316" y="336" width="154" height="40" rx="5"/>
<text class="s wa" x="393" y="352" text-anchor="middle">(XᵀX)⁻¹: O(p³)</text>
<text class="s m" x="393" y="368" text-anchor="middle">singular if collinear</text>
</svg>
<figcaption>XᵀX is a small square of feature-feature sums and Xᵀy holds feature-target sums; inverting the square costs O(p³).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: unscaled features give a long narrow valley and gradient descent zigzags. Right: standardized features give a round bowl and the path goes almost straight to the bottom."><title>Left: unscaled features give a long narrow valley and gradient descent zigzags. Right: standardized features give a round bowl and the path goes almost straight to the bottom.</title><desc>Without scaling the valley is long and narrow and steps zigzag; after standardizing it is round and steps head straight down.</desc>
<defs><marker id="b0501co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0501cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">Unscaled</text>
<text class="s m" x="120" y="42" text-anchor="middle">long narrow valley</text>
<ellipse class="ln" cx="120" cy="140" rx="100" ry="26"/>
<ellipse class="ln" cx="120" cy="140" rx="70" ry="18.2"/>
<ellipse class="ln" cx="120" cy="140" rx="40" ry="10.4"/>
<circle class="fo" cx="120" cy="140" r="4"/>
<text class="h" x="360" y="24" text-anchor="middle">Standardized</text>
<text class="s m" x="360" y="42" text-anchor="middle">round bowl</text>
<ellipse class="ln" cx="360" cy="140" rx="70" ry="60"/>
<ellipse class="ln" cx="360" cy="140" rx="49" ry="42"/>
<ellipse class="ln" cx="360" cy="140" rx="28" ry="24"/>
<circle class="fo" cx="360" cy="140" r="4"/>
<path class="lw" d="M32,118 L52,162 L72,122 L90,157 L106,128 L118,150 L120,142" marker-end="url(#b0501cw)"/>
<text class="s wa" x="120" y="220" text-anchor="middle">many steps, slow</text>
<path class="lo" d="M302,92 L352,134" marker-end="url(#b0501co)"/>
<text class="s ok" x="360" y="220" text-anchor="middle">few steps, fast</text>
<line class="gr" x1="240" y1="20" x2="240" y2="230"/>
<text class="s" x="240" y="256" text-anchor="middle">Standardize each feature: (x − mean) / std</text>
</svg>
<figcaption>Without scaling the valley is long and narrow and steps zigzag; after standardizing it is round and steps head straight down.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two weight planes. Loss ovals grow from the best-fit point. They first touch the L1 diamond at its top corner, where w1 is zero, and touch the L2 circle at a smooth point where both weights are nonzero."><title>Two weight planes. Loss ovals grow from the best-fit point. They first touch the L1 diamond at its top corner, where w1 is zero, and touch the L2 circle at a smooth point where both weights are nonzero.</title><desc>Loss ovals first touch the diamond at a corner on an axis (a weight is exactly 0); they touch the circle at a smooth point (no zeros).</desc>
<defs><marker id="b0501dn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">L1 (Lasso): diamond</text>
<path class="ln" d="M25.0,190.7 H215.0" marker-end="url(#b0501dn)"/>
<path class="ln" d="M84.1,245.6 V64.0" marker-end="url(#b0501dn)"/>
<text class="s m" x="215" y="208.7" text-anchor="end">w₁</text>
<text class="s m" x="92.1" y="68">w₂</text>
<polygon class="bxa" points="126.3,190.7 84.1,148.5 41.9,190.7 84.1,232.9"/>
<ellipse class="lw" cx="139.0" cy="118.9" rx="69.0" ry="48.8"/>
<ellipse class="ln dash" cx="139.0" cy="118.9" rx="46.3" ry="32.7"/>
<ellipse class="ln dash" cx="139.0" cy="118.9" rx="23.9" ry="16.9"/>
<circle class="fm" cx="139" cy="118.9" r="3.5"/>
<circle class="fo" cx="84.1" cy="148.5" r="5"/>
<text class="h" x="360" y="22" text-anchor="middle">L2 (Ridge): circle</text>
<path class="ln" d="M265.0,190.7 H455.0" marker-end="url(#b0501dn)"/>
<path class="ln" d="M324.1,245.6 V64.0" marker-end="url(#b0501dn)"/>
<text class="s m" x="455" y="208.7" text-anchor="end">w₁</text>
<text class="s m" x="332.1" y="68">w₂</text>
<circle class="bxa" cx="324.1" cy="190.7" r="42.2"/>
<ellipse class="lw" cx="379.0" cy="118.9" rx="60.0" ry="42.5"/>
<ellipse class="ln dash" cx="379.0" cy="118.9" rx="40.3" ry="28.5"/>
<ellipse class="ln dash" cx="379.0" cy="118.9" rx="20.8" ry="14.7"/>
<circle class="fm" cx="379" cy="118.9" r="3.5"/>
<circle class="fo" cx="343.5" cy="153.2" r="5"/>
<text class="s ok" x="120" y="290" text-anchor="middle">touch at corner: w₁ = 0</text>
<text class="s" x="360" y="290" text-anchor="middle">touch on curve: w₁, w₂ ≠ 0</text>
<text class="s m" x="240" y="44" text-anchor="middle">● best fit (no penalty)</text>
</svg>
<figcaption>Loss ovals first touch the diamond at a corner on an axis (a weight is exactly 0); they touch the circle at a smooth point (no zeros).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Sigmoid curve from z equals minus 7 to 7. It gives 0.007 at minus 5, 0.5 at 0, and 0.993 at 5, and is almost flat outside minus 5 to 5."><title>Sigmoid curve from z equals minus 7 to 7. It gives 0.007 at minus 5, 0.5 at 0, and 0.993 at 5, and is almost flat outside minus 5 to 5.</title><desc>The sigmoid squashes any score z into (0, 1); almost all of the change happens between z = −5 and z = 5.</desc>
<defs><marker id="b0501en" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="107.1" y="30" width="285.8" height="190" rx="0"/>
<path class="ln" d="M50,220 H460" marker-end="url(#b0501en)"/>
<path class="ln" d="M50,220 V20" marker-end="url(#b0501en)"/>
<text class="s m" x="46" y="14">σ(z)</text>
<line class="gr dash" x1="50" y1="125" x2="450" y2="125"/>
<line class="gr dash" x1="50" y1="30" x2="450" y2="30"/>
<text class="s m" x="44" y="34" text-anchor="end">1</text>
<text class="s m" x="44" y="129" text-anchor="end">0.5</text>
<text class="s m" x="44" y="224" text-anchor="end">0</text>
<path class="la" d="M50,219.8 L55,219.8 L60,219.8 L65,219.7 L70,219.7 L75,219.6 L80,219.5 L85,219.4 L90,219.3 L95,219.2 L100,219 L105,218.8 L110,218.6 L115,218.3 L120,218 L125,217.6 L130,217.2 L135,216.7 L140,216 L145,215.3 L150,214.4 L155,213.4 L160,212.2 L165,210.8 L170,209.1 L175,207.2 L180,204.9 L185,202.3 L190,199.3 L195,195.8 L200,191.9 L205,187.4 L210,182.4 L215,176.9 L220,170.7 L225,164.1 L230,157 L235,149.4 L240,141.5 L245,133.3 L250,125 L255,116.7 L260,108.5 L265,100.6 L270,93 L275,85.9 L280,79.3 L285,73.1 L290,67.6 L295,62.6 L300,58.1 L305,54.2 L310,50.7 L315,47.7 L320,45.1 L325,42.8 L330,40.9 L335,39.2 L340,37.8 L345,36.6 L350,35.6 L355,34.7 L360,34 L365,33.3 L370,32.8 L375,32.4 L380,32 L385,31.7 L390,31.4 L395,31.2 L400,31 L405,30.8 L410,30.7 L415,30.6 L420,30.5 L425,30.4 L430,30.3 L435,30.3 L440,30.2 L445,30.2 L450,30.2"/>
<circle class="fo" cx="107.1" cy="218.7" r="4"/>
<text class="s ok" x="113.1" y="208.7">0.007</text>
<circle class="fo" cx="250" cy="125" r="4"/>
<text class="s ok" x="258" y="129">0.5</text>
<circle class="fo" cx="392.9" cy="31.3" r="4"/>
<text class="s ok" x="384.9" y="47.3" text-anchor="end">0.993</text>
<text class="s m" x="107.1" y="238" text-anchor="middle">−5</text>
<text class="s m" x="250" y="238" text-anchor="middle">0</text>
<text class="s m" x="392.9" y="238" text-anchor="middle">5</text>
<text class="s m" x="250" y="258" text-anchor="middle">z = wᵀx + b; shaded: where it changes</text>
</svg>
<figcaption>The sigmoid squashes any score z into (0, 1); almost all of the change happens between z = −5 and z = 5.</figcaption>
</figure>

That is logistic regression. Same linear core, same weights, same features—plus one extra function call converting linear score into probability. Loss, optimization, regularization—all follow from that choice.

## Log-Loss: A New Measure of Wrongness

In linear regression, we minimized squared error. Can we do same here? Technically yes. Practically terrible. Push squared error through sigmoid, loss surface becomes non-convex—bowl turns into terrain with multiple valleys and flat plateaus. Gradient descent gets lost. Blindfolded hiker can stop in wrong hollow.

Need loss function that stays convex and punishes confident wrong predictions hard. This works:

```text
L = −(1/n) Σ [yᵢ · log(pᵢ) + (1 − yᵢ) · log(1 − pᵢ)]
```

Build intuition with shop that actually survived (y = 1). Predict p = 0.99, sample loss is −log(0.99) ≈ 0.01—confident and right, almost no penalty. Predict p = 0.50, loss is −log(0.50) ≈ 0.69—uncertain, moderate penalty. Predict p = 0.01, loss is −log(0.01) ≈ 4.61—confident and wrong, massive penalty.

Logarithm makes penalty asymptotic. As predicted probability for true class approaches zero, loss shoots toward infinity. Being 99% sure and wrong costs vastly more than being 60% sure and wrong. Exactly what you want.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Log-loss for a true label of 1, minus log p, against predicted p. It is 0.01 at p 0.99, 0.69 at p 0.5, and 4.61 at p 0.01, rising toward infinity as p goes to 0."><title>Log-loss for a true label of 1, minus log p, against predicted p. It is 0.01 at p 0.99, 0.69 at p 0.5, and 4.61 at p 0.01, rising toward infinity as p goes to 0.</title><desc>For a true 1, the loss −log(p) is near zero when confident and right, and shoots up when confident and wrong.</desc>
<defs><marker id="b0501fn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,220 H460" marker-end="url(#b0501fn)"/>
<path class="ln" d="M50,220 V20" marker-end="url(#b0501fn)"/>
<text class="s m" x="46" y="14">loss</text>
<path class="lw" d="M52.7,30.3 L56,60.6 L59.3,77.2 L62.7,88.8 L66,97.6 L69.3,104.8 L72.6,110.8 L75.9,116 L79.2,120.5 L82.5,124.6 L85.8,128.3 L89.1,131.7 L92.4,134.8 L95.8,137.6 L99.1,140.3 L102.4,142.7 L105.7,145.1 L109,147.3 L112.3,149.3 L115.6,151.3 L118.9,153.2 L122.2,155 L125.6,156.7 L128.9,158.3 L132.2,159.9 L135.5,161.4 L138.8,162.8 L142.1,164.2 L145.4,165.5 L148.7,166.8 L152,168.1 L155.4,169.3 L158.7,170.5 L162,171.6 L165.3,172.7 L168.6,173.8 L171.9,174.8 L175.2,175.9 L178.5,176.9 L181.8,177.8 L185.1,178.8 L188.5,179.7 L191.8,180.6 L195.1,181.5 L198.4,182.3 L201.7,183.2 L205,184 L208.3,184.8 L211.6,185.6 L214.9,186.3 L218.3,187.1 L221.6,187.8 L224.9,188.6 L228.2,189.3 L231.5,190 L234.8,190.7 L238.1,191.3 L241.4,192 L244.7,192.6 L248,193.3 L251.4,193.9 L254.7,194.5 L258,195.1 L261.3,195.7 L264.6,196.3 L267.9,196.9 L271.2,197.5 L274.5,198.1 L277.8,198.6 L281.2,199.2 L284.5,199.7 L287.8,200.2 L291.1,200.8 L294.4,201.3 L297.7,201.8 L301,202.3 L304.3,202.8 L307.6,203.3 L311,203.8 L314.3,204.2 L317.6,204.7 L320.9,205.2 L324.2,205.7 L327.5,206.1 L330.8,206.6 L334.1,207 L337.4,207.4 L340.7,207.9 L344.1,208.3 L347.4,208.7 L350.7,209.2 L354,209.6 L357.3,210 L360.6,210.4 L363.9,210.8 L367.2,211.2 L370.5,211.6 L373.9,212 L377.2,212.4 L380.5,212.7 L383.8,213.1 L387.1,213.5 L390.4,213.9 L393.7,214.2 L397,214.6 L400.3,215 L403.7,215.3 L407,215.7 L410.3,216 L413.6,216.4 L416.9,216.7 L420.2,217.1 L423.5,217.4 L426.8,217.7 L430.1,218.1 L433.4,218.4 L436.8,218.7 L440.1,219 L443.4,219.4 L446.7,219.7 L450,220"/>
<circle class="fa" cx="54" cy="45" r="4"/>
<text class="s" x="64" y="49">4.61: sure and wrong</text>
<circle class="fa" cx="250" cy="193.7" r="4"/>
<text class="s" x="258" y="185.7">0.69: unsure</text>
<circle class="fa" cx="446" cy="219.6" r="4"/>
<text class="s" x="440" y="209.6" text-anchor="end">0.01</text>
<text class="s m" x="50" y="238" text-anchor="middle">0</text>
<text class="s m" x="250" y="238" text-anchor="middle">0.5</text>
<text class="s m" x="450" y="238" text-anchor="middle">1</text>
<text class="s m" x="44" y="34" text-anchor="end">5</text>
<text class="s m" x="44" y="224" text-anchor="end">0</text>
<text class="s m" x="250" y="258" text-anchor="middle">x: predicted p for the true class (y = 1)</text>
</svg>
<figcaption>For a true 1, the loss −log(p) is near zero when confident and right, and shoots up when confident and wrong.</figcaption>
</figure>

This loss has two names: **binary cross-entropy** and **negative log-likelihood**. Minimizing it equals maximum likelihood estimation—finding weights that make observed data most probable. Two names. Same math. Same pattern as OLS and Gaussian MLE in linear regression.

## The Decision Boundary and Odds Ratios

Initial surprise: sigmoid is not decision boundary. Decision boundary is set of points where wᵀx + b = 0. That is **hyperplane**—line in 2D, flat plane in 3D, flat surface in higher dimensions. Sigmoid takes signed distance from hyperplane and converts it into probability. Far positive side gives p ≈ 1. Far negative side gives p ≈ 0. Boundary itself gives p = 0.5.

This is why name is logistic *regression*, not logistic classification. Underlying model draws straight cut through feature space. It cannot curve around clusters. If classes are not linearly separable, logistic regression makes best straight cut it can. No more. Add polynomial or interaction features if you need curves.

Real superpower of logistic regression—and reason it dominates in regulated industries—is weight interpretation. Each coefficient has direct, measurable meaning through **odds ratios**.

One-unit increase in feature xⱼ multiplies positive-class odds by e^(wⱼ). If weight for "number of nearby competitors" is −0.4, then e^(−0.4) ≈ 0.67—each extra competitor cuts survival odds about 33%. If weight for "foot traffic (hundreds per day)" is 0.8, then e^(0.8) ≈ 2.23—each extra hundred daily pedestrians more than doubles survival odds.

Banker can understand this. Regulator can audit this. Business owner can act on this. Hard to get same precision from random forest.

Common trap: odds ≠ probability. "Doubles the odds" does NOT mean "doubles the probability." If baseline probability is 5%, doubling odds moves it to about 10%. If baseline is 40%, doubling odds moves it to about 57%. Conversion is nonlinear. Always state baseline when translating odds ratios into probabilities for stakeholders.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Doubling the odds moves probability from 5 percent to about 10 percent, but from 40 percent to about 57 percent."><title>Doubling the odds moves probability from 5 percent to about 10 percent, but from 40 percent to about 57 percent.</title><desc>Doubling the odds is not doubling the probability: the move depends on the baseline.</desc>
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
<figcaption>Doubling the odds is not doubling the probability: the move depends on the baseline.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="One linear predictor eta feeds three GLMs. Identity link gives any real mean, logit link gives a mean between 0 and 1, log link gives a positive mean."><title>One linear predictor eta feeds three GLMs. Identity link gives any real mean, logit link gives a mean between 0 and 1, log link gives a positive mean.</title><desc>One linear predictor η = Xβ; the link decides what range the mean μ can take.</desc>
<defs><marker id="b0501ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="120" width="92" height="50" rx="5"/>
<text x="56" y="141.9" text-anchor="middle">η = Xβ</text>
<text class="s m" x="56" y="158.2" text-anchor="middle">any number</text>
<text class="s m" x="184" y="26" text-anchor="middle">distribution, link</text>
<text class="s m" x="316" y="26" text-anchor="middle">shape of μ</text>
<text class="s m" x="422" y="26" text-anchor="middle">μ range</text>
<path class="la" d="M102,145 C118,145 114,71 128,71" marker-end="url(#b0501ha)"/>
<rect class="bx" x="130" y="40" width="116" height="62" rx="5"/>
<text x="188" y="59.9" text-anchor="middle">Gaussian</text>
<text class="s m" x="188" y="76.2" text-anchor="middle">identity link</text>
<text class="s ac" x="188" y="92.2" text-anchor="middle">μ = η</text>
<rect class="bx" x="264" y="46" width="106" height="50" rx="2"/>
<path class="la" d="M264,96 L265.3,95.4 L266.6,94.8 L268,94.1 L269.3,93.5 L270.6,92.9 L271.9,92.2 L273.3,91.6 L274.6,91 L275.9,90.4 L277.2,89.8 L278.6,89.1 L279.9,88.5 L281.2,87.9 L282.6,87.2 L283.9,86.6 L285.2,86 L286.5,85.4 L287.9,84.8 L289.2,84.1 L290.5,83.5 L291.8,82.9 L293.1,82.2 L294.5,81.6 L295.8,81 L297.1,80.4 L298.4,79.8 L299.8,79.1 L301.1,78.5 L302.4,77.9 L303.8,77.2 L305.1,76.6 L306.4,76 L307.7,75.4 L309.1,74.8 L310.4,74.1 L311.7,73.5 L313,72.9 L314.4,72.2 L315.7,71.6 L317,71 L318.3,70.4 L319.6,69.8 L321,69.1 L322.3,68.5 L323.6,67.9 L324.9,67.2 L326.3,66.6 L327.6,66 L328.9,65.4 L330.2,64.8 L331.6,64.1 L332.9,63.5 L334.2,62.9 L335.6,62.2 L336.9,61.6 L338.2,61 L339.5,60.4 L340.9,59.8 L342.2,59.1 L343.5,58.5 L344.8,57.9 L346.1,57.2 L347.5,56.6 L348.8,56 L350.1,55.4 L351.4,54.8 L352.8,54.1 L354.1,53.5 L355.4,52.9 L356.8,52.2 L358.1,51.6 L359.4,51 L360.7,50.4 L362.1,49.8 L363.4,49.1 L364.7,48.5 L366,47.9 L367.4,47.3 L368.7,46.6 L370,46"/>
<text class="s ok" x="422" y="76" text-anchor="middle">any real</text>
<path class="la" d="M102,145 C118,145 114,153 128,153" marker-end="url(#b0501ha)"/>
<rect class="bx" x="130" y="122" width="116" height="62" rx="5"/>
<text x="188" y="141.9" text-anchor="middle">Bernoulli</text>
<text class="s m" x="188" y="158.2" text-anchor="middle">logit link</text>
<text class="s ac" x="188" y="174.2" text-anchor="middle">μ = σ(η)</text>
<rect class="bx" x="264" y="128" width="106" height="50" rx="2"/>
<path class="la" d="M264,177.6 L265.3,177.5 L266.6,177.5 L268,177.4 L269.3,177.3 L270.6,177.3 L271.9,177.2 L273.3,177.1 L274.6,176.9 L275.9,176.8 L277.2,176.7 L278.6,176.5 L279.9,176.3 L281.2,176.1 L282.6,175.9 L283.9,175.6 L285.2,175.3 L286.5,175 L287.9,174.7 L289.2,174.3 L290.5,173.8 L291.8,173.4 L293.1,172.8 L294.5,172.2 L295.8,171.6 L297.1,170.9 L298.4,170.1 L299.8,169.3 L301.1,168.4 L302.4,167.5 L303.8,166.4 L305.1,165.3 L306.4,164.2 L307.7,162.9 L309.1,161.6 L310.4,160.3 L311.7,158.9 L313,157.5 L314.4,156 L315.7,154.5 L317,153 L318.3,151.5 L319.6,150 L321,148.5 L322.3,147.1 L323.6,145.7 L324.9,144.4 L326.3,143.1 L327.6,141.8 L328.9,140.7 L330.2,139.6 L331.6,138.5 L332.9,137.6 L334.2,136.7 L335.6,135.9 L336.9,135.1 L338.2,134.4 L339.5,133.8 L340.9,133.2 L342.2,132.6 L343.5,132.2 L344.8,131.7 L346.1,131.3 L347.5,131 L348.8,130.7 L350.1,130.4 L351.4,130.1 L352.8,129.9 L354.1,129.7 L355.4,129.5 L356.8,129.3 L358.1,129.2 L359.4,129.1 L360.7,128.9 L362.1,128.8 L363.4,128.7 L364.7,128.7 L366,128.6 L367.4,128.5 L368.7,128.5 L370,128.4"/>
<text class="s ok" x="422" y="158" text-anchor="middle">0 to 1</text>
<path class="la" d="M102,145 C118,145 114,235 128,235" marker-end="url(#b0501ha)"/>
<rect class="bx" x="130" y="204" width="116" height="62" rx="5"/>
<text x="188" y="223.9" text-anchor="middle">Poisson</text>
<text class="s m" x="188" y="240.2" text-anchor="middle">log link</text>
<text class="s ac" x="188" y="256.2" text-anchor="middle">μ = e^η</text>
<rect class="bx" x="264" y="210" width="106" height="50" rx="2"/>
<path class="la" d="M264,259.9 L265.3,259.9 L266.6,259.9 L268,259.8 L269.3,259.8 L270.6,259.8 L271.9,259.8 L273.3,259.8 L274.6,259.8 L275.9,259.8 L277.2,259.7 L278.6,259.7 L279.9,259.7 L281.2,259.7 L282.6,259.6 L283.9,259.6 L285.2,259.6 L286.5,259.6 L287.9,259.5 L289.2,259.5 L290.5,259.4 L291.8,259.4 L293.1,259.4 L294.5,259.3 L295.8,259.3 L297.1,259.2 L298.4,259.1 L299.8,259.1 L301.1,259 L302.4,258.9 L303.8,258.8 L305.1,258.7 L306.4,258.6 L307.7,258.5 L309.1,258.4 L310.4,258.3 L311.7,258.2 L313,258 L314.4,257.9 L315.7,257.7 L317,257.5 L318.3,257.3 L319.6,257.1 L321,256.9 L322.3,256.6 L323.6,256.4 L324.9,256.1 L326.3,255.8 L327.6,255.5 L328.9,255.1 L330.2,254.7 L331.6,254.3 L332.9,253.9 L334.2,253.4 L335.6,252.9 L336.9,252.3 L338.2,251.7 L339.5,251.1 L340.9,250.4 L342.2,249.6 L343.5,248.8 L344.8,248 L346.1,247 L347.5,246 L348.8,244.9 L350.1,243.8 L351.4,242.5 L352.8,241.1 L354.1,239.7 L355.4,238.1 L356.8,236.4 L358.1,234.5 L359.4,232.6 L360.7,230.4 L362.1,228.1 L363.4,225.6 L364.7,223 L366,220.1 L367.4,217 L368.7,213.6 L370,210"/>
<text class="s ok" x="422" y="240" text-anchor="middle">above 0</text>
<text class="s m" x="240" y="282" text-anchor="middle">The same IRLS fit works for every row.</text>
</svg>
<figcaption>One linear predictor η = Xβ; the link decides what range the mean μ can take.</figcaption>
</figure>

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
