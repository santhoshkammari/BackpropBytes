# Gaussian Processes & Bayesian Optimization

## Idea
A Gaussian Process is a distribution over functions: it predicts a value and an error bar everywhere, and the kernel is the main modeling choice. Bayesian Optimization uses such a surrogate to choose the next expensive evaluation wisely.

## Picture
```mermaid
flowchart LR
  D["Few data points<br/>3 weather stations"] --> K["Choose kernel<br/>Matérn-5/2, RBF, periodic"]
  K --> GP["GP posterior<br/>mean and variance everywhere"]
  GP --> S["Scale problem O(n³)<br/>sparse GPs, inducing points"]
  GP --> A["Acquisition function<br/>EI, UCB, PI"]
  A --> E["Evaluate expensive<br/>function at best point"]
  E -->|"add result, refit"| GP
  E --> MF["Multi-fidelity<br/>Hyperband, BOHB"]
```

Gaussian Processes give regression and classification with built-in uncertainty estimates — exact tool when data is scarce and every prediction needs error bars. Origin in geostatistics in 1960s under name **kriging**, after South African mining engineer Danie Krige. Carl Rasmussen and Christopher Williams’ 2006 textbook formalized them for machine learning. GPs also power Bayesian Optimization — most sample-efficient method we have for tuning expensive black-box functions.

## The Weather Station Problem

Imagine meteorologist job. Three weather stations scattered across valley. Station A near lake reads 18°C. Station B on ridge reads 12°C. Station C in town center reads 20°C. Farmer calls: “What’s temperature at my field, 3 km east of Station A?”

Could fit straight line. Or parabola. Or wiggly polynomial through all three points. Each choice commits to specific shape, too early with only three data points. Better answer: “Given three readings and assumption that temperature changes smoothly over short distances, field is probably around 17°C — but confidence is low. Want more confidence? Give more stations.” That’s what Gaussian Process does. No single curve. It considers *all* smooth curves passing near data and scores which look more plausible. Where data is dense, plausible curves agree and uncertainty stays low. Where data is sparse, curves fan out and uncertainty rises.

We use this valley and these weather stations as running example. Starts with three stations. By end, it teaches everything we need.

## What “Distribution Over Functions” Actually Means

Phrase “distribution over functions” sounds dangerous. Here’s useful unpacking.

Start with single random variable. Gaussian distribution gives bell curve: some values more likely, some less. Now take two random variables — temperature at Station A and Station B. **Multivariate Gaussian** gives two-dimensional bell shape and encodes correlation. If Station A is warm, Station B is probably warm too. Same valley. Multivariate Gaussian captures that.

Now take three random variables — temperatures at A, B, and C. Same story in three dimensions. Multivariate Gaussian still works. Specify it with 3-element mean vector and 3×3 covariance matrix.

Now big leap. Imagine weather station at every point in valley — infinite locations. Then infinite random variables, one temperature per location. Need Gaussian distribution over all of them at once. That’s Gaussian Process. Infinite-dimensional extension of multivariate Gaussian. Pick any finite collection of locations, and temperatures there follow multivariate Gaussian distribution.

GP needs two pieces. **Mean function** m(x): expected temperature at location x before data (usually zero; let data speak). **Kernel function** k(x, x′): how correlated temperatures at two locations should be. Kernel holds interesting modeling decisions.

```text
f(x) ~ GP(m(x), k(x, x'))

Pick any finite set of locations x₁, x₂, ..., xₙ:
[f(x₁), f(x₂), ..., f(xₙ)] ~ Normal(μ, K)

where μᵢ = m(xᵢ)  and  Kᵢⱼ = k(xᵢ, xⱼ)
```

Regular regression says “answer is this line.” GP says “answer sits somewhere in this bundle of curves, with probabilities.” Every curve in bundle is function. GP assigns probabilities across bundle. That’s distribution over functions.

First read felt like clever math trick, not practical tool. Wrong. It works. Reason: kernel.

## The Kernel: Your Only Modeling Decision

In most machine learning, you choose architecture: layers, neurons, activation functions. In GP, choose **kernel** (covariance function). That’s core choice. Kernel encodes beliefs about function before data — smoothness, variation speed, repetition.

Kernel k(x, x′) takes two input locations, returns number for output correlation. If x and x′ are close and kernel returns large value, GP expects nearby points to have similar function values. Smooth functions. If kernel drops fast with distance, GP allows more wiggly behavior.

Back to valley: if temperature changes gradually over kilometers, use kernel where points a few hundred meters apart stay highly correlated, points 10 km apart are weakly correlated, and points 50 km apart are almost independent. That belief, written as function, is kernel.

### The RBF (Squared Exponential) Kernel

Common starting point. Formula: k(x, x′) = σ² exp(−||x − x′||² / 2l²). Correlation between two points decays like Gaussian bell curve with distance. Parameter l is **lengthscale** — it controls how far apart two points can be and still stay correlated. Short l means wiggly functions. Long l means gentle sweeping curves.

Functions from RBF kernel are infinitely differentiable — smoother than real physical processes. Sounds good. Can hurt in practice. RBF assumes world is *very* smooth; real data often isn’t. RBF-based GPs can produce unrealistically confident predictions between data points because they refuse to wiggle.

### The Matérn Kernel

Matérn family fixes over-smoothness by adding parameter ν, which controls how many times function is differentiable. Matérn-3/2 (ν = 3/2) gives once-differentiable functions — smooth, but corners allowed. Matérn-5/2 (ν = 5/2) gives twice-differentiable functions. As ν goes to infinity, Matérn converges to RBF.

In practice, Matérn-5/2 is default recommendation for most applications. Smooth enough for nice predictions. Rough enough to stay realistic. Remember one thing: **start with Matérn-5/2, not RBF.**

### The Periodic Kernel

Some functions repeat. Daily temperature cycles. Weekly sales patterns. Heart rhythms. Periodic kernel has form k(x, x′) = σ² exp(−2 sin²(π|x − x′|/p) / l²), where p is period. Two points exactly one period apart act like neighbors.

Now fun part: kernels combine. Add periodic kernel to Matérn kernel, get function with repeating seasonal pattern plus long-term trend. Multiply periodic kernel by RBF, get pattern that repeats but whose amplitude changes over time. Kernel composition lets GPs express complex structural beliefs — far more interpretable than stacking neural network layers.

Every kernel has hyperparameters: lengthscale, variance, period. Learn them from data by maximizing **marginal likelihood** — probability of observed data given kernel and hyperparameters, integrated over all possible functions. Elegant part of GP framework: model balances fit and complexity automatically. No separate validation set needed.

This elegance costs. We hit cost soon.

## GP Regression, Step by Step

Back to weather valley. Walk through exact GP prediction steps. No hand-waving.

We have three stations. Positions along valley (in km): x = [2, 5, 8]. Temperature readings: y = [18, 12, 20]. Choose Matérn-5/2 kernel with lengthscale l = 3 and variance σ² = 1, plus observation noise σ\_n² = 0.1 for thermometer imprecision.

First build **kernel matrix** K. This 3×3 matrix has entry Kᵢⱼ = k(xᵢ, xⱼ). Diagonal entries are k(x, x) = σ² = 1; each station is perfectly correlated with itself. Off-diagonal entries measure correlation for each station pair — stations 2 km apart get high value, stations 6 km apart get lower value. Add noise: K_noisy = K + σ\_n² I.

Now farmer asks about position x\* = 5.5, point between Stations B and C. Compute k\*, vector of correlations between x\* and each training station. Station B at x = 5 is closest, so its entry in k\* is largest.

Predictive mean — best temperature guess — comes from this formula:

```text
μ* = k*ᵀ (K + σ²ₙ I)⁻¹ y
```

Read right to left. Take training temperatures y. Weight them by how “important” each station is; matrix inverse does that. Then combine those weights with how correlated x\* is with each station. Stations close to x\* and carrying non-redundant information get most weight. Result: single number, predicted temperature.

Predictive variance — uncertainty — comes from this:

```text
σ²* = k** − k*ᵀ (K + σ²ₙ I)⁻¹ k*
```

Start with prior variance k\*\* — how uncertain we were before data. Then subtract variance reduction from training data. Near station, reduction is large and uncertainty is small. Far from any station, reduction is small and uncertainty is large. That behavior makes GPs useful for decision-making: model tells you where it knows things and where it’s guessing.

Entire posterior — updated GP after data — is itself GP. That means we can predict at any number of new locations and get full multivariate Gaussian distribution over all of them. Predictions at nearby locations are correlated, so uncertainty band stays smooth and continuous, not jagged mess of independent error bars.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

# Our three weather stations
X_train = np.array([[2], [5], [8]])
y_train = np.array([18, 12, 20])

# Matérn-5/2 kernel + noise term
kernel = Matern(nu=2.5, length_scale=3.0) + WhiteKernel(noise_level=0.1)
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
gp.fit(X_train, y_train)

# Predict across the valley
X_test = np.linspace(0, 10, 200).reshape(-1, 1)
y_pred, y_std = gp.predict(X_test, return_std=True)

# y_pred[i]  = predicted temperature at X_test[i]
# y_std[i]   = uncertainty (one standard deviation)
# Near stations: y_std is small.  Far from stations: y_std grows.
```

That code is whole thing. Fit three points. Get predictions with uncertainty everywhere. No architecture selection, no training epochs, no learning rate. Kernel is model.

## GP Classification

So far we predict continuous temperatures. What if weather stations recorded something binary — whether it rained (1) or not (0) at each location? We still want probability of rain at farmer’s field, with uncertainty.

Problem: Gaussian distribution lives on real numbers, from −∞ to +∞. Probabilities live between 0 and 1. Need bridge.

GP classification introduces **latent function** f(x) with GP prior — it can take any real value. Then push f(x) through **squashing function** (sigmoid or probit, Gaussian CDF) to get probability: p(rain | x) = σ(f(x)). If latent function is large and positive at location x, rain probability is high. If it’s large and negative, probability is low. If it’s near zero, uncertainty stays high.

Catch is real. In GP regression, Gaussian likelihood works nicely with Gaussian prior — posterior is available in closed form. In classification, likelihood is Bernoulli, not Gaussian, and posterior is no longer tractable. Need approximation.

Two main approximation strategies: **Laplace approximation** (find posterior mode, fit Gaussian around it — fast but sometimes inaccurate) and **Expectation Propagation** (iteratively refine Gaussian approximation to each likelihood term — slower but more accurate). Variational inference is third option and grows popular because it scales better.

My intuition here is still forming. In practice, Laplace approximation works fine for well-separated classes. If decision boundary is subtle, Expectation Propagation often gives better calibrated uncertainties.

## The O(n³) Problem and Sparse GPs

Here elegance of GPs hits reality. Prediction formula has (K + σ²I)⁻¹ in it — inverse of n×n matrix, where n is number of training points. Matrix inversion is O(n³) in time and O(n²) in memory. For three weather stations, trivial. For 1,000 stations, few seconds. For 10,000 stations, minutes. For 100,000, impractical on most hardware.

Concrete scale: if CPU can do about 10 billion floating-point operations per second, inverting 10,000×10,000 matrix takes around 100 seconds. 100,000×100,000 matrix? About 100,000 seconds — more than a day. Cubic scaling is brutal.

Main fix is **sparse GPs with inducing points**. Idea: do not use all n training points to define GP posterior. Pick small set of m points (**inducing points** or pseudo-inputs, where m is much smaller than n) and approximate full GP with those points. Think of m “summary stations” in valley that capture essential behavior of all n stations.

Inducing points do not have to be actual data points. Their locations and associated function values are *learned* during optimization, usually by maximizing variational lower bound on marginal likelihood (formalized by Titsias in 2009). Cost drops from O(n³) to O(nm²) — huge improvement when m is 500 and n is 100,000.

Second approach is **Random Fourier Features**. Insight: certain kernels (RBF, Matérn) can be approximated by random trigonometric features. Once you compute these features, GP reduces to Bayesian linear regression, which is O(nd²) where d is number of features. Trade kernel fidelity for speed.

In practice, **GPyTorch** (built on PyTorch) and **GPflow** (built on TensorFlow) make sparse GPs and GPU-accelerated inference accessible. GPyTorch especially pushed GP inference to datasets with hundreds of thousands of points using inducing points, conjugate gradients, and GPU parallelism. Not magic — approximation loses some fidelity, especially in uncertainty estimates — but for most practical work, it works well.

First time I saw sparse GP fit 50,000 points in under minute and produce sensible uncertainty bands, surprise hit. Approximation loss was much smaller than expected. But edge cases exist — multi-modal functions, data with sharp transitions — where inducing point approximation can miss structure. Good engineering, not free lunch.

## Bayesian Optimization: Searching Smartly

Here GPs earn keep in modern ML practice. Not as standalone regression model — neural networks largely took that market — but as engine inside **Bayesian Optimization**.

Problem: function is expensive to evaluate. Training deep neural network with specific hyperparameters takes 4 hours. Running physics simulation takes 6 hours. Synthesizing candidate molecule in wet lab takes week. You want input that maximizes or minimizes function, and 10,000 evaluations are impossible. Maybe 50 are affordable.

Grid search divides space into regular grid and evaluates every point. For 5 hyperparameters with 10 values each, that’s 100,000 evaluations — at 4 hours each, roughly 45 years. Random search is better; it doesn’t waste evaluations on unimportant dimensions. But it does not learn from past evaluations. Each new trial is as uninformed as first.

Bayesian Optimization learns. It keeps **surrogate model** — cheap approximation of expensive function — and uses it to choose next evaluation. Surrogate is usually GP because GPs give exact thing we need: predicted function value at any point plus uncertainty estimate showing how much we might learn there.

Loop looks like this. Start with few initial evaluations, often random. Fit GP to those evaluations. Ask: “given what I know so far, where should I evaluate next to make most progress?” **Acquisition function** answers that. We maximize it over cheap GP surrogate instead of expensive real function. Then evaluate real function at recommended point, add result to data, update GP, repeat.

Back to valley analogy: imagine drilling for water, each bore hole costs $10,000. After three holes, GP tells you where water is likely (high predicted value) and where uncertainty is high (high variance). Acquisition function combines both signals to choose fourth drilling location. After 20 strategic holes, you find water table’s peak — something random drilling might need 200 holes to reach.

## Acquisition Functions: Where to Look Next

Acquisition function is decision engine of Bayesian Optimization. It takes GP’s posterior — mean prediction μ(x) and uncertainty σ(x) at every point — and produces single score for each candidate location. Highest score marks next evaluation.

Every acquisition function faces same tension: **exploitation** — evaluate where GP predicts good values — versus **exploration** — evaluate where GP is uncertain, because something better may hide there. Lean too hard toward exploitation, get stuck in local optimum. Lean too hard toward exploration, waste evaluations on irrelevant regions.

### Expected Improvement (EI)

Most popular acquisition function. Good default. EI asks: “If I evaluate at point x, how much improvement over current best result do I *expect*?” Expectation is taken over GP’s posterior distribution at x.

Use drilling analogy. Best hole so far hit water at depth 15 meters. At new candidate location, GP predicts mean 13 meters with standard deviation 5 meters. True depth still has reasonable chance to exceed 15; bell curve stretches well past it. EI computes average over all ways this point could beat 15, weighted by probability. If mean is below 15 but uncertainty is large, expected improvement can still be significant. Lucky hit possible. That’s how EI balances exploitation and exploration.

EI has closed-form solution involving Gaussian PDF and CDF, so computation stays fast. In practice, it works well in about 80% of tuning problems without fiddling.

### Upper Confidence Bound (UCB)

UCB takes direct approach: UCB(x) = μ(x) + κσ(x). Predicted mean plus multiple of uncertainty. Parameter κ is knob. Set κ high, acquisition function favors uncertain regions — exploration. Set κ low, it favors regions where mean is already high — exploitation.

I like UCB because exploration-exploitation tradeoff is explicit and tunable. Early in search, crank κ up to 2 or 3 for broad exploration. Late with little budget left, drop it to 0.5 and refine around best region. EI doesn’t give that dial.

### Probability of Improvement (PI)

PI asks: “What is probability that this point beats current best?” Simplest of three, but flaw is famous: too greedy. PI treats point that beats current best by 0.001 same as point that beats it by 10. It chases high-probability, low-magnitude improvements and tends to get stuck near current best. Rarely right choice when budget matters.

For most hyperparameter tuning: start with EI. If you suspect multiple good regions in search space, switch to UCB with moderate κ. PI exists for theoretical completeness. Reach for it last.

### BO for Hyperparameter Tuning: A Worked Example

Now practice. We tune XGBoost classifier with Bayesian Optimization using Optuna. Optuna’s default surrogate is **Tree-structured Parzen Estimator** (TPE), not GP — TPE handles mixed continuous/categorical spaces better than GPs do, so it is practical default. Core idea stays same: surrogate model guides search.

```python
import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3,
                                             log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5,
                                                1.0),
    }
    clf = XGBClassifier(**params, eval_metric='logloss', random_state=42)
    return cross_val_score(clf, X, y, cv=5, scoring='accuracy').mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

Each of those 50 trials uses all previous trials. Optuna builds surrogate, chooses most promising hyperparameter combination, evaluates it, updates. Fifty intelligent trials often beat 500 random ones. Power of Bayesian Optimization — not faster single evaluations, but far fewer wasted evaluations.

For GP-based BO specifically, say when search space is purely continuous, **BoTorch** (Meta’s library built on GPyTorch) gives full control over GP surrogate and acquisition function. Setup is more complex, but it is tool of choice for research and custom optimization problems.

## Multi-Fidelity Bayesian Optimization

One more problem remains. Even if Bayesian Optimization chooses evaluation points intelligently, each evaluation may still take hours. Training neural network for 100 epochs is slow. Training it for 5 epochs? Fast. Gives rough estimate of how those hyperparameters will perform.

Multi-fidelity Bayesian Optimization uses that idea: do not always evaluate full expensive function. Use cheap low-fidelity approximations — fewer epochs, less data, lower resolution — to kill bad candidates fast. Save expensive high-fidelity evaluations for promising ones.

Most influential algorithm here is **Hyperband**, which runs multiple rounds of **Successive Halving**. Start with many hyperparameter configurations, each given tiny resource budget, say 1 epoch. Evaluate all. Throw away worst half. Double budget for survivors. Repeat until one remains. Hyperband runs several of these races with different starting configurations and budget allocations, automatically balancing many cheap evaluations against few expensive ones.

**BOHB** (Bayesian Optimization + HyperBand) combines Hyperband’s resource allocation with TPE surrogate for choosing *which* configurations to try. Instead of picking configurations randomly, as vanilla Hyperband does, BOHB uses surrogate model to propose configurations more likely to be good. It gets sample efficiency of Bayesian Optimization and resource efficiency of early stopping.

This matters because it changes economics of hyperparameter tuning. Without multi-fidelity, 50-trial BO search where each trial takes 4 hours costs 200 hours. With BOHB, most configurations die after few minutes, and only top candidates get full 4-hour treatment. Total cost may drop to 20–30 hours for same quality result.

My favorite part of multi-fidelity BO: it matches how humans tune models. Train for few epochs, glance at loss curve, mutter “that’s terrible,” kill it. BOHB automates that instinct with principled framework underneath.

## Recall
1. What two pieces define a Gaussian Process?
2. Why is Matérn-5/2 a better default than RBF?
3. Why does GP prediction cost O(n³), and how do sparse GPs reduce it?
4. Why is GP classification harder than GP regression?
5. How does Expected Improvement balance exploration and exploitation, and what knob does UCB give?
6. How does BOHB cut the cost of hyperparameter tuning?

<details><summary>Answers</summary>

1. A mean function m(x) and a kernel (covariance) function k(x, x′).
2. RBF gives infinitely differentiable functions, which are too smooth for real data and can give overconfident predictions between points. Matérn-5/2 is smooth enough but rough enough to stay realistic.
3. The prediction formula inverts an n×n matrix. Sparse GPs use m inducing points (m much smaller than n), which brings cost down to O(nm²).
4. The likelihood is Bernoulli, not Gaussian, so the posterior is no longer in closed form; you need Laplace approximation, Expectation Propagation, or variational inference.
5. EI averages the improvement over the current best across the GP's posterior, so a point with a lower mean but large uncertainty can still score high. UCB = μ(x) + κσ(x), and κ is an explicit dial: high for exploration, low for exploitation.
6. It uses Hyperband (successive halving on cheap low-fidelity runs) to kill bad configurations early, and a TPE surrogate to propose good configurations; only the top candidates get the full budget.

</details>

## Related on BackpropBytes
- [143 — Prereq: Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [054 — Solving Systems Without Inverting Matrices](../topics/054-solving-systems-without-inverting-matrices.html)
- [131 — When Matrices Get Too Big](../topics/131-when-matrices-get-too-big.html)
- [Linear algebra at scale](../learn/28-linear-algebra-at-scale.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
