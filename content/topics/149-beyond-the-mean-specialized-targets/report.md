# 149 — Beyond the mean: specialized targets

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The basic supervised recipe assumes one target of one kind: a continuous `y` for regression, a single class for classification. Real targets refuse that shape all the time. This deep dive covers the six in the syllabus section:

| Target reality | Question you actually need answered | Tool |
| --- | --- | --- |
| The tail matters more than the centre | "How bad can it get?" | Quantile regression |
| Coefficients are not fully known | "How sure are we, and where?" | Bayesian linear regression |
| The probability will drive a decision | "Does 0.8 mean 80%?" | Probability calibration |
| Many labels per example | "Which flags are on?" | Multi-label classification |
| Labels have order, not distance | "Which rating, and how far off?" | Ordinal regression |
| Data never stops arriving | "What now, and what next?" | Online learning |

Each one replaces a hidden assumption of the basic recipe: the summary of the target (mean → quantile or full distribution), the output semantics (score → probability), the output space (one label → a set), the label geometry (unordered → ordered), or the data assumption (fixed i.i.d. batch → a stream).

## 1. Quantile regression: model the tail, not the average

The mean is one number summarising a conditional distribution, and it is exactly the wrong number when the decision is about risk. If expected loss is \$2,000 but the 95th percentile is \$50,000, the average hides the event that can sink the portfolio. Quantile regression estimates the conditional τ-quantile

`qτ(x) = inf{ q : P(Y ≤ q | X = x) ≥ τ }`

for any τ in (0, 1), by minimising the **pinball loss** (also called the check loss):

`ρτ(u) = u (τ − 1{u < 0}) = τu if u ≥ 0, (τ − 1)u if u < 0`, with `u = y − ŷ`.

The asymmetry is the whole idea. At τ = 0.5 the loss is half the absolute error and the optimum is the conditional median. At τ = 0.9 an under-prediction costs 0.9|u| while an over-prediction costs only 0.1|u|: being too low is nine times more expensive, so the fit is pushed up to the 90th percentile. Taking the derivative of the expected loss in q gives `−τ + F(q)`, which is zero exactly when `F(q) = τ` — the loss is minimised by the true quantile, not approximately, exactly.

Koenker and Bassett introduced regression quantiles in *Econometrica* in 1978 (46(1):33–50, [JSTOR 1913643](https://www.jstor.org/stable/1913643)), generalising the sample-quantile minimisation problem to the linear model and establishing the joint asymptotic distribution of the family of estimates. The least-absolute-deviation (τ = 0.5) estimator is the important special case they generalise. The estimator is a linear program: minimise `Σ ρτ(yi − xiᵀβ)` over β, which a standard LP solver handles. In scikit-learn, `QuantileRegressor` calls `scipy.optimize.linprog` (HiGHS by default, [docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html)); statsmodels' `QuantReg` uses iterative reweighted least squares ([docs](https://www.statsmodels.org/stable/generated/statsmodels.regression.quantile_regression.QuantReg.html)).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Pinball loss against the error y minus prediction. The median tau 0.5 has symmetric arms of slope 0.5. The 90th percentile tau 0.9 has a shallow left arm of slope 0.1 for over-predictions and a steep right arm of slope 0.9 for under-predictions, nine times more expensive.">
<defs><marker id="p149a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Pinball loss ρτ(u)</text>
<path class="ln" d="M50,200 H440" marker-end="url(#p149a)"/>
<path class="ln" d="M240,200 V30" marker-end="url(#p149a)"/>
<path class="ln dash" d="M50,124 L240,200 L430,124"/>
<path class="la" d="M50,185 L240,200 L430,63"/>
<text class="s m" x="60" y="115">τ = 0.5</text>
<text class="s ac" x="250" y="90">τ = 0.9</text>
<text class="s ac" x="60" y="176">slope 0.1</text>
<text class="s ac" x="330" y="118">slope 0.9</text>
<text class="s m" x="60" y="139">slope 0.5</text>
<text class="s" x="145" y="228" text-anchor="middle">over-prediction</text>
<text class="s" x="350" y="228" text-anchor="middle">under-prediction</text>
<text class="s m" x="240" y="250" text-anchor="middle">error u = y − ŷ</text>
<text class="s m" x="252" y="38">loss</text>
<text class="s" x="240" y="266" text-anchor="middle">τ = 0.9 tilts the V: guessing too low costs 9× more.</text>
</svg>
<figcaption>At τ = 0.9 the right arm is nine times steeper than the left, so the optimum moves up to the 90th percentile.</figcaption>
</figure>

Two practical wrinkles:

- **Quantile crossing.** Fitting each τ independently gives no guarantee that `q̂0.9(x) ≥ q̂0.5(x)` for every x. The estimates are valid individually but nonsense jointly. Chernozhukov, Fernández-Val and Galichon (*Econometrica* 78(3), 2010) fix it by rearrangement: sort the fitted values at each x, which weakly improves the estimate. Joint estimation is the other route.
- **Intervals.** Quantile regression gives a distribution sketch for free: fit τ = 0.05 and 0.95 and the gap is a 90% interval, no normality assumed. Quantile regression forests extend the idea to random forests (Meinshausen, *JMLR* 7, 2006, [paper](https://jmlr.org/papers/v7/meinshausen06a.html)). Conformalized quantile regression (Romano, Patterson and Candès, NeurIPS 2019) adds a calibration step on top so the interval gets finite-sample coverage `≥ 1 − α` even when the quantile model is wrong.

Where it earns its keep: demand planning (stock for the 95th percentile), delivery estimates (give a range), risk and expected shortfall, and any "how bad can it get" question. Gradient boosting exposes it directly (`GradientBoostingRegressor(loss="quantile", alpha=0.9)`, LightGBM's `objective="quantile"`).

## 2. Bayesian linear regression: the answer is a distribution

Ordinary least squares returns one vector `β̂ = (XᵀX)⁻¹Xᵀy`. That number comes with a standard error, but the error is bolted on afterwards from assumptions about residuals. Bayesian linear regression makes uncertainty part of the model from the start.

Model: `y = Xw + ε`, `ε ~ N(0, σ²I)`, prior `w ~ N(m0, S0)`. The posterior is Gaussian with

`SN = (S0⁻¹ + σ⁻²XᵀX)⁻¹`, `mN = SN(S0⁻¹m0 + σ⁻²Xᵀy)`.

The predictive distribution for a new input `x*` is

`p(y* | x*, D) = N( mNᵀx*, σ² + x*ᵀSNx* )`.

That variance has two honest pieces: irreducible noise `σ²`, and parameter uncertainty `x*ᵀSNx*`, which shrinks where data is dense and stays large where it is not. OLS gives you the first term only if you ask for it; the Bayesian version carries both, and it grows when you extrapolate away from the data.

The standard conjugate treatment puts a normal–inverse-gamma prior on `(w, σ²)`: the marginal posterior of `w` and the predictive distribution are then Student-t, with heavier tails than a Gaussian (Bishop, *PRML*, §3.3). The credible interval is direct: "with 95% probability, given the data and the prior, the coefficient is in this range." A confidence interval is a statement about the procedure under repeated sampling. In the Gaussian linear model with a flat prior the numbers coincide; the meaning does not.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Three bell curves for one coefficient on the same axis. The prior is wide and flat. The posterior after 5 points is narrower. The posterior after 50 points is a tall narrow spike: more data concentrates the posterior.">
<defs><marker id="p149f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Posterior tightens as data arrives</text>
<path class="ln" d="M40,170 H440" marker-end="url(#p149f)"/>
<path class="ln dash" d="M30,170 C100,170 170,130 240,130 C310,130 380,170 450,170"/>
<path class="la" d="M135,170 C170,170 205,80 240,80 C275,80 310,170 345,170"/>
<path class="lo" d="M198,170 C218,170 226,40 240,40 C254,40 262,170 282,170"/>
<line class="gr dash" x1="240" y1="40" x2="240" y2="170"/>
<text class="s m" x="330" y="126">prior</text>
<text class="s ac" x="300" y="76">after 5 points</text>
<text class="s ok" x="248" y="34">after 50 points</text>
<text class="s m" x="240" y="196" text-anchor="middle">coefficient β</text>
<text class="s m" x="444" y="162" text-anchor="end">0</text>
</svg>
<figcaption>Each observation multiplies the posterior by a likelihood, so the width shrinks; the prior only decides where the curve starts.</figcaption>
</figure>

Two ways to use it:

- **Full posterior.** Conjugate priors give a closed form; for GLMs or non-conjugate models, Laplace approximation or MCMC (PyMC, Stan) is the fallback.
- **Evidence approximation.** MacKay's *Bayesian interpolation* (Neural Computation 4(3), 1992) maximises the marginal likelihood over the noise and weight precisions instead of fixing them by hand. scikit-learn's `BayesianRidge` implements exactly this, iterating on `alpha` (noise precision) and `lambda` (weight precision) and exposing `sigma_` (posterior covariance) plus `predict(return_std=True)` ([docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.BayesianRidge.html)). `ARDRegression` uses one precision per feature, which drives irrelevant coefficients' precisions to infinity and gives sparse solutions.

The connection to what you already know: with a Gaussian prior `w ~ N(0, α⁻¹I)` the MAP estimate is exactly ridge regression. Bayesian linear regression is ridge regression plus the error bars, and with a Laplace prior the MAP is the lasso. Cost is the catch: the posterior covariance needs `O(d³)` work (a Cholesky factor), so d in the thousands is where you stop doing it dense.

## 3. Probability calibration: does 0.8 mean 80%?

A classifier is **calibrated** if, among all the cases where it predicts probability p, the observed positive rate is p:

`P(y = 1 | p̂ = p) = p` for every p.

Accuracy says nothing about this. A model can rank perfectly and be badly calibrated, or be 99% accurate on an unbalanced set while its "80%" means 60%. The diagnostic is the **reliability diagram**: bin the predictions, plot mean predicted probability per bin against the observed fraction of positives. The diagonal is perfect. Below the diagonal means overconfident ("says 0.8, delivers 0.6"). The summary number is expected calibration error, `ECE = Σ_b (n_b/n) |acc(b) − conf(b)|` ([Guo et al. 2017](http://proceedings.mlr.press/v70/guo17a/guo17a.pdf)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Reliability diagram: predicted probability across, actual fraction positive up. The dashed diagonal is perfect calibration. The solid curve sags below it: the model says 0.8 but only 0.6 of those cases are positive, so it is overconfident.">
<defs><marker id="p149b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Reliability diagram</text>
<path class="ln" d="M70,250 H300" marker-end="url(#p149b)"/>
<path class="ln" d="M70,250 V40" marker-end="url(#p149b)"/>
<path class="ln dash" d="M70,250 L290,40"/>
<path class="la" d="M81,241 L114,214 L158,181 L202,151 L246,124 L279,61"/>
<line class="gr dash" x1="246" y1="250" x2="246" y2="124"/>
<line class="gr dash" x1="70" y1="124" x2="246" y2="124"/>
<circle class="fw" cx="246" cy="124" r="5"/>
<text class="s wa" x="252" y="112">0.8 → 0.6</text>
<text class="s m" x="70" y="266" text-anchor="middle">0</text>
<text class="s m" x="180" y="266" text-anchor="middle">0.5</text>
<text class="s m" x="290" y="266" text-anchor="middle">1</text>
<text class="s m" x="62" y="254" text-anchor="end">0</text>
<text class="s m" x="62" y="149" text-anchor="end">0.5</text>
<text class="s m" x="62" y="44" text-anchor="end">1</text>
<text class="s m" x="180" y="288" text-anchor="middle">predicted probability</text>
<text class="s m" x="14" y="150" text-anchor="middle" transform="rotate(-90 14 150)">actual</text>
<text class="s m" x="320" y="60">dashed:</text>
<text class="s" x="320" y="76">perfect</text>
<text class="s wa" x="320" y="120">below it:</text>
<text class="s wa" x="320" y="136">overconfident</text>
<text class="s" x="320" y="190">fix on held-out</text>
<text class="s" x="320" y="206">data: Platt or</text>
<text class="s" x="320" y="222">isotonic</text>
</svg>
<figcaption>Below the diagonal means overconfident: the model says 80% but only 60% of those cases are positive.</figcaption>
</figure>

Why probabilities go wrong: margins push scores away from zero, tree ensembles average many votes, regularisation shrinks, class imbalance shifts the base rate, and deep networks with too many parameters memorise and become overconfident. Guo et al. (ICML 2017) showed that depth, width, weight decay and batch norm all move calibration, and that a single temperature parameter often fixes it.

The standard fixes, all fitted on data the model did not train on:

- **Platt scaling** (Platt 1999): fit `p = 1/(1 + exp(A·s + B))` on the raw score s by minimising log loss. Two parameters, hard to overfit, works when the distortion is sigmoid-shaped.
- **Isotonic regression** (Zadrozny and Elkan, KDD 2002): fit a non-decreasing step function by pool-adjacent-violators. No shape assumption, but it needs a lot of data and can overfit small calibration sets.
- **Temperature scaling** (Guo et al. 2017): for multiclass, divide the logits by one learned scalar T. It cannot change the argmax, so accuracy is untouched and only the probabilities move.

scikit-learn wraps all of this: `CalibratedClassifierCV(clf, method="sigmoid"|"isotonic", cv=5)`. The one rule that matters: calibrate on held-out data. Calibrating on the training set gives you perfectly calibrated training predictions and nothing at test time.

Finally, know what calibration does *not* do: Platt and isotonic are monotone, so ranking (and AUC) is unchanged. If all you need is the order, skip it. If you act on the number — set a threshold, price a loan, feed it to another model, compute expected value — it is the difference between a decision and a guess. And prefer proper scoring rules (Brier, log loss) when comparing models: both are minimised in expectation by the true probabilities, while ECE depends on the binning and accuracy is not proper at all. The Brier score even decomposes into calibration minus resolution plus uncertainty (Murphy 1973).

## 4. Multi-label classification: many answers per example

Here each example has a set of labels: `Y ∈ {0,1}^m`, one bit per label. A loan application can be high debt-to-income *and* have an employment gap *and* a recent credit inquiry. The labels are not mutually exclusive, so the multiclass frame is wrong at the output layer.

The mechanical fix is one line: replace softmax with **sigmoid** and categorical cross-entropy with **binary cross-entropy**, one binary loss per label (Tsoumakas and Katakis, *Multi-label classification: an overview*, 2007):

`BCE = −(1/m) Σ_j [ yj log σ(zj) + (1 − yj) log(1 − σ(zj)) ]`.

Softmax normalises across labels, so raising one probability forces the others down; sigmoid scores each label on its own, so any subset can be on. That is the entire difference between "pick one" and "pick any".

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="The same three scores through two output layers. Softmax gives 0.59, 0.40 and 0.01, which sum to 1. Sigmoid gives 0.90, 0.86 and 0.10, each on its own, so two flags can both be on.">
<text class="h" x="95" y="24" text-anchor="middle">softmax</text>
<text class="s m" x="95" y="42" text-anchor="middle">multiclass: sum = 1</text>
<rect class="bx" x="40" y="137.4" width="30" height="82.6" rx="2"/>
<text class="s" x="55" y="131.4" text-anchor="middle">0.59</text>
<rect class="bx" x="80" y="164" width="30" height="56" rx="2"/>
<text class="s" x="95" y="158" text-anchor="middle">0.40</text>
<rect class="bx" x="120" y="218.6" width="30" height="1.4" rx="2"/>
<text class="s" x="135" y="212.6" text-anchor="middle">0.01</text>
<text class="s" x="55" y="238" text-anchor="middle">debt</text>
<text class="s" x="95" y="238" text-anchor="middle">job gap</text>
<text class="s" x="135" y="238" text-anchor="middle">inquiry</text>
<line class="ln" x1="25" y1="220" x2="165" y2="220"/>
<text class="h" x="335" y="24" text-anchor="middle">sigmoid</text>
<text class="s m" x="335" y="42" text-anchor="middle">multi-label: each alone</text>
<rect class="bxo" x="280" y="94" width="30" height="126" rx="2"/>
<text class="s" x="295" y="88" text-anchor="middle">0.90</text>
<rect class="bxo" x="320" y="99.6" width="30" height="120.4" rx="2"/>
<text class="s" x="335" y="93.6" text-anchor="middle">0.86</text>
<rect class="bxo" x="360" y="206" width="30" height="14" rx="2"/>
<text class="s" x="375" y="200" text-anchor="middle">0.10</text>
<text class="s" x="295" y="238" text-anchor="middle">debt</text>
<text class="s" x="335" y="238" text-anchor="middle">job gap</text>
<text class="s" x="375" y="238" text-anchor="middle">inquiry</text>
<line class="ln" x1="265" y1="220" x2="405" y2="220"/>
<text class="s" x="240" y="264" text-anchor="middle">Same three scores into both.</text>
<text class="s" x="240" y="282" text-anchor="middle">Multi-label: sigmoid + BCE, one loss per label.</text>
</svg>
<figcaption>Softmax makes the flags compete for one total of 1; sigmoid scores each flag on its own, so several can be on at once.</figcaption>
</figure>

Classical reductions, when you are not in a neural net:

- **Binary relevance**: m independent binary classifiers. Simple, parallel, ignores label correlations.
- **Label powerset**: treat each distinct label subset as one class. Captures every correlation, but the number of classes explodes (2^m possible) and rare subsets get almost no data.
- **Classifier chains** (Read, Pfahringer, Holmes and Frank, 2009): order the labels, and each classifier gets the features plus the predictions of the earlier labels in the chain. Captures dependence, but chain order matters; ensembles of chains average over orders.
- **RAkEL**: random k-label subsets, each solved with label powerset, then vote.

Deep nets usually skip the reductions because the shared hidden layers learn correlations implicitly; only the output activation and loss change from the multiclass setup.

Evaluation needs care because "correct" has several meanings:

- **Hamming loss**: fraction of individual label decisions that are wrong. Forgiving.
- **Subset accuracy**: every label must match exactly. Brutal, and dominated by the common all-zeros case when labels are sparse.
- **Micro F1**: pool all decisions; **macro F1**: average per label, so rare labels count as much as common ones.
- **Precision@k / ranking loss**: for when you must return a short list.

Threshold choice is part of the model: 0.5 per label is optimal for Hamming loss only when the probabilities are calibrated; otherwise tune per-label thresholds on validation data, or pick the top-k to match a cardinality constraint. scikit-learn has `OneVsRestClassifier` and `MultiOutputClassifier`; `classification_report(..., average="samples")` gives the per-example average.

## 5. Ordinal regression: order without distance

Credit ratings A < B < C < D < E are ordered, but the gap from A to B is not the gap from D to E. Treat it as multiclass and predicting A when the truth is B costs the same as predicting A when the truth is E. Treat it as regression on 1..5 and you assert equal spacing and a continuous latent target, then round arbitrarily.

**Ordinal regression** threads that needle with a latent variable. Imagine an unobserved score `y* = wᵀx + ε`, and observed categories cut by thresholds `θ1 < θ2 < ... < θK−1`:

`Y = k  ⇔  θk−1 < y* ≤ θk`, so `P(Y ≤ k | x) = F(θk − wᵀx)`.

With logistic F you get the **proportional odds** model:

`logit P(Y ≤ k | x) = θk − wᵀx`.

The name says it all: the odds of being at most k are multiplied by the same factor when x changes, whatever k is. That is a strong assumption (parallel lines across cuts), and it is why the model is so economical: one weight vector w for all K−1 cuts, and only the thresholds differ. McCullagh formalised the general class in *Regression models for ordinal data* (JRSS-B 42(2):109–142, 1980); the proportional odds and proportional hazards models are its two most useful members. Partial proportional odds relaxes the assumption by letting some features have a different slope per cut.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A hidden score line cut by four uneven thresholds theta 1 to theta 4 into five ordered ratings A to E. Two borrowers are dots on the line; features move a dot, thresholds stay fixed.">
<defs><marker id="p149d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,110 H450" marker-end="url(#p149d)"/>
<rect class="bxa" x="30" y="98" width="70" height="24" rx="0"/>
<text class="s" x="65" y="115" text-anchor="middle">A</text>
<rect class="bx" x="100" y="98" width="70" height="24" rx="0"/>
<text class="s" x="135" y="115" text-anchor="middle">B</text>
<rect class="bxa" x="170" y="98" width="120" height="24" rx="0"/>
<text class="s" x="230" y="115" text-anchor="middle">C</text>
<rect class="bx" x="290" y="98" width="60" height="24" rx="0"/>
<text class="s" x="320" y="115" text-anchor="middle">D</text>
<rect class="bxa" x="350" y="98" width="100" height="24" rx="0"/>
<text class="s" x="400" y="115" text-anchor="middle">E</text>
<line class="la" x1="100" y1="88" x2="100" y2="134"/>
<text class="s ac" x="100" y="150" text-anchor="middle">θ₁</text>
<line class="la" x1="170" y1="88" x2="170" y2="134"/>
<text class="s ac" x="170" y="150" text-anchor="middle">θ₂</text>
<line class="la" x1="290" y1="88" x2="290" y2="134"/>
<text class="s ac" x="290" y="150" text-anchor="middle">θ₃</text>
<line class="la" x1="350" y1="88" x2="350" y2="134"/>
<text class="s ac" x="350" y="150" text-anchor="middle">θ₄</text>
<text class="s m" x="450" y="150" text-anchor="end">hidden score</text>
<circle class="fo" cx="140" cy="110" r="6"/>
<text class="s ok" x="140" y="174" text-anchor="middle">borrower 1</text>
<circle class="fo" cx="315" cy="110" r="6"/>
<text class="s ok" x="315" y="174" text-anchor="middle">borrower 2</text>
<text class="s" x="240" y="24" text-anchor="middle">P(Y ≤ k) = σ(θₖ − wᵀx)</text>
<text class="s m" x="240" y="212" text-anchor="middle">One weight vector w for all cuts; 5 classes need 4 cuts.</text>
</svg>
<figcaption>Four learned cut points split one hidden score into five ordered ratings; the gaps between them need not be equal.</figcaption>
</figure>

Neural nets can do it too. CORAL (Cao, Mirjalili and Raschka, *Pattern Recognition Letters* 140, 2020) turns a K-class ordinal problem into K−1 binary tasks "is y > k", shares one weight vector, and uses a single bias plus a cumulative threshold so the predicted ranks are always consistent: if the model says y > 2 it also says y > 1. Rank inconsistency is the failure mode of doing K−1 independent binary classifiers.

Metrics follow the same logic as the model: mean absolute error in class distance, quadratic weighted kappa (QWK) which penalises a two-notch miss four times a one-notch miss, and the ranked probability score. Plain accuracy is the wrong metric because it ignores how far off you were.

Tooling: scikit-learn has no native ordinal model (a real interview gotcha); `mord` provides `LogisticAT` (proportional odds), `LogisticIT` (non-proportional) and `OrdinalRidge`; R has `MASS::polr` and `ordinal::clm`; statsmodels has `OrderedModel`. Use ordinal whenever the target is a rating, severity, grade, survey scale or age band.

## 6. Online learning: the model never stops training

In the batch world you see all the data, fit, and freeze. In the online world, at each step t: see `x_t`, predict `ŷ_t`, then the label `y_t` arrives, you pay `ℓ(ŷ_t, y_t)`, and you update. Data may be non-stationary, the distribution may change forever, and memory may be bounded.

The right yardstick is not accuracy but **regret**, the gap to the best fixed model chosen in hindsight:

`R_T = Σ_t ℓ(ŵ_t, z_t) − min_w Σ_t ℓ(w, z_t)`.

An algorithm is no-regret if `R_T / T → 0`: it converges to the best fixed competitor without ever retraining from scratch (Cesa-Bianchi and Lugosi, *Prediction, Learning, and Games*, 2006).

Two canonical bounds:

- **Hedge / multiplicative weights** over N experts: regret `O(√(T log N))`. Weight each expert by how well it has done; bad experts fade exponentially.
- **Online gradient descent** for convex losses: `O(√T)` with a `1/√t` learning rate; `O(log T)` when the loss is strongly convex.

The perceptron is the cleanest example with a mistake bound instead of a regret bound: if the data is separable with margin γ and `‖x‖ ≤ R`, it makes at most `(R/γ)²` mistakes (Novikoff 1962). More margin, fewer updates, independent of the number of examples.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="The online loop: a new point x arrives, the model predicts y-hat, the true label arrives, the error is scored, and then partial fit updates the weights before the next point.">
<defs><marker id="p149e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="10" width="140" height="40" rx="5"/>
<text class="s" x="240" y="34" text-anchor="middle">new point x</text>
<rect class="bxa" x="330" y="92" width="140" height="40" rx="5"/>
<text class="s" x="400" y="116" text-anchor="middle">predict ŷ</text>
<rect class="bx" x="170" y="174" width="140" height="40" rx="5"/>
<text class="s" x="240" y="198" text-anchor="middle">label y arrives</text>
<rect class="bxo" x="10" y="92" width="140" height="40" rx="5"/>
<text class="s" x="80" y="116" text-anchor="middle">score error</text>
<path class="la" d="M310,36 C360,40 400,60 400,90" marker-end="url(#p149e)"/>
<path class="la" d="M400,132 C400,170 360,190 312,194" marker-end="url(#p149e)"/>
<path class="la" d="M170,194 C120,190 80,170 80,134" marker-end="url(#p149e)"/>
<path class="la" d="M80,92 C80,60 120,40 168,34" marker-end="url(#p149e)"/>
<text class="s ac" x="240" y="140" text-anchor="middle">then partial_fit</text>
<text class="s m" x="240" y="116" text-anchor="middle">next point</text>
<text class="s m" x="240" y="250" text-anchor="middle">Score uses only predictions made before the answer.</text>
</svg>
<figcaption>Predict first, then learn: every error is scored before the model has seen that label.</figcaption>
</figure>

**Evaluation.** k-fold cross-validation assumes i.i.d. data and shuffles the future into the past. The honest online estimator is **prequential** (or progressive) validation, due to Dawid (*The prequential approach*, JRSS-A 147(2), 1984): for each new point, predict first, score the prediction, then update. The running error uses only predictions made before their labels, and it is exactly what the deployed model would have scored. Gama et al. (*Machine Learning* 2013) show that prequential error with forgetting converges to the Bayes error under stationarity, and that holdout and prequential agree in the limit.

**Drift.** The distribution `P(y | x)` can change: suddenly, gradually, incrementally, or cyclically ([Gama et al., *A survey on concept drift adaptation*, ACM Computing Surveys 46(4), 2014](https://dl.acm.org/doi/10.1145/2523813)). Three knobs handle it:

- **Detect**: DDM, ADWIN, Page-Hinkley monitor errors and flag a change.
- **Forget**: sliding windows, exponential decay, or sample weighting put more mass on recent data.
- **Ensemble**: keep several models and swap or reweight as drift appears (streaming bagging, online boosting).

There is a stability–plasticity tradeoff: forget too fast and you chase noise, too slow and you serve a stale model.

**In practice.** `SGDClassifier`, `SGDRegressor` and `PassiveAggressiveClassifier` implement `partial_fit`, which takes a mini-batch and updates in place; pass `classes=` on the first call. `HashingVectorizer` keeps the feature space fixed when new words appear, which is the streaming text pattern. The learning rate schedule (`constant`, `invscaling`, `optimal`) is part of the model: `optimal` follows the theoretical `1/(λt)` rate for strongly convex losses.

## The common thread

All six are the same move: find the assumption the default recipe quietly made, and replace it with the one your target actually satisfies.

- Mean → **quantile**: the summary is the tail.
- Point estimate → **posterior**: the answer is a distribution.
- Score → **probability**: the output must mean what it says.
- One label → **a set**: the outputs are not exclusive.
- Unordered class → **ordered class**: the labels have geometry.
- Batch → **stream**: the data has a clock.

## Recall

1. For τ = 0.9, how much more does an under-prediction cost than an over-prediction?
2. Why can independently fitted quantile lines cross, and what fixes it?
3. What is the difference between a credible interval and a confidence interval?
4. A model says 0.8 but only 60% of those cases are positive. What is wrong and how do you fix it, and on which data?
5. Why sigmoid and not softmax for multi-label classification?
6. For 5 ordered classes, how many thresholds does a cumulative-link model learn?
7. How do you evaluate a model that keeps learning from a stream?

<details><summary>Answers</summary>

1. Nine times: 0.9|u| for under-prediction versus 0.1|u| for over-prediction.
2. Each τ is fitted separately, with no constraint tying them together, so in sparse regions the 0.9 line can dip below the 0.5 line. Fix by rearrangement (sort the fitted values at each x) or by joint estimation.
3. A credible interval is a posterior statement about the parameter given the data and prior: P(θ ∈ C | D) = 0.95. A confidence interval is a statement about the procedure over repeated samples: 95% of such intervals cover the true θ. Numbers can coincide; meanings do not.
4. It is overconfident (miscalibrated). Fix with Platt scaling or isotonic regression, fitted on held-out data, never on the training set.
5. Softmax forces the m probabilities to sum to 1, which encodes mutual exclusivity. Sigmoid scores each label independently, so any subset can be on; train with one binary cross-entropy per label.
6. Four (K − 1), with θ1 < θ2 < θ3 < θ4.
7. Prequential validation: for each point, predict first, score, then update. With drift, also report the error over a sliding window or with forgetting.

</details>

## Sources

- Koenker, R. and Bassett, G. (1978). Regression Quantiles. *Econometrica* 46(1):33–50. [JSTOR](https://www.jstor.org/stable/1913643)
- Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2010). Quantile and probability curves without crossing. *Econometrica* 78(3):1093–1125.
- Meinshausen, N. (2006). Quantile Regression Forests. *JMLR* 7:983–999. [PDF](https://jmlr.org/papers/v7/meinshausen06a/meinshausen06a.pdf)
- Romano, Y., Patterson, E. and Candès, E. (2019). Conformalized Quantile Regression. NeurIPS.
- MacKay, D. J. C. (1992). Bayesian Interpolation. *Neural Computation* 4(3):415–447.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §3.3.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*.
- Zadrozny, B. and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. KDD. [DOI](https://doi.org/10.1145/775047.775151)
- Niculescu-Mizil, A. and Caruana, R. (2005). Predicting good probabilities with supervised learning. ICML, 625–632. [DOI](https://doi.org/10.1145/1102351.1102430)
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML. [PDF](http://proceedings.mlr.press/v70/guo17a/guo17a.pdf)
- Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology* 12:595–600.
- Tsoumakas, G. and Katakis, I. (2007). Multi-label classification: an overview. *IJDWM* 3(3):1–13.
- Read, J., Pfahringer, B., Holmes, G. and Frank, E. (2009). Classifier chains for multi-label classification. ECML PKDD, 254–269. [Springer](https://link.springer.com/chapter/10.1007/978-3-642-04174-7_17)
- McCullagh, P. (1980). Regression models for ordinal data. *JRSS-B* 42(2):109–142. [PDF](https://academic.oup.com/jrsssb/article-pdf/42/2/109/49097431/jrsssb_42_2_109.pdf)
- Cao, W., Mirjalili, V. and Raschka, S. (2020). Rank consistent ordinal regression for neural networks with application to age estimation. *Pattern Recognition Letters* 140:325–331. [DOI](https://doi.org/10.1016/j.patrec.2020.11.008)
- Cesa-Bianchi, N. and Lugosi, G. (2006). *Prediction, Learning, and Games*. Cambridge University Press.
- Novikoff, A. (1962). On convergence proofs for perceptrons. Symposium on the Mathematical Theory of Automata.
- Dawid, A. P. (1984). Statistical theory: the prequential approach. *JRSS-A* 147(2):278–292.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M. and Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys* 46(4), article 44. [DOI](https://doi.org/10.1145/2523813)

## Related on BackpropBytes
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
