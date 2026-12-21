# 143 — Hyperparameter search lineage

**Part:** 04 Classical Machine Learning > Model Selection, Hyperparameter Tuning & Experiment Tracking > Hyperparameter search lineage
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Every trained model has two kinds of numbers. **Parameters** are the weights the optimizer learns from data. **Hyperparameters** are the numbers you set *before* training: learning rate, depth, `C`, `k` in k-nearest neighbours, dropout, batch size, which kernel, how many layers. They are not part of the fitted model, but they decide what the fitted model can become.

Hyperparameter optimization (HPO) is the outer loop that wraps training:

```
L̂(λ) = (1/k) Σ_i L(A_λ(D_train^(i)), D_val^(i))        λ* ∈ argmin_{λ ∈ Λ} L̂(λ)
```

`A_λ` is the learning algorithm configured by `λ`, `Λ` is the search space, `L` is the loss, and the sum is k-fold cross-validation. The search lineage that follows is the story of how this outer loop got smarter about every expensive training run it spends:

**manual → grid → random → Bayesian (GP, TPE) → multi-fidelity (Hyperband, BOHB) → frameworks (Optuna, Ray Tune) → transfer (μP).**

The through-line is simple: *spend the next expensive run on the most informative configuration*, and stop hopeless runs early.

## Hyperparameter definition

A hyperparameter is a setting that is fixed for one training run. The distinction is about *who chooses it and when*, not about the model:

| Kind | Examples | Chosen by |
|---|---|---|
| Model parameters | weights, biases, embeddings | the optimizer, from data |
| Optimization hyperparameters | learning rate, batch size, epochs, optimizer, momentum, schedule | you (or the tuner) |
| Capacity hyperparameters | depth, width, heads, `k` in kNN, number of trees | you |
| Regularization hyperparameters | weight decay, dropout, `C`, `min_samples_leaf`, kernel width | you |
| Structural / categorical | activation, kernel type, pooling, preprocessing | you |
| Nuisance | random seed, number of workers, logging interval | you, but they should not matter |

Three facts worth keeping straight:

1. **They change what the model can learn.** `k=1` in kNN is a jagged, zero-bias classifier; `k=51` is a smooth, high-bias one. `C` in an SVM is the inverse regularization strength. Depth in a tree is capacity.
2. **They change how well training finds the answer.** A learning rate ten times too large never converges; ten times too small costs ten times the compute.
3. **Tuning is itself learning from a finite sample.** `L̂(λ)` is a noisy estimate of generalization error, so choosing `λ` that minimizes it over many candidates over-fits the *selection criterion*. Cawley and Talbot (2010) showed this over-fitting can be as large as the difference between algorithms, and that it biases any subsequent performance estimate: "a non-negligible variance introduces the potential for over-fitting in model selection as well as in training the model" (https://www.jmlr.org/papers/v11/cawley10a.html). The practical fix is nested cross-validation: tune in an inner loop, estimate in an outer loop, and never report the score the tuner optimized.

The HPO handbook (Bischl et al., 2021) frames the problem in exactly these terms: minimize the estimated generalization error over a search space that may be continuous, discrete, categorical or conditional (https://arxiv.org/abs/2107.05847).

## Search space design

The search space is a modelling decision, not boilerplate. Get it wrong and no optimizer can save you.

**Element types.** `Λ` is usually a product of per-hyperparameter domains, or a graph when some knobs only exist when others are set:

- **continuous, bounded**: learning rate, weight decay, `C`, `γ`, dropout.
- **integer**: depth, number of units, `k`, number of trees.
- **categorical**: optimizer, activation, kernel, augmentation on/off.
- **conditional**: `units_l2` exists only if `n_layers >= 2`; `momentum` only for SGD; `beta1, beta2` only for Adam.

**Use log scales for scale-free quantities.** A learning rate of `1e-3` versus `2e-3` is the same *ratio* as `0.1` versus `0.2`, and ratios are what matter for gradient steps and regularization strengths. Sampling uniformly on `[1e-5, 1e-1]` puts 90% of the mass in the top decade and 0.09% in the bottom one; log-uniform puts 25% in each decade. In scikit-learn this is `loguniform`; in Optuna it is `suggest_float(..., log=True)`.

**Bounds encode priors.** Too wide wastes trials on obviously broken values; too narrow misses the optimum. Start from the literature (the learning rate that works at your batch size and model family), widen by one decade on each side, then shrink after the first look at results.

**Conditional spaces are graphs.** A tree-structured space keeps the trial valid: you never sample `beta2` for SGD. Optuna's define-by-run API makes this natural because the space is built while the trial runs, not declared upfront.

**Dimensions are not independent in effect.** Which knobs matter depends on the dataset, the architecture and the scale. A space that is well designed for a 10M-parameter model may be wrong for a 1B one; μP (below) is the principled answer to that drift.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A conditional search space drawn as a tree: the optimizer choice decides which other hyperparameters exist.">
<defs><marker id="r143a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A search space is a graph, not a box</text>
<rect class="bxa" x="175" y="38" width="130" height="32" rx="6"/>
<text x="240" y="59" text-anchor="middle">optimizer</text>
<path class="ln" d="M240,70 V92 H80 V118" marker-end="url(#r143a)"/>
<path class="ln" d="M240,70 V118" marker-end="url(#r143a)"/>
<path class="ln" d="M240,70 V92 H400 V118" marker-end="url(#r143a)"/>
<rect class="bx" x="25" y="120" width="110" height="30" rx="6"/>
<text x="80" y="140" text-anchor="middle">adam</text>
<rect class="bx" x="185" y="120" width="110" height="30" rx="6"/>
<text x="240" y="140" text-anchor="middle">sgd</text>
<rect class="bx" x="345" y="120" width="110" height="30" rx="6"/>
<text x="400" y="140" text-anchor="middle">rmsprop</text>
<path class="ln dash" d="M80,150 V178" marker-end="url(#r143a)"/>
<path class="ln dash" d="M240,150 V178" marker-end="url(#r143a)"/>
<path class="ln dash" d="M400,150 V178" marker-end="url(#r143a)"/>
<rect class="bx" x="25" y="180" width="110" height="28" rx="6"/>
<text class="s" x="80" y="198" text-anchor="middle">lr, beta1, beta2</text>
<rect class="bx" x="185" y="180" width="110" height="28" rx="6"/>
<text class="s" x="240" y="198" text-anchor="middle">lr, momentum</text>
<rect class="bx" x="345" y="180" width="110" height="28" rx="6"/>
<text class="s" x="400" y="198" text-anchor="middle">lr, alpha</text>
<text class="s m" x="240" y="236" text-anchor="middle">children exist only when the parent is chosen</text>
</svg>
<figcaption>Conditional hyperparameters make the space a tree: the optimizer choice decides which knobs exist at all.</figcaption>
</figure>

## The Knob-Turning Problem

Before any of the algorithms, there was a human turning knobs:

```
while not happy:
    train(config)
    look at the validation curve
    adjust one knob
```

Manual search is not stupid. It uses everything a number cannot: reading a loss curve, noticing that the model is underfitting before touching regularization, knowing that the dataset is small so `C` should be small. It is also how most of the literature before 2010 was configured, and it can be very efficient when only a handful of trials fit in the budget.

Its problems are just as real:

- **It does not scale.** With 10 knobs and 5 plausible values each, the product is about 10 million runs. A human samples maybe 30.
- **It is biased and irreproducible.** Two experts pick different knobs; the reasoning is not written down; the result depends on the order of experiments.
- **It is expensive in the scarcest resource.** The human's attention, not the GPU.
- **It has no memory across projects.** The next dataset starts from zero.

Every automatic method is an attempt to keep manual search's good part (use past results to choose the next trial) and drop the human from the inner loop. The three questions any tuner must answer:

1. **Proposal** — which configuration to try next?
2. **Allocation** — how much budget to give it before deciding?
3. **Stopping** — when is a trial clearly hopeless?

Grid, random, Bayesian and multi-fidelity methods are different answers to these three.

## Grid Search and Why It Wastes Your Time

Grid search enumerates a fixed set of values per hyperparameter and evaluates every combination:

```
Λ_grid = {λ : λ_j ∈ {v_j1, ..., v_jm_j} for every j}
|Λ_grid| = ∏_j m_j
```

It is the default in most tutorials because it is deterministic, easy to explain and trivially parallel. In one or two dimensions it is excellent: you can plot the whole response surface. In high dimensions it is the worst of the classic strategies.

**The projection argument.** Bergstra and Bengio (2012) make the failure precise with a two-variable function that is really one-dimensional: `f(x, y) = g(x) + h(y) ≈ g(x)`. Nine grid trials in 2-D give `g(x)` only three distinct values, because every x is repeated for each y. Nine random trials give nine distinct values of x. In `d` dimensions with `n` grid points, each axis sees only `n^(1/d)` distinct values; random search sees `n` (with probability 1).

The paper's Figure 1 states it in one sentence: "With grid search, nine trials only test g(x) in three distinct places. With random search, all nine trials explore distinct values of g."

**The numbers get silly fast.** A 32-dimensional DBN space with 3 values per knob is `3^32 ≈ 1.9 × 10^15` runs. Even 5 values on 10 knobs is ~9.8 million runs. The cost is exponential in the number of dimensions, and most of those dimensions turn out not to matter.

**When grid search is right anyway:**

- 1-3 dimensions, where you want the whole surface;
- a final small sweep to produce a clean ablation table;
- a discrete, tiny space where exhaustive is cheap;
- reproducibility theatre: "we tried every combination" is easy to defend.

The rule of thumb: grid search is a *visualization tool* for low dimensions, not a *search algorithm* for high ones.

## Grid Search — What Happens Under the Hood

In scikit-learn, `GridSearchCV(estimator, param_grid, cv=5, scoring=None, n_jobs=None, refit=True)` does this (https://scikit-learn.org/stable/modules/grid_search.html):

1. `ParameterGrid(param_grid)` expands the dict of lists into the Cartesian product, a list of parameter dicts. `param_grid` may be a list of dicts to search disjoint spaces.
2. For each candidate, the cross-validator (`KFold(5)` by default, `StratifiedKFold` for classifiers) splits the training data into `cv` train/validation folds.
3. For every candidate × fold, it clones the estimator, fits it on the fold's train part and scores it on the validation part: `n_candidates × cv` fits.
4. Scores are averaged per candidate; the best mean score wins (`best_index_`, `best_params_`, `best_score_`).
5. If `refit=True`, it fits the best candidate once more on all the training data and stores it as `best_estimator_`; `predict` uses that. With `refit=False`, no final model is stored.

Things that bite in practice:

- **Cost.** `n_candidates × cv + 1` full fits. Parallelism (`n_jobs`) helps wall-clock time but not total compute.
- **Leakage.** Any preprocessing (scaling, feature selection, target encoding) must live inside a `Pipeline` and be part of the search, or each fold's validation set leaks into its own preprocessing. Put the step name in the grid: `"scaler__with_mean": [True, False]`.
- **Selection bias.** The reported `best_score_` is the maximum of many noisy estimates, so it is optimistic. Report a nested-CV number, not `best_score_`, as the final estimate (Cawley and Talbot, 2010).
- **Failed fits.** `error_score="raise"` turns a bad combination into an immediate error instead of a silent `nan`.
- **Memory of results.** `cv_results_` holds all scores; with many candidates and large arrays it can be big.
- **No early stopping.** Every candidate runs to completion, which is exactly the waste Hyperband later fixes.

`RandomizedSearchCV` keeps the same machinery and replaces step 1 with `n_iter` samples drawn from `param_distributions` (any object with an `rvs` method, e.g. `scipy.stats.loguniform`). `HalvingGridSearchCV` adds successive halving over the candidates: the bridge from grid search to Hyperband.

## Random Search: The Lazy Genius

Random search is four lines:

```
for t in 1..T:
    λ_t ~ p(λ)          # uniform or log-uniform over the same space
    score_t = evaluate(λ_t)
return argmax_t score_t
```

No model, no memory, no assumptions beyond the sampling distribution. And yet it beats grid search in high dimensions. The reason is **low effective dimensionality**: most objective functions depend strongly on a few directions and weakly on the rest. If `f(x_1..x_d) ≈ g(x_S)` with `|S| = k ≪ d`, then random search draws `T` distinct values in *every* coordinate, so it explores the important subspace as if it had run `T` trials in `k` dimensions. Grid search explores it with only `T^(k/d)` distinct combinations. For `d = 32`, `k = 2`, `T = 1000`: grid gives about `1000^(1/16) ≈ 1.5` effective points; random gives 1000.

Bergstra and Bengio (2012) verified this empirically on a 32-dimensional DBN space (https://www.jmlr.org/papers/v13/bergstra12a.html):

- against a pure grid search: random search found models as good or better in a fraction of the computation;
- against a thoughtful manual + grid search: statistically equal on **4 of 7** datasets, superior on **1 of 7**;
- a Gaussian-process analysis of the hyperparameter-to-validation-score function found effective dimensionality of **1 to 4**, i.e. "for most data sets only a few of the hyper-parameters really matter, but different hyper-parameters are important on different data sets. This phenomenon makes grid search a poor choice for configuring algorithms for new data sets."

Random search also has properties no grid has: it is **anytime** (the first trial is a valid result, stop whenever), **embarrassingly parallel** (each trial independent), and **fair** as a baseline (any adaptive method must beat it to justify itself).

Its weakness is the flip side of having no model: trial 500 is drawn from the same distribution as trial 1, even after 499 clear failures. It cannot exploit structure, and it cannot stop a bad trial early. That is the gap Bayesian optimization fills.

## Bayesian Optimization: Learning From Failures

Bayesian optimization (BO) is the principled answer to "use past trials to choose the next one." It builds a cheap probabilistic surrogate of the expensive objective and uses the surrogate's uncertainty to decide where to look.

History, briefly: Bayesian optimization for expensive black-box functions goes back to the 1960s-70s (Kushner 1964; Mockus and co-workers). Jones, Schonlau and Welch (1998) made it practical for engineering design with EGO ("Efficient Global Optimization"), which combined a GP with expected improvement and a branch-and-bound optimizer (https://doi.org/10.1023/A:1008306431147). Brochu, Cora and de Freitas (2010) is the standard tutorial (https://arxiv.org/abs/1012.2599). Snoek, Larochelle and Adams (2012) brought it to machine-learning hyperparameters (https://arxiv.org/abs/1206.2944); Bergstra et al. (2011) replaced the GP with TPE (https://papers.nips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html).

The generic sequential model-based optimization (SMBO) loop, exactly as in the TPE paper's Figure 1:

```
H = ∅
for t = 1, 2, ...:
    fit model M_t to H                    # surrogate: GP, TPE, random forest
    x* = argmax_x a(x | M_t)              # acquisition: where to look next
    y* = evaluate f(x*)                  # one expensive training run
    H = H ∪ {(x*, y*)}
return best (x*, y*) in H
```

Two components, two design decisions:

- **The surrogate** `M_t` approximates `f`. It must be cheap to fit and to predict, and it must expose uncertainty.
- **The acquisition** `a(x)` scores each candidate by how useful its evaluation would be. It is where exploration versus exploitation is decided.

Why "Bayesian"? A prior over functions plus observed data gives a posterior; the acquisition is a decision-theoretic functional of that posterior. The prior matters most when data is scarce, which is exactly the HPO regime (tens of trials, not millions).

## Gaussian process surrogates

A Gaussian process is a distribution over functions such that any finite set of values is jointly Gaussian:

```
f(x) ~ GP(m(x), k(x, x'))
[f(x_1), ..., f(x_n)] ~ N(m, K),   K_ij = k(x_i, x_j)
```

`m(x)` is the mean function (often zero after centering), `k` the covariance kernel. Any smooth-ish function is a plausible draw; the kernel sets the smoothness.

**Kernels.** The radial basis function `k = exp(-||x - x'||² / (2ℓ²))` assumes very smooth functions. The Matérn 5/2 used by Snoek et al. is less smooth and better for real loss surfaces. **ARD** (automatic relevance determination) gives each dimension its own length scale `ℓ_j`: a small `ℓ_j` means the function changes quickly in that dimension, so it is relevant; a huge `ℓ_j` means it is nearly flat, so it is irrelevant. The GP thus learns a soft version of the same "few dimensions matter" story that motivates random search.

**Posterior predictive.** With zero mean, noise `σ_n²`, and `k_* = [k(x*, x_1), ..., k(x*, x_n)]^T` (Rasmussen and Williams, GPML, eq. 2.25-2.26, https://gaussianprocess.org/gpml/):

```
μ(x*) = k_*^T (K + σ_n² I)^{-1} y
σ²(x*) = k(x*, x*) - k_*^T (K + σ_n² I)^{-1} k_*
```

The mean interpolates the observed values (smoothed by noise); the variance shrinks to the noise floor near observed points and grows away from them. That is exactly the "where have I looked, where am I unsure" map the acquisition function needs.

**Kernel hyperparameters** (length scales, noise, amplitude) are fit by maximizing the log marginal likelihood (GPML eq. 5.8):

```
log p(y | X, θ) = -½ y^T K_y^{-1} y - ½ log |K_y| - (n/2) log 2π,   K_y = K + σ_n² I
```

The first term rewards fitting the data, the second penalizes complexity (the determinant grows when the kernel claims lots of independent variation), the third is constant. Marginal likelihood is the Occam's razor that keeps ARD from declaring every dimension relevant.

**Cost and limits.** Fitting is `O(n³)` in the number of observed trials (a Cholesky of an `n × n` matrix), prediction `O(n²)`. For HPO `n` is small (tens to hundreds), so this is cheap compared to training. The limits show up when `n` is large, when the space is discrete or conditional, or when the objective is noisy and non-stationary: a GP assumes a single smooth sample path. The alternatives that grew out of those limits: random-forest surrogates (SMAC), TPE (next section), and multi-fidelity methods that shorten each trial instead of modelling it better.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A Gaussian process posterior over loss with three observed trials, its uncertainty band, and an acquisition curve whose peak picks the next trial.">
<defs><marker id="r143b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Surrogate + acquisition, one step</text>
<path class="gr" d="M50,230 H460"/>
<path class="gr" d="M50,230 V40"/>
<text class="s m" x="466" y="234">λ</text>
<text class="s m" x="20" y="44">loss</text>
<path class="la" d="M50,195 C80,192 100,180 130,160 C170,133 200,112 240,112 C280,112 310,150 350,168 C390,183 430,188 460,188"/>
<path class="ln dash" d="M50,175 C80,168 100,148 130,120 C170,85 200,70 240,72 C280,76 310,125 350,145 C390,160 430,165 460,165"/>
<path class="ln dash" d="M50,215 C80,210 100,202 130,192 C170,170 200,155 240,152 C280,155 310,180 350,192 C390,203 430,208 460,208"/>
<circle class="fo" cx="130" cy="160" r="5"/>
<circle class="fo" cx="240" cy="112" r="5"/>
<circle class="fo" cx="350" cy="168" r="5"/>
<path class="la" d="M300,50 H330"/>
<text class="s" x="336" y="54">mean</text>
<path class="ln dash" d="M380,50 H410"/>
<text class="s" x="416" y="54">±1σ</text>
<path class="ln dash" d="M160,105 V180"/>
<path class="gr" d="M50,300 H460"/>
<text class="s m" x="24" y="304">EI</text>
<path class="la" d="M50,298 C90,297 120,294 145,282 C155,277 165,276 175,284 C190,294 220,298 260,299 C320,300 400,299 460,299"/>
<circle class="fa" cx="160" cy="276" r="4"/>
<path class="la dash" d="M160,272 V186" marker-end="url(#r143b)"/>
<text class="s ac" x="178" y="280">argmax EI</text>
<text class="s m" x="50" y="316">the peak of EI is the next configuration to train</text>
</svg>
<figcaption>The GP gives a mean and an uncertainty band; the acquisition function turns both into the next point to evaluate.</figcaption>
</figure>

## Acquisition functions

Three classics (minimization, incumbent `f*`, posterior `μ(x), σ(x)`):

**Probability of improvement (PI).**

```
PI(x) = Φ((μ(x) - f* - ξ) / σ(x))
```

The probability that the next point beats the incumbent by at least `ξ`. It is greedy: a point with a tiny predicted improvement but tiny variance can win, and it often over-exploits.

**Expected improvement (EI).** With `z = (f* - μ(x) - ξ) / σ(x)`:

```
EI(x) = E[max(f* - f(x), 0)]
      = (f* - μ(x) - ξ) Φ(z) + σ(x) φ(z)
```

The first term rewards being better than the incumbent on average (exploitation), the second rewards uncertainty (exploration). It is closed-form for a GP, non-negative, and vanishes where the model is both certain and no better than the incumbent. EI is the workhorse.

**Upper confidence bound (UCB).**

```
UCB(x) = μ(x) + κ σ(x)
```

Optimistic in the face of uncertainty; `κ` sets how much to explore. GP-UCB (Srinivas et al., 2010) gives regret bounds with `κ_t` growing slowly over time.

**Practical details that matter more than the choice of formula:**

- **Optimize the acquisition, not the objective.** EI is highly multimodal, so use a grid or Latin hypercube plus local search (L-BFGS with restarts, CMA-ES), or sample candidates.
- **Cost-aware acquisition.** Snoek et al. (2012) proposed expected improvement *per second*: divide by the expected training time, which varies by orders of magnitude across configurations (a huge learning rate may diverge in one epoch, a deep model may take hours). They model duration and integrate it out.
- **Parallel BO.** With several workers free at once, evaluate a batch. Monte Carlo EI (Snoek et al. 2012), q-EI and knowledge gradient do this; the cheap alternative is "constant liar" (fill imagined observations and re-run EI).
- **Warm start.** If a previous study on a similar task exists, seed the GP with those observations instead of starting from zero.

Snoek et al.'s headline result: on CIFAR-10, GP-EI with an ARD Matérn 5/2 kernel, integrated over GP hyperparameters, reached **14.98% test error**, while a human expert's carefully tuned configuration sat at **18%**; "our algorithms surpassed a human expert at selecting hyperparameters on the competitive CIFAR-10 dataset and as a result beat the state of the art by over 3%."

## TPE: model P(x|y), not P(y|x)

The tree-structured Parzen estimator (Bergstra, Bardenet, Bengio, Kégl, 2011) flips the modelling question. Instead of a GP over `p(y|x)`, model `p(x|y)` and `p(y)` directly:

```
p(x|y) = l(x)  if y < y*
         g(x)  if y ≥ y*
```

`l(x)` is the density of configurations that did well (the "good" set), `g(x)` the density of the rest. `y*` is a quantile `γ` of observed losses, so `p(y < y*) = γ`. Both densities are Parzen estimators: a mixture of one kernel per observation, with the tree structure handling conditional parameters.

The EI derivation then collapses beautifully (TPE paper, eq. 3):

```
EI_{y*}(x) ∝ (γ + (1 - γ) g(x)/l(x))^{-1}
```

So maximizing EI means maximizing the ratio `l(x)/g(x)`: points that are likely under the good density and unlikely under the bad one. The algorithm samples candidates from `l` and keeps the one with the smallest `g/l`.

Why it won users: the runtime is linear in the number of observations (versus cubic for a GP), it handles mixed and conditional spaces natively, it has few hyperparameters, and it parallelizes well. It is still the default sampler in Optuna. Its weakness is that `l` and `g` are local density estimates with no smoothness assumption across distant regions, so it can be slower than a GP on smooth low-dimensional problems.

## Hyperband: race configurations at low fidelity

Both BO and random search train every trial to completion. In deep learning that is the dominant cost, and most configurations are clearly bad after a few epochs. Multi-fidelity methods spend the budget where the learning curve says it should go.

**Successive halving** (Jamieson and Talwalkar, 2016; also called the bandit approach): given `n` configurations and budget `B`, give each `r = B/n`, evaluate, keep the best `1/η`, multiply `r` by `η`, repeat. Every rung costs the same `B`, and the final survivor gets `B` all to itself. The catch: you must choose `n` (explore many at low fidelity) versus `r` (exploit few at high fidelity), and you do not know which is right.

**Hyperband** (Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar, 2017/2018, https://arxiv.org/abs/1603.06560) hedges that choice: run several successive-halving brackets with different `n`/`r` trade-offs. Parameterized by the maximum resource `R` and halving rate `η`:

```
s_max = floor(log_η R)
for s in {s_max, ..., 0}:
    n = ceil( (B/R) · η^s / (s + 1) )
    r = R · η^{-s}
    run SuccessiveHalving(n, r)      # each bracket spends B
B = (s_max + 1) R
```

`s = s_max` is the most exploratory bracket (many configs, one unit of resource); `s = 0` is the most exploitative (few configs, full resource). The paper frames the whole thing as a pure-exploration **non-stochastic infinite-armed bandit**: configurations are arms, resource is the reward proxy, and the goal is to identify the best arm with high probability.

Worked example from the paper, `R = 81`, `η = 3` → `s_max = 4`, five brackets. The two extremes:

| Bracket | n configs | r epochs | What happens |
|---|---|---|---|
| s = 4 (most exploratory) | 81 | 1 | 81×1 → 27×3 → 9×9 → 3×27 → 1×81 |
| s = 0 (most exploitative) | 5 | 81 | 5×81 → 1×81 |

Every bracket spends about `B = (s_max + 1)R = 405` epoch-evaluations, so the full five-bracket run costs about `(s_max + 1)B = 2025`. Recommendations from the paper: `η = 3` or `4` (small values give many brackets; `R = 81, η = 3` gives five); only run brackets that do a baseline level of exploration.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Successive halving: nine configurations train for one epoch, the best three train for three epochs, and the best one trains for nine epochs.">
<defs><marker id="r143c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Successive halving: one bracket</text>
<text class="s m" x="20" y="38">η = 3, so keep the best third after each rung</text>
<text class="s m" x="20" y="76">r = 1</text>
<rect class="bx" x="60" y="58" width="28" height="28"/>
<rect class="bx" x="96" y="58" width="28" height="28"/>
<rect class="bx" x="132" y="58" width="28" height="28"/>
<rect class="bx" x="168" y="58" width="28" height="28"/>
<rect class="bx" x="204" y="58" width="28" height="28"/>
<rect class="bx" x="240" y="58" width="28" height="28"/>
<rect class="bx" x="276" y="58" width="28" height="28"/>
<rect class="bx" x="312" y="58" width="28" height="28"/>
<rect class="bx" x="348" y="58" width="28" height="28"/>
<text class="s m" x="392" y="76">9 configs</text>
<text class="s m" x="20" y="146">r = 3</text>
<rect class="bxo" x="96" y="128" width="28" height="28"/>
<rect class="bxo" x="204" y="128" width="28" height="28"/>
<rect class="bxo" x="312" y="128" width="28" height="28"/>
<text class="s m" x="392" y="146">3 configs</text>
<text class="s m" x="20" y="216">r = 9</text>
<rect class="bxo" x="96" y="198" width="28" height="28"/>
<text class="s m" x="392" y="216">1 config</text>
<path class="ln" d="M110,86 V126" marker-end="url(#r143c)"/>
<path class="ln" d="M218,86 V126" marker-end="url(#r143c)"/>
<path class="ln" d="M326,86 V126" marker-end="url(#r143c)"/>
<path class="ln" d="M110,156 V196" marker-end="url(#r143c)"/>
<text class="s m" x="20" y="256">Each rung trains survivors η× longer for the same total cost.</text>
<text class="s m" x="20" y="274">Hyperband runs many brackets: many configs briefly, or few configs fully.</text>
</svg>
<figcaption>Successive halving spends the same budget on every rung: many configurations briefly, then few configurations for longer.</figcaption>
</figure>

**ASHA** (asynchronous successive halving, Li et al., 2018, https://arxiv.org/abs/1810.05934) removes the synchronous rungs: trials are promoted as soon as they beat the median of their rung, so a slow trial never blocks the others. It is the practical version in Ray Tune and Optuna's ASHA pruner.

**Known biases.** Early-epoch scores are noisy and can favour fast starters (high learning rate, shallow models) over configurations that would win at convergence. The resource axis must correlate with final performance, and a little noise is tolerable but not free.

## BOHB and the productized stack

**BOHB** (Falkner, Klein, Hutter, 2018, https://arxiv.org/abs/1807.01774) combines the two families: Hyperband's brackets decide *how much* budget each configuration gets, and TPE decides *which* configuration to try next inside each bracket, trained on all observations so far (with a minimum number of random trials before the model kicks in). It combines the strengths of both and is the canonical "Bayesian optimization with early stopping" method.

**Optuna** (Akiba et al., KDD 2019, https://arxiv.org/abs/1907.10902) is the framework that made the lineage usable: a define-by-run API (the search space is code, so conditional spaces are natural), TPE as the default sampler, a pruning API (`MedianPruner`, ASHA, Hyperband), pluggable storage (in-memory, SQLite, Postgres) for distributed studies, a dashboard, and integrations for most training frameworks.

**Ray Tune** (Liaw et al., 2018, https://arxiv.org/abs/1807.05118) focuses on distributed execution: many trials across a cluster, ASHA and population-based training (PBT) as schedulers. **PBT** (Jaderberg et al., 2017) evolves a population *during* training: the worst members copy weights and hyperparameters from the best and perturb them, so the budget follows the winners.

**Ax / BoTorch** (Balandat et al., 2019, https://arxiv.org/abs/1910.06403) is the GP-BO line made industrial: Monte Carlo acquisition functions, q-EI, multi-objective, constrained, and cost-aware BO.

The modern default stack is: Optuna or Ray Tune as the driver, TPE or a GP for proposal, ASHA or Hyperband for pruning, and a tracked study (SQLite/Postgres plus MLflow or W&B) for reproducibility.

## Warm starts and transfer

The last step in the lineage is not a new sampler but a new assumption: *don't start from zero*.

- **Warm-start BO.** Seed the surrogate with observations from a previous study on a similar task, or meta-learn the GP prior across tasks.
- **Multi-fidelity as transfer.** Successive halving is transfer from short runs to long runs.
- **μP / Tensor Programs V** (Yang et al., 2022, https://arxiv.org/abs/2203.03466): in the maximal update parameterization many optimal hyperparameters stay stable as model size changes. μTransfer means tuning them on a small model and applying them zero-shot to the full-sized one: the paper tunes pretraining HPs on a 13M-parameter model and beats published BERT-large (350M) numbers for the cost of one BERT-large pretraining run.
- **Learning-curve extrapolation.** Fit a curve to early epochs and stop or promote on the predicted final score.

The lesson: hyperparameters are not independent of scale. The search space itself moves when the model grows, which is why "we tuned it on the small model" is only valid under a transfer guarantee like μP.

## The lineage in one table

| Era | Method | Uses past trials? | Cost per decision | Best when |
|---|---|---|---|---|
| pre-2000s | manual search | human memory | one training run | few knobs, expert available |
| 1990s- | grid search | no | `n_candidates × k` fits | 1-3 dims, ablations |
| 2012 | random search | no | one trial | high-dim, cheap trials, baseline |
| 1978/1998/2012 | GP Bayesian optimization | yes, GP posterior | `O(n³)` fit | expensive trials, small `n` |
| 2011 | TPE | yes, `l(x)/g(x)` | `O(n)` | mixed/conditional spaces |
| 2016-18 | Hyperband / ASHA | racing only | low-fidelity trials | cheap early stopping |
| 2018 | BOHB | TPE + racing | both | deep learning budget |
| 2019+ | Optuna / Ray Tune / Ax | pluggable | framework | production |
| 2022+ | μP / transfer | across models | proxy model | large model families |

## Practical defaults

1. **Write down the space.** Types, bounds, scales (log for lr/weight decay/`C`/`γ`), conditionals. The space is half the result.
2. **Always run random search first.** It is the baseline; if TPE cannot beat it in the same budget, the space or the metric is the problem.
3. **Budget decides the method.** Few trials (< 50): random or TPE. Expensive trials, small `n`: GP-BO. Deep learning with epochs: Hyperband/ASHA, then BOHB. Huge model families: tune with μP on a proxy.
4. **Cross-validate correctly.** Preprocessing inside the pipeline; nested CV for the number you report; one seed is not enough for small datasets.
5. **Prune aggressively.** Median or ASHA pruners, with a warm-up rung so no trial dies at epoch 0.
6. **Log every trial.** Config, score, duration, seed, code version. A study without a log is a story, not a result.
7. **Never tune on the test set.** Not once, not "just to check."

## The single fact

Hyperparameter search evolved from *enumerating* a fixed lattice (grid), to *sampling* it (random), to *modelling* the response surface and choosing the next trial by expected improvement (GP-BO), to *modelling the conditional density ratio* (TPE), to *racing configurations at low fidelity* (Hyperband), to *combining both* (BOHB), and the reason random search beat grid search is the same reason all of it works: most objectives have low effective dimensionality, so a search that covers every dimension independently wastes nothing on the dimensions that do not matter, while a grid wastes exponentially much on exactly those.

## What is still missing

- A hands-on benchmark of the same task under grid, random, TPE and GP-BO at equal budget (lab work).
- The theory of regret bounds for GP-UCB and Hyperband in more detail.
- Multi-objective HPO (Pareto front of accuracy vs latency vs memory) — only named here.
- Population-based training and learning-curve extrapolation as full sections.

## Next targets

- The neighbouring topics: 142 (baselines and earning complexity) and 144 (experiment tracking and reproducibility).
- The same-section long read: `content/book/ch04/05-model-selection.md`.

## Sources

- Bergstra, J. and Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. JMLR 13:281-305. https://www.jmlr.org/papers/v13/bergstra12a.html
- Bergstra, J., Bardenet, R., Bengio, Y., Kégl, B. (2011). Algorithms for Hyper-Parameter Optimization. NIPS 24. https://papers.nips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html
- Snoek, J., Larochelle, H., Adams, R. P. (2012). Practical Bayesian Optimization of Machine Learning Algorithms. https://arxiv.org/abs/1206.2944
- Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., Talwalkar, A. (2018). Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. https://arxiv.org/abs/1603.06560
- Falkner, S., Klein, A., Hutter, F. (2018). BOHB: Robust and Efficient Hyperparameter Optimization at Scale. https://arxiv.org/abs/1807.01774
- Li, L., Jamieson, K., Rostamizadeh, A., Gonina, E., Hardt, M., Recht, B., Talwalkar, A. (2018). A System for Massively Parallel Hyperparameter Tuning (ASHA). https://arxiv.org/abs/1810.05934
- Bischl, B. et al. (2021). Hyperparameter Optimization: Foundations, Algorithms, Best Practices and Open Challenges. https://arxiv.org/abs/2107.05847
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press. https://gaussianprocess.org/gpml/
- Jones, D. R., Schonlau, M., Welch, W. J. (1998). Efficient Global Optimization of Expensive Black-Box Functions. Journal of Global Optimization 13:455-492. https://doi.org/10.1023/A:1008306431147
- Brochu, E., Cora, V. M., de Freitas, N. (2010). A Tutorial on Bayesian Optimization of Expensive Cost Functions. https://arxiv.org/abs/1012.2599
- Cawley, G. C. and Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. JMLR 11:2079-2107. https://www.jmlr.org/papers/v11/cawley10a.html
- Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD. https://arxiv.org/abs/1907.10902
- Liaw, R. et al. (2018). Tune: A Research Platform for Distributed Model Selection and Training. https://arxiv.org/abs/1807.05118
- Balandat, M. et al. (2019). BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization. https://arxiv.org/abs/1910.06403
- Yang, G. et al. (2022). Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer. https://arxiv.org/abs/2203.03466
- scikit-learn: Tuning the hyper-parameters of an estimator. https://scikit-learn.org/stable/modules/grid_search.html
- Optuna documentation. https://optuna.readthedocs.io/en/stable/
