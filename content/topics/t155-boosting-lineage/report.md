# 155 — Boosting lineage (AdaBoost → GBM → XGBoost → LightGBM → CatBoost → tabular FMs)

**Part:** 04 Classical Machine Learning > Trees & Ensembles
**Status:** done
**Started:** 2026-12-22
**Method:** Read the primary papers → pull the one idea each generation added → write the lineage as one story

## What we are looking at

Boosting is one loop repeated: **predict, look at what is wrong, add a small model that fixes it**. Bagging trains many models independently and averages them to cut variance; boosting trains them *in sequence*, each one on the mistakes of the ensemble so far, to cut bias. The lineage is the same loop with one piece upgraded at a time:

| Generation | Year | Piece upgraded |
|---|---|---|
| AdaBoost | 1995–97 | the *error signal*: reweight misclassified examples |
| Gradient boosting | 2001 | the *loss*: fit the negative gradient of any differentiable loss |
| XGBoost | 2016 | the *objective*: second-order Taylor + explicit regularization; the *system*: sparsity-aware, cache-aware, distributed |
| LightGBM | 2017 | the *speed*: histograms, GOSS, EFB, leaf-wise growth |
| CatBoost | 2018 | the *bias*: ordered boosting and ordered target statistics for categoricals |
| Tabular foundation models | 2022–25 | whether we *train at all*: in-context prediction from a pretrained prior |

Everything after gradient boosting is still gradient boosting. The differences are what estimate of the gradient is used, how the tree is grown, and how much of it is regularized.

<figure class="dg">
<svg viewBox="0 0 480 332" role="img" aria-label="A vertical timeline of six generations. 1997 AdaBoost: reweight mistakes. 2001 Gradient boosting: fit the negative gradient. 2016 XGBoost: second order plus regularization. 2017 LightGBM: histograms, GOSS, EFB. 2018 CatBoost: ordered boosting and categorical features. 2022 to 2025 tabular foundation models: in-context learning.">
<text class="h" x="20" y="22">One loop, six generations</text>
<path class="ln" d="M52,50 V300"/>
<circle class="fa" cx="52" cy="62" r="4"/>
<circle class="fa" cx="52" cy="104" r="4"/>
<circle class="fa" cx="52" cy="146" r="4"/>
<circle class="fa" cx="52" cy="188" r="4"/>
<circle class="fa" cx="52" cy="230" r="4"/>
<circle class="fa" cx="52" cy="272" r="4"/>
<rect class="bxa" x="70" y="46" width="76" height="32" rx="4"/>
<text class="s mono" x="108" y="67" text-anchor="middle">1997</text>
<rect class="bx" x="156" y="46" width="90" height="32" rx="4"/>
<text class="s" x="201" y="67" text-anchor="middle">AdaBoost</text>
<text class="s m" x="256" y="67">reweight mistakes</text>
<rect class="bxa" x="70" y="88" width="76" height="32" rx="4"/>
<text class="s mono" x="108" y="109" text-anchor="middle">2001</text>
<rect class="bx" x="156" y="88" width="90" height="32" rx="4"/>
<text class="s" x="201" y="109" text-anchor="middle">Gradient boosting</text>
<text class="s m" x="256" y="109">fit −∂L/∂F</text>
<rect class="bxa" x="70" y="130" width="76" height="32" rx="4"/>
<text class="s mono" x="108" y="151" text-anchor="middle">2016</text>
<rect class="bx" x="156" y="130" width="90" height="32" rx="4"/>
<text class="s" x="201" y="151" text-anchor="middle">XGBoost</text>
<text class="s m" x="256" y="151">2nd order + penalty</text>
<rect class="bxa" x="70" y="172" width="76" height="32" rx="4"/>
<text class="s mono" x="108" y="193" text-anchor="middle">2017</text>
<rect class="bx" x="156" y="172" width="90" height="32" rx="4"/>
<text class="s" x="201" y="193" text-anchor="middle">LightGBM</text>
<text class="s m" x="256" y="193">histograms, GOSS, EFB</text>
<rect class="bxa" x="70" y="214" width="76" height="32" rx="4"/>
<text class="s mono" x="108" y="235" text-anchor="middle">2018</text>
<rect class="bx" x="156" y="214" width="90" height="32" rx="4"/>
<text class="s" x="201" y="235" text-anchor="middle">CatBoost</text>
<text class="s m" x="256" y="235">ordered boosting</text>
<rect class="bxa" x="70" y="256" width="76" height="32" rx="4"/>
<text class="s mono" x="108" y="277" text-anchor="middle">2022–25</text>
<rect class="bx" x="156" y="256" width="90" height="32" rx="4"/>
<text class="s" x="201" y="277" text-anchor="middle">Tabular FMs</text>
<text class="s m" x="256" y="277">predict in context</text>
<text class="s m" x="20" y="320">Each row keeps the loop and replaces one part of it.</text>
</svg>
<figcaption>The lineage is cumulative: each generation keeps the boosting loop and upgrades one piece of it.</figcaption>
</figure>

## The boosting philosophy

A single deep tree has low bias and high variance. A single stump has high bias and low variance. Bagging attacks the first problem: average many high-variance models and the variance falls. Boosting attacks the second: add many high-bias models, each one fitted to what the current ensemble still gets wrong, and the bias falls.

Write the ensemble after `m` rounds as an additive model:

```text
F_m(x) = F_{m-1}(x) + ν · f_m(x),     ν = learning rate (shrinkage)
```

`f_m` is a weak learner (usually a shallow tree), `ν` is small (0.01–0.1). Three questions define every boosting algorithm:

1. **What is "wrong"?** The loss on each example, or a weighted version of it.
2. **What does the next model fit?** The negative gradient of that loss (or, in AdaBoost, the reweighted labels).
3. **How big is the step?** A line search, shrunk by `ν`.

The committee analogy from the long read still holds, but the relay team is the right picture: runner 1 gives a rough time, runner 2 only has to fix runner 1's error, runner 3 fixes what is left. Each runner specializes in the mistakes of the ones before.

## Sequential ensemble correction

The key structural fact: **the models are not independent**. `f_m` is trained on data that depends on `F_{m-1}`, and `F_{m-1}` depends on `f_1 … f_{m-1}`. That gives boosting its power (each model targets the current error) and its danger (it can chase noise).

- Adding trees helps until the ensemble starts fitting label noise; validation loss then rises. This is why early stopping is mandatory.
- Bagging: more trees never hurts. Boosting: more trees can hurt.
- Shrinkage `ν < 1` trades compute for generalization: each tree is only a partial correction, so errors in one tree get diluted by later ones.
- Randomized variants (row subsampling, column subsampling) decorrelate the trees and usually improve accuracy as well as speed.

## AdaBoost

**Setup.** Binary labels `y ∈ {−1, +1}`, training set of `n` points, weights `w_i` initialized to `1/n`.

**Round t.**
1. Train weak learner `h_t` on the weighted data.
2. Weighted error: `ε_t = Σ_i w_i · [h_t(x_i) ≠ y_i] / Σ_i w_i`.
3. Learner weight: `α_t = ½ · ln((1 − ε_t) / ε_t)`.
4. Update: `w_i ← w_i · exp(−α_t · y_i · h_t(x_i))`, then renormalize.

**Final model:** `H(x) = sign( Σ_t α_t · h_t(x) )`.

**Why that α.** AdaBoost is forward stagewise additive modeling with exponential loss `L(F) = Σ_i exp(−y_i F(x_i))`. With `w_i = exp(−y_i F_{t−1}(x_i))`, one round minimizes

```text
Σ_i w_i · exp(−α · y_i · h_t(x_i))
  = e^{−α} · (1 − ε_t) · W + e^{α} · ε_t · W,     W = Σ_i w_i
```

Setting the derivative to zero gives `e^{2α} = (1 − ε_t)/ε_t`, so `α_t = ½ ln((1 − ε_t)/ε_t)`. A 10% error rate gives `α ≈ 1.10`; a 50% error rate gives `α = 0` (a coin flip gets no vote).

**Why it generalizes.** The training-error bound is

```text
training error ≤ Π_t 2√(ε_t(1 − ε_t)) = Π_t √(1 − 4γ_t²) ≤ exp(−2 Σ_t γ_t²)
```

where `γ_t = ½ − ε_t` is the edge. As long as each weak learner is a little better than chance, training error falls exponentially. The margin theory of Schapire et al. (1998) explains the surprising part: test error often keeps falling after training error hits zero, because AdaBoost keeps increasing the margins of the correctly classified points.

**Weaknesses.**
- Exponential loss punishes mistakes very hard, so label noise and outliers get huge weights and can hijack later rounds.
- Needs a weak learner that can handle weights.
- Multiclass versions are awkward: AdaBoost.M1 fails if the weak learner is too weak (error ≥ ½), so SAMME adds `ln(K − 1)` to `α`.

**Variants.** AdaBoost.M1/M2 (multiclass), AdaBoost.R2 (regression), SAMME and SAMME.R (scikit-learn's multiclass forms), BrownBoost and LogitBoost (different loss).

## Gradient boosting: hiking down a valley

Friedman (2001) generalized AdaBoost from exponential loss to **any differentiable loss**. The move is to stop thinking of the model as a weighted vote and start thinking of it as a function `F` being optimized.

**Functional gradient descent.** The loss `L(F) = Σ_i l(y_i, F(x_i))` is a function of a function. Its negative functional gradient at the current `F` is just the vector of negative partial derivatives:

```text
r_im = − ∂l(y_i, F(x_i)) / ∂F(x_i)   evaluated at F = F_{m−1}
```

`r_im` is the **pseudo-residual** of example `i`. It is the direction in which `F(x_i)` should move to reduce the loss fastest. For squared loss it is the ordinary residual `y_i − F(x_i)`; for other losses it is a different error signal.

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="One boosting round. Start from F equal to 6. With y equal to 10 the residual is 4. A tree fitted to the residual predicts 3.5. With learning rate 0.1 the new prediction is 6 plus 0.1 times 3.5, which is 6.35.">
<defs><marker id="t155r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One round, squared loss</text>
<rect class="bx" x="20" y="40" width="200" height="36" rx="5"/>
<text class="s mono" x="120" y="63" text-anchor="middle">F₀ = 6   (all rows)</text>
<path class="la" d="M120,76 V104" marker-end="url(#t155r2a)"/>
<rect class="bxa" x="20" y="108" width="200" height="36" rx="5"/>
<text class="s mono" x="120" y="131" text-anchor="middle">r = y − F₀ = 10 − 6 = 4</text>
<path class="la" d="M120,144 V172" marker-end="url(#t155r2a)"/>
<rect class="bx" x="20" y="176" width="200" height="36" rx="5"/>
<text class="s mono" x="120" y="199" text-anchor="middle">tree h on (x, r):  h = 3.5</text>
<path class="la" d="M120,212 V240" marker-end="url(#t155r2a)"/>
<rect class="bxo" x="20" y="244" width="200" height="36" rx="5"/>
<text class="s mono" x="120" y="267" text-anchor="middle">F₁ = 6 + 0.1 · 3.5 = 6.35</text>
<text class="s m" x="252" y="63">the target y = 10</text>
<text class="s m" x="252" y="131">what we are still off by</text>
<text class="s m" x="252" y="199">fits the error, not y</text>
<text class="s m" x="252" y="267">moved 0.35 toward 10</text>
</svg>
<figcaption>Each tree is fitted to the pseudo-residual, and only a shrunken fraction of its prediction is added.</figcaption>
</figure>

**Pseudo-residuals for common losses.**

| Loss | `l(y, F)` | `−∂l/∂F` |
|---|---|---|
| Squared | `½(y − F)²` | `y − F` |
| Absolute | `|y − F|` | `sign(y − F)` |
| Huber | quadratic near 0, linear far | `y − F` clipped |
| Logistic (y ∈ {0,1}) | `−[y ln p + (1−y) ln(1−p)]`, `p = σ(F)` | `y − p` |
| Exponential (y ∈ {−1,1}) | `e^{−yF}` | `y · e^{−yF}` |
| Poisson | `e^F − yF` | `y − e^F` |

AdaBoost is the exponential-loss case. Squared loss gives plain residual fitting, which is why the "fit the residuals" story is the simplest picture of gradient boosting.

**The algorithm (Friedman 2001).**

```text
F₀(x) = argmin_c Σ_i l(y_i, c)
for m = 1 … M:
    r_im = −∂l(y_i, F(x_i))/∂F    at F = F_{m−1}        # pseudo-residuals
    fit tree h_m to (x_i, r_im)
    γ_m = argmin_γ Σ_i l(y_i, F_{m−1}(x_i) + γ h_m(x_i))  # line search
    F_m = F_{m−1} + ν · γ_m · h_m
```

**Tree correction steps.** A tree is piecewise constant: it splits the feature space into leaves `R_jm` and predicts one value per leaf. So the line search is done per leaf:

```text
γ_jm = argmin_γ Σ_{i ∈ R_jm} l(y_i, F_{m−1}(x_i) + γ)
```

For squared loss this is just the mean residual in the leaf. For logistic loss Friedman uses the one-step Newton approximation `γ_jm = Σ(y_i − p_i) / Σ p_i(1 − p_i)`. XGBoost's leaf weight is the same Newton step with a penalty (below).

**Shrinkage and stochasticity.**
- `ν` (learning rate) 0.01–0.1: smaller steps need more trees but generalize better.
- Friedman (2002) added **stochastic gradient boosting**: sample a fraction of rows each round. Like bagging, it decorrelates the trees and often improves accuracy; it is also faster per round.
- Breiman's **arcing** view: AdaBoost is adaptive resampling, and its success comes from the resamples becoming increasingly different from each other.

**AnyBoost (Mason et al. 1999).** The general form: choose `h_m` to maximize the inner product `−⟨∇L(F_{m−1}), h_m⟩` (i.e., the most downhill direction available in the hypothesis class), then do a line search. With exponential loss this reduces to AdaBoost's weighted error minimization. Gradient boosting is steepest descent in function space where the allowed directions are trees.

## XGBoost: second order + regularization

XGBoost (Chen & Guestrin, 2016) keeps the additive model but changes the objective from "loss only" to **loss + a penalty on the trees**:

```text
L(φ) = Σ_i l(ŷ_i, y_i) + Σ_k Ω(f_k),      Ω(f) = γ·T + ½·λ·‖w‖²
```

`T` is the number of leaves, `w` the leaf weights. This is what makes it "extreme": the regularization is part of the objective being optimized, not an afterthought.

**Second-order Taylor expansion.** At round `t`, with `g_i = ∂l(ŷ_i, y_i)/∂ŷ` and `h_i = ∂²l(ŷ_i, y_i)/∂ŷ²` evaluated at the current prediction:

```text
L̃(t) = Σ_i [ g_i · f_t(x_i) + ½ · h_i · f_t²(x_i) ] + γ·T + ½·λ·Σ_j w_j²
```

Why it matters: the gradient alone says which way to go; the Hessian says how far. For squared loss `h_i = 1`; for logistic loss `h_i = p_i(1 − p_i)`, so uncertain examples get larger steps. It is a Newton step per leaf, not just a gradient step.

**Optimal leaf weight.** For a fixed tree structure, group examples by leaf `j` with `G_j = Σ_{i∈j} g_i` and `H_j = Σ_{i∈j} h_i`. The objective is a quadratic in each `w_j`:

```text
w_j* = − G_j / (H_j + λ)
```

and the best value of the objective for that structure is

```text
L̃* = − ½ · Σ_j G_j² / (H_j + λ) + γ·T
```

**Split gain.** Growing a tree means finding the split that improves `L̃*` the most. For a split into left `L` and right `R`:

```text
gain = ½ [ G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ) ] − γ
```

`γ` is the minimum gain a split must earn; `λ` shrinks leaf weights; `min_child_weight` requires `H_j` to be large enough. These three are the regularization knobs that map directly onto the formula.

**Engineering (the "scalable" half).**
- **Sparsity-aware split finding**: each node learns a *default direction* for missing or zero entries, so missing values are handled natively without imputation.
- **Weighted quantile sketch**: for approximate split search, candidate split points are chosen from a quantile sketch weighted by the Hessian `h_i`, so each bucket carries a similar share of the objective.
- **Column blocks**: features are pre-sorted and stored in blocks, so a split scan is a single pass over contiguous arrays and can be parallelized across columns.
- **Cache-aware access**: the gradient array is prefetched to hide random-access latency; sorted indices are stored as 32-bit integers.
- **Out-of-core and sharding**: blocks can be compressed and read from disk, and the data can be sharded across machines.

The paper reports that XGBoost was used in **17 of the 29 winning solutions** posted on Kaggle's blog during 2015.

**Practical hyperparameters.** `eta` (learning rate, usually 0.01–0.3), `max_depth` (3–10), `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`, `lambda`, `alpha`, plus early stopping on a validation set.

## LightGBM: speed when data is big and wide

LightGBM (Ke et al., 2017) keeps the gradient boosting math but changes how the tree is grown and how the data is scanned. The problem it targets: with pre-sorted exact split search, every feature needs a full scan of every instance at every level.

**Histogram-based splits.** Bucket each continuous feature into a small number of bins (default `max_bin = 255`). Build a histogram of `(Σg, Σh, count)` per bin in one `O(#data)` pass, then search splits over the bins instead of the data. Cost per split becomes `O(#bins)` after the histogram exists. It also uses less memory (one byte per bin, not a float per value) and gains are computed by simple sums.

**Histogram subtraction.** For a node, build the histogram of the *smaller* child and subtract it from the parent's histogram to get the other child's. That roughly halves the histogram work per level.

**Leaf-wise (best-first) growth.** Instead of growing every level evenly, LightGBM repeatedly splits the leaf with the largest gain. For the same number of leaves it reduces training loss more than level-wise growth, at the cost of deeper, less balanced trees. `num_leaves` is the main complexity control (default 31); `max_depth` defaults to unlimited, which is why small datasets overfit with defaults.

**GOSS (Gradient-based One-Side Sampling).** Examples with small gradients are already well learned. Keep the top `a` fraction with the largest gradients, sample `b` fraction from the rest, and amplify the sampled ones by `(1 − a)/b` to keep the gradient sum unbiased. Default `a = 0.2`, `b = 0.2` (amplification 4). The paper bounds the approximation error this introduces.

**EFB (Exclusive Feature Bundling).** Sparse data has features that rarely are non-zero together (e.g., one-hot columns). Bundle them into one feature, so the bundle's histogram holds each original feature's statistics separately. Deciding which features to bundle is graph coloring where conflicts mean "both non-zero on some row" and a small conflict rate is tolerated. Fewer features means fewer scans.

**Categorical splits.** For a categorical feature, sort categories by `(Σg)/(Σh)` and find the best threshold, `O(k log k)` for `k` categories instead of enumerating subsets (`2^k`).

**Where it bites.** Leaf-wise growth overfits small data; tune `num_leaves`, `min_data_in_leaf` and `max_depth`. `min_data_in_leaf` defaults matter more than in XGBoost.

## CatBoost: removing the bias that comes from using the target

CatBoost (Prokhorenkova et al., 2018) started from a subtle problem in how every boosting library handles categorical features and residuals: **prediction shift**.

**The problem with target statistics.** Encoding a category by the mean target is powerful but leaks: `x_i`'s encoding includes `y_i`. The usual fix splits by class, but that is worse for small counts (it re-introduces the leak through the class counts). CatBoost instead uses **ordered target statistics**: pick a random permutation of the rows; for row `i`, compute the statistic only from rows that come *before* it in the permutation:

```text
ts_i = (count_in_class_before + a · p) / (count_before + a)
```

where `p` is a prior (the dataset mean) and `a` is a smoothing weight. No row ever sees its own label.

**Prediction shift in residuals.** The same leak hides in boosting itself. The residual for example `i` is computed from a model `F_{m−1}` that was trained on `i` (including `y_i`), so residuals are systematically too small on the training set compared to unseen data. The model ends up biased.

**Ordered boosting.** For one permutation, train `n` support models `M_1 … M_n`, where `M_i` has seen only the first `i` examples. The residual for example `i` comes from `M_{i−1}`, never from a model that saw `i`. This is expensive; CatBoost makes it practical with a limited number of permutations and models, and uses the ordering for target statistics too.

**Oblivious (symmetric) trees.** Every node at the same depth uses the same split. A depth-`d` tree has `2^d` leaves and is an indexed array at prediction time, which makes scoring very fast and acts as a regularizer (the same split must help across the whole level).

**Feature combinations.** Categorical features are greedily combined into new features (up to `max_ctr_complexity`, default 4) when the combination improves the fit. This is how CatBoost captures interactions like `country × device`.

**Out of the box.** CatBoost's defaults are tuned; it is often the strongest baseline on datasets with many categorical columns and small data, and it is usually the one to beat on leaderboards when you want a model with no manual feature engineering.

## Tabular foundation models: the newest branch

A **tabular foundation model** is pretrained once on a huge number of synthetic tabular tasks, then applied to a new dataset with **no gradient steps at all**: the training rows are fed as context, and the model outputs predictions for the test rows in one forward pass (in-context learning). The pretraining prior plays the role that the hypothesis class plays in classical learning.

- **TabPFN** (Hollmann et al., 2022): a transformer trained on millions of synthetic datasets drawn from a prior of random causal structures and functions. "Solves small tabular classification problems in a second", no hyperparameter tuning, competitive with tuned baselines. v1 limits: about 1,000 training rows, 100 features, classification only.
- **TabPFN v2** (Nature, 2025): extends the same idea to 10,000 rows and 500 features, regression and classification, and reports about 2.8 seconds where tuning a baseline takes hours, with speedups up to 5,140× (classification) and 3,000× (regression).
- **TabICL** (2025): a two-stage architecture (column embeddings, then an in-context transformer over rows) to push in-context tabular learning to larger datasets.
- **TabM** (2025): not a foundation model, but the deep-learning branch's strongest cheap idea: an MLP with parameter-efficient ensembling, competitive with transformers at a fraction of the cost.
- **FT-Transformer** (Gorishniy et al., 2021): tokenize each feature, run a transformer over the tokens. The reference deep architecture for tabular data.

**Does deep learning beat boosting?** The honest answer from the benchmarks:
- Grinsztajn et al. (2022), 45 datasets: tree-based models are still best on medium-sized tabular data. Neural nets struggle with uninformative features, non-rotationally-invariant patterns, and irregular target functions.
- McElfresh et al. (2023), 19 algorithms × 176 datasets: no family wins everywhere. Boosted trees are strong on skewed, heavy-tailed features; TabPFN is very strong below a few thousand rows; neural nets win on some dataset families.
- Shwartz-Ziv & Armon (2021): XGBoost beats the then-current deep tabular models on most datasets, and an ensemble of both is better than either.
- The practical rule: try boosted trees first (they are still the baseline to beat), try TabPFN/TabICL when the data is small and you want an answer in seconds, and go deep only when the data has structure trees cannot express (text-like columns, embeddings, large `n`).

## Putting the lineage together

| Model | Error signal | Step size | Tree growth | Categoricals | Main strength |
|---|---|---|---|---|---|
| AdaBoost | weighted misclassification | `α = ½ ln((1−ε)/ε)` | usually stumps | no | theory, simplicity |
| GBM | pseudo-residual | line search × `ν` | depth-wise | no | any differentiable loss |
| XGBoost | grad + Hessian, regularized | Newton step `−G/(H+λ)` | depth-wise, exact/approx | no (needs encoding) | accuracy + system |
| LightGBM | same as XGBoost | same | leaf-wise | yes (optimal split) | speed on big/wide data |
| CatBoost | ordered residuals | same | oblivious | yes (ordered TS) | categoricals, defaults |
| Tabular FMs | learned prior | none (in-context) | transformer | via tokens/embeddings | tiny data, zero tuning |

Two threads run through all of them:
1. **The loss defines the error signal.** Changing the loss changes what "the next tree fits". Everything else is how you approximate it.
2. **Regularization is not a separate step.** Shrinkage, subsampling, tree depth, `λ`, `γ`, early stopping, and even the ordered statistics are all ways of stopping the sequence from fitting noise.

## Sources

- Freund & Schapire, *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*, JCSS 1997. Overview: https://en.wikipedia.org/wiki/AdaBoost
- Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, Annals of Statistics 2001. https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full
- Friedman, *Stochastic Gradient Boosting*, 2002. Overview: https://en.wikipedia.org/wiki/Gradient_boosting
- Mason, Baxter, Bartlett & Frean, *Boosting Algorithms as Gradient Descent* (AnyBoost), NeurIPS 1999.
- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016. https://arxiv.org/abs/1603.02754 · docs: https://xgboost.readthedocs.io/en/stable/tutorials/model.html
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017. https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html · docs: https://lightgbm.readthedocs.io/en/latest/Features.html
- Prokhorenkova et al., *CatBoost: unbiased boosting with categorical features*, NeurIPS 2018. https://arxiv.org/abs/1706.09516 · docs: https://catboost.ai/docs/en/concepts/algorithm-main-stages
- Dorogush, Ershov & Gulin, *CatBoost: gradient boosting with categorical features support*, 2018. https://arxiv.org/abs/1810.11363
- Hollmann et al., *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second*, ICLR 2023. https://arxiv.org/abs/2207.01848
- Hollmann et al., *Accurate predictions on small data with a tabular foundation model* (TabPFN v2), Nature 2025. https://www.nature.com/articles/s41586-024-08328-6
- Qu et al., *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*, ICML 2025. https://arxiv.org/abs/2502.05564
- Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), NeurIPS 2021. https://arxiv.org/abs/2106.11959
- Gorishniy et al., *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*, ICLR 2025. https://arxiv.org/abs/2410.24210
- Grinsztajn, Oyallon & Varoquaux, *Why do tree-based models still outperform deep learning on tabular data?*, NeurIPS 2022. https://arxiv.org/abs/2207.08815
- McElfresh et al., *When Do Neural Nets Outperform Boosted Trees on Tabular Data?*, NeurIPS 2023. https://arxiv.org/abs/2305.02997
- Shwartz-Ziv & Armon, *Tabular Data: Deep Learning is Not All You Need*, Information Fusion 2022. https://arxiv.org/abs/2106.03253
- scikit-learn ensemble guide (AdaBoost variants, gradient boosting implementations): https://scikit-learn.org/stable/modules/ensemble.html
