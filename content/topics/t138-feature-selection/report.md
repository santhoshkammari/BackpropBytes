# 138 — Feature selection

**Part:** 04 Classical Machine Learning
**Section:** Data Preparation & Feature Engineering
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Feature selection decides which input columns a model is allowed to see. The phrase hides three different questions: *is this column informative at all*, *is it informative given the others*, and *does the model I will train actually benefit from it*. The first is a variance question, the second a redundancy question, the third a model question. **Filter** methods answer the first two with statistics computed without a model, **wrappers** answer the third by training models repeatedly, and **embedded** methods answer it while the model trains.

This note covers the filter family in detail (variance threshold, correlation, VIF, mutual information, chi-squared, ANOVA F, and the `SelectKBest` family around them), then the reasons a filter is never the whole answer, then the one rule that decides whether any of it is honest: selection has to happen inside the cross-validation loop.

Sources: the scikit-learn user guide and API pages, Penn State STAT 462/501, Belsley's collinearity diagnostics, Kraskov–Stögbauer–Grassberger on MI estimation, Guyon–Elisseeff (JMLR 2003), Kohavi–John on wrappers, Peng et al. on mRMR, Strobl et al. on random-forest importance bias, Fisher–Rudin–Dominici on model reliance, and Meinshausen–Bühlmann on stability selection. Numbers are recomputed from the definitions, not copied from prose.

## The kitchen pantry problem

Your pantry has two hundred ingredients and tonight's recipe needs five. A fuller pantry is not a better dinner. You spend longer choosing, some ingredients fight each other, and a dish that uses everything tastes muddled. Feature selection is choosing the ingredients for *this* dish: relevant, not redundant, and few enough that the result generalizes.

The formal version is blunt. With `p` features there are `2^p` possible subsets: 1,048,576 at `p = 20`, about a billion at `p = 30`. Exhaustive search is dead almost immediately. Meanwhile a linear model with `p` features has `p + 1` parameters, so once `p ≥ n − 1` it can fit the training rows exactly, whatever the labels are. Training error goes to zero precisely when the model stops having to choose. The pantry problem is that "use everything" is always available and always looks best on the data you fit it to.

## Why select: four reasons and one curve

Guyon and Elisseeff (2003) name three objectives: improving prediction performance, giving faster and more cost-effective predictors, and providing a better understanding of the underlying process. A fourth, practical one: fewer columns mean fewer places for leakage, fewer things to break in production, and a shorter conversation with the person who has to maintain it.

The prediction argument is the **curse of dimensionality**. In `p` dimensions, sampling a unit cube at ten points per axis needs `10^p` points (ten billion at `p = 10`), so the data get sparse exponentially fast. Distances also concentrate: with many independent coordinates the nearest and farthest neighbors drift toward the same distance, so "nearest neighbor" carries less meaning as `p` grows (Beyer et al., 1999).

The accuracy argument has a shape. Hughes (1968) showed that, for a fixed design sample, mean recognition accuracy first *increases* as more measurements are made on each pattern and then *decays* past a peak. More features help while they carry signal; after that they add parameters, variance and noise, and the classifier gets worse. The peak moves left as the sample shrinks or the noise grows, which is why "collect more features" and "collect more rows" are different decisions.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three curves of accuracy against number of features for small, medium and large sample sizes. Each curve rises to a peak and then falls, and the peak moves right as the sample size grows.">
<text class="h" x="20" y="22">More features help, then hurt</text>
<text class="s m" x="20" y="40">fixed sample size · noise features add variance, not signal</text>
<line class="ln" x1="60" y1="190" x2="450" y2="190"/>
<line class="ln" x1="60" y1="190" x2="60" y2="44"/>
<text class="s m" x="255" y="222" text-anchor="middle">number of features</text>
<text class="s m" x="60" y="34" text-anchor="middle">accuracy</text>
<path class="la" d="M60,168 C95,92 120,58 145,62 C200,70 300,140 440,180"/>
<path class="lo" d="M60,172 C130,110 200,66 240,60 C290,68 360,120 440,160"/>
<path class="lw" d="M60,176 C150,140 250,96 330,56 C370,60 410,80 440,104"/>
<line class="gr dash" x1="145" y1="62" x2="145" y2="190"/>
<line class="gr dash" x1="240" y1="60" x2="240" y2="190"/>
<line class="gr dash" x1="330" y1="56" x2="330" y2="190"/>
<text class="s ac" x="448" y="172" text-anchor="end">n small</text>
<text class="s ok" x="448" y="152" text-anchor="end">n medium</text>
<text class="s wa" x="448" y="96" text-anchor="end">n large</text>
</svg>
<figcaption>For a fixed sample, accuracy climbs while new features carry signal and falls once they are mostly noise. A bigger sample pushes the peak to the right: the Hughes peaking phenomenon.</figcaption>
</figure>

## The map: filter, wrapper, embedded

- **Filter** — score each feature with a statistic that never sees a model: variance, correlation, VIF, mutual information, chi-squared, ANOVA F. Fast, model-free, and blind to interactions and redundancy.
- **Wrapper** — treat the model as a black box and search subsets by training it: recursive feature elimination (RFE), forward/backward sequential selection, floating search. Expensive, model-specific, and able to see interactions.
- **Embedded** — selection happens during fitting: Lasso's L1 penalty, tree importance, Boruta, stability selection. The cost is one training run, and the selection is tied to that model.
- **Hybrid** — filter first (cheap, drops the obvious junk), then a wrapper or embedded method on what remains. This is what most real pipelines do.

Feature *extraction* (PCA, autoencoders) is a different operation: it builds new columns. Selection keeps the original ones, which is why it is the interpretable option and the one a domain expert can argue with.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Three rows for the three families of feature selection. Filters use variance, correlation, VIF, mutual information, chi-squared and ANOVA; they are fast, model-free and blind to interactions. Wrappers use recursive feature elimination and sequential selection; they are slow but see interactions. Embedded methods use Lasso, tree importance and Boruta, and select during fitting, tied to one model.">
<text class="h" x="20" y="24">Three families of selection</text>
<rect class="bxa" x="20" y="44" width="440" height="74" rx="6"/>
<text class="h ac" x="34" y="66">Filter</text>
<text class="s" x="34" y="88">variance · correlation · VIF · MI · chi² · ANOVA F</text>
<text class="s m" x="34" y="108">fast · model-free · blind to interactions</text>
<rect class="bxo" x="20" y="132" width="440" height="74" rx="6"/>
<text class="h ok" x="34" y="154">Wrapper</text>
<text class="s" x="34" y="176">RFE · forward / backward SFS · floating search</text>
<text class="s m" x="34" y="196">slow · trains the model at every step · sees interactions</text>
<rect class="bx" x="20" y="220" width="440" height="74" rx="6"/>
<text class="h" x="34" y="242">Embedded</text>
<text class="s" x="34" y="264">Lasso · tree importance · Boruta · stability selection</text>
<text class="s m" x="34" y="284">one fit · selection tied to that model</text>
</svg>
<figcaption>Filters are cheap and blind; wrappers are expensive and see the model; embedded methods get both at the price of committing to one model.</figcaption>
</figure>

## Variance threshold

The cheapest filter: drop columns whose variance is below a threshold. In scikit-learn, `VarianceThreshold(threshold=0.0)` (the default) removes only constant columns, and a column is removed when its training-set variance is *lower than* the threshold. It looks at `X` only, never at `y`, so it also works unsupervised.

For a 0/1 column, `Var = p(1 − p)` where `p` is the fraction of ones. The maximum is 0.25 at `p = 0.5`. The sklearn user guide's example drops boolean features that are 0 or 1 in more than 80% of rows, using `threshold = 0.8 * (1 − 0.8) = 0.16`: at `p = 0.8` the variance is exactly 0.16, and anything more lopsided is below it.

Three things it will not tell you:

- **Variance has units.** A column in dollars has a variance in dollars², which dwarfs a probability column. Comparing variances across columns is only meaningful when they share a scale; standardize first if you must compare.
- **A rare flag has tiny variance.** A fraud indicator that is 1% ones has `Var = 0.01 · 0.99 = 0.0099`. A threshold of 0.1 deletes it. The most predictive column in the table is often the rarest one.
- **High variance is not signal.** A pure-noise column scaled to millions passes any threshold. The filter removes the *certainly useless*, not the *probably useful*.

It is a sanity check, not a selection strategy: run it at zero (or a hair above) to kill constants and near-constants, and make the decision to raise the threshold deliberately, per column type.

## Correlation

`r = cov(x, y) / (σx σy)` measures **linear** association. Spearman's `ρ` is Pearson's `r` computed on ranks, so it measures any **monotone** association and shrugs off monotone rescaling. Both are symmetric and in `[−1, 1]`.

The standard uses in a feature pipeline:

- **Drop near-duplicates.** If `|r| > 0.9` or `0.95` between two features, keep one: they carry nearly the same information and both will be selected by any univariate score. Cluster the features by correlation and keep one representative per cluster.
- **Spot leakage.** A feature correlated with the target at ~1.0 is usually the answer, not a predictor. Investigate before celebrating.
- **Screen for the target**, with the same blind spot as every filter: `r` only sees straight lines.

Pearson's `r = 0` does *not* mean independence. A symmetric U-shape has zero correlation and a strong dependence, which is exactly what mutual information is for.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A U-shaped scatter of points, symmetric about its center, with a flat dashed line through the mean. The straight-line fit is flat, so Pearson correlation is about zero, yet the target clearly depends on the feature.">
<text class="h" x="20" y="22">A relationship correlation cannot see</text>
<text class="s m" x="20" y="42">symmetric U: the best straight line is flat</text>
<line class="ln" x1="60" y1="210" x2="450" y2="210"/>
<line class="ln" x1="60" y1="210" x2="60" y2="64"/>
<text class="s m" x="255" y="240" text-anchor="middle">feature x</text>
<text class="s m" x="60" y="54" text-anchor="middle">target y</text>
<circle class="fa" cx="90" cy="200" r="4"/>
<circle class="fa" cx="120" cy="163.6" r="4"/>
<circle class="fa" cx="150" cy="134.5" r="4"/>
<circle class="fa" cx="180" cy="112.7" r="4"/>
<circle class="fa" cx="210" cy="98.2" r="4"/>
<circle class="fa" cx="240" cy="90.9" r="4"/>
<circle class="fa" cx="270" cy="90.9" r="4"/>
<circle class="fa" cx="300" cy="98.2" r="4"/>
<circle class="fa" cx="330" cy="112.7" r="4"/>
<circle class="fa" cx="360" cy="134.5" r="4"/>
<circle class="fa" cx="390" cy="163.6" r="4"/>
<circle class="fa" cx="420" cy="200" r="4"/>
<line class="gr dash" x1="70" y1="130" x2="440" y2="130"/>
<text class="s wa" x="70" y="122">best straight line</text>
<text class="s wa" x="440" y="122" text-anchor="end">Pearson r ≈ 0</text>
<text class="s ok" x="255" y="80" text-anchor="middle">mutual information is large</text>
</svg>
<figcaption>The points sit on a symmetric U, so the linear fit is flat and `r ≈ 0`. The target still depends on the feature completely; a filter that ranks by `r` would throw it away.</figcaption>
</figure>

## VIF: correlation is pairwise, collinearity is not

Pairwise correlations miss joint structure. Penn State's STAT 462 gives the canonical example: `X3 = 2·X1 + 5·X2 + error`. No pair is perfectly correlated, yet the three columns are nearly dependent, and the regression cannot tell their effects apart.

The **variance inflation factor** of column `j` is

```
VIF_j = 1 / (1 − R²_j)
```

where `R²_j` comes from regressing `X_j` on all the *other* predictors. It is exactly the factor by which the variance of the fitted coefficient is inflated:

```
Var(β̂_j) = σ² · VIF_j / SST_j        SE(β̂_j) ∝ √VIF_j
```

So `VIF = 5` means the other columns explain 80% of `X_j` and the standard error is `√5 ≈ 2.24×` larger; `VIF = 10` means `R² = 0.9` and `√10 ≈ 3.16×`. The common cutoffs are 10 (PSU's "indicates multicollinearity"), 5, and sometimes 4 or 2.5; O'Brien (2007) argues there is no universal number, because it depends on what you need the coefficient for. A model that only predicts does not care; a model whose coefficients you will read does.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A curve of VIF against R-squared. VIF is 1 at zero, 5 at R-squared 0.8, 10 at 0.9 and 20 at 0.95, rising steeply as R-squared approaches 1.">
<text class="h" x="20" y="22">VIF = 1 / (1 − R²_j)</text>
<text class="s m" x="20" y="42">R²_j: how much the other features explain column j</text>
<line class="ln" x1="60" y1="210" x2="440" y2="210"/>
<line class="ln" x1="60" y1="210" x2="60" y2="50"/>
<text class="s m" x="250" y="238" text-anchor="middle">R²_j of column j on the rest</text>
<text class="s m" x="60" y="42" text-anchor="middle">VIF</text>
<path class="la" d="M60,202.5 L98,201.7 L136,200.6 L174,199.3 L212,197.5 L250,195 L288,191.3 L326,185 L345,180 L364,172.5 L376.5,165 L388,157.5 L398,150 L405.7,142.5 L410,135 L413.4,127.5 L416.7,120 L419.2,112.5 L421.5,105 L423.3,97.5 L425,90 L426.5,82.5 L427.8,75 L428.9,67.5 L430,60"/>
<line class="gr dash" x1="364" y1="172.5" x2="364" y2="210"/>
<line class="gr dash" x1="60" y1="172.5" x2="364" y2="172.5"/>
<circle class="fw" cx="364" cy="172.5" r="4"/>
<line class="gr dash" x1="410" y1="135" x2="410" y2="210"/>
<line class="gr dash" x1="60" y1="135" x2="410" y2="135"/>
<circle class="fw" cx="410" cy="135" r="4"/>
<text class="s wa" x="356" y="160" text-anchor="end">0.8 → VIF 5</text>
<text class="s wa" x="402" y="120" text-anchor="end">0.9 → VIF 10</text>
<text class="s m" x="20" y="210">0</text>
<text class="s m" x="440" y="226" text-anchor="end">1</text>
</svg>
<figcaption>VIF 5 already means the rest of the columns explain 80% of this one; VIF 10 means 90%, and the standard error is 3.16 times larger. Past that the curve is nearly vertical.</figcaption>
</figure>

Practical notes:

- **VIF needs `p < n`**: you cannot regress a column on more columns than you have rows and get a meaningful `R²`. With wide data, use condition indices or a regularized model instead.
- **It does not tell you which feature to drop.** The highest VIF is a hint; the domain decides. Dropping one column changes every other VIF, so iterate.
- **It is about the design, not the target.** A column can have VIF 20 and be the best predictor in the model.
- **Trees do not care.** A split is `x ≤ t`; correlated columns just share the splits.

The multivariate alternative is the **condition number** of the (scaled) design matrix, from its singular values: `κ = μ_max / μ_min`. Belsley's rule of thumb: condition indices around 30 suggest moderate collinearity and above 100 severe. His variance-decomposition proportions go further and say *which* columns are involved, which VIF cannot.

## Mutual information

`I(X; Y)` is the amount of uncertainty about `Y` removed by knowing `X`:

```
I(X; Y) = Σ p(x, y) log( p(x, y) / (p(x) p(y)) )
        = H(Y) − H(Y|X)
        = H(X) + H(Y) − H(X, Y)
```

Properties that matter for selection:

- **Non-negative**, and zero exactly when `X` and `Y` are independent (for the true distribution).
- **Invariant under invertible transforms** of either variable: it cannot be fooled by scale or by a monotone reshaping, and it sees the U-shape that correlation misses.
- **Symmetric**, and it says nothing about direction or shape. It is a dependence score, not a slope.
- **Units depend on the log base**: bits with `log2`, nats with `ln`. scikit-learn uses natural logs, so its scores are nats; divide by `ln 2 ≈ 0.6931` for bits.

Estimation is the hard part, and the part that bites in a pipeline:

- **Discrete**: plug-in from counts. That estimator is biased upward by roughly `(|X| − 1)(|Y| − 1) / (2n)` nats, so a high-cardinality column looks informative even when it is random.
- **Continuous**: binning is the naive route and the answer depends on the bins; the Kraskov–Stögbauer–Grassberger estimator (2004) uses k-nearest-neighbor distances instead and avoids fixed bins.
- **scikit-learn**: `mutual_info_classif` / `mutual_info_regression` are kNN-based, default `n_neighbors=3`, add a tiny amount of noise to continuous columns to break ties, and clip negative estimates to 0 (the estimator can return negatives). `discrete_features` defaults to `'auto'`, which guesses from the data type; pass an explicit boolean mask when you know which columns are counts or categories.

The classic trap is a random identifier or a many-valued category: with enough distinct values, the plug-in/kNN estimate is positive for a useless column. Compare against a shuffled-label baseline (permutation test), or cross-fit the estimate, before you trust a ranking. And MI needs more samples than an F-test to be accurate (sklearn user guide), so on small data the extra power is partly illusory.

## SelectKBest and the univariate family

scikit-learn wraps every score function in the same `fit`/`transform` interface, which is what lets them live in a `Pipeline`:

| Class | Keeps | Default |
|---|---|---|
| `SelectKBest(score_func, k)` | the `k` highest scores | `f_classif`, `k=10` |
| `SelectPercentile(score_func, percentile)` | the top percentage | `f_classif`, `percentile=10` |
| `SelectFpr(score_func, alpha)` | `p < alpha`, per feature, uncorrected | `f_classif`, `alpha=0.05` |
| `SelectFdr(score_func, alpha)` | Benjamini–Hochberg FDR at `alpha` | `f_classif`, `alpha=0.05` |
| `SelectFwe(score_func, alpha)` | Bonferroni, `p < alpha / m` | `f_classif`, `alpha=0.05` |
| `GenericUnivariateSelect(score_func, mode, param)` | any of the above by `mode` | `mode='percentile'` |

Details that matter:

- `k` (or `percentile`, or `alpha`) is a **hyperparameter**. Tune it inside cross-validation, not by looking at the test score.
- `SelectKBest` keeps exactly `k`; ties are broken by column order, which can be arbitrary.
- The score function returns `(scores, pvalues)` or just scores; `SelectKBest` and `SelectPercentile` only need the ranking.
- Do not mix a regression score with a classification target (or the reverse). sklearn warns; the result is garbage, not an error.
- `k='all'` bypasses selection, which is handy inside a grid search over `k`.

## Chi-squared and ANOVA F

**Chi-squared** (`chi2`) treats each feature and the class as two categorical variables and tests independence with the Pearson statistic on the contingency table:

```
χ² = Σ (observed − expected)² / expected,     expected = row_total · col_total / n
dof = (r − 1)(c − 1)
```

For a binary target `c = 2`, so `dof = r − 1`. Requirements and gotchas:

- Features must be **non-negative** (booleans, counts, frequencies). Continuous features must be binned first (`KBinsDiscretizer`); negatives are an error.
- It measures *any* association between the bins and the class, not its strength or direction.
- With a 2×2 table and no continuity correction, `χ² = z²` of the two-proportion test.
- The statistic grows with `n`: on a large dataset every feature is "significant", so compare the ranking, not the p-value.
- The `p`-value is only trustworthy when expected counts are not tiny (Cochran's rule: none below 1, at most 20% below 5).

**ANOVA F** (`f_classif`) tests whether the class means of a feature are equal:

```
F = MS_between / MS_within = (SS_between / (k − 1)) / (SS_within / (n − k))
```

with `k` classes. For two classes `F = t²`. It assumes independent observations, approximate normality within each class, and equal variances; with large `n` it tolerates moderate violations, and Kruskal–Wallis is the rank-based fallback. It detects **mean shifts only**: a feature that changes the *variance* or the shape of the class distribution gets a low score.

`f_regression` is the regression counterpart, and it is worth knowing what it is: the F-test of the univariate slope is `F = (n − 2) · r² / (1 − r²)`, a monotone function of `|r|`. Ranking by `f_regression` is ranking by absolute Pearson correlation, with a p-value attached.

The common failure of both tests is the p-value's dependence on `n`: with a million rows a negligible effect is "significant", with thirty rows a large one is not. Use the score for ranking and the p-value for a sanity check, and always with the multiple-testing correction in mind: testing `m` features at `α = 0.05` expects `0.05m` false positives when nothing is real. Bonferroni (`α/m`) controls the family-wise error; Benjamini–Hochberg controls the false discovery rate, rejecting the largest `k` with `p_(k) ≤ (k/m) · q`, which is why `SelectFdr` keeps far more features than `SelectFwe` on wide data.

## What filters cannot see

Every univariate score is computed one column at a time. That buys speed and loses four things:

1. **Redundancy.** Two copies of the same strong signal both score high, both get selected, and the second adds nothing. mRMR was invented to fix exactly this.
2. **Interactions.** The XOR example: `y = x1 XOR x2`. Each column alone is balanced across classes, so every univariate score is zero, and both columns get dropped. The pair predicts `y` perfectly.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two contingency tables, one for x1 against y and one for x2 against y. Each cell holds one observation, so each column's distribution of y is the same at both values and mutual information is zero. The right table maps each (x1, x2) pair to y and shows y equals x1 XOR x2, with mutual information of one bit.">
<text class="h" x="20" y="24">XOR: each column says nothing, the pair says everything</text>
<line class="gr" x1="160" y1="44" x2="160" y2="196"/>
<line class="gr" x1="320" y1="44" x2="320" y2="196"/>
<text class="s mono" x="20" y="62">x1   y0  y1</text>
<text class="s mono" x="20" y="86">0     1   1</text>
<text class="s mono" x="20" y="110">1     1   1</text>
<text class="s wa mono" x="20" y="146">MI = 0</text>
<text class="s mono" x="180" y="62">x2   y0  y1</text>
<text class="s mono" x="180" y="86">0     1   1</text>
<text class="s mono" x="180" y="110">1     1   1</text>
<text class="s wa mono" x="180" y="146">MI = 0</text>
<text class="s mono" x="340" y="62">x1 x2  y</text>
<text class="s mono" x="340" y="86">0  0   0</text>
<text class="s mono" x="340" y="110">0  1   1</text>
<text class="s mono" x="340" y="134">1  0   1</text>
<text class="s mono" x="340" y="158">1  1   0</text>
<text class="s ok mono" x="340" y="186">MI = 1 bit</text>
<text class="s m" x="20" y="222">Each column alone is balanced across the classes,</text>
<text class="s m" x="20" y="242">so a univariate filter scores both at zero and</text>
<text class="s m" x="20" y="256">drops them before the pair is ever tested.</text>
</svg>
<figcaption>Row and column marginals are identical for both classes, so `I(x1; y) = I(x2; y) = 0`; jointly `y = x1 XOR x2`, so `I((x1, x2); y) = 1` bit.</figcaption>
</figure>

3. **The subset, not the ranking.** The best `k`-subset need not contain the top-`k` features. If the top two are near-duplicates, replacing the second with a mediocre but independent feature gives a better model. Ranking is a greedy proxy for a combinatorial problem.
4. **Stability and the model.** Rankings flip on small perturbations, and a feature that is useless to a linear model can be gold for a tree. A filter also cannot tell you whether `k` should be 5 or 50; only a model and a validation score can.

The multiple-testing problem is a fifth: an uncorrected `SelectKBest` on p-values is a machine for finding noise. Correct it, or rank by score.

## Beyond filters

- **mRMR** (Peng et al., 2005) picks features greedily by *relevance minus redundancy*: `MID = I(x; y) − mean_s I(x; x_s)`, or the quotient form `MIQ`. It is still a filter, but the score now depends on what is already selected.
- **Wrappers**: forward/backward sequential selection, floating search (Pudil et al., 1994), and **RFE** (Guyon et al., 2002, SVM-RFE for gene selection), which fits the model, drops the weakest feature(s), and repeats. Each step costs a fit; backward from `p` features is `O(p²)` fits, which is why it is used after a filter.
- **Lasso** (L1): the penalty's corners on the axes give exact zeros. Its geometry is the reason it selects, and its weaknesses are the reason elastic net exists: among correlated predictors Lasso picks one arbitrarily, and with `p > n` it keeps at most `n` of them. Elastic net's L2 term makes a correlated group enter together (Zou–Hastie, 2005).
- **Tree importance**: impurity-based importance (MDI) is biased toward high-cardinality and high-scale features (Strobl et al., 2007); permutation importance on held-out data measures *model reliance* and is fairer but inflated by correlated features (Fisher–Rudin–Dominici, 2019). Drop-column importance is the strictest and the slowest.
- **Boruta** (Kursa–Rudnicki, 2010): for each feature add a shuffled "shadow", fit, and keep features that beat the best shadow. It aims at *all relevant* features, not a minimal optimal set, which is a different promise from most methods.
- **Stability selection** (Meinshausen–Bühlmann, 2010): run the selector on many half-samples and keep features chosen in a high fraction of them. It turns an unstable selector into a stable one and gives finite-sample FDR control.

## Selection and cross-validation: the rule

The cardinal sin is to select on the full dataset and *then* cross-validate. The selector has already seen the validation rows, so the score is optimistic, sometimes wildly. The literature is unambiguous: Ambroise and McLachlan (2002) on gene extraction, Varma and Simon (2006) on cross-validation for model selection, and a 2021 radiomics study that measured the AUC inflation directly by running the same experiment both ways.

The fix is mechanical: put selection in a `Pipeline`, so that each CV fold fits it on that fold's training rows and applies it to the held-out rows.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top row: selecting features on all rows before cross-validation gives an optimistic score, because the selector already saw the validation rows. Bottom row: inside each fold the selector is fit on the training rows only, then the model is scored on the held-out rows, which gives an honest score.">
<defs><marker id="r138p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Where selection sits decides if the score is honest</text>
<text class="s wa" x="20" y="54">outside CV: the selector has seen the test rows</text>
<rect class="bx" x="20" y="66" width="100" height="40" rx="6"/>
<text class="s" x="70" y="91" text-anchor="middle">all rows</text>
<rect class="bxw" x="150" y="66" width="100" height="40" rx="6"/>
<text class="s" x="200" y="91" text-anchor="middle">select</text>
<rect class="bx" x="280" y="66" width="100" height="40" rx="6"/>
<text class="s" x="330" y="91" text-anchor="middle">CV score</text>
<path class="ln" d="M120,86 H150" marker-end="url(#r138p)"/>
<path class="ln" d="M250,86 H280" marker-end="url(#r138p)"/>
<text class="s wa" x="396" y="91">too good</text>
<line class="gr" x1="20" y1="128" x2="460" y2="128"/>
<text class="s ok" x="20" y="158">inside CV: refit the selector on each train fold</text>
<rect class="bx" x="20" y="170" width="90" height="40" rx="6"/>
<text class="s" x="65" y="195" text-anchor="middle">train fold</text>
<rect class="bxo" x="130" y="170" width="90" height="40" rx="6"/>
<text class="s" x="175" y="195" text-anchor="middle">select</text>
<rect class="bx" x="240" y="170" width="90" height="40" rx="6"/>
<text class="s" x="285" y="195" text-anchor="middle">fit</text>
<rect class="bx" x="350" y="170" width="90" height="40" rx="6"/>
<text class="s" x="395" y="195" text-anchor="middle">score val</text>
<path class="ln" d="M110,190 H130" marker-end="url(#r138p)"/>
<path class="ln" d="M220,190 H240" marker-end="url(#r138p)"/>
<path class="ln" d="M330,190 H350" marker-end="url(#r138p)"/>
<text class="s m" x="20" y="240">The held-out rows are never seen by the selector,</text>
<text class="s m" x="20" y="258">so the score estimates what a new row will get.</text>
<text class="s m" x="20" y="284">A Pipeline does this for you inside cross_val_score.</text>
</svg>
<figcaption>Selecting once on all rows leaks the validation labels into the choice of features; refitting per fold is what makes the cross-validation score mean anything.</figcaption>
</figure>

For tuning `k` as well, use **nested CV**: the inner loop chooses `k`, the outer loop estimates the score. And watch the *stability* of the selected set across folds; if the top features change every fold, the ranking is noise and `k` is a knob without a meaning.

## Decision cheat sheet

| Situation | Use | Then |
|---|---|---|
| Constant / near-constant columns | `VarianceThreshold(0)` | raise only with a reason, per column type |
| Many duplicate or near-duplicate features | correlation, cluster, keep one per cluster | check `|r| > 0.9` |
| Coefficients you will interpret | VIF (and condition number) | iterate, use domain to choose what to drop |
| Nonlinear but low-dimensional | mutual information | compare to a shuffled-label baseline |
| Counts / text / booleans, classification | `chi2` | bin continuous columns first |
| Roughly normal classes, means matter | `f_classif` | check group sizes, use Kruskal–Wallis if off |
| Want a fixed budget | `SelectKBest` / `SelectPercentile` | tune `k` in CV |
| Want error control | `SelectFdr` (FDR) or `SelectFwe` (FWER) | more features kept under FDR |
| Modest `p`, expensive model | RFE or SFS with CV | nested CV |
| Wide, sparse, linear model | Lasso / elastic net | elastic net for correlated groups |
| Trees, all-relevant question | Boruta or permutation importance | conditional importance if correlated |
| Unstable selection | stability selection | threshold on selection frequency |

## Common mistakes

1. Selecting on all data, then cross-validating. The score is optimistic and the features are contaminated.
2. Using `chi2` on features with negatives, or on continuous features without binning.
3. Setting `VarianceThreshold` high enough to delete the rare flag that carries the signal.
4. Comparing variances across columns with different units.
5. Reading a p-value as importance: with huge `n` everything is significant; with small `n` nothing is.
6. Forgetting the multiple-testing correction across hundreds or thousands of features.
7. Trusting a `mutual_info` ranking with no shuffled-label baseline on high-cardinality columns.
8. Dropping features by pairwise correlation and calling the collinearity solved.
9. Using tree MDI importance on mixed-type features without knowing it is biased.
10. Tuning `k` on the test score; use nested CV.
11. Selecting features before splitting time series (future peeking), or before grouping (group leakage).
12. Assuming the selected set is the "true" one: it is one answer from one criterion on one sample.

## The single fact

**Univariate filters rank features by how much each explains alone, which is cheap and blind; redundancy and interactions live only in the joint distribution, so a filter decides what to consider, never what to keep; and whichever method you use, if the selection saw the validation rows the score is fiction.**

## What is still missing

- Exact small-sample behavior of the kNN MI estimator (bias vs `n` and vs cardinality) beyond the plug-in formula.
- A measured comparison of VIF, condition index and variance-decomposition proportions on the same design.
- The floating-search family (SFFS, SFBS) only in outline; the wrapper cost analysis deserves its own note.
- Boruta's stopping rule and the "tentative" region in detail.
- How much `k` selection changes between folds on real data; I have the theory, not the numbers.

## Next targets

- 139 preprocessing pipelines (where selection lives in a `Pipeline`/`ColumnTransformer`).
- 140 class imbalance (selection interacts badly with rare classes).
- The regularization long read (`content/book/ch04/06-...`) for the Lasso geometry in more depth.

## Sources

- scikit-learn user guide, "Feature selection": https://scikit-learn.org/stable/modules/feature_selection.html
- scikit-learn API: `VarianceThreshold`, `SelectKBest`, `chi2`, `mutual_info_classif`, `RFE`, `SelectFromModel`.
- Penn State STAT 462, "Detecting Multicollinearity Using Variance Inflation Factors": https://online.stat.psu.edu/stat462/node/180 ; STAT 501 for the condition index.
- Belsley, Kuh, Welsch (1980), *Regression Diagnostics*; Belsley (1991), "A Guide to Using the Collinearity Diagnostics", *Computational Economics*.
- Kraskov, Stögbauer, Grassberger (2004), "Estimating mutual information", *Phys. Rev. E* 69, 066138.
- Guyon & Elisseeff (2003), "An Introduction to Variable and Feature Selection", *JMLR* 3, 1157–1182.
- Hughes (1968), "On the mean accuracy of statistical pattern recognizers", *IEEE Trans. Information Theory* 14(1), 55–63.
- Kohavi & John (1997), "Wrappers for feature subset selection", *Artificial Intelligence* 97, 273–324.
- Peng, Long, Ding (2005), "Feature selection based on mutual information: criteria of max-dependency, max-relevance, and min-redundancy", *IEEE TPAMI* 27(8), 1226–1238.
- Strobl, Boulesteix, Zeileis, Hothorn (2007), "Bias in random forest variable importance measures", *BMC Bioinformatics* 8:25.
- Fisher, Rudin, Dominici (2019), "All Models are Wrong, but Many are Useful", *JMLR* 20(177).
- Meinshausen & Bühlmann (2010), "Stability selection", *JRSS-B* 72(4), 417–473.
- Zou & Hastie (2005), "Regularization and variable selection via the elastic net", *JRSS-B* 67(2), 301–320.
- Ambroise & McLachlan (2002), "Selection bias in gene extraction on the basis of microarray gene-expression data", *PNAS* 99(10).
- Varma & Simon (2006), "Bias in error estimation when using cross-validation for model selection", *BMC Bioinformatics* 7:91.
