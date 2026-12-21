# 131 — Choosing metrics & honest uncertainty

**Part:** 04 Classical Machine Learning > Honest Evaluation: Splits, Cross-Validation, Leakage & Metrics
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section long reads → deep-read primary sources (metric docs, Goodhart, conformal) → notes → report

## The question behind the metric

A metric is not a property of a model. It is a property of a model **and** a dataset **and** a decision. The same fraud model can look excellent under accuracy and useless under recall, and both numbers are correct. So the useful question is never "which metric is best?" but "what decision does this number drive, and what would make it a lie?"

Two numbers are never enough. A metric needs three companions before it counts as evidence:

1. a **baseline** (what a trivial predictor scores),
2. an **interval** (how much of it is sampling noise),
3. a **protocol** (which split, which threshold, which seeds).

This note is about choosing the first and being honest about the other two.

## Metric selection strategy

### 1. Start from the decision, not the model

Write down the decision the system makes: approve a loan, alert an analyst, rank ten documents, page an engineer. Then write the cost of each way it can be wrong. If a missed fraud costs 100× a false alarm, the metric is not accuracy; it is recall at a fixed alert budget, or expected cost with that ratio.

Expected cost makes the choice explicit:

```
E[cost] = P(positive) · (1 − recall) · C_FN  +  P(negative) · FPR · C_FP
```

If you can name `C_FN` and `C_FP`, you can rank models by that formula instead of arguing about F1. If you cannot name them, report the confusion matrix at a few operating points and let the decision-maker see the trade-off. Hiding a trade-off inside one scalar is how metrics become politics.

There is a second, sharper version of this rule: the metric must match the **capacity** of the decision. If an analyst can inspect 100 alerts a day, the deployment metric is precision@100, not global precision at 0.5. If the threshold is fixed by policy, tune and report at that threshold. A metric computed at a threshold you never ship measures a system you never run.

### 2. Score the quantity you actually predict

A classifier usually outputs a probability, but many metrics score a hard label. Those are different targets, and mixing them up silently changes what you optimize.

For probabilities, use a **strictly proper scoring rule**: log loss or the Brier score. Both are minimized only by the true probability, so a model cannot improve its score by lying about its confidence. The Brier score is bounded and decomposes as

```
Brier = reliability − resolution + uncertainty      (Murphy 1973)
```

which is why it punishes miscalibration and rewards discrimination in one readable number. Log loss punishes confident mistakes without bound, which is right when a 0.99 wrong is much worse than a 0.6 wrong, and wrong when you have noisy labels.

For point predictions, the metric should match the **target functional** (scikit-learn's model-evaluation guide makes this point directly):

- squared error → the conditional **mean**
- absolute error → the conditional **median**
- pinball loss at τ → the τ-**quantile**
- log loss / Brier → the whole **distribution**

If you optimize MAE and then report RMSE, you are evaluating a different estimator than the one your training chose. That is not a crime, but it has to be deliberate.

Finally, choose the threshold **separately** from the probability quality. A model can be well calibrated and badly thresholded, or vice versa. Tune the threshold on validation data, freeze it, and report both the threshold-free score (AUC, log loss) and the thresholded one (precision, recall, cost) at the shipped point.

### 3. Always beat a trivial baseline

Every metric has a "do nothing" score, and it is rarely zero:

| Metric | Baseline |
|---|---|
| Accuracy | majority-class share |
| PR-AUC / AP | positive prevalence P/(P+N) |
| ROC-AUC | 0.5 |
| R² | 0 (the mean predictor) |
| MAE / RMSE | error of the mean (or median) predictor |
| NDCG@k | random ranking |
| MASE | 1 (the naive forecast) |

A raw 0.87 PR-AUC means nothing until you know prevalence is 0.02 (excellent) or 0.80 (mediocre). Baselines convert a number into a claim.

### 4. One primary metric, a few guardrails

Optimize one number. Watch two or three others that can veto a release: worst-slice recall, calibration error, latency at p95, flag rate, cost per decision. Many primary metrics means you will cherry-pick the one that improved; no guardrails means you will ship a model that improved its metric and hurt the product.

### 5. Aggregate honestly

Micro-averaging weights each example equally; macro-averaging weights each class equally; a per-query average weights each query equally regardless of its length. They answer different questions. For a rare but costly class, macro or worst-slice is usually the honest view. Beware **Simpson's paradox**: an overall metric can improve while every slice regresses, if the mix of slices changed (for example, more easy queries arrived). Report the slice table, not just the total.

### 6. Fix the protocol before you look

Same splits, same preprocessing inside the pipeline, same threshold policy, same seeds, same code. If the protocol changes between the two numbers you are comparing, you are measuring the protocol. Write the protocol down before the run; it is the cheapest defense against fooling yourself.

## The reference table

The long read in this section ([Evaluation Metrics](../../book/ch04/04-evaluation-metrics.md)) has the full metric catalogue. This table is keyed by the question instead:

| Question | Primary | Baseline | Trap |
|---|---|---|---|
| Are my probabilities trustworthy? | Brier / log loss + reliability curve | base-rate Brier | ECE is bin-dependent and not a proper score |
| Will I catch rare positives? | PR-AUC / AP | prevalence | AP is noisy with few positives; ROC looks optimistic |
| Which threshold do I ship? | expected cost, or Fβ at the chosen point | cost of doing nothing | tuning the threshold on test data |
| Is the classifier good in all four cells? | MCC | 0 | undefined when a row or column is constant |
| Is the ranking good? | NDCG@k (graded), MAP (binary), MRR (one answer) | random ranker | cutoff must match the attention budget |
| How wrong is the regression? | MAE (median), RMSE (mean, big misses), R² (relative) | mean predictor | R² grows with more features; MAPE explodes near 0 |
| Is the forecast good? | MASE, pinball, Diebold–Mariano between two | naive forecast | scale-dependent metrics across series |
| Is the improvement real? | paired test + interval | 0 difference | reusing the test set inflates |
| Can I promise per-prediction coverage? | conformal interval or set | model interval (no guarantee) | exchangeability assumed |

## Goodhart's law

> When a measure becomes a target, it ceases to be a good measure. — Marilyn Strathern (1997)

The idea is older than ML (Campbell's law in social science), but ML is where it bites hardest, because we optimize metrics for a living. Manheim and Garrabrant (2018, [arXiv:1803.04585](https://arxiv.org/abs/1803.04585)) separate four mechanisms, which are worth knowing because they have different fixes:

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Four variants of Goodhart's law in a two by two grid. Regressional: the proxy is the goal plus noise, so the best of many runs is partly lucky. Extremal: the correlation breaks at the edge, so pushing F1 to the maximum games it. Causal: the proxy is an effect, not a cause, so clicks rise while trust falls. Adversarial: someone optimizes against the metric, like fraudsters adapting.">
<defs><marker id="r131ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Four ways a metric stops meaning what you think</text>
<rect class="bxa" x="20" y="36" width="210" height="92" rx="6"/>
<text class="h" x="34" y="58">Regressional</text>
<text class="s" x="34" y="82">proxy = goal + noise</text>
<text class="s m" x="34" y="102">best of 50 runs = luckiest seed</text>
<text class="s m" x="34" y="120">it regresses on a fresh set</text>
<rect class="bxa" x="250" y="36" width="210" height="92" rx="6"/>
<text class="h" x="264" y="58">Extremal</text>
<text class="s" x="264" y="82">correlation breaks at the edge</text>
<text class="s m" x="264" y="102">push F1 to the max and it games</text>
<text class="s m" x="264" y="120">more is not monotonically better</text>
<rect class="bxa" x="20" y="140" width="210" height="92" rx="6"/>
<text class="h" x="34" y="162">Causal</text>
<text class="s" x="34" y="186">proxy is an effect, not a cause</text>
<text class="s m" x="34" y="206">clicks go up, trust goes down</text>
<text class="s m" x="34" y="224">improving it does not move the goal</text>
<rect class="bxa" x="250" y="140" width="210" height="92" rx="6"/>
<text class="h" x="264" y="162">Adversarial</text>
<text class="s" x="264" y="186">someone optimizes against you</text>
<text class="s m" x="264" y="206">fraudsters adapt, users learn</text>
<text class="s m" x="264" y="224">the data changes because you shipped</text>
<text class="s m" x="20" y="252">different fix for each: more data · audit set · causal test · refreshed metric</text>
</svg>
<figcaption>The four variants share a symptom (a rising metric) and need different defenses.</figcaption>
</figure>

**Regressional.** The proxy is the goal plus noise. Selecting the maximum of many noisy estimates selects the noise too, so the winner's score is biased up and falls on a fresh sample. This is the leaderboard-overfitting version of the winner's curse.

**Extremal.** The relationship holds where you have data and breaks where you are pushing. A classifier optimized to the extreme of F1 can raise F1 by giving up on hard cases; a language model optimized to the extreme of likelihood memorizes. The metric is fine in the middle and pathological at the edge.

**Causal.** The proxy is a downstream effect of the goal. Click-through rate is caused partly by relevance and partly by curiosity; maximizing it does not maximize satisfaction. Time on page rises when the page is confusing. The fix is a causal measurement, not a better proxy.

**Adversarial.** Another agent optimizes against your metric. Fraudsters change behavior after your model ships; users learn what the recommender rewards; content farms learn the ranking.

Two ML-native consequences are worth naming. **Performative prediction** (Perdomo et al., 2020, [arXiv:2002.06673](https://arxiv.org/abs/2002.06673)): the distribution depends on the deployed model, so the right objective is performative risk, and naive retraining on the new distribution can oscillate instead of converging. **Delayed impact** (Liu et al., 2018, [arXiv:1803.04383](https://arxiv.org/abs/1803.04383)): a lending model that looks fair today can improve or worsen a group's credit score years later; the immediate metric cannot see it.

Practical defenses:

- Keep an **audit set** you never optimize on, and look at it rarely.
- Pair the cheap proxy with an expensive measurement: A/B test, human rating, dollars saved.
- Pre-register the metric and the stopping rule before the run.
- Rotate the metric; keep some of it private.
- Treat "primary improved, guardrail worsened" as a failure, not a win.
- When the decision is large, measure the causal effect, not the correlate.

## When metrics go wrong in production

### Leakage inflated the offline number

The classic failure: an offline score that cannot be reproduced in production because the model saw the answer during training. Four common forms:

- **Target leakage**: a feature computed after the label (a "closed" flag, a post-chargeback field).
- **Group leakage**: the same patient, user or document appears in train and test.
- **Temporal leakage**: a random split on time-ordered data, so the model trains on the future.
- **Duplicates and near-duplicates**: the same row, or a paraphrase, on both sides.

Symptoms: a score that is too good, a feature with implausible importance, a cliff when the split is fixed. Defense: split by entity or time, put all preprocessing inside the fold, and ask of every feature "would this value exist at prediction time?" A permutation test on a suspicious feature is a cheap check.

### Distribution shift

Three kinds, with different consequences:

- **Covariate shift**: P(x) changes, P(y|x) does not. Calibration and thresholded metrics move even if the model is unchanged.
- **Label shift**: P(y) changes. ROC-AUC is roughly invariant, but PR-AUC's baseline moves with prevalence, and a fixed threshold changes precision/recall a lot.
- **Concept shift**: P(y|x) changes. Everything moves.

A random test set from 2019 measures 2019. Evaluate on recent slices, and monitor the score distribution and the flag rate, not just the final metric.

### Feedback loops and label bias

When the model decides what gets labelled (moderation, fraud review, recommender clicks), the labelled data describes the model's policy, not the world. The metric can improve while the system gets worse, because it only ever sees what it chose to look at. Fixes: exploration, holdout traffic, counterfactual estimators, or an independent label source.

### Aggregation traps

Macro vs micro, per-query vs per-item, mean vs median latency. A p50 latency that is fine while p99 pages the on-call engineer. Report the aggregation you use in the name of the metric (macro-F1, p95 latency, NDCG@10) and show the per-slice table.

### Threshold and capacity drift

Scores drift, the threshold does not. A model that was 40% precision at 0.5 becomes 15% precision at 0.5 after a shift. Conversely, if the product can act on only k items a day, the operating point is top-k and should be evaluated as such. Pin the decision rule, not just the score.

### Label delay and censoring

Fraud chargebacks arrive in 60–90 days, churn needs an observation window, loans default over years. Evaluating only matured labels biases toward easy, fast cases. Use a fixed maturation window, survival analysis, or provisional labels with an explicit correction.

### Proxy divergence

The offline metric is a proxy for a business outcome. When they disagree, trust the online measurement. The correct pipeline is: offline metrics as a filter, shadow or canary deployment, then A/B or interleaving as the judge. An offline gain that does not show up online is a hypothesis that failed, not an argument.

### Monitoring

Monitor four layers: inputs (drift), scores (distribution, calibration), decisions (flag rate, threshold crossings), and outcomes (the real metric, per slice, when labels arrive). Alert on a change that is larger than its interval, not on a point crossing a line.

## Honest uncertainty

### A metric is an estimate

The test set is a sample. Write every reported number as `value [interval] (n, positives)`. Without the interval, a 0.003 difference between two models is indistinguishable from a different random seed.

### Intervals for a rate

For a proportion `p = k/n`, the textbook **Wald** interval is `p ± z√(p(1−p)/n)`. It is symmetric, it can leave [0, 1], and it has zero width at p = 0 or 1, which is exactly wrong: 20/20 does not mean the error rate is certainly 0.

The **Wilson** interval inverts the score test and behaves near the edges:

```
center = (p + z²/(2n)) / (1 + z²/n)
half   = z √(p(1−p)/n + z²/(4n²)) / (1 + z²/n)
```

For 17/20: Wald gives [0.694, 1.006] (impossible), Wilson gives [0.640, 0.948]. For 20/20: Wald gives [1, 1], Wilson gives [0.839, 1]. Clopper–Pearson is exact but conservative. For 0 errors in n, the **rule of three**: the 95% upper bound is about 3/n.

For anything more complex than a rate (AUC, F1, NDCG), bootstrap **the unit that was sampled**: queries or users, not individual rows, when rows are dependent.

### Comparing two models on one test set

The same test set makes the comparison paired, and pairing is most of the power.

- **McNemar's test**: build the 2×2 table of agreements. Only the discordant cells `b` and `c` matter; `χ² = (|b − c| − 1)² / (b + c)` on one degree of freedom.
- **Paired bootstrap**: resample the test set, compute the difference each time, and take its interval. This works for AUC, F1, NDCG, anything.

An unpaired t-test over per-example scores ignores the pairing and is the wrong default.

### Comparing across datasets

Demšar (2006, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR): with two classifiers use the Wilcoxon signed-rank test over datasets; with several use Friedman plus a post-hoc test (Nemenyi, or a corrected Wilcoxon/Holm). Do not compare average ranks without the test, and remember that fewer than ~10 datasets gives low power.

### Benchmark variance

Bouthillier et al. (2021, [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)) decompose benchmark variance into data sampling, weight initialization and hyperparameter selection. Their finding is uncomfortable: many reported improvements are within the noise of those choices. Report a distribution over seeds, state how hyperparameters were selected, and prefer a fixed one-shot protocol when you cannot afford a full study.

### Multiplicity and the winner's curse

If you pick the best of k configurations on the same validation set, its score is the maximum of k noisy estimates and is biased upward by roughly the size of that noise. The fix is procedural: nested cross-validation, a fresh test set touched once, or a selective-inference correction. A leaderboard is a maximum, not an unbiased sample.

### Anytime-valid monitoring

A 95% interval is valid at a fixed sample size. Looking at it every day and stopping when it excludes zero inflates the false-positive rate substantially. **Confidence sequences** (Howard et al., 2021, [arXiv:1810.08240](https://arxiv.org/abs/1810.08240)) give time-uniform bounds that stay valid under continuous peeking, which is what a dashboard actually needs.

### Regression and forecast uncertainty

Keep two intervals apart: the interval for a *prediction* (where the next y falls) and the interval for a *metric* (how well the model scores). They are different widths and answer different questions. For forecasts, MASE is scale-free across series, and the Diebold–Mariano test compares two forecasts' loss differentials with the right autocorrelation correction.

## Conformal prediction

Conformal prediction turns any model into a set-valued predictor with a coverage guarantee. It is the cleanest answer to "how uncertain is this specific prediction?" that does not require a probabilistic model.

### The split conformal recipe

For regression with a nonconformity score `s(x, y) = |y − f(x)|`:

1. Fit `f` on the training set.
2. On a held-out calibration set of `n` points, compute `s_i = |y_i − f(x_i)|`.
3. Let `q` be the `⌈(n+1)(1−α)⌉`-th smallest score.
4. Predict `C(x) = [f(x) − q, f(x) + q]`.

If the calibration and test points are exchangeable, then `P(y ∈ C(x)) ≥ 1 − α` (Angelopoulos and Bates, 2021, [arXiv:2107.07511](https://arxiv.org/abs/2107.07511); Lei et al., 2018, [arXiv:1604.04173](https://arxiv.org/abs/1604.04173)). With continuous scores the coverage is at most `1 − α + 1/(n+1)`, so `n` matters: at α = 0.1 you need at least 19 calibration points for a non-trivial guarantee, and hundreds for a tight one.

For classification, score each candidate label (`1 − p̂(y|x)`, or cumulative mass for APS) and keep the labels whose score is below `q`. Set size becomes the uncertainty: one label when confident, many when not.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Twenty sorted calibration scores as bars, increasing from left to right. The 19th smallest, at the 90 percent quantile, is marked q. Scores up to q are kept, the two above it are allowed to miss, which is about 10 percent.">
<defs><marker id="r131ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Split conformal: keep scores up to q</text>
<rect class="bx" x="30" y="140" width="16" height="20"/>
<rect class="bx" x="50" y="140" width="16" height="26"/>
<rect class="bx" x="70" y="140" width="16" height="32"/>
<rect class="bx" x="90" y="140" width="16" height="38"/>
<rect class="bx" x="110" y="140" width="16" height="44"/>
<rect class="bx" x="130" y="140" width="16" height="50"/>
<rect class="bx" x="150" y="140" width="16" height="56"/>
<rect class="bx" x="170" y="140" width="16" height="62"/>
<rect class="bx" x="190" y="140" width="16" height="68"/>
<rect class="bx" x="210" y="140" width="16" height="74"/>
<rect class="bx" x="230" y="140" width="16" height="80"/>
<rect class="bx" x="250" y="140" width="16" height="86"/>
<rect class="bx" x="270" y="140" width="16" height="92"/>
<rect class="bx" x="290" y="140" width="16" height="98"/>
<rect class="bx" x="310" y="140" width="16" height="104"/>
<rect class="bx" x="330" y="140" width="16" height="110"/>
<rect class="bx" x="350" y="140" width="16" height="116"/>
<rect class="bx" x="370" y="140" width="16" height="122"/>
<rect class="bxo" x="390" y="140" width="16" height="128"/>
<rect class="bxw" x="410" y="140" width="16" height="134"/>
<rect class="bxw" x="430" y="140" width="16" height="140"/>
<path class="lw dash" d="M398,24 V160"/>
<text class="s wa" x="398" y="18" text-anchor="middle">q</text>
<text class="s m" x="30" y="178">sorted calibration scores, smallest first</text>
<text class="s ok" x="210" y="198" text-anchor="middle">kept: 90%</text>
<text class="s wa" x="420" y="198" text-anchor="middle">may miss: 10%</text>
</svg>
<figcaption>The quantile is chosen so that a new exchangeable point falls below it with probability at least 1 − α.</figcaption>
</figure>

### What the guarantee says, and does not

It is **marginal**: averaged over all x, at least 90% of intervals cover. It is not conditional (Vovk, 2012). A subgroup with larger residuals can be covered 70% of the time while the average stays at 90%. If that matters, report coverage per slice, or use group-conditional (Mondrian) conformal when the group is known at prediction time.

It says nothing about **width**. A bad model gets honest but useless wide intervals. Efficiency is a separate goal: choose a better score. Conformalized quantile regression (Romano et al., 2019, [arXiv:1905.03222](https://arxiv.org/abs/1905.03222)) conformalizes quantile regression and gets intervals that adapt their width to x.

### Variants that matter

- **Full conformal**: refit for every candidate label; uses all data, expensive.
- **Jackknife+ / CV+** (Barber et al., 2021, [arXiv:1905.02928](https://arxiv.org/abs/1905.02928)): leave-one-out or k-fold residuals. Better with small calibration sets and robust when the model is unstable.
- **CQR**: adaptive-width intervals for heteroscedastic regression.
- **Covariate shift** (Tibshirani et al., 2019, [arXiv:1904.06019](https://arxiv.org/abs/1904.06019)): weight calibration scores by the density ratio `w(x) = p_test(x)/p_cal(x)`; the guarantee survives if the weights are right.
- **Risk control** (Angelopoulos et al., 2022, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)): conformal is a special case of controlling any monotone risk, such as false-negative rate, instead of miscoverage.
- **Online / adaptive**: adaptive conformal inference (Gibbs and Candès, 2021, [arXiv:2106.00170](https://arxiv.org/abs/2106.00170)) updates α from past errors; conformal PID control ([arXiv:2307.16895](https://arxiv.org/abs/2307.16895)) handles time series. Exchangeability fails over time, so the guarantee becomes long-run coverage, not per-point coverage.

### Using it well

- Keep the calibration set untouched by model selection, and calibrate **after** all tuning.
- Check coverage on a rolling window in production; if it drifts, recalibrate or switch to an adaptive method.
- Treat the set size as a product decision: a 90% set with four classes is not useful to a human even though it is honest.
- Conformal does not fix a biased model. It makes the model's uncertainty honest, not the model correct.

## Putting it together

1. Name the decision and the cost of each error.
2. Pick one primary metric, two guardrails, and the trivial baselines.
3. Fix the protocol; split by entity or time; tune thresholds inside the training data.
4. Report `value [interval]`, and compare paired models with McNemar or a paired bootstrap.
5. Check calibration and the worst slice, not only the average.
6. Monitor inputs, scores, decisions and outcomes in production; trust online over offline when they disagree.
7. Wrap the model in conformal when you need per-prediction coverage, and say out loud that it is marginal.

## Sources

- scikit-learn, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) and [Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- Murphy, *A New Vector Partition of the Probability Score* (1973)
- Saito and Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot* (PLOS ONE, 2015)
- Chicco and Jurman, *The advantages of the Matthews correlation coefficient over F1* (BMC Genomics, 2020)
- Strathern, *Improving ratings: audit in the British University system* (1997)
- Manheim and Garrabrant, [Categorizing Variants of Goodhart's Law](https://arxiv.org/abs/1803.04585) (2018)
- Perdomo et al., [Performative Prediction](https://arxiv.org/abs/2002.06673) (2020)
- Liu et al., [Delayed Impact of Fair Machine Learning](https://arxiv.org/abs/1803.04383) (2018)
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (2021)
- Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets* (JMLR, 2006)
- Howard et al., [Time-uniform, nonparametric, nonasymptotic confidence sequences](https://arxiv.org/abs/1810.08240) (2021)
- Angelopoulos and Bates, [A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511) (2021)
- Lei et al., [Distribution-Free Predictive Inference for Regression](https://arxiv.org/abs/1604.04173) (2018)
- Romano et al., [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222) (2019)
- Barber et al., [Predictive inference with the jackknife+](https://arxiv.org/abs/1905.02928) (2021)
- Tibshirani et al., [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019) (2019)
- Angelopoulos et al., [Conformal Risk Control](https://arxiv.org/abs/2208.02814) (2022)
- Gibbs and Candès, [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170) (2021)
- Angelopoulos et al., [Conformal PID Control for Time Series Prediction](https://arxiv.org/abs/2307.16895) (2023)
