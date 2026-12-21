# 142 — Baselines and earning complexity

**Part:** Classical Machine Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A model score on its own is a number without a denominator. "87% accuracy" is impressive or embarrassing depending on what a rule of thumb, a constant predictor, or a logistic regression already gets on the same split. **A baseline is the control experiment of machine learning**: the cheapest model that could possibly work, measured under exactly the same protocol, so that a fancy model's score can be read as a *gain* instead of an absolute.

This note follows one thread: the baseline is also the price list for complexity. Each step up the model ladder (constant → rule → linear → trees → nets) buys expressive power and pays in compute, latency, memory, maintenance and explanation. "Earning complexity" means making each step show evidence that the gain is real, bigger than noise, and worth the price.

## The Uncomfortable Truth

Before any mechanics, the theorem that kills "the best algorithm" as a concept. In 1996 Wolpert proved the **No Free Lunch** results for learning; in 1997 he and Macready proved the search/optimization version [1][2]. In the authors' own plain-language summary: "any two algorithms are equivalent when their performance is averaged across all possible problems."

The intuition is a conservation law. Take algorithm A that wins on problem 1. Some other problem exists where it loses by exactly as much, because over all possible objective functions the two algorithms' score sequences are permutations of the same multiset. The Wikipedia article on the search form adds the important refinement: it is not only that all algorithms tie under the uniform prior; "there are just as many prior distributions in which learning algorithm A beats B (on average) as vice versa" [3].

Why this frees rather than paralyzes: since no algorithm is universally better, "which model?" has no answer independent of the data. **Inductive bias** - "the set of assumptions that the learner uses to predict outputs of given inputs that it has not encountered" [4] - is what an algorithm brings, and the data distribution decides whether that bias helps or hurts. Real data is not uniform over all functions: images have locality, text has grammar, tabular columns have relationships. That structure is the free lunch the theorem says cannot exist for *all* problems.

Practical consequence: the only place to settle "is this model better?" is your data, under a protocol that makes the comparison fair. The baseline is the control in that experiment. Everything else in this note is about running that control well.

<figure class="dg">
<svg viewBox="0 0 470 286" role="img" aria-label="Two algorithms scored on six problems. Algorithm A gets 90, 80, 70, 60, 50, 40 and algorithm B gets the same six numbers shuffled, 40, 50, 60, 70, 80, 90. Both average 65, but A wins on problem 1 and B wins on problem 6.">
<text class="h" x="20" y="24">Same six problems, two algorithms</text>
<text class="s m" x="20" y="46">B's scores are exactly A's scores, shuffled</text>
<text class="s m" x="20" y="76">problem</text>
<text class="s m" x="132" y="76" text-anchor="middle">1</text>
<text class="s m" x="188" y="76" text-anchor="middle">2</text>
<text class="s m" x="244" y="76" text-anchor="middle">3</text>
<text class="s m" x="300" y="76" text-anchor="middle">4</text>
<text class="s m" x="356" y="76" text-anchor="middle">5</text>
<text class="s m" x="412" y="76" text-anchor="middle">6</text>
<text class="s" x="20" y="108">algo A</text>
<rect class="bx" x="104" y="88" width="56" height="30"/>
<text class="mono" x="132" y="108" text-anchor="middle">90</text>
<rect class="bx" x="160" y="88" width="56" height="30"/>
<text class="mono" x="188" y="108" text-anchor="middle">80</text>
<rect class="bx" x="216" y="88" width="56" height="30"/>
<text class="mono" x="244" y="108" text-anchor="middle">70</text>
<rect class="bx" x="272" y="88" width="56" height="30"/>
<text class="mono" x="300" y="108" text-anchor="middle">60</text>
<rect class="bx" x="328" y="88" width="56" height="30"/>
<text class="mono" x="356" y="108" text-anchor="middle">50</text>
<rect class="bx" x="384" y="88" width="56" height="30"/>
<text class="mono" x="412" y="108" text-anchor="middle">40</text>
<text class="s" x="20" y="148">algo B</text>
<rect class="bx" x="104" y="128" width="56" height="30"/>
<text class="mono" x="132" y="148" text-anchor="middle">40</text>
<rect class="bx" x="160" y="128" width="56" height="30"/>
<text class="mono" x="188" y="148" text-anchor="middle">50</text>
<rect class="bx" x="216" y="128" width="56" height="30"/>
<text class="mono" x="244" y="148" text-anchor="middle">60</text>
<rect class="bx" x="272" y="128" width="56" height="30"/>
<text class="mono" x="300" y="148" text-anchor="middle">70</text>
<rect class="bx" x="328" y="128" width="56" height="30"/>
<text class="mono" x="356" y="148" text-anchor="middle">80</text>
<rect class="bx" x="384" y="128" width="56" height="30"/>
<text class="mono" x="412" y="148" text-anchor="middle">90</text>
<path class="gr" d="M20,186 H440"/>
<rect class="bxa" x="20" y="202" width="150" height="32" rx="5"/>
<text class="s" x="95" y="223" text-anchor="middle">mean A = 65</text>
<rect class="bxa" x="190" y="202" width="150" height="32" rx="5"/>
<text class="s" x="265" y="223" text-anchor="middle">mean B = 65</text>
<text class="s ok" x="110" y="264" text-anchor="middle">problem 1: A wins 90 to 40</text>
<text class="s m" x="350" y="264" text-anchor="middle">problem 6: B wins 90 to 40</text>
<text class="s" x="235" y="284" text-anchor="middle">Averaged over all problems, they tie.</text>
</svg>
<figcaption>No Free Lunch: B's row is A's row shuffled, so the averages are identical even though one algorithm wins on each individual problem.</figcaption>
</figure>

## A Toy Problem Worth Caring About

Concrete running example, from the long read on model selection (`content/book/ch04/05-model-selection.md`):

- 5,000 houses, 12 features (square footage, bedrooms, crime rate, school rating, listing price, distance to downtown, lot size, year built, garage spaces, renovated, previous days on market, season listed).
- Target: did the house sell within 30 days? **35% sold**, 65% did not.

Two numbers to keep: the majority-class predictor ("not sold") gets **65% accuracy** without looking at a single feature, and a logistic regression on the 12 standardized features gets **0.742**. (The long read reports these; the dataset itself is not in this repo.)

Why this problem is worth caring about:

- It is small enough to compute every floor by hand and large enough to have interactions.
- The target is imbalanced enough that accuracy lies: a model that never predicts the positive class scores 65%.
- It has a natural business metric. Predicting slow sales is the point, so recall on the positive class matters more than raw accuracy.
- It is not special. Every supervised problem has the same two numbers: a floor and a first real benchmark.

## Start With the Dumbest Thing That Could Work

The habit that separates shippers from tinkerers: **always fit the zero-intelligence predictor first**. For the house problem that is "never sold within 30 days" for classification, and the mean (or median) price for regression.

It costs seconds and buys four things:

1. **A floor.** The 0.650 is the number every later model is a delta over. Without it, a 0.66 result is unreadable: good? bad?
2. **A pipeline smoke test.** If a gradient-boosted model cannot beat the dummy, the bug is probably in the features, the join, or the evaluation, not in the model. Debugging the pipeline is far cheaper than debugging a model.
3. **A metric check.** If accuracy looks great at the floor, the metric is wrong for the problem (see the floor section).
4. **A stopping rule.** If the simple model already clears the business requirement, the complex model has to justify itself against a working system, not against nothing.

Google's *Rules of Machine Learning* says the same from production experience: don't be afraid to launch without ML, start with a heuristic, and "your simple model provides you with baseline metrics and a baseline behavior that you can use to test more complex models" [5]. Teams skip this step because the model is the exciting part, and then spend weeks tuning a pipeline whose fancy model is one point above the majority class.

There is also a **no-ML baseline**: the existing business rule or human process. In most deployments it is the real competitor, and it is free to measure if you have historical decisions.

## Baseline models

Baselines are a ladder, cheapest first. scikit-learn ships the bottom rungs as `DummyClassifier` and `DummyRegressor`: "DummyClassifier makes predictions that ignore the input features. This classifier serves as a simple baseline to compare against other more complex classifiers" [6]. The default `DummyClassifier` strategy is `"prior"`; `"most_frequent"` returns the majority label, `"stratified"` samples from the label distribution, and `"uniform"` samples labels uniformly.

| Rung | What it is | House example | What it tells you |
|---|---|---|---|
| Constant / prior | Majority class (classification) or mean/median (regression) | "not sold" → 0.650 | The floor; the metric's no-information value |
| Random / stratified | Sample from the label distribution | coin flip weighted 35/65 | What "chance" looks like as a distribution |
| Heuristic rule | One feature, one threshold, or a business rule | "price above median → slow sale" | Whether the simplest signal already works |
| Linear model | Logistic/linear regression on scaled features | 0.742 | The first real benchmark; interpretable |
| Domain default | The cheap model practitioners of that domain use | seasonal naive (time series), most-popular (recsys), bag-of-words + linear or fastText (text), kNN (small low-dim) | A strong, well-understood reference |
| Human / label ceiling | Human-level performance or inter-annotator agreement | expert labels + kappa | An estimate of where label noise starts |
| Published baseline | A prior paper's number, reproduced on the same split and metric | a paper's 0.75 | What the literature claims, not what it got |

Each rung is a different *kind* of statement, not just a different model. The constant says "this is what no information gets". The random baseline says "this is the distribution under the null". The heuristic says "this is what a human rule gets". The linear model says "this is what additive structure gets". The domain default says "this is what a competent practitioner gets for free". The human baseline says "this is roughly where label noise starts". The published baseline says "this is the claim we are testing".

Evidence for why the upper rungs matter more than they look:

- **Text.** fastText is described by its authors as "a simple and efficient baseline for text classification", and they show it is "often on par with deep learning classifiers in terms of accuracy, and many orders of magnitude faster" [7].
- **Language modelling.** Melis et al. re-evaluated several architectures with large-scale hyperparameter tuning and found "standard LSTM architectures, when properly regularised, outperform more recent models" [8]. The "newer architecture" was often just less tuned.
- **Recommenders.** Dacrema et al. reproduced 7 of 18 neural top-n recommenders from top venues: "6 of them can often be outperformed with comparably simple heuristic methods, e.g., based on nearest-neighbor or graph-based techniques", and the seventh "did not consistently outperform a well-tuned non-neural linear ranking method" [9].
- **Tabular.** Tree ensembles remain state of the art on medium-sized tabular data even without accounting for their speed advantage [10], and a later 176-dataset study finds the NN-vs-GBDT debate "overemphasized": on many datasets the difference is negligible, or light tuning matters more than the algorithm family [11].
- **Time series.** The naive forecast (last value) is optimal for a random walk, and seasonal naive is the standard reference for seasonal data [12].

The pattern: in most domains there is a cheap method that is embarrassingly strong. That method is the baseline you must beat, not the model you compare against after you have beaten a dummy.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="Four groups of baselines by what they know. Ignoring X: constant or prior, random or stratified. Using X lightly: one-rule heuristic, linear or logistic. Domain default: seasonal naive, most-popular, fastText. Reference points: human or label ceiling, published number.">
<text class="h" x="20" y="24">Baselines by what they know</text>
<rect class="bx" x="20" y="42" width="440" height="58" rx="6"/>
<rect class="bxa" x="20" y="42" width="6" height="58"/>
<text class="h" x="40" y="66">ignores X</text>
<text class="s m" x="40" y="86">constant / prior &#183; random / stratified</text>
<rect class="bx" x="20" y="116" width="440" height="58" rx="6"/>
<rect class="bxa" x="20" y="116" width="6" height="58"/>
<text class="h" x="40" y="140">uses X lightly</text>
<text class="s m" x="40" y="160">one-rule heuristic &#183; linear / logistic</text>
<rect class="bx" x="20" y="190" width="440" height="58" rx="6"/>
<rect class="bxa" x="20" y="190" width="6" height="58"/>
<text class="h" x="40" y="214">domain default</text>
<text class="s m" x="40" y="234">seasonal naive &#183; most-popular &#183; fastText</text>
<rect class="bx" x="20" y="264" width="440" height="58" rx="6"/>
<rect class="bxa" x="20" y="264" width="6" height="58"/>
<text class="h" x="40" y="288">reference points</text>
<text class="s m" x="40" y="308">human / label ceiling &#183; published number</text>
</svg>
<figcaption>Each rung answers a different question: what no information gets, what a rule gets, what a domain expert gets for free, and what the literature claims.</figcaption>
</figure>

## The constant-prediction floor

The constant predictor is special: its score can be computed exactly, before any train/test split, from the label distribution alone. That score is the metric's **floor**, and it differs wildly between metrics. For a binary target with positive rate p = 0.35:

| Metric | Constant predictor's value | Why |
|---|---|---|
| Accuracy | 0.65 | Always predict the majority class: max(p, 1−p) |
| Balanced accuracy | 0.50 | Mean of the two recalls; one of them is 0 |
| ROC-AUC | 0.50 | Constant score → every pair ties → 0.5 by definition |
| Average precision (PR-AUC) | 0.35 | Precision is p at every recall level (checked by simulation) |
| Cohen's kappa | 0.00 | Agreement beyond chance is exactly chance |
| MCC | undefined | Zero variance → zero denominator; about 0 for a random varying predictor |
| Brier score | 0.2275 | p(1−p) for the constant p: the variance of the labels |
| Log loss | 0.934 bits | The entropy H(0.35) |

The 5,000 house rows split into 1,750 sold and 3,250 not sold, so the majority predictor's confusion matrix is 3,250 correct negatives and 1,750 missed positives: accuracy 0.650, recall 0.000. It never says "sold".

Two things follow.

First, **accuracy on an imbalanced target is a bad primary metric.** A model that never predicts the positive class gets 0.65, so the interesting range is 0.65–1.00, and 0.70 sounds much better than it is. Metrics with a meaningful floor - Cohen's kappa, MCC, balanced accuracy, average precision, Brier skill score - put chance at 0 and make the gain readable. The Brier skill score makes this explicit: BSS = 1 − BS/BS_ref, so 0 means "exactly as good as the reference forecast" and negative means worse [13]. Forecasting has the general version: "skill measures the superiority of a forecast over a simple historical baseline of past observations" [14].

Second, **the floor depends on the metric, so the metric is part of the modelling decision.** Precision-recall curves are more informative than ROC on imbalanced data [15]; MCC is a more reliable single number than F1 or accuracy when classes are imbalanced [16]. The `caret` package prints the "no-information rate" - "the largest proportion of the observed classes" - next to every confusion matrix so you cannot forget it [17]. Adjusted metrics (adjusted Rand index, kappa) exist for the same reason: an unadjusted score on a random labelling is not zero [18].

For regression the floor is the mean or the median: `DummyRegressor(strategy="mean")` has R² = 0 by construction, and its RMSE is the standard deviation of the target. For MAE the optimal constant is the median, and for pinball loss it is the corresponding quantile: scikit-learn's table of strictly consistent scoring functions lists which constant is optimal for which loss [19]. For clustering, the random-labelling baseline is ARI about 0.

<figure class="dg">
<svg viewBox="0 0 470 300" role="img" aria-label="Confusion matrix of the majority predictor on 5,000 houses. Of 1,750 actually sold, 1,750 are predicted not sold and 0 sold. Of 3,250 actually not sold, 3,250 are predicted not sold and 0 sold. Accuracy is 3,250 over 5,000 equal to 0.650, recall is 0, precision is undefined, AUC is 0.500 and average precision is 0.350.">
<text class="h" x="20" y="24">The 65% model that never says yes</text>
<text class="s m" x="20" y="52">actual</text>
<text class="s m" x="200" y="52" text-anchor="middle">pred: not sold</text>
<text class="s m" x="340" y="52" text-anchor="middle">pred: sold</text>
<rect class="bx" x="20" y="62" width="140" height="44"/>
<text class="s" x="90" y="82" text-anchor="middle">sold</text>
<text class="s m" x="90" y="98" text-anchor="middle">1,750 rows</text>
<rect class="bxw" x="160" y="62" width="120" height="44"/>
<text class="mono" x="220" y="90" text-anchor="middle">1,750</text>
<rect class="bx" x="280" y="62" width="120" height="44"/>
<text class="mono" x="340" y="90" text-anchor="middle">0</text>
<rect class="bx" x="20" y="106" width="140" height="44"/>
<text class="s" x="90" y="126" text-anchor="middle">not sold</text>
<text class="s m" x="90" y="142" text-anchor="middle">3,250 rows</text>
<rect class="bxo" x="160" y="106" width="120" height="44"/>
<text class="mono" x="220" y="134" text-anchor="middle">3,250</text>
<rect class="bx" x="280" y="106" width="120" height="44"/>
<text class="mono" x="340" y="134" text-anchor="middle">0</text>
<text class="s" x="20" y="182">accuracy = 3,250 / 5,000 = 0.650</text>
<text class="s wa" x="20" y="204">recall = 0 / 1,750 = 0.000</text>
<text class="s" x="20" y="226">precision = 0 / 0: undefined</text>
<text class="s" x="20" y="248">ROC-AUC = 0.500 &#183; avg precision = 0.350</text>
<text class="s m" x="20" y="278">It ignores all 12 features and still gets 65%.</text>
</svg>
<figcaption>The majority predictor is right about every house that did not sell and wrong about every house that did, yet accuracy alone reads 0.650.</figcaption>
</figure>

## The linear benchmark

After the floor, the first model that actually learns is the linear one. It is the cheapest model that can use features *together*, it is convex (one global optimum), it trains in milliseconds, and its coefficients are readable.

**R² is already a baseline-relative metric.** R² = 1 − SS_res/SS_tot, where SS_tot is the squared error of the mean predictor. So:

- R² = 0 means you did exactly as well as always predicting the mean.
- R² = 1 means perfect.
- R² < 0 means you did *worse* than the mean, which is possible on held-out data and is a sign that something is badly wrong [20].

That is a useful design pattern: choose a metric that encodes the baseline, so the baseline is 0 by definition. R² does it for regression; kappa and MCC do it for classification; skill scores do it for forecasts.

For classification, logistic regression is the analogue. Its coefficients are log-odds, so `exp(coef)` is an odds ratio per unit of feature, and the model is "a simple, well-analyzed baseline model" [21]. That interpretability is a debugging tool, not just a reporting nicety: a coefficient with the wrong sign (higher price → faster sale) usually means a leak, a sign error, or a mis-scaled column - a bug a boosted tree would happily absorb and hide.

Two cautions:

- **Give the linear model a fair shot.** If the relationship is curved, a raw linear fit is a straw man, not a baseline. Add the transforms you already believe in (logs, splines, known interactions) before declaring "nonlinear models win".
- **Look at the data, not only the score.** Anscombe's quartet is four datasets with nearly identical means, variances, correlations and regression lines, and completely different shapes [22]. A benchmark that is only a number can be identical for four different stories.

<figure class="dg">
<svg viewBox="0 0 470 300" role="img" aria-label="R squared as a baseline-relative score. A bar of total variation SST is split into residual error SSE and explained part SSR. The mean predictor leaves all of SST unexplained so R squared is 0. A perfect model has SSE 0 so R squared is 1. A bad out-of-sample model can have SSE larger than SST so R squared is negative.">
<text class="h" x="20" y="24">R² = 1 − SSE / SST</text>
<text class="s m" x="20" y="48">SST = error of the mean predictor</text>
<text class="s" x="20" y="88">mean model</text>
<rect class="bxw" x="150" y="72" width="300" height="26"/>
<text class="s" x="300" y="90" text-anchor="middle">SSE = SST → R² = 0</text>
<text class="s" x="20" y="136">perfect</text>
<rect class="bxo" x="150" y="120" width="300" height="26"/>
<text class="s" x="300" y="138" text-anchor="middle">SSE = 0 → R² = 1</text>
<text class="s" x="20" y="184">worse than mean</text>
<rect class="bxw" x="150" y="168" width="180" height="26"/>
<rect class="bx" x="330" y="168" width="120" height="26"/>
<text class="s wa" x="240" y="186" text-anchor="middle">SSE &gt; SST</text>
<text class="s" x="390" y="186" text-anchor="middle">SST</text>
<text class="s wa" x="150" y="222">R² = 1 − 420/300 = −0.40</text>
<text class="s m" x="20" y="252">The mean predictor is the zero point, by definition.</text>
<text class="s m" x="20" y="274">That is why negative R² is possible out of sample.</text>
</svg>
<figcaption>R² is not "percent accuracy": it is the fraction of the mean model's error that you removed, so 0 is the mean model and negative is worse than it.</figcaption>
</figure>

## Earning your way to complexity

Now the central discipline. Going from linear to a forest to a boosted ensemble to a neural net is not free: each step costs compute, latency, memory, engineering, monitoring and explanation. **Complexity must be earned**, and "earned" means passing all of these gates:

1. **Statistically real.** The gain must exceed fold-to-fold noise. Report mean ± SD over folds/seeds, and use paired tests on identical splits: McNemar's test for two classifiers on one split (it looks only at the discordant pairs) [23]; the 5×2 CV paired t-test for small samples; Wilcoxon signed-ranks for many datasets; Friedman + Nemenyi when comparing many classifiers across many datasets [24]. A gain smaller than one SD of the folds is not a gain.
2. **Practically significant.** The gain must move the decision. A 0.005 AUC improvement that leaves the operating threshold unchanged is a rounding error; the same improvement on a rare-event detector can be huge. Compare on the metric the business uses, not only on the metric that flatters.
3. **Robust.** Re-run with different seeds, a later time window, a missing feature, a different slice. If the gain exists on one split only, it is an artifact. Bouthillier et al. model the benchmarking process and show "variance due to data sampling, parameter initialization and hyperparameter choice impact markedly the results" [25].
4. **Honestly measured.** If you tuned on the same folds you report, the number is optimistic. Nested CV fixes it: tune inside each outer training fold, score once on the outer test fold. scikit-learn's own example: "choosing the parameters that maximize non-nested CV biases the model to the dataset, yielding an overly-optimistic score" [26]. The gap can be several points on small data.
5. **Affordable.** Latency, memory, serving cost, retraining cost, on-call burden, and the cost of explaining it to a regulator. The model is a small part of an ML system; data dependencies, configuration and glue code dominate the maintenance bill [27].
6. **Parsimonious.** Among models that are statistically indistinguishable, take the simplest. This is Occam's razor as a decision rule, and it has a formal version: the **one-standard-error rule** picks the simplest model whose CV error is within one standard error of the best [28].

The **bitter lesson** is the counterweight and deserves a fair hearing: over long horizons, general methods that scale with compute have beaten methods that encode human knowledge [29]. That is true at the frontier, but it is not an argument against baselines. A scaling result is itself a comparison to a smaller or simpler model; the baseline is the control that tells you the compute bought something. The lesson says "stop hand-coding knowledge into features", not "skip the control experiment".

**Learning curves** tell you where the next unit of effort should go:

- Train and validation both low and close → underfit: add capacity or better features.
- Train high, validation much lower → overfit: more data, regularization, or a simpler model.
- Validation still rising with n → more data will help.
- Validation plateaued → more data will not; change the representation or the model class [30].

That is the whole loop: floor → simple → complex → validate honestly → check cost → decide → document. One variable at a time, each rung compared with the previous one on the same protocol.

<figure class="dg">
<svg viewBox="0 0 480 470" role="img" aria-label="A yes/no flow for promoting a model. It must beat the floor, then the linear benchmark, have a gain larger than fold noise, move the business metric, survive seeds and slices, and fit latency and team. Each no sends you back: fix data, keep linear, keep simpler, re-check the metric, investigate, or reconsider.">
<defs><marker id="t142fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Does the complexity pay?</text>
<rect class="bxa" x="50" y="42" width="230" height="38" rx="6"/>
<text class="s" x="165" y="66" text-anchor="middle">1. beats the floor?</text>
<rect class="bxa" x="50" y="102" width="230" height="38" rx="6"/>
<text class="s" x="165" y="126" text-anchor="middle">2. beats the linear benchmark?</text>
<rect class="bxa" x="50" y="162" width="230" height="38" rx="6"/>
<text class="s" x="165" y="186" text-anchor="middle">3. gain &gt; fold noise?</text>
<rect class="bxa" x="50" y="222" width="230" height="38" rx="6"/>
<text class="s" x="165" y="246" text-anchor="middle">4. moves the business metric?</text>
<rect class="bxa" x="50" y="282" width="230" height="38" rx="6"/>
<text class="s" x="165" y="306" text-anchor="middle">5. survives seeds and slices?</text>
<rect class="bxa" x="50" y="342" width="230" height="38" rx="6"/>
<text class="s" x="165" y="366" text-anchor="middle">6. fits latency and team?</text>
<rect class="bxo" x="50" y="408" width="230" height="38" rx="6"/>
<text class="s" x="165" y="432" text-anchor="middle">ship and document</text>
<path class="ln" d="M165,80 V100" marker-end="url(#t142fa)"/>
<path class="ln" d="M165,140 V160" marker-end="url(#t142fa)"/>
<path class="ln" d="M165,200 V220" marker-end="url(#t142fa)"/>
<path class="ln" d="M165,260 V280" marker-end="url(#t142fa)"/>
<path class="ln" d="M165,320 V340" marker-end="url(#t142fa)"/>
<path class="ln" d="M165,380 V406" marker-end="url(#t142fa)"/>
<text class="s ok" x="172" y="96">yes</text>
<text class="s ok" x="172" y="156">yes</text>
<text class="s ok" x="172" y="216">yes</text>
<text class="s ok" x="172" y="276">yes</text>
<text class="s ok" x="172" y="336">yes</text>
<text class="s ok" x="172" y="400">yes</text>
<path class="lw" d="M280,61 H330" marker-end="url(#t142fa)"/>
<path class="lw" d="M280,121 H330" marker-end="url(#t142fa)"/>
<path class="lw" d="M280,181 H330" marker-end="url(#t142fa)"/>
<path class="lw" d="M280,241 H330" marker-end="url(#t142fa)"/>
<path class="lw" d="M280,301 H330" marker-end="url(#t142fa)"/>
<path class="lw" d="M280,361 H330" marker-end="url(#t142fa)"/>
<text class="s wa" x="305" y="55" text-anchor="middle">no</text>
<text class="s wa" x="305" y="115" text-anchor="middle">no</text>
<text class="s wa" x="305" y="175" text-anchor="middle">no</text>
<text class="s wa" x="305" y="235" text-anchor="middle">no</text>
<text class="s wa" x="305" y="295" text-anchor="middle">no</text>
<text class="s wa" x="305" y="355" text-anchor="middle">no</text>
<rect class="bxw" x="330" y="42" width="130" height="38" rx="6"/>
<text class="s" x="395" y="66" text-anchor="middle">fix data / features</text>
<rect class="bxw" x="330" y="102" width="130" height="38" rx="6"/>
<text class="s" x="395" y="126" text-anchor="middle">keep linear</text>
<rect class="bxw" x="330" y="162" width="130" height="38" rx="6"/>
<text class="s" x="395" y="186" text-anchor="middle">keep simpler</text>
<rect class="bxw" x="330" y="222" width="130" height="38" rx="6"/>
<text class="s" x="395" y="246" text-anchor="middle">re-check metric</text>
<rect class="bxw" x="330" y="282" width="130" height="38" rx="6"/>
<text class="s" x="395" y="306" text-anchor="middle">investigate</text>
<rect class="bxw" x="330" y="342" width="130" height="38" rx="6"/>
<text class="s" x="395" y="366" text-anchor="middle">reconsider</text>
</svg>
<figcaption>Every rung has to clear the same gates; a "no" anywhere sends you back to the previous, cheaper model instead of forward.</figcaption>
</figure>

## Complexity and generalization

What *is* model complexity, and why does more of it sometimes help?

**Classical view: bias-variance.** Expected squared error decomposes into noise + bias² + variance. A more flexible model has lower bias and higher variance; the sum is U-shaped in capacity. Underfitting is the left side (high bias), overfitting the right side (high variance).

**Capacity measures.** VC dimension is "a measure of the size (capacity, complexity, expressive power, richness, or flexibility) of a class of sets" [31]; structural risk minimization minimizes training error plus a capacity penalty; Rademacher complexity and norm-based bounds are the modern refinements.

**The modern twist: double descent.** Belkin et al. showed the textbook U-curve is only the first half: as capacity grows past the interpolation point, test error falls again, so the full curve is a U followed by a second descent [32]. Nakkiran et al. gave the deep-learning version, introduced **effective model complexity**, and showed regimes where "increasing (even quadrupling) the number of train samples actually hurts test performance" [33]. The x-axis is effective complexity, not parameter count.

**Why capacity alone does not explain generalization.** Zhang et al. trained standard networks on completely random labels and they fit them perfectly - so memorization is not the limiting factor - yet the same networks generalize on real labels [34]. Something about the data, the optimization path and the inductive bias does the work; the parameter count does not. "Benign overfitting" names the phenomenon where a model interpolates noise and still predicts well [35].

**Regularization is how you buy capacity without paying all the variance:** weight decay (ridge), L1 (lasso), early stopping, dropout, data augmentation, smaller architectures, ensembling, Bayesian priors. AIC and BIC are the same trade-off in model-selection clothing: fit (likelihood) minus a penalty for parameters, with BIC's ln(n)·k harsher than AIC's 2k once n > 7 [36][37]. MDL reaches the same place from coding theory: the best model compresses the data shortest [38].

**Occam's razor is a heuristic, not a theorem.** It says prefer the simpler explanation, but "simpler" has to be defined, and modern practice shows that huge models can generalize beautifully. The defensible version is: among models with equal out-of-sample evidence, prefer the simpler one. That is exactly the one-standard-error rule.

What this means for baselines: the baseline is the **zero point of the capacity axis**. Without it, "this model is complex" has no measurable meaning. With it, complexity is just "distance from the simplest model that works", and generalization is "did the extra capacity buy a real gain on held-out data".

<figure class="dg">
<svg viewBox="0 0 470 300" role="img" aria-label="Stacked error bars at three capacity levels: simple, medium and complex. Noise is constant. Bias squared shrinks from left to right, variance grows, and the total is smallest in the middle, which is why the error curve is U-shaped.">
<text class="h" x="20" y="24">Where the error goes as capacity grows</text>
<path class="ln" d="M50,240 H440"/>
<path class="ln" d="M50,240 V60"/>
<text class="s m" x="44" y="150" text-anchor="middle" transform="rotate(-90 44 150)">error</text>
<rect class="fm" x="80" y="210" width="72" height="30"/>
<rect class="fa" x="80" y="120" width="72" height="90"/>
<rect class="fw" x="80" y="110" width="72" height="10"/>
<text class="s m" x="116" y="262" text-anchor="middle">simple</text>
<rect class="fm" x="220" y="210" width="72" height="30"/>
<rect class="fa" x="220" y="165" width="72" height="45"/>
<rect class="fw" x="220" y="130" width="72" height="35"/>
<text class="s m" x="256" y="262" text-anchor="middle">medium</text>
<rect class="fm" x="360" y="210" width="72" height="30"/>
<rect class="fa" x="360" y="195" width="72" height="15"/>
<rect class="fw" x="360" y="100" width="72" height="95"/>
<text class="s m" x="396" y="262" text-anchor="middle">complex</text>
<text class="s" x="116" y="102" text-anchor="middle">total</text>
<text class="s ok" x="256" y="122" text-anchor="middle">total: min</text>
<text class="s" x="396" y="92" text-anchor="middle">total</text>
<rect class="fm" x="110" y="282" width="12" height="12"/>
<text class="s" x="128" y="292">noise</text>
<rect class="fa" x="200" y="282" width="12" height="12"/>
<text class="s" x="218" y="292">bias²</text>
<rect class="fw" x="290" y="282" width="12" height="12"/>
<text class="s" x="308" y="292">variance</text>
<text class="s m" x="396" y="292">sum = U</text>
</svg>
<figcaption>More capacity trades bias for variance; the total error is the sum, and the U-curve is just where that sum is smallest.</figcaption>
</figure>

## The decision procedure

A compact checklist for any new problem:

1. Define the metric, and compute its floor from the label distribution.
2. Fit the no-ML rule (or existing process) and the constant predictor.
3. Fit the cheapest real model (linear, or the domain default).
4. Add complexity one rung at a time, and keep a rung only if it clears the gates above.
5. Report every number as a delta over the previous rung, with uncertainty.
6. Keep the simplest model within one standard error of the best.
7. Write down what you tried, what it scored, why you chose the winner, and what you gave up. Future-you is the main reader.

Reporting practice matters here too: Dodge et al. argue that a single test-set number is not enough, and propose reporting expected validation performance as a function of the search budget [39]; a later critique points out that their estimator has its own biases and caveats [40]. The safe habit is to report the budget, the number of trials, the seeds, and the variance, not just the winning score.

## The single fact

**A score is only a delta over a baseline: the constant predictor gives every metric its floor, the linear model is the first real benchmark, and extra complexity has to beat it by more than noise and cost before it earns its place.**

## What is still missing

- Real benchmark numbers for the house problem (the dataset is not in this repo).
- Measured latency and memory cost per rung on our machines.
- The tuning and tracking half of the workflow: hyperparameter search lineage (143) and experiment tracking (144).

## Next targets

- Item 143: "Hyperparameter search lineage"
- Item 144: "Experiment tracking & reproducibility"

## Sources

1. Wolpert, *The Lack of A Priori Distinctions Between Learning Algorithms*, Neural Computation 8(7), 1996. https://doi.org/10.1162/neco.1996.8.7.1341
2. Wolpert & Macready, *No Free Lunch Theorems for Optimization*, IEEE Transactions on Evolutionary Computation 1(1), 1997. https://doi.org/10.1109/4235.585893
3. Wikipedia, *No free lunch in search and optimization*. https://en.wikipedia.org/wiki/No_free_lunch_in_search_and_optimization
4. Wikipedia, *Inductive bias*. https://en.wikipedia.org/wiki/Inductive_bias
5. Google, *Rules of Machine Learning: Best Practices for ML Engineering* (Zinkevich). https://developers.google.com/machine-learning/guides/rules-of-ml
6. scikit-learn, *DummyClassifier* and *Dummy estimators* user guide. https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
7. Joulin et al., *Bag of Tricks for Efficient Text Classification* (fastText), 2016. https://arxiv.org/abs/1607.01759
8. Melis, Dyer & Blunsom, *On the State of the Art of Evaluation in Neural Language Models*, 2017. https://arxiv.org/abs/1707.05589
9. Dacrema, Cremonesi & Jannach, *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches*, 2019. https://arxiv.org/abs/1907.06902
10. Grinsztajn, Oyallon & Varoquaux, *Why do tree-based models still outperform deep learning on tabular data?*, 2022. https://arxiv.org/abs/2207.08815
11. McElfresh et al., *When Do Neural Nets Outperform Boosted Trees on Tabular Data?*, 2023. https://arxiv.org/abs/2305.02997
12. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, ch. 5.2. https://otexts.com/fpp3/simple-methods.html
13. Wikipedia, *Brier score* (skill score). https://en.wikipedia.org/wiki/Brier_score
14. Wikipedia, *Forecast skill*. https://en.wikipedia.org/wiki/Forecast_skill
15. Saito & Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*, PLOS ONE, 2015. https://doi.org/10.1371/journal.pone.0118432
16. Chicco & Jurman, *The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation*, BMC Genomics, 2020. https://doi.org/10.1186/s12864-019-6413-7
17. Kuhn, *caret: Measuring performance*. https://topepo.github.io/caret/measuring-performance.html
18. scikit-learn, *Clustering performance evaluation*. https://scikit-learn.org/stable/modules/clustering.html
19. scikit-learn, *Metrics and scoring* (strictly consistent scoring functions). https://scikit-learn.org/stable/modules/model_evaluation.html
20. Wikipedia, *Coefficient of determination*. https://en.wikipedia.org/wiki/Coefficient_of_determination
21. Wikipedia, *Logistic regression*. https://en.wikipedia.org/wiki/Logistic_regression
22. Wikipedia, *Anscombe's quartet*. https://en.wikipedia.org/wiki/Anscombe%27s_quartet
23. Wikipedia, *McNemar's test*. https://en.wikipedia.org/wiki/McNemar%27s_test
24. Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7, 2006. https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf
25. Bouthillier et al., *Accounting for Variance in Machine Learning Benchmarks*, 2021. https://arxiv.org/abs/2103.03098
26. scikit-learn, *Nested versus non-nested cross-validation*. https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
27. Sculley et al., *Hidden Technical Debt in Machine Learning Systems*, NeurIPS 2015. https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
28. Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, §7.10 (one-standard-error rule). https://hastie.su.domains/ElemStatLearn/
29. Sutton, *The Bitter Lesson*, 2019. http://www.incompleteideas.net/IncIdeas/BitterLesson.html
30. scikit-learn, *Validation curves: plotting scores to evaluate models*. https://scikit-learn.org/stable/modules/learning_curve.html
31. Wikipedia, *Vapnik–Chervonenkis dimension*. https://en.wikipedia.org/wiki/Vapnik%E2%80%93Chervonenkis_dimension
32. Belkin et al., *Reconciling modern machine learning practice and the bias-variance trade-off*, 2018. https://arxiv.org/abs/1812.11118
33. Nakkiran et al., *Deep Double Descent: Where Bigger Models and More Data Hurt*, 2019. https://arxiv.org/abs/1912.02292
34. Zhang et al., *Understanding deep learning requires rethinking generalization*, 2016. https://arxiv.org/abs/1611.03530
35. Bartlett et al., *Benign Overfitting in Linear Regression*, 2019. https://arxiv.org/abs/1906.11300
36. Wikipedia, *Akaike information criterion*. https://en.wikipedia.org/wiki/Akaike_information_criterion
37. Wikipedia, *Bayesian information criterion*. https://en.wikipedia.org/wiki/Bayesian_information_criterion
38. Wikipedia, *Minimum description length*. https://en.wikipedia.org/wiki/Minimum_description_length
39. Dodge et al., *Show Your Work: Improved Reporting of Experimental Results*, 2019. https://arxiv.org/abs/1909.03004
40. *Showing Your Work Doesn't Always Work*, 2020. https://arxiv.org/abs/2004.13705
41. Musgrave, Belongie & Lim, *A Metric Learning Reality Check*, 2020. https://arxiv.org/abs/2003.08505
42. Lucic et al., *Are GANs Created Equal? A Large-Scale Study*, 2017. https://arxiv.org/abs/1711.10337
43. Domingos, *A Few Useful Things to Know About Machine Learning*, CACM 55(10), 2012. https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf
44. scikit-learn, *Common pitfalls and recommended practices*. https://scikit-learn.org/stable/common_pitfalls.html
45. *Automatic Construction of Strong Simple Baselines*, 2026. https://arxiv.org/abs/2610.40700
46. He et al., *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*, 2015. https://arxiv.org/abs/1502.01852
47. Holte, *Very simple classification rules perform well on most commonly used datasets*, Machine Learning 11, 1993 (cited in Weka's OneR). https://weka.sourceforge.io/doc.dev/weka/classifiers/rules/OneR.html
48. Wikipedia, *Cross-validation (statistics)*. https://en.wikipedia.org/wiki/Cross-validation_(statistics)
49. Wikipedia, *Hyperparameter optimization*. https://en.wikipedia.org/wiki/Hyperparameter_optimization
50. Wikipedia, *Occam's razor*. https://en.wikipedia.org/wiki/Occam%27s_razor
