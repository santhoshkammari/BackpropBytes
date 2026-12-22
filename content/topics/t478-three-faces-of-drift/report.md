# 478 — The Three Faces of Drift

**Part:** 12 MLOps · Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** Read the section long read, then six primary papers (surveys and detection methods) and two tool docs. Every number below was checked in the source text.

## What we are looking at

A deployed model is a frozen function `f` in a world that keeps moving. `f` does not change when the world does; the loss does. Drift is the general name for that mismatch: a change over time in the joint distribution `P(X, Y)` of inputs and outcomes. Gama et al. define concept drift between `t0` and `t1` as `∃X : p_t0(X, y) ≠ p_t1(X, y)`; Bayram et al. write the same definition as `P_t(X, y) ≠ P_t+w(X, y)`.

Two different lists hide inside the word:

- **What you can observe:** data drift (`P(X)` moved), prediction drift (`P(Ŷ)` moved), performance drift (the loss moved).
- **What actually changed:** covariate shift (`P(X)` moved, `P(Y|X)` did not), prior probability shift (`P(Y)` moved), concept drift (`P(Y|X)` moved).

The first list is observable. The second is causal. They are not the same list, and most of the discipline is about not confusing them: retraining for a prior shift wastes a week, while recalibrating through a concept drift is adjusting the thermostat while the house burns.

## The joint, two ways

Every drift name is a promise about which factor moved and which stayed put:

- `P(X, Y) = P(X) · P(Y|X)`: covariate shift freezes `P(Y|X)`; concept drift lets it move.
- `P(X, Y) = P(Y) · P(X|Y)`: label (prior) shift freezes `P(X|Y)`; only `P(Y)` moves.

<figure class="dg">
<svg viewBox="0 0 480 206" role="img" aria-label="The same joint distribution factored two ways. Left: P(X,Y) equals P(X) times P(Y|X), naming data drift and concept drift. Right: P(X,Y) equals P(Y) times P(X|Y), naming prior shift and the conditional that label shift keeps fixed.">
<defs><marker id="t478r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Same joint, two factorizations</text>
<rect class="bxa" x="16" y="40" width="220" height="34" rx="6"/>
<text x="126" y="62" text-anchor="middle">P(X, Y)</text>
<rect class="bxa" x="244" y="40" width="220" height="34" rx="6"/>
<text x="354" y="62" text-anchor="middle">P(X, Y)</text>
<path class="ln" d="M126,74 V78 H69 V96" marker-end="url(#t478r1a)"/>
<path class="ln" d="M126,74 V78 H183 V96" marker-end="url(#t478r1a)"/>
<path class="ln" d="M354,74 V78 H297 V96" marker-end="url(#t478r1a)"/>
<path class="ln" d="M354,74 V78 H411 V96" marker-end="url(#t478r1a)"/>
<rect class="bx" x="16" y="98" width="106" height="62" rx="6"/>
<text x="69" y="120" text-anchor="middle">P(X)</text>
<text class="s ac" x="69" y="138" text-anchor="middle">data drift</text>
<text class="s m" x="69" y="152" text-anchor="middle">covariate shift</text>
<rect class="bx" x="130" y="98" width="106" height="62" rx="6"/>
<text x="183" y="120" text-anchor="middle">P(Y|X)</text>
<text class="s wa" x="183" y="138" text-anchor="middle">concept drift</text>
<text class="s m" x="183" y="152" text-anchor="middle">real drift</text>
<rect class="bx" x="244" y="98" width="106" height="62" rx="6"/>
<text x="297" y="120" text-anchor="middle">P(Y)</text>
<text class="s ac" x="297" y="138" text-anchor="middle">prior shift</text>
<text class="s m" x="297" y="152" text-anchor="middle">label shift</text>
<rect class="bx" x="358" y="98" width="106" height="62" rx="6"/>
<text x="411" y="120" text-anchor="middle">P(X|Y)</text>
<text class="s ok" x="411" y="138" text-anchor="middle">held fixed</text>
<text class="s m" x="411" y="152" text-anchor="middle">under label shift</text>
<text class="s m" x="16" y="192">A name is a promise about which factor is stable.</text>
</svg>
<figcaption>Both sides describe the same change; they differ in which conditional they assume did not move.</figcaption>
</figure>

Same joint, different assumption. "Label shift" and "covariate shift" are not two kinds of data; they are two promises about which conditional is stable. A detector has to be told, or has to test, which promise it is allowed to make.

## Deep reads

### Source 1: Gama, Žliobaitė, Bifet, Pechenizkiy, Bouchachia, A Survey on Concept Drift Adaptation (ACM Computing Surveys, 2014)

- Formal definition: drift between `t0` and `t1` if `∃X : p_t0(X, y) ≠ p_t1(X, y)` — a change in the joint distribution, not only in the marginal.
- The joint can move in three components: class priors `p(y)`, class-conditional `p(X|y)`, posterior `p(y|X)`.
- **Real concept drift** = change in `p(y|X)`, with or without change in `p(X)`.
- **Virtual drift** = change in `p(X)` that does not affect `p(y|X)`. The survey settles on this after listing earlier conflicting uses: incomplete data representation, decision-boundary change, sampling shift, feature change.
- **Population drift** = change in the population from which future samples are drawn, compared with the design sample.
- The running example separates them nicely: a news portal changes writing style (population drift); a crisis changes how many house vs holiday articles appear (prior shift); the user buys a house and now wants holiday homes (real concept drift).
- Only real concept drift changes the decision boundary. Virtual drift and prior changes can still hurt when combined with it.
- Patterns over time: **sudden/abrupt**, **incremental**, **gradual**, **recurring**, plus outliers (which are not drift). Severity, predictability and frequency are further dimensions.
- Supervised detection families: sequential analysis (CUSUM, Page-Hinkley; `O(1)` memory and time), statistical process control (DDM, EWMA; `O(1)`), two-window distribution comparison (ADWIN; `O(log W)`), and ensembles.
- CUSUM: `g_t = max(0, g_{t-1} + (x_t − δ))`, alarm when `g_t > λ`, then reset. `δ` is the tolerated change, `λ` the threshold; both trade detection speed against false alarms.
- DDM: error rate `p_i` with `σ_i = sqrt(p_i(1−p_i)/i)`; warning at `p_i + σ_i ≥ p_min + 2σ_min`, out-of-control at `3σ_min`.

### Source 2: Bayram, Ahmed, Kassler, From Concept Drift to Model Degradation: An Overview on Performance-Aware Drift Detectors (arXiv 2203.11070, 2022)

- Main complaint: the same term is used for different drift types and different terms for the same type. The paper builds a consolidated taxonomy, then reviews detectors that use the model's own performance degradation as the signal.
- Concept drift in streams is the streaming correspondent of dataset shift in batch learning.
- Decomposition: `P_t(X, y) = P_t(y|X) · P_t(X) = P_t(X|y) · P_t(y)`.
- Source of change:
  - `P(y|X)` changed → concept drift (with sub-cases such as intersected and full concept drift).
  - `P(X)` changed → covariate shift; if `P(y|X)` is unchanged this is virtual drift.
  - `P(y)` changed → prior-probability shift; sub-cases include concept evolution (new classes) and concept deletion.
- Transition patterns: sudden, gradual, recurring, incremental.
- Performance-based detectors fall into three families: statistical process control (DDM, EDDM, ECDD/EWMA, CUSUM variants, AUC-based metrics), windowing (ADWIN and friends), and ensemble learning (SEA, AWE, AUE, DWM, Learn++.NSE, ...).

### Source 3: Lu, Liu, Dong, Gu, Gama, Zhang, Learning under Concept Drift: A Review (IEEE TKDE, 2019)

- Three sources for `P_t(X, y) = P_t(X) · P_t(y|X)`:
  - **Source I:** `P(X)` changes, `P(Y|X)` fixed — feature-space drift, also called virtual drift.
  - **Source II:** `P(Y|X)` changes, `P(X)` fixed — decision-boundary drift, actual drift.
  - **Source III:** both.
- Detection framework in four stages: (1) data retrieval, (2) data modeling, (3) test-statistic calculation, (4) hypothesis test (p-value or error rate).
- That is the same four-stage shape as Hinder's unsupervised survey below; independent groups converge on it.

### Source 4: Hinder, Vaquet, Hammer, One or Two Things We Know about Concept Drift: A Survey on Monitoring Evolving Environments (arXiv 2310.15826, 2023)

- Focus: unsupervised drift detection for monitoring, where labels are absent.
- Definitions: a time window `W` has a distribution `D_W`; drift is `D_W ≠ D_W'` for two windows.
- Detection pipeline, four stages:
  1. **Acquire** windows: fixed, growing or sliding; or implicit via a model.
  2. **Descriptor**: histogram/grid bins, tree-based bins, k-nearest-neighbor graph, kernel matrix, model embedding.
  3. **Dissimilarity**: total variation, Hellinger, MMD, Jensen-Shannon, KL, Wasserstein, model loss, moment differences.
  4. **Normalize**: turn the score into a p-value or a calibrated scale — kernel two-sample test, KS, HSIC, bootstrap, or ROC-AUC/accuracy.
- Beyond detection: **localization** (which features or subspace moved) and **explanation**.

### Source 5: Rabanser, Günnemann, Lipton, Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift (NeurIPS 2019)

- Problem: ML systems fail silently, and practice rarely inspects incoming data for signs of distribution shift.
- Pipeline: dimensionality reduction, then a two-sample test.
- Reduction choices: PCA, sparse random projection, untrained autoencoder (UAE), trained autoencoder (TAE), black-box model softmax outputs (BBSDs) or hard predictions (BBSDh), domain classifier.
- Tests: MMD (multivariate kernel) and per-dimension KS with a Bonferroni correction.
- Findings:
  - BBSDs (soft outputs of an already-trained classifier) was the best reduction overall for univariate testing; UAE was best for multivariate testing.
  - Multiple univariate tests with Bonferroni were comparable to multivariate kernel tests despite the correction.
  - The domain-discriminating classifier is poor with at most 100 samples but catches up later; it is most useful for characterizing a shift's type and whether it is harmful.
  - Large shifts can be detected with better than chance accuracy at about 20 samples; medium and small shifts need orders of magnitude more.
  - MNIST itself shows a statistically significant but not worrisome shift: "significant" is not "harmful".

### Source 6: Lipton, Wang, Smola, Detecting and Correcting for Label Shift with Black Box Predictors (ICML 2018)

- Label shift: `q(y, x) = q(y) · p(x|y)` — the label marginal moves, the class-conditional does not. Medical intuition: a disease causes symptoms, so during an outbreak `P(y)` moves while `P(x|y)` stays.
- Contrast with covariate shift: `q(y, x) = q(x) · p(y|x)`.
- **BBSE** (Black Box Shift Estimation): estimate `w_l = q(y_l) / p(y_l)` by solving `A·w = b`, where `A` is the predictor's confusion matrix on training data and `b` is the average predictor output on the new data. Consistent when `A` is invertible; it works even for biased or uncalibrated predictors.
- Detection falls out of the same identity: `p(f(x)) = C_ŷ|y · p(y)`, where `C_ŷ|y` is the confusion matrix. A mismatch between the prediction distribution on training and new data is evidence of label shift. Test the predictions, not every feature.
- Correction: reweight posteriors by `w`, or resample.

### Source 7: NannyML docs, Estimation of performance of the monitored model

**URL:** https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html

- **CBPE** (classification): if the model returns calibrated probabilities, the expected error of a prediction is `|ŷ_j − p̂_j|`, so expected accuracy is the mean of `1 − |ŷ_j − p̂_j|`. The same trick estimates confusion-matrix cells and therefore any metric built from them (precision, recall, ROC AUC, ...).
- Assumptions: calibrated probabilities; no covariate shift into unseen regions; **no concept drift**; a large enough sample. It handles covariate shift well precisely because `P(Y|X)` is unchanged.
- **DLE** (regression): train a "nanny model" `h(X, f(X))` on reference data to predict the loss of the monitored model, then average `h` over new data to estimate MAE/RMSE. Same assumptions: no concept drift, no unseen regions, and error that varies with the features.

### Source 8: Evidently docs, Data drift

**URL:** https://docs.evidentlyai.com/metrics/explainer_drift.md

- Compares reference vs current data per column and picks a test by column type and size:
  - At most 1000 reference rows: KS for numeric (`n_unique > 5`), chi-square for categorical, Z-test for binary; drift if `p < 0.05`.
  - More than 1000 rows: Wasserstein distance for numeric, Jensen-Shannon for categorical; drift if the score is at least 0.1.
- Text: domain classifier; drift if ROC AUC > 0.55 on large data, or above the 95th percentile of a random classifier on small data.
- Dataset-level drift = a chosen share of drifted columns.

### Source 9: the section long read, `content/book/ch15/06-monitoring-observability.md`

- PSI worked example, 3 age bins, training 30/50/20 vs production 10/40/50: per-bin `0.220 + 0.022 + 0.275 = 0.517`.
- `PSI = KL(prod‖train) + KL(train‖prod)`; it is symmetric because it sums both directions of KL.
- Rule-of-thumb thresholds: `< 0.1` similar, `0.1–0.25` investigate, `> 0.25` retrain (from credit risk).
- KS = maximum CDF gap; returns a statistic and a p-value; huge samples flag tiny shifts as significant.
- KL is asymmetric and undefined when a bin is empty on one side; Jensen-Shannon fixes both.
- CBPE breaks under concept drift, because the model stays confident while being wrong.
- Static thresholds catch catastrophic drops; CUSUM and Page-Hinkley catch slow bleed.
- Shadow mode (champion/challenger), then A/B; define guardrail metrics before the experiment.
- Retraining triggers: time, performance, drift, volume; combine them and log the reason.

## The map: three faces, three causes

### Prediction drift can only see data drift

For a frozen model, `Ŷ = f(X)` is a deterministic function of `X`. Therefore `P_t(Ŷ)` is `P_t(X)` pushed through `f`:

`P_t(Ŷ) = P_t(X) ∘ f^{-1}`

Consequences:

- **Prediction drift implies data drift.** If `P(X)` is unchanged, `P(Ŷ)` is unchanged. The contrapositive is the useful one: no input change, no output change.
- **Concept drift never moves `P(Ŷ)`.** `f` never looks at `Y`, so `P(Y|X)` is not in the formula. A model can be 50% wrong with exactly the output mix it had at 90% correct.
- **Prior shift usually moves `P(X)` too.** If `P(X|Y)` is stable, `P(X) = Σ_y P(y)·P(X|y)`, so a class-mix change shows up as input drift and possibly output drift.
- **Performance drift can come from all three causes, plus bugs.** `L_t = E_{P_t}[ℓ(f(X), Y)]`:
  - `P(Y|X)` change is always a threat.
  - `P(X)` change hurts only if the new region is where `f` errs (extrapolation, sparse support); it is benign if `f` is right there.
  - `P(Y)` change can leave ranking metrics like AUC unchanged when `P(X|Y)` is fixed (TPR and FPR per class do not move), while accuracy, precision, calibration and every threshold-based decision do move.
  - Pipeline and schema bugs are not drift at all, yet they are the most common cause of "the model broke".

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="Three panels over time, with a concept-drift event at the dashed line: the input distribution stays flat, the prediction distribution stays flat, but accuracy falls from about 0.78 to 0.60.">
<text class="h" x="16" y="22">Concept drift: invisible to inputs and outputs</text>
<text class="s m" x="86" y="46" text-anchor="middle">inputs P(X)</text>
<text class="s m" x="240" y="46" text-anchor="middle">outputs P(Ŷ)</text>
<text class="s m" x="394" y="46" text-anchor="middle">accuracy</text>
<path class="ln" d="M20,150 V60 M20,150 H152"/>
<path class="ln" d="M174,150 V60 M174,150 H306"/>
<path class="ln" d="M328,150 V60 M328,150 H460"/>
<path class="ln dash" d="M99,60 V150"/>
<path class="ln dash" d="M253,60 V150"/>
<path class="ln dash" d="M407,60 V150"/>
<path class="la" d="M20,104 L34,101 L48,107 L62,103 L76,106 L90,102 L104,105 L118,101 L132,106 L146,103"/>
<path class="la" d="M174,106 L188,102 L202,107 L216,104 L230,101 L244,106 L258,103 L272,105 L286,101 L300,104"/>
<path class="lw" d="M328,84 L342,84 L356,85 L370,85 L384,86 L398,87 L412,93 L426,105 L440,118 L454,130"/>
<text class="s ok" x="86" y="168" text-anchor="middle">flat</text>
<text class="s ok" x="240" y="168" text-anchor="middle">flat</text>
<text class="s wa" x="394" y="168" text-anchor="middle">falls: 0.78 → 0.60</text>
<text class="s m" x="253" y="58" text-anchor="middle">rules change</text>
<text class="s m" x="16" y="196">The model still answers. The answers still look the same.</text>
<text class="s" x="16" y="216">Only the loss knows, and the loss needs labels.</text>
</svg>
<figcaption>When P(Y|X) changes, neither the input mix nor the output mix has to move; only the loss does.</figcaption>
</figure>

So the faces are ordered by cost, not by importance:

- **Data drift:** cheap, early, but neither necessary nor sufficient for harm.
- **Prediction drift:** cheap, but only a projection of data drift; not necessary for harm.
- **Performance drift:** the only direct measure of harm, and the only one that needs labels or strong assumptions.

That is why a practical stack runs all three: inputs catch change early, outputs catch it cheaply, labels confirm it. And why diagnosis matters: the same PSI number means "ignore" on an unimportant feature and "retrain" on the feature the model leans on.

## Face 1: data drift (the inputs moved)

What is compared: a reference window (training data, or a stable period) against a current window, per feature or as a vector.

Univariate methods:

- **PSI** on bins defined from the reference. Rule of thumb: `< 0.1` similar, `0.1–0.25` investigate, `> 0.25` retrain. It has no p-value and depends on the bin count.
- **KS test** for numeric features: the maximum gap between the two empirical CDFs, plus a p-value. Distribution-free, but oversensitive at large `n`.
- **Chi-square** for categorical features, **Z-test** for binary proportions.
- **KL / Jensen-Shannon** for an information-theoretic score; JS is the symmetric, always-finite version.

Multivariate methods:

- **MMD** (kernel two-sample test) on the joint vector or on an embedding.
- **Energy distance**, **Wasserstein** distance.
- **Classifier two-sample test / domain classifier**: train a classifier to tell reference from current; AUC near 0.5 means no drift, near 1 means obvious drift. Evidently uses this for text and recommends it for characterizing shift.
- **Black-box shift detection**: replace the input vector with an existing model's predictions, then test those. Rabanser found this the best overall choice for univariate testing.

Practical notes:

- Run many per-feature tests and the false-positive rate explodes; Bonferroni keeps it in check, and Rabanser found it still competitive with multivariate tests.
- p-values answer "is there any difference", not "does it matter". Always report an effect size and check whether the drifted feature is one the model uses.
- Schema drift (renamed column, new enum value, sudden nulls) is structural, not statistical; validate the schema before any test runs.
- The same machinery applies to embeddings: reduce text or images to vectors, then test the vectors.

## Face 2: prediction drift (the outputs moved)

What is compared: the distribution of the model's output on reference vs current data — scores, predicted classes, or confidence.

- Numeric scores: KS, Wasserstein, PSI on score bins.
- Predicted classes: chi-square on the class mix, or a Z-test per class.
- Confidence/entropy: mean confidence, entropy, margin between top classes.
- For LLM systems: output length, refusal rate, embedding of responses, score distribution.

What it buys you:

- No labels needed, cheap to compute, and it catches the observable consequence of input drift.
- Under calibrated probabilities and no concept drift, it is a fair proxy for performance (that is exactly the CBPE assumption).
- It is the cheapest clue for telling prior shift from covariate shift: a class-mix change points at `P(Y)`, a broad score-shape change at `P(X)`.

What it cannot do:

- It cannot see concept drift (the formula above).
- It is not necessary for harm: the model can get worse with identical outputs.
- It is not sufficient for harm: the output mix can move while accuracy stays the same.
- It is a symptom, so it should trigger a diagnosis, not a retrain.

## Face 3: performance drift (the loss moved)

What is compared: the metric on a recent window against a reference window (or a control chart over time).

With labels:

- Rolling accuracy, precision, recall, F1, AUC, calibration error, RMSE/MAE.
- Classic detectors: DDM (warning at 2σ, drift at 3σ of the error rate), EDDM, ECDD/EWMA, CUSUM, Page-Hinkley, ADWIN, FHDDM.
- Two-window tests: compare the metric or the error distribution between reference and current windows.
- The labels usually arrive late (minutes for a purchase, months for a loan default, years for health outcomes), so this face is often a retroactive view.

Without labels:

- **CBPE**: expected accuracy from calibrated confidence, `mean(1 − |ŷ − p̂|)`; it handles covariate shift and breaks under concept drift.
- **DLE**: a nanny model predicts the loss from features and predictions; it assumes no concept drift.
- **Importance weighting / BBSE**: estimate and correct label shift, then reweight the metric; it assumes label shift, not arbitrary concept drift.
- **Proxy signals**: business KPIs (clicks, purchases, conversions), disagreement between models, downstream decision rates. They are correlated with performance, not equal to it.

What to do when it fires:

- Check infrastructure first (latency, errors, memory, pods).
- Check the data pipeline next (schema, nulls, feature freshness) — the long read's rule of thumb is that data pipeline problems cause about 40% of production ML incidents.
- Slice by segment; an aggregate can hide one segment on fire.
- Find the inflection point and overlay deployments, pipeline runs and external events.
- Try to reproduce with logged features.
- Then decide: retrain (concept drift), recalibrate (prior shift), collect data (new region), fix the pipeline (bug), or ignore (benign).

## The detector stack

Every detector, supervised or not, is the same four stages (Hinder; Lu converges on the same shape):

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Four stages of a drift detector: acquire reference and current windows, build a descriptor, compute a dissimilarity score, normalize it into a p-value or threshold, then alert or not.">
<defs><marker id="t478r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Anatomy of a drift detector</text>
<rect class="bxa" x="16" y="38" width="448" height="40" rx="6"/>
<text x="30" y="63">1 · acquire windows</text>
<text class="s m" x="452" y="63" text-anchor="end">reference vs current</text>
<path class="ln" d="M240,78 V92" marker-end="url(#t478r2a)"/>
<rect class="bx" x="16" y="94" width="448" height="40" rx="6"/>
<text x="30" y="119">2 · descriptor</text>
<text class="s m" x="452" y="119" text-anchor="end">histogram, embedding, model output</text>
<path class="ln" d="M240,134 V148" marker-end="url(#t478r2a)"/>
<rect class="bx" x="16" y="150" width="448" height="40" rx="6"/>
<text x="30" y="175">3 · dissimilarity</text>
<text class="s m" x="452" y="175" text-anchor="end">PSI, KS, MMD, JS, Wasserstein</text>
<path class="ln" d="M240,190 V204" marker-end="url(#t478r2a)"/>
<rect class="bx" x="16" y="206" width="448" height="40" rx="6"/>
<text x="30" y="231">4 · normalize</text>
<text class="s m" x="452" y="231" text-anchor="end">p-value, bootstrap, fixed threshold</text>
<path class="ln" d="M240,246 V260" marker-end="url(#t478r2a)"/>
<rect class="bxo" x="150" y="262" width="180" height="24" rx="12"/>
<text class="s" x="240" y="279" text-anchor="middle">alert or no alert</text>
</svg>
<figcaption>Pick windows, describe them, score the difference, calibrate the score: every detector is these four stages.</figcaption>
</figure>

Alerting on top of it:

- Static thresholds catch sudden catastrophic drops.
- Sequential tests (CUSUM, Page-Hinkley, EWMA) catch slow bleed by accumulating small deviations.
- Tier the alerts: page (catastrophic), chat (investigate today), dashboard (weekly review). A pager that fires for everything stops being a pager.

## Face-to-method summary

| Face | What moved | No labels | With labels | Usual fix |
|---|---|---|---|---|
| Data drift | `P(X)` | PSI, KS, chi², MMD, domain classifier, BBSD | — | inspect, collect data, retrain if the new region hurts |
| Prediction drift | `P(Ŷ)` | PSI/KS on scores, class mix, confidence | — | diagnose: prior vs covariate vs benign |
| Performance drift | loss `ℓ(Ŷ,Y)` | CBPE, DLE, BBSE reweighting, proxy KPIs | rolling metric, DDM, CUSUM, Page-Hinkley, ADWIN | retrain, recalibrate, collect, or fix the pipeline |

## The single fact

**`P(Ŷ)` is a function of `P(X)` alone, so prediction drift can never see concept drift: the face that tells you the model got worse is the one that needs labels.**

## Source list

1. `gama2014-survey.pdf` — Gama et al., A Survey on Concept Drift Adaptation: formal definition, real/virtual/population drift, patterns, CUSUM/DDM/ADWIN
2. `bayram2022-performance-drift.pdf` — Bayram et al., From Concept Drift to Model Degradation: consolidated taxonomy, performance-based detector families
3. `lu2018-review.pdf` — Lu et al., Learning under Concept Drift: A Review: three sources, four-stage detection framework
4. `hinder2023-unsupervised.pdf` — Hinder et al., One or Two Things We Know about Concept Drift: unsupervised monitoring pipeline, localization, explanation
5. `rabanser2019-failing-loudly.pdf` — Rabanser et al., Failing Loudly: two-sample testing after dimensionality reduction, BBSD, Bonferroni, domain classifiers
6. `lipton2018-label-shift.pdf` — Lipton et al., Detecting and Correcting for Label Shift: BBSE, label-shift detection and correction
7. NannyML docs, performance estimation: https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html
8. Evidently docs, data drift: https://docs.evidentlyai.com/metrics/explainer_drift.md
9. `content/book/ch15/06-monitoring-observability.md` — the section long read: PSI example and thresholds, alerting, shadow mode, retraining triggers
