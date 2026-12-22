# 484 — Retraining Triggers: When to Pull the Lever

**Part:** 12 MLOps
**Section:** Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** syllabus sweep → primary sources (papers, vendor docs, production rubrics) → notes → diagrams

## What we are looking at

A deployed model is a snapshot of a world that keeps moving. Retraining is how you take a new snapshot, and the interesting question is not *how* to retrain (that is the pipeline) but *when*. Retrain too eagerly and you burn compute, churn the model, and risk shipping a worse one. Retrain too late and the model quietly serves stale predictions for weeks. This topic is the decision policy in between: the signals you can watch, the math that turns a signal into evidence, and the guards that keep a trigger from becoming an outage.

The framing that keeps it honest: **a retraining trigger is a classifier with asymmetric costs.** It says "retrain" or "keep", it will be wrong sometimes, and the two errors cost very different things. A false alarm costs a training run, a review, and a deployment risk. A miss costs bad predictions on live traffic for as long as it takes labels to arrive. Tune it like a classifier: understand both error rates, and never judge it by a single threshold.

## What actually goes stale

"The model is old" is not a diagnosis. Four different things move, and each one calls for a different response.

| What changed | Formal shape | Visible without labels? | Usual response |
|---|---|---|---|
| Inputs / population | p(x) changes, p(y\|x) stays | Yes, immediately | reweight, retrain if it moves decision regions |
| Label prior | p(y) changes, p(x\|y) stays | Yes, with a confusion matrix | reweight or recalibrate; often no full retrain |
| Concept | p(y\|x) changes | No (or only via proxies) | retrain once labels arrive |
| Calibration | probabilities stop matching frequencies | Partly (ECE on delayed labels) | recalibrate first |
| The system around it | schema, units, feature job, dependency, vendor API | Yes, from metadata and invariants | fix the pipeline, not the model |

A fifth case is not drift at all: the model is fine but the **business changed** (new segment, new policy, new cost of an error). That is a requirements change, and no drift detector will see it.

## The six trigger families

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="Six families of retraining triggers branch from one root: calendar, data volume, drift, performance, upstream change and incident or manual call.">
<defs><marker id="r484aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="250" y="24" text-anchor="middle">One lever, six kinds of hand</text>
<rect class="bxa" x="160" y="36" width="180" height="34" rx="6"/>
<text class="h" x="250" y="58" text-anchor="middle">Retraining trigger</text>
<path class="ln" d="M250,70 V86"/>
<path class="ln" d="M110,86 H390"/>
<path class="ln" d="M250,86 V273"/>
<path class="ln" d="M250,133 H200" marker-end="url(#r484aa)"/>
<path class="ln" d="M250,133 H300" marker-end="url(#r484aa)"/>
<path class="ln" d="M250,203 H200" marker-end="url(#r484aa)"/>
<path class="ln" d="M250,203 H300" marker-end="url(#r484aa)"/>
<path class="ln" d="M250,273 H200" marker-end="url(#r484aa)"/>
<path class="ln" d="M250,273 H300" marker-end="url(#r484aa)"/>
<rect class="bx" x="20" y="110" width="180" height="46" rx="5"/>
<text x="110" y="130" text-anchor="middle">Calendar</text>
<text class="s m" x="110" y="148" text-anchor="middle">weekly or monthly cron</text>
<rect class="bx" x="300" y="110" width="180" height="46" rx="5"/>
<text x="390" y="130" text-anchor="middle">Data volume</text>
<text class="s m" x="390" y="148" text-anchor="middle">N new labels arrived</text>
<rect class="bx" x="20" y="180" width="180" height="46" rx="5"/>
<text x="110" y="200" text-anchor="middle">Drift</text>
<text class="s m" x="110" y="218" text-anchor="middle">PSI, KS, MMD, BBSE</text>
<rect class="bx" x="300" y="180" width="180" height="46" rx="5"/>
<text x="390" y="200" text-anchor="middle">Performance</text>
<text class="s m" x="390" y="218" text-anchor="middle">AUC or MAE drop</text>
<rect class="bx" x="20" y="250" width="180" height="46" rx="5"/>
<text x="110" y="270" text-anchor="middle">Upstream</text>
<text class="s m" x="110" y="288" text-anchor="middle">schema, units, vendor model</text>
<rect class="bx" x="300" y="250" width="180" height="46" rx="5"/>
<text x="390" y="270" text-anchor="middle">Incident</text>
<text class="s m" x="390" y="288" text-anchor="middle">bug, audit, manual call</text>
</svg>
<figcaption>Production does not pick one trigger: it combines a cheap always-on trigger with fast signals and a few hard overrides.</figcaption>
</figure>

### 1. Calendar (time-based)

A cron job: retrain every week, month or quarter. It is trivial to operate, it bounds staleness, and it satisfies auditors who want a documented cadence. But it is blind: it retrains when nothing changed and still misses a regime change that happens the day after a run.

Keep it as a **floor**, not the whole policy. It also has a maintenance cost that surprises teams: a model retrained twice a year by one engineer is hard to reproduce when that engineer leaves (the ML Test Score makes this exact point about staleness).

### 2. Data volume

Fire after N new labelled examples, or when new data is X% of the training set. This is really a **gate** for other triggers: statistical power depends on sample size, and retraining on 12 fresh labels is noise. It says nothing about whether the new data is informative, so never use it alone.

### 3. Drift

Any change in the distribution of inputs, predictions or labels. It needs no ground truth, it fires immediately, and it is the earliest warning you can get. Its weakness is that it measures *change*, not *harm*: a feature can drift while the decision boundary never notices, and a model can degrade with no input drift at all (pure concept change).

### 4. Performance

The metric itself: AUC, MAE, calibration error, a business KPI, or a proxy. This is the closest thing to the truth, and it is usually the last to arrive. Label delays are structural: a churn label may take 90 days, a credit default 12 months, a medical outcome a month. By the time a performance trigger fires, users have already been served bad predictions for a while.

Three ways to shorten the delay:
- **proxy labels** (clicks, conversions, downstream actions),
- **estimated performance** from predictions alone (CBPE, DLE),
- **human review** of a sample of logged traffic.

### 5. Upstream change

The model's world includes its data sources. A renamed column, a unit change, a new null code, a feature job that stopped, a vendor model that will be retired: these break a model without showing any drift. This trigger is metadata and release management, not statistics: schema contracts, dependency notifications, and a calendar of deprecation dates.

### 6. Incident, audit or manual

A bug report, a fairness complaint, a regulator's finding, a security event, a new policy. A human pulls the lever and writes down why. This is the only trigger that can catch "the world changed but no metric moved yet", and it should have a documented path into the same pipeline.

Google's MLOps guidance names essentially these families for continuous training: on demand, on a schedule, on availability of new training data, on model performance degradation, and on significant changes in data distributions.

## Drift math you will actually meet

A drift score is evidence, not a verdict. Each method answers a slightly different question, and they disagree often enough that production systems run several.

### PSI (Population Stability Index)

Bin the reference and current values, compute each bin's share, and sum:

```
PSI = Σ_i (p_i − q_i) · ln(p_i / q_i)
```

Where p is the reference share and q the current share. It is symmetric and zero when the distributions match. The famous rule of thumb:

- PSI < 0.10: little change
- 0.10 to 0.25: moderate change
- PSI > 0.25: significant change, action required

The 2020 paper on PSI's statistical properties points out that these benchmarks are used **without reference to type I or type II error rates**. They are folklore, not a test. PSI also depends on binning (quantile bins on which sample?), on sample size, and on the reference window. Treat 0.25 as a conversation starter, not a law.

### KS (Kolmogorov–Smirnov)

For one feature:

```
D = sup_x |F_ref(x) − F_cur(x)|
```

It is the largest gap between the two empirical CDFs, and it comes with a p-value. Two problems in production: it is univariate (a shift that lives in a combination of features is invisible), and with large samples almost any real difference becomes "significant". At 10 million rows, use the effect size D, not just the p-value.

### Chi-square and KL / JS

For categorical counts, a chi-square test compares observed to expected frequencies. KL divergence `Σ p ln(p/q)` is asymmetric and unbounded, which makes it a poor alerting metric; Jensen–Shannon, `JS = ½ KL(p‖m) + ½ KL(q‖m)` with `m = (p+q)/2`, is symmetric and bounded, which is why libraries prefer it. All of them need smoothing when a bin has zero counts.

### MMD (Maximum Mean Discrepancy)

A kernel two-sample test: embed both samples in a reproducing kernel Hilbert space and measure the distance between their means. The unbiased estimate for samples x and x' is

```
MMD² = (1/m(m−1)) Σ_{i≠j} κ(x_i,x_j)
     + (1/n(n−1)) Σ_{i≠j} κ(x'_i,x'_j)
     − (2/mn)   Σ_{i,j} κ(x_i,x'_j)
```

A squared-exponential kernel with the bandwidth set to the median pairwise distance is the common default. The p-value comes from a permutation test. MMD detects *any* distributional difference, including mean and variance, at the price of O(n²) and no localisation: it tells you "different", not "which feature".

### Classifier two-sample test (C2ST)

Train a classifier to distinguish reference rows from current rows. If it cannot beat chance (AUC ≈ 0.5), the two samples look the same; if it separates them easily, they differ. It gives you a learned representation and, from feature importance, a hint about *where* the difference lives. Evidently uses a domain classifier for text drift, with an ROC AUC threshold (0.55 by default for larger samples) and a permutation-based threshold for small ones.

### Label shift: BBSE

For label shift, p(y) changes but p(x|y) does not. With a black-box predictor f, the predicted-label distribution is `μ_ŷ = C_{ŷ|y} · μ_y`, where C is the confusion matrix. Invert it:

```
ŵ = Ĉ_{ŷ,y}^{-1} · μ̂_ŷ,    μ̂_y = diag(ν̂_y) · ŵ
```

The useful property: BBSE works even when the predictor is biased, inaccurate or uncalibrated, as long as the confusion matrix is invertible and estimated on held-out data. Variants that use calibrated probabilities and maximum likelihood (MLS, with bias-corrected calibration) tighten the estimate.

### Performance without labels: CBPE and DLE

CBPE estimates a classification metric from the model's confidence scores by estimating confusion-matrix elements. It assumes the probabilities are well calibrated, that there is no concept drift, that drift stays inside regions the model has seen, and that the sample is large enough. It handles covariate shift well, and it fails exactly when concept drift makes it most needed. DLE does the same for regression by training a "nanny model" to predict the loss of each prediction.

### Calibration drift

A model can keep its ranking (AUC stable) and still become unsafe, because its probabilities stop meaning anything. That is what the acute kidney injury study found: seven models developed on 2003 admissions and validated over the next nine years kept their discrimination, but calibration declined as all of them increasingly overpredicted risk. Random forest and neural nets kept calibration better than the regression models. The authors' conclusion was not "retrain annually" but that updating protocols should respond to periods of rapid drift instead of fixed annual or biannual intervals.

This is the single most useful lesson in the topic: **the metric you monitor determines the failure you can see.** AUC alone would have missed it.

## From signal to decision

A raw threshold on a raw metric makes a terrible trigger. Three ideas turn signals into a policy.

**Persistence (hysteresis).** Require k of the last n windows over the threshold, or an EWMA, before firing. A single PSI spike is noise; five windows in a row is a regime. This is exactly the debounce logic in hardware.

**Cooldown.** After a retrain, wait until enough new data exists to judge it. Without a cooldown, a trigger that fires on drift will fire again the week after retraining (the data is still drifted), and you get thrash.

**Cost.** Retraining is not free, and neither is being stale. If the expected loss reduction from a retrain, times the traffic it affects, exceeds the cost of retraining plus the risk of deploying a worse model, then pull the lever. CARA (Cost-Aware Retraining Algorithm) makes this trade-off explicitly over streams of data and queries, and reports better accuracy than drift-detection baselines while making fewer retraining decisions.

<figure class="dg">
<svg viewBox="0 0 500 260" role="img" aria-label="A weekly PSI line crosses the 0.25 threshold once and comes back, then stays above it for three windows. The policy fires only on the sustained crossing, and a cooldown follows the retrain.">
<defs><marker id="r484ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="gr" d="M40,40 V200"/>
<path class="gr" d="M40,200 H465"/>
<path class="lw dash" d="M40,100 H462"/>
<text class="s wa" x="230" y="92">PSI 0.25 threshold</text>
<polyline class="ln" points="50,180 80,176 110,168 140,172 170,120 200,160 230,152 260,96 290,76 320,68 350,80 380,140 410,152 440,160"/>
<circle class="fa" cx="50" cy="180" r="3.5"/><circle class="fa" cx="80" cy="176" r="3.5"/><circle class="fa" cx="110" cy="168" r="3.5"/><circle class="fa" cx="140" cy="172" r="3.5"/><circle class="fa" cx="170" cy="120" r="3.5"/><circle class="fa" cx="200" cy="160" r="3.5"/><circle class="fa" cx="230" cy="152" r="3.5"/><circle class="fa" cx="260" cy="96" r="3.5"/><circle class="fa" cx="290" cy="76" r="3.5"/><circle class="fa" cx="320" cy="68" r="3.5"/><circle class="fa" cx="350" cy="80" r="3.5"/><circle class="fa" cx="380" cy="140" r="3.5"/><circle class="fa" cx="410" cy="152" r="3.5"/><circle class="fa" cx="440" cy="160" r="3.5"/>
<text class="s m" x="170" y="140" text-anchor="middle">one spike: wait</text>
<text class="s ac" x="320" y="50" text-anchor="middle">3 in a row: fire</text>
<path class="la dash" d="M335,40 V196" marker-end="url(#r484ba)"/>
<text class="s ac" x="341" y="36">retrain</text>
<path class="ln" d="M350,220 H445"/>
<path class="ln" d="M350,214 V226"/>
<path class="ln" d="M445,214 V226"/>
<text class="s m" x="397" y="242" text-anchor="middle">cooldown</text>
<text class="s m" x="50" y="220">week 1</text>
<text class="s m" x="440" y="220" text-anchor="end">week 14</text>
</svg>
<figcaption>Hysteresis ignores the single spike; the retrain fires after three consecutive windows over the line, then a cooldown blocks a second run.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="A retraining decision flows through six stages: signals, gates, cost check, training a challenger, validation, and rollout.">
<defs><marker id="r484ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="90" y="20" width="300" height="38" rx="5"/>
<text x="240" y="44" text-anchor="middle">Signals: drift, performance, age, upstream</text>
<rect class="bx" x="90" y="74" width="300" height="38" rx="5"/>
<text x="240" y="98" text-anchor="middle">Gates: enough new labels, cooldown over</text>
<rect class="bx" x="90" y="128" width="300" height="38" rx="5"/>
<text x="240" y="152" text-anchor="middle">Cost: expected benefit &gt; retrain cost</text>
<rect class="bxa" x="90" y="182" width="300" height="38" rx="5"/>
<text x="240" y="206" text-anchor="middle">Train challenger on a frozen snapshot</text>
<rect class="bx" x="90" y="236" width="300" height="38" rx="5"/>
<text x="240" y="260" text-anchor="middle">Validate: golden set, slices, backtest</text>
<rect class="bxo" x="90" y="290" width="300" height="38" rx="5"/>
<text x="240" y="314" text-anchor="middle">Roll out: shadow, canary, promote or roll back</text>
<path class="ln" d="M240,58 V72" marker-end="url(#r484ca)"/>
<path class="ln" d="M240,112 V126" marker-end="url(#r484ca)"/>
<path class="ln" d="M240,166 V180" marker-end="url(#r484ca)"/>
<path class="ln" d="M240,220 V234" marker-end="url(#r484ca)"/>
<path class="ln" d="M240,274 V288" marker-end="url(#r484ca)"/>
<text class="s m" x="400" y="100">no: keep</text>
<text class="s m" x="400" y="154">no: log why</text>
<text class="s m" x="400" y="208">champion stays</text>
<text class="s m" x="400" y="262">worse: discard</text>
</svg>
<figcaption>The trigger only starts the pipeline. A challenger is trained, validated and rolled out behind the champion before it takes traffic.</figcaption>
</figure>

### The decision rule

```
retrain if:
  hard:  age > max_age, upstream broken, or incident
  or    soft: (sustained drift or performance drop)
        and new_labels >= min_labels
        and days_since_retrain >= cooldown
        and expected_benefit > retrain_cost
```

Hard triggers bypass the statistical gates because they are not statistical: a broken schema or a manual call needs action now. Soft triggers must pass all the gates. Log the reasons either way; the log is what you review when someone asks why the model changed on Tuesday.

## What "retrain" means: the strategy ladder

Retraining is not one action. From cheapest to most invasive:

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Five update strategies on a spectrum of cost and blast radius: recalibrate, reweight, warm start, full retrain, online update.">
<defs><marker id="r484da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,120 H470" marker-end="url(#r484da)"/>
<text class="s m" x="32" y="112">cheap</text>
<text class="s m" x="468" y="112" text-anchor="end">expensive</text>
<circle class="fa" cx="65" cy="120" r="4"/>
<circle class="fa" cx="160" cy="120" r="4"/>
<circle class="fa" cx="255" cy="120" r="4"/>
<circle class="fa" cx="350" cy="120" r="4"/>
<circle class="fa" cx="445" cy="120" r="4"/>
<rect class="bx" x="22" y="48" width="86" height="30" rx="5"/>
<text class="s" x="65" y="68" text-anchor="middle">recalibrate</text>
<rect class="bx" x="117" y="48" width="86" height="30" rx="5"/>
<text class="s" x="160" y="68" text-anchor="middle">reweight</text>
<rect class="bx" x="212" y="48" width="86" height="30" rx="5"/>
<text class="s" x="255" y="68" text-anchor="middle">warm start</text>
<rect class="bx" x="307" y="48" width="86" height="30" rx="5"/>
<text class="s" x="350" y="68" text-anchor="middle">full retrain</text>
<rect class="bx" x="402" y="48" width="86" height="30" rx="5"/>
<text class="s" x="445" y="68" text-anchor="middle">online</text>
<text class="s m" x="65" y="148" text-anchor="middle">minutes</text>
<text class="s m" x="160" y="148" text-anchor="middle">no new model</text>
<text class="s m" x="255" y="148" text-anchor="middle">hours</text>
<text class="s m" x="350" y="148" text-anchor="middle">days</text>
<text class="s m" x="445" y="148" text-anchor="middle">per batch</text>
<text class="s m" x="65" y="168" text-anchor="middle">calibration only</text>
<text class="s m" x="160" y="168" text-anchor="middle">label shift</text>
<text class="s m" x="255" y="168" text-anchor="middle">reuse weights</text>
<text class="s m" x="350" y="168" text-anchor="middle">resets all</text>
<text class="s m" x="445" y="168" text-anchor="middle">ops heavy</text>
<text class="s m" x="250" y="205" text-anchor="middle">cost and blast radius</text>
</svg>
<figcaption>Match the update to what moved: calibration drift needs a recalibration, label shift needs reweighting, a new regime needs a real retrain.</figcaption>
</figure>

- **Recalibrate** (Platt scaling, isotonic): fixes probability drift when ranking is intact. Minutes. The AKI study is the case for trying this first.
- **Reweight**: importance weighting for label shift or covariate shift, using estimated weights. No new model, but weights can be unstable when the shift is extreme.
- **Warm start / fine-tune**: initialise from the champion and train on the new data. Cheap, but not free: Ash and Adams show warm-started networks can generalise *worse* than fresh initialisation even when final training losses look similar; their shrink-perturb trick mitigates it. Never assume warm start is strictly better.
- **Full retrain**: train from scratch on a new snapshot. Resets accumulated quirks, costs the most, and can still regress.
- **Online / incremental**: update continuously as data arrives. Cheapest per step, hardest to operate and to audit. "Incremental learning" is also three different problems: task-incremental, domain-incremental and class-incremental, with different methods and failure modes.

There is also **retraining stability**: independently retraining each batch can make the model's structure and explanations jump around. Bertsimas et al. show a Pareto trade-off, where accepting a 2% reduction in predictive power buys a 30% improvement in stability on average. If users or auditors depend on the model's reasons, stability is a real objective, not a nicety.

For small data changes, **DeltaGrad** shows another route: cache information during training and update the model when points are added or removed instead of retraining from scratch.

## Retraining is a release, not a cron job

The pipeline that retrains is a production system, and the model it produces is a release candidate. The ML Test Score's four groups of seven tests map onto it well: data tests (schema, invariants, privacy), model tests (staleness impact understood, quality sufficient on important slices), infrastructure tests (reproducible training, integration tested, canary, rollback), and monitoring tests (dependency notifications, training/serving skew, staleness, numerical stability, latency, prediction quality).

Guards worth having:

- **Before training:** schema and invariants, point-in-time correctness (no future leakage), label-delay handling, deduplication, PII, and a check that the new snapshot is not empty or truncated.
- **Before promotion:** a frozen golden eval set, slice metrics (the global metric can hide a segment regression), calibration, latency, fairness checks, and a backtest on a time-ordered holdout.
- **During rollout:** shadow mode first, then a canary at a few percent, with automatic rollback on guardrail metrics.
- **After rollout:** monitor the new model like any model. A successful training job is not a successful model.

Two failure modes deserve their own names:

**Silent retraining failure.** The job fails, the old model keeps serving, and nobody notices because the dashboard shows the pipeline as "green" or shows nothing at all. Alert on *model age*, not only on job status.

**Retraining on a poisoned snapshot.** Upstream data errors compound (data cascades), and a retrain faithfully bakes them into the new model. Data validation is part of the trigger, not an optional extra.

## Failure modes

1. **Drift-only triggers.** Drift is necessary evidence, not sufficient. Irrelevant features drift all the time.
2. **Performance-only triggers.** Labels arrive late; the damage is done before the metric moves.
3. **Trigger thrash.** No cooldown or hysteresis, so the model retrains every week and never stabilises.
4. **Retraining on feedback-loop data.** The model's own predictions influenced the labels (recommendations, credit, policing). Retraining amplifies the loop instead of correcting it.
5. **Reference-window drift.** Comparing to the original training set forever means PSI grows monotonically and means nothing. Compare to a recent, stable reference, and say which one.
6. **Metric blindness.** Watching AUC while calibration rots (or the reverse).
7. **Train/serve skew.** The retrained model uses a feature that is computed differently online.
8. **Moving the eval set.** If the test set changes with the data, every model looks better. Freeze a golden set.
9. **Warm-start complacency.** A warm-started model that fits the new data can still be worse than a fresh one.
10. **No rollback.** The new model is worse and there is no tested path back.

## LLM-specific triggers

Foundation models add a different calendar, because the model is often a dependency you do not control:

- **Provider deprecation.** OpenAI, for example, runs models through Active, Deprecated and Shutdown states with published dates; pin exact model IDs and check shutdown dates in CI.
- **Eval regression.** A new model or prompt version must beat the incumbent on a fixed eval set, with slices for the tasks you care about, before it takes traffic.
- **Input drift.** Prompts get longer, languages change, new document types appear. Monitor token length, refusal rate, tool-call error rate, and retrieval hit rate.
- **Index freshness.** For retrieval-augmented systems, "retraining" often means re-embedding and re-indexing the corpus. A stale index is a stale model.
- **Price, context window and safety policy changes.** A vendor change can force a migration even when quality is unchanged.

The cheapest-first ladder for LLM apps is: refresh the retrieval index → change the prompt → add tools → fine-tune → retrain or replace the base model. Most "the model is stale" complaints are fixed at the first two rungs.

## A playbook

| Symptom | First check | Likely trigger | Action |
|---|---|---|---|
| AUC fell, inputs look normal | label delay; slice metrics | concept drift | retrain when labels arrive; add a proxy |
| Inputs drifted, AUC flat | feature importance; prediction drift | harmless drift | wait, lower the threshold, drop the feature from the alert set |
| Calibration error rose, AUC flat | reliability curve | calibration drift | recalibrate first |
| One segment collapsed | per-segment metrics | local drift or data bug | investigate before retraining |
| Predictions flat or nulls | schema, feature job, units | upstream break | fix the pipeline, do not retrain |
| Model age high, no alerts | job history, trigger logs | silent failure | alert on age; repair the trigger |
| Retrain every week, metrics oscillate | stability of outputs; seeds | thrash | add cooldown, hysteresis, stability objective |
| New vendor model announced | deprecation calendar | dependency change | migrate and re-run the eval set |

The one-page checklist: define what "bad" means in business terms; pick one label-free early signal and one label-based truth signal; add hard overrides for age, upstream and incidents; require persistence, minimum data and cooldown; compute the cost of both errors; backtest the trigger on history (detection delay, false alarms per year, would it have helped?); roll out behind a champion with rollback; and review every retrain with its reasons logged.

## The single fact

Staleness is not one number. A model can be accurate and miscalibrated, calibrated and wrong on a new segment, or fine on average and broken upstream. Trigger on the thing that moved, and prove the retrain helped.

## Recall

1. Why is drift alone a weak retraining trigger?
2. What does BBSE estimate, and what assumption does it need?
3. Why can a model with stable AUC be unsafe?
4. What is hysteresis, and why does a retraining policy need it?
5. When is recalibration enough instead of a full retrain?
6. Why might warm starting hurt?

<details><summary>Answers</summary>

1. Drift measures change, not harm: an irrelevant feature can drift while the decision boundary never notices, and pure concept drift can hurt with no input drift. Use drift as early evidence, confirm with performance or cost.
2. It estimates the new label distribution q(y) under label shift (p(x|y) unchanged), by inverting the predictor's confusion matrix. It needs an invertible confusion matrix estimated on held-out data; the predictor itself need not be calibrated.
3. AUC only measures ranking. The probabilities can stop matching observed frequencies (calibration drift), which changes decisions that use the probability, as the AKI models showed over nine years.
4. Requiring k of n windows over a threshold (or an EWMA) before firing, plus a cooldown after a retrain. It filters noise and prevents retraining every week on data that is still drifted.
5. When discrimination is intact and only the probability mapping moved: recalibration is minutes of work and does not risk the ranking. If slices or ranking changed, recalibrate is not enough.
6. Warm-started weights are a strong prior from the old regime; they can lead to worse generalisation than fresh initialisation even when the final training loss looks similar. Perturbation tricks help, but the assumption must be tested.

</details>

## Sources

### Source 1: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
**URL:** https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
Google Cloud Architecture Center, "MLOps: Continuous delivery and automation pipelines in machine learning" (Kazmierczak, Salama, Huerta).
- The five CT triggers: "On demand: Ad hoc manual execution of the pipeline. On a schedule: New, labeled data is systematically available ... On availability of new training data ... On model performance degradation ... On significant changes in the data distributions (concept drift)."
- Data validation decides "whether you should retrain the model or stop the execution of the pipeline": schema skews stop it; value skews mean "you need to trigger a retraining of the model to capture these changes."
- Model validation compares the new model to the current one and checks "performance ... consistent on various segments of the data" before promotion; canary or A/B follows.
- Monitoring output is "a trigger to execute the pipeline or to execute a new experiment cycle."

### Source 2: Breck et al., "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction" (IEEE BigData 2017)
**URL:** https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/
- "we present 28 specific tests and monitoring needs, drawn from experience with a wide range of production ML systems."
- The 28 split into four groups of seven: data, model, ML infrastructure, monitoring.
- Monitoring tests include "Dependency changes result in notification", "Training and serving are not skewed", "Models are not too stale", "Models are numerically stable", "Computing performance has not regressed", "Prediction quality has not regressed".
- Model 4 is "The impact of model staleness is known"; Infra 6 is canary; Infra 7 is "Models can be quickly and safely rolled back to a previous serving version".
- On infrequent manual retraining: "if that engineer leaves the team, this process may be difficult to replicate."

### Source 3: Sculley et al., "Hidden Technical Debt in Machine Learning Systems" (NeurIPS 2015)
**URL:** https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
- "Changing Anything Changes Everything" (CACE): entanglement means a change in one feature or model can change everything downstream.
- Feedback loops: "A model may directly influence the selection of its own future training data"; hidden loops work "indirectly through the world."
- Data dependencies are a first-class maintenance cost, and the ML code is a small fraction of the system.

### Source 4: Gama et al., "A Survey on Concept Drift Adaptation" (ACM Computing Surveys 2014)
**URL:** https://doi.org/10.1145/2523813
- Drift patterns: "sudden/abrupt", "incremental", "gradual", "reoccuring concepts", plus outliers that are "not concept drift."
- Drift "may happen suddenly/abruptly by switching from one concept to another", or gradually as a concept becomes less accurate.
- Detection families include sequential analysis (CUSUM, Page-Hinkley), statistical process control, and ADWIN, the adaptive sliding window change detector and estimator that needs no assumption about the data distribution.

### Source 5: Gretton et al., "A Kernel Two-Sample Test" (JMLR 2012)
**URL:** https://jmlr.org/papers/v13/gretton12a.html
- MMD measures the distance between distribution embeddings in an RKHS: `MMD(F, p, q) = ||μ_p − μ_q||²_F`.
- The unbiased squared estimate is the three-term statistic over within-sample and cross-sample kernel sums, with a squared-exponential kernel and σ set to the median pairwise distance as a common default.
- It is a two-sample test, so a permutation/bootstrap null distribution gives the p-value.

### Source 6: Rabanser et al., "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift" (NeurIPS 2019)
**URL:** https://arxiv.org/abs/1810.11953
- Their conclusion: (i) "black-box shift detection with soft predictions works well across a wide variety of shifts, even when some of its underlying assumptions do not hold"; (ii) "aggregated univariate tests performed separately on each latent dimension offer comparable shift detection performance to multivariate two-sample tests"; (iii) "harnessing predictions from domain-discriminating classifiers enables characterization of a shift's type and its malignancy."
- Practical takeaway: reduce dimensions, run several detectors, and use the domain classifier both to detect and to explain.

### Source 7: Lipton et al., "Detecting and Correcting for Label Shift with Black Box Predictors" (ICML 2018)
**URL:** https://arxiv.org/abs/1802.03916
- "We propose Black Box Shift Estimation (BBSE) to estimate the test distribution p(y)."
- "BBSE works even when predictors are biased, inaccurate, or uncalibrated, so long as their confusion matrices are invertible."
- It proves consistency and gives error bounds; the estimator is the inverse confusion matrix applied to the predicted-label distribution.

### Source 8: Alexandari et al., "Maximum Likelihood with Bias-Corrected Calibration is Hard-To-Beat at Label Shift Adaptation" (ICML 2020)
**URL:** https://arxiv.org/abs/1901.06852
- Maximum-likelihood label-shift estimation with calibrated probabilities, plus a bias correction for calibration error, is a strong and simple baseline.

### Source 9: Mahadevan & Mathioudakis, "Cost-aware retraining for machine learning" (Knowledge-Based Systems)
**URL:** https://doi.org/10.1016/j.knosys.2024.111610
- "Retraining a machine learning (ML) model is essential to maintaining its performance as the data change over time. However, retraining is also costly..."
- The decision problem is Retrain vs Keep, with costs on both sides.
- "CARA ... optimizes the trade-off over streams of data and queries"; it "has better accuracy than drift detection baselines while making fewer retraining decisions."

### Source 10: Bertsimas et al., "Towards Stable Machine Learning Model Retraining via Slowly Varying Sequences" (arXiv 2403.19871)
**URL:** https://arxiv.org/abs/2403.19871
- Greedy per-batch retraining ignores "the stability of the model's structure or analytical insights across retraining iterations."
- The framework finds sequences of models on the predictive-power/stability Pareto frontier; evaluated across regression, trees, boosted trees and neural nets, including a production pipeline at a major US hospital.
- "on average, a 2% reduction in predictive power leads to a 30% improvement in stability."

### Source 11: Ash & Adams, "On Warm-Starting Neural Network Training" (arXiv 1910.08475)
**URL:** https://arxiv.org/abs/1910.08475
- "warm-starting seems to yield poorer generalization performance than models that have fresh random initializations, even though the final training losses are similar."
- "We also provide a surprisingly simple trick that overcomes this pathology" (shrink-perturb).

### Source 12: Wu, Dobriban & Davidson, "DeltaGrad: Rapid retraining of machine learning models" (arXiv 2006.14755)
**URL:** https://arxiv.org/abs/2006.14755
- "Machine learning models are not static and may need to be retrained on slightly changed datasets, for instance, with the addition or deletion of a set of data points."
- "DeltaGrad ... [uses] information cached during the training phase" to update faster than retraining from scratch.

### Source 13: van de Ven, Tuytelaars & Tolias, "Three types of incremental learning" (Nature Machine Intelligence 2022)
**URL:** https://doi.org/10.1038/s42256-022-00568-3
- "fundamental types, or 'scenarios', of continual learning: task-incremental, domain-incremental and class-incremental learning."
- Each scenario is a different problem with different evaluation and methods, so "incremental learning" is not a single recipe.

### Source 14: Davis et al., "Calibration drift in regression and machine learning models for acute kidney injury" (JAMIA 2017)
**URL:** https://doi.org/10.1093/jamia/ocx030
- Seven parallel models from 2003 VA admissions, validated over nine subsequent years.
- "Discrimination was maintained for all models. Calibration declined as all models increasingly overpredicted risk."
- Random forest and neural nets maintained calibration better; the magnitude of overprediction grew over time for regression models.
- "Model updating protocols should ... respond to periods of rapid performance drift rather than be limited to regularly scheduled annual or biannual intervals."

### Source 15: Davis et al., "Detection of calibration drift in clinical prediction models to inform model updating" (JBI 2020)
**URL:** https://doi.org/10.1016/j.jbi.2020.103611
- Calibration drift detection is a separate monitoring problem from discrimination monitoring, and it should inform when to update.

### Source 16: "On the retraining frequency of global models in retail demand forecasting" (Machine Learning with Applications 2025)
**URL:** https://doi.org/10.1016/j.mlwa.2025.100769
- Ten ML and DL models, two large retail demand datasets, scenarios from continuous updates to no retraining.
- "less frequent retraining strategies maintain the forecast accuracy while reducing the computational costs."
- "periodic retraining offers a good balance between predictive performance and efficiency, both in the case of point and probabilistic forecasting."

### Source 17: "Adaptive Machine Learning for Dynamic Environments: Evaluating Data Drift-Triggered Retraining in COVID-19 Severity Prediction" (HICSS 2026)
**URL:** https://doi.org/10.24251/hicss.2026.576
- Four strategies compared: naive (static), periodic, clinically guided context-driven, and data-drift-triggered.
- "data drift-triggered retraining strikes an effective tradeoff between predictive performance and retraining cost. It matches the performance of periodic retraining while requiring far fewer retraining cycles."

### Source 18: "Statistical properties of the population stability index" (Journal of Risk Model Validation 2020)
**URL:** https://doi.org/10.21314/jrmv.2020.227
- PSI is widely used in banking to compare development and current populations.
- The rule of thumb is PSI < 0.10 "little change", 0.10–0.25 "moderate change", > 0.25 "significant change, action required".
- "These benchmarks are used without reference to statistical type I or type II error rates"; the paper derives PSI's statistical properties and makes recommendations.

### Source 19: NannyML, "Estimation of Performance of the Monitored Model"
**URL:** https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html
- CBPE estimates metrics from confidence scores; DLE trains a "nanny model" to predict the loss of each prediction for regression.
- CBPE assumptions: well-calibrated probabilities; no covariate shift into unseen regions; no concept drift; large enough sample. It handles covariate shift well and "will not work under concept drift".

### Source 20: Evidently, "Data drift" explainer
**URL:** https://docs.evidentlyai.com/metrics/explainer_drift
- The default test depends on column type, reference size and cardinality.
- For ≤ 1000 reference rows: KS for numeric, chi-square for categorical, a proportion test for binary.
- For > 1000 rows: Wasserstein distance for numeric, Jensen–Shannon divergence for categorical, with a 0.1 threshold; text uses a domain classifier with an ROC AUC threshold (0.55 default for larger samples).

### Source 21: Vertex AI Model Monitoring overview
**URL:** https://cloud.google.com/vertex-ai/docs/model-monitoring/overview
- Monitoring jobs run on a schedule or on demand, track skew and drift against a baseline, and alert when thresholds are exceeded so you can "re-evaluate or retrain your model".

### Source 22: Amazon SageMaker Model Monitor
**URL:** https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html
- Monitors data quality, model quality (needs ground-truth labels merged from S3), bias drift and feature attribution drift.
- Alerts on deviations let you "take corrective actions ... like retraining models, auditing upstream systems".

### Source 23: OpenAI, Deprecations
**URL:** https://platform.openai.com/docs/deprecations
- Lifecycle states: Active, Deprecated (retirement announced, still usable until the shutdown date), Shutdown (no longer accepts requests).
- "Software relying on OpenAI models may need occasional updates to keep working"; customers are notified and can check shutdown dates in CI.

### Source 24: Sambasivan et al., "'Everyone wants to do the model work, not the data work': Data Cascades in High-Stakes AI" (CHI 2021)
**URL:** https://doi.org/10.1145/3411764.3445518
- Data cascades are compounding downstream effects of upstream data problems, often invisible until deployment; retraining on an unvalidated snapshot can bake them in.
