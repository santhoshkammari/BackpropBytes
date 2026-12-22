# 485 — Debugging Production Models: The Investigation Playbook

**Part:** 12 MLOps > Monitoring, Drift & Observability > Debugging Production Models — The Investigation Playbook
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The premise: a production model fails silently

A web service that breaks returns a 500. A model that breaks usually returns `200 OK` with well-formed JSON. The prediction is valid Python, the probability is between 0 and 1, the response schema passes, and the answer is wrong. That asymmetry is the whole reason this topic needs its own playbook: the failure has no stack trace, and the truth arrives late.

Three properties make ML incidents harder than software incidents:

1. **The output is still valid.** Nothing crashes, so nothing pages you unless you monitor quality, not just uptime (Google SRE: https://sre.google/sre-book/monitoring-distributed-systems/).
2. **Ground truth is delayed or censored.** A loan default is known months later, a purchase in days, a fraud dispute in weeks. You debug on proxies for most of the incident (NannyML: https://nannyml.readthedocs.io/en/main/how_it_works/performance_estimation.html).
3. **The system includes data and people.** The "model" is a slice of a much larger pipeline: upstream producers, joins, feature stores, labels, dashboards, reward functions and human overrides. Most incidents live outside the model weights (Sculley et al.: https://papers.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf).

So the playbook is not "stare at the model". It is: **stabilize the system, narrow the search space, and prove the cause** — the same discipline SREs use for distributed systems, with ML-specific checks layered in.

## What "debugging" means here: symptom, fault, cause

Use three words precisely, because sloppy language sends people to the wrong place:

- **Symptom** — what you observe: "accuracy 78% → 52%", "p99 latency 3 s", "support tickets about wrong prices".
- **Fault** — the mechanical defect: a column renamed upstream, a tokenizer version mismatch, a stale cache, a label join off by one day, a GPU driver regression.
- **Cause** — why the fault existed and survived: no schema contract, no canary on the feature pipeline, a dashboard that averaged away the failing slice.

Debugging moves from symptom to fault with evidence, then from fault to cause with a postmortem. Fixing only the fault without the cause guarantees the same incident returns under a new name (Google SRE: https://sre.google/sre-book/postmortem-culture/).

## The loop at a glance

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Seven stages of an ML incident: detect, declare, contain, scope, reproduce and localize, fix and verify, postmortem. Each stage has a short note on the right.">
<defs><marker id="t485a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">The investigation loop</text>
<rect class="bxa" x="16" y="38" width="448" height="36" rx="6"/>
<text x="28" y="61">1 detect</text><text class="s m" x="452" y="61" text-anchor="end">alert · user report · business metric</text>
<path class="ln" d="M40,74 V82" marker-end="url(#t485a)"/>
<rect class="bx" x="16" y="82" width="448" height="36" rx="6"/>
<text x="28" y="105">2 declare</text><text class="s m" x="452" y="105" text-anchor="end">severity · roles · timeline doc</text>
<path class="ln" d="M40,118 V126" marker-end="url(#t485a)"/>
<rect class="bxw" x="16" y="126" width="448" height="36" rx="6"/>
<text x="28" y="149">3 contain</text><text class="s m" x="452" y="149" text-anchor="end">rollback · fallback · flag off</text>
<path class="ln" d="M40,162 V170" marker-end="url(#t485a)"/>
<rect class="bx" x="16" y="170" width="448" height="36" rx="6"/>
<text x="28" y="193">4 scope</text><text class="s m" x="452" y="193" text-anchor="end">slice · compare · timeline</text>
<path class="ln" d="M40,206 V214" marker-end="url(#t485a)"/>
<rect class="bx" x="16" y="214" width="448" height="36" rx="6"/>
<text x="28" y="237">5 reproduce + localize</text><text class="s m" x="452" y="237" text-anchor="end">replay logged inputs, bisect</text>
<path class="ln" d="M40,250 V258" marker-end="url(#t485a)"/>
<rect class="bxo" x="16" y="258" width="448" height="36" rx="6"/>
<text x="28" y="281">6 fix + verify</text><text class="s m" x="452" y="281" text-anchor="end">same slice, same metric, holdout</text>
<path class="ln" d="M40,294 V302" marker-end="url(#t485a)"/>
<rect class="bx" x="16" y="302" width="448" height="36" rx="6"/>
<text x="28" y="325">7 postmortem</text><text class="s m" x="452" y="325" text-anchor="end">action items with owners</text>
</svg>
<figcaption>Containment comes before diagnosis: stop user harm first, then investigate with the system stabilized.</figcaption>
</figure>

The order matters. The SRE incident chapter is blunt about it: "Stop the bleeding, restore service, and preserve the evidence for root-causing" (Google SRE: https://sre.google/sre-book/managing-incidents/). A debugging session that starts by reading model code while the bad model is still serving is not debugging, it is damage.

## Phase 0: detection and declaration

### What should have paged you

Good detection is layered, because each layer catches a different failure:

| Layer | Example signal | What it catches | Blind spot |
|---|---|---|---|
| Infra | error rate, p99 latency, pod restarts, GPU OOM | serving is down or slow | model still answers, wrongly |
| Data | schema violation, null rate, freshness, volume | pipeline broke | distribution changed but is valid |
| Drift | PSI, KS, MMD on top features | inputs moved | does not say if quality dropped |
| Proxy quality | confidence shift, prediction mix, CBPE | likely quality drop | breaks under concept drift |
| True quality | delayed labels, backfilled accuracy | actual regression | arrives days late |
| Business | conversion, revenue, disputes, tickets | user harm | late, noisy, confounded |

The mistake is treating any single layer as "the monitoring". Drift can fire with no quality loss. Quality can fall with no drift. Business metrics move for reasons that have nothing to do with the model. Evidently's drift guide makes the same point: drift is a proxy signal, not a verdict, and data-quality issues must be checked before drift is interpreted (Evidently: https://www.evidentlyai.com/ml-in-production/data-drift).

### When to declare an incident

Google's practical criteria: if you need a second team, if the outage is customer-visible, or if the issue is still unsolved after an hour of concentrated analysis, declare (Google SRE: https://sre.google/sre-book/managing-incidents/). For ML add two more triggers:

- A **guardrail** metric (fairness, safety, fraud loss, p99) breached, even if the primary metric looks fine.
- A **silent** failure confirmed: the model has been wrong for an unknown period and nobody noticed.

Declaring early is cheap. The incident commander can always downgrade it.

### Roles, so one person does not do everything

The Incident Command System roles from the SRE book map cleanly onto ML:

- **Incident commander (IC)** — owns state and decisions; does not debug.
- **Ops lead** — the only person changing production: rollback, flag, restart, threshold.
- **Communications** — updates stakeholders, keeps the incident doc current.
- **Planning** — files bugs, tracks what changed, arranges handoff.

A solo on-call engineer is all four at 2 AM, which is exactly why the first act should be to pull in a second person for the challenging parts. The unmanaged incident in the SRE chapter goes wrong because everyone freelances changes without coordination (Google SRE: https://sre.google/sre-book/managing-incidents/).

### Preserve evidence before you touch anything

Rollback changes the state you need later. Capture, in the incident doc or an object store:

- model name, version, artifact hash, serving image tag, config flags;
- a sample of raw requests and responses (with IDs), plus feature vectors if logged;
- the exact window of bad behavior and a comparable good window;
- upstream dataset/table snapshots or partition names for the bad period;
- dashboards screenshots with the time range, not just the current number;
- deploy, config and pipeline-run history for the preceding 72 hours.

If you cannot preserve the features, at least preserve the request IDs and the feature hash. The rest can be reconstructed from the serving log if you have one.

### Containment menu, cheapest first

1. **Roll back the model** to the previous champion. Fastest if the incident correlates with a release.
2. **Turn off the feature flag** that gates the new behavior, if the release was flag-gated.
3. **Roll back the feature pipeline** or backfill the bad partition.
4. **Fallback** to a heuristic, a simpler model, or a human queue.
5. **Raise the abstention rate** or lower the decision threshold so uncertain cases go to review (selective classification trades coverage for accuracy; https://proceedings.mlr.press/v130/gangrade21a/gangrade21a.pdf).
6. **Disable the model entirely** when harm is high and the fallback is acceptable.

Containment is not a fix. Record what you changed and when, because your later analysis will otherwise be measuring a different system.

## Phase 1: triage the layers before reading any model code

The first useful question is not "why is the model wrong?" but "is the model wrong, or is the system around it wrong?" Roughly four out of five production ML incidents are data, schema, feature or infrastructure problems rather than a sudden change in the learned function. The long read's breakdown (40% data pipeline, 25% schema/feature change, 20% genuine drift, 15% infrastructure) is a reasonable prior; treat it as a prior, not a law (https://santhoshkammari.github.io/BackpropBytes/).

A five-minute triage:

- **Serving health:** error rate, p99, queue depth, pod restarts, GPU memory, disk. If the serving layer is crash-looping, you have an ops incident with an ML-shaped symptom. Kubernetes' own debugging guide starts from `kubectl describe pod` and events, not from the application code (Kubernetes: https://kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/).
- **Prediction health:** distribution of scores, predicted classes, abstentions, output length for LLMs. A sudden mass of one class or one token is a serving or preprocessing bug more often than "drift".
- **Input health:** schema, nulls, ranges, categorical vocabulary, freshness, row count. This is the highest hit rate per minute spent.
- **Version health:** is the model you think is serving actually serving? Check the version reported in the response or metrics, not the deployment YAML. A stale pod, a canary still receiving traffic, or a shadow model accidentally promoted will waste hours.
- **Last change:** deploys, config, feature definitions, upstream vendor, data retention job, dependency upgrade. "What changed?" is the highest-value question in all of debugging.

The SRE troubleshooting chapter formalizes this as: state the problem precisely, triage (is it really my problem? what is the impact? what changed?), examine (collect data from the system, not from memory), diagnose (form and test hypotheses), then test and treat (Google SRE: https://sre.google/sre-book/effective-troubleshooting/).

### Compare against a control, not against your memory

"You remembered the metric as 78%" is not evidence. Compare:

- the same metric over a **known-good window** (yesterday, last week, same hour last week);
- the same metric on a **control** population (champion model, old version, holdout, region not changed);
- the same metric computed **the old way** and the new way, to separate a metric change from a behavior change.

Canarying already gives you the control: the canary is the change, the rest of the fleet is the control, and the canary's impact on the error budget is proportional to its traffic share (Google SRE Workbook: https://sre.google/workbook/canarying-releases/). If you deployed to 5% and the overall metric moved 1%, the canary population may be at 20% error. The aggregate hides it; per-version breakdown exposes it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Six fault families as cards: data and features, serving path, model and training, infrastructure, evaluation, feedback and process. Each card lists three example faults.">
<text class="h" x="16" y="22">Where the fault usually lives</text>
<rect class="bxa" x="16" y="40" width="148" height="74" rx="6"/>
<text x="28" y="62">data &amp; features</text>
<text class="s m" x="28" y="82">schema break, stale join</text>
<text class="s m" x="28" y="98">nulls, units, label noise</text>
<rect class="bxa" x="176" y="40" width="148" height="74" rx="6"/>
<text x="188" y="62">serving path</text>
<text class="s m" x="188" y="82">preprocess drift, order</text>
<text class="s m" x="188" y="98">timeout, fallback, version</text>
<rect class="bxa" x="336" y="40" width="128" height="74" rx="6"/>
<text x="348" y="62">model &amp; training</text>
<text class="s m" x="348" y="82">bad checkpoint, NaN</text>
<text class="s m" x="348" y="98">leakage, tokenizer</text>
<rect class="bx" x="16" y="126" width="148" height="74" rx="6"/>
<text x="28" y="148">infrastructure</text>
<text class="s m" x="28" y="168">GPU OOM, crashloop</text>
<text class="s m" x="28" y="184">queueing, disk full</text>
<rect class="bx" x="176" y="126" width="148" height="74" rx="6"/>
<text x="188" y="148">evaluation</text>
<text class="s m" x="188" y="168">metric bug, label leak</text>
<text class="s m" x="188" y="184">judge drift, contamination</text>
<rect class="bx" x="336" y="126" width="128" height="74" rx="6"/>
<text x="348" y="148">feedback</text>
<text class="s m" x="348" y="168">loop, delayed labels</text>
<text class="s m" x="348" y="184">human override, policy</text>
<text class="s m" x="16" y="240">Start with the families that are cheap to check and common:</text>
<text class="s" x="16" y="260">data, serving, infra. Reach the model last.</text>
<text class="s m" x="16" y="284">A model is rarely the first thing that changed.</text>
</svg>
<figcaption>Six places a production ML system breaks. The model itself is one card out of six.</figcaption>
</figure>

## Phase 2: blast radius and scoping

### Slice before you average

Aggregate metrics are the most effective way to hide a disaster. A model at 52% overall can be 78% on desktop and 15% on mobile. Once you see that, the search space collapses: it is a mobile-serving problem, or a feature that is missing on mobile, or a tokenizer difference in the mobile SDK.

Oakden-Rayner et al. gave this a name: **hidden stratification**. Within one label, clinically meaningful subgroups (e.g., pneumothorax with a chest drain versus without) can fail badly even when overall AUC looks strong, because the subgroup is a small share of the test set (Oakden-Rayner et al.: https://dl.acm.org/doi/10.1145/3368555.3384468). The same thing happens in fraud, ranking, and LLM evals: the aggregate is dominated by the easy majority.

Slices worth checking, roughly in order of yield:

- model version, endpoint, pod, region, device, app version, SDK version;
- user cohort: new vs returning, tenure, plan, language, country;
- input properties: length bucket, missing-feature pattern, category, source channel;
- output properties: predicted class, confidence bucket, abstained or not, fallback used;
- time: hour, day, week, and the exact minute the metric changed;
- label availability: labeled vs unlabeled, early vs late labels.

Automated slice discovery exists (Slice Finder searches for interpretable, large, problematic slices; https://mlsys.org/Conferences/doc/2018/8.pdf), but the manual grid above finds most issues faster than setting up the tool.

### Simpson's paradox is not exotic

A model can improve in every segment and get worse overall when the mix of segments changes. If mobile traffic doubled and mobile is harder, overall accuracy falls while every segment's accuracy is flat or up. Always report the segment metric next to the segment's share. This is the same confusion as "data drift without concept drift" in the drift literature (Evidently: https://www.evidentlyai.com/ml-in-production/data-drift).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Horizontal bars of accuracy by segment: overall 52, mobile 15, desktop 78, new users 34, returning 71, country A 61, country B 48. The aggregate line at 52 crosses the mobile and new-user bars, which are far below it.">
<text class="h" x="16" y="22">Aggregate 52% hides a 15% slice</text>
<path class="ln dash" d="M295,34 V260"/>
<text class="s m" x="295" y="278" text-anchor="middle">aggregate 52%</text>
<text class="s" x="16" y="56">overall</text>
<rect class="bxa" x="150" y="42" width="146" height="18"/>
<text class="s mono" x="306" y="56">52</text>
<text class="s" x="16" y="86">mobile</text>
<rect class="bxw" x="150" y="72" width="42" height="18"/>
<text class="s mono wa" x="202" y="86">15</text>
<text class="s" x="16" y="116">desktop</text>
<rect class="bxo" x="150" y="102" width="218" height="18"/>
<text class="s mono ok" x="378" y="116">78</text>
<text class="s" x="16" y="146">new users</text>
<rect class="bxw" x="150" y="132" width="95" height="18"/>
<text class="s mono wa" x="255" y="146">34</text>
<text class="s" x="16" y="176">returning</text>
<rect class="bxo" x="150" y="162" width="199" height="18"/>
<text class="s mono ok" x="359" y="176">71</text>
<text class="s" x="16" y="206">country A</text>
<rect class="bx" x="150" y="192" width="171" height="18"/>
<text class="s mono" x="331" y="206">61</text>
<text class="s" x="16" y="236">country B</text>
<rect class="bx" x="150" y="222" width="134" height="18"/>
<text class="s mono" x="294" y="236">48</text>
<text class="s m" x="16" y="290">bar length = accuracy, 0 to 100</text>
</svg>
<figcaption>Every bar is the same metric on a different slice; two slices sit far below the aggregate line.</figcaption>
</figure>

### Compare populations, not just numbers

- Bad window vs good window of the **same** model → environment or data change.
- Bad model vs champion on the **same** inputs → model change.
- Bad endpoint vs other endpoints → serving/config.
- Bad segment vs rest → feature availability or population mix.

Each comparison isolates one axis. That is differential debugging, and it is the core move of the whole playbook.

## Phase 3: the timeline and change correlation

### Build the timeline before the theory

Write down, on one axis:

- first bad observation and last good observation (from raw data, not from when someone noticed);
- model deploys, config changes, flag flips, dependency upgrades;
- data pipeline runs, backfills, schema migrations, vendor changes;
- traffic mix changes, marketing campaigns, holidays, market events;
- upstream business changes (pricing, policy, inventory).

The gap between "when it broke" and "when we noticed" is itself a finding: it measures detection debt. The gap between "when it broke" and "the nearest change" is a hypothesis, not proof.

### Change-point detection instead of eyeballing

For a metric series, a change-point detector formalizes "it started here":

- **CUSUM** accumulates deviations from an expected mean and fires when the sum crosses a threshold; it is good at small persistent shifts (https://cusum.readthedocs.io/en/latest/tech_doc/detector/cusum/ph_test.html).
- **Page-Hinkley** is a related sequential test with a tolerance parameter.
- **KS / PSI per window** against a reference window catches distribution changes, not just mean shifts.
- **Segmented regression / intervention analysis** estimates the size and timing of an effect while controlling for trend and seasonality.

The practical trap is seasonality: a metric that drops every Sunday will fire a naive detector every Sunday. Compare to the same hour/day last week, or include seasonality in the model, before believing the change point.

### Correlation is cheap; causation needs an intervention

The deploy at 7:45 and the drop at 8:00 is a strong lead, not a conclusion. Three ways to upgrade it:

1. **Differential:** the change affected one region/version/cohort and the metric moved only there.
2. **Dose-response:** more exposure (higher canary share, more affected users) → bigger effect.
3. **Reversal:** rollback restores the metric. (This is also containment, so you get it almost for free.)

If rollback does not restore the metric, the deploy was not the cause (or not the only cause), and you should say so early instead of defending the first hypothesis.

## Phase 4: reproduce it

Reproduction turns a rumor into an object you can bisect.

### The minimum viable reproduction

Take a handful of known-bad production examples and replay them through the model with **exact** logged inputs. If the model was logged with features, this is easy. If it was not, this is the moment you discover why Rule #29 of Rules of ML exists: "The best way to make sure that you train like you serve is to save the set of features used at serving time, and then pipe those features to a log to use them at training time" (Zinkevich: https://developers.google.com/machine-learning/guides/rules-of-ml). Logging the feature vector (or a hash plus a queryable store) is the single highest-leverage investment for future debugging.

### Pin everything

A reproduction that does not pin the environment is a coin flip:

- model artifact hash and version;
- tokenizer/processor version;
- library versions (framework, CUDA, driver);
- preprocessing config and feature definitions;
- random seeds and determinism settings;
- hardware (GPU model, precision, tensor parallelism).

The JAX FAQ has a beautiful example of why: wrapping a function in `jit` can change its numeric output, because XLA rewrites `log(sqrt(x))` into `0.5 * log(x)`; mathematically identical, numerically different (JAX: https://jax.readthedocs.io/en/latest/faq.html). If a compiler optimization can change the last digits, then "same code" is not the same computation. For GPU nondeterminism, PyTorch documents which operations are deterministic and how to request determinism (PyTorch: https://pytorch.org/docs/stable/notes/randomness.html).

### When it will not reproduce

That is information, not failure:

- **Data-dependent:** only some inputs trigger it → bisect the input space (length, missing fields, rare category).
- **State-dependent:** cache, session, feature store, stale pod → replay against the same instance or clear state.
- **Concurrency:** race in feature computation or batch assembly → look for interleaving, retries, timeouts.
- **Nondeterminism:** GPU kernels, sampling, temperature > 0 → run N times and measure the variance before calling it a bug.
- **Already fixed:** the bad pod was evicted or the model rolled back → you need the preserved artifact and logs.

The classic training-side equivalent is Karpathy's "overfit one batch": if the model cannot drive loss to near zero on two examples, there is a bug, and you should not proceed to the full run (Karpathy: https://karpathy.github.io/2019/04/25/recipe/). The production equivalent is: if you cannot make one bad example bad on purpose, you have not localized the fault.

## Phase 5: localize the fault, layer by layer

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="Eight layers of one prediction from client to feedback, each with a typical failure: wrong units, timeout or retry storm, stale cache or missing key, imputation or tokenizer mismatch, GPU out of memory or wrong weights, threshold or business rule, silent fallback, wrong label logging.">
<defs><marker id="t485b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">One prediction, eight places to break</text>
<rect class="bx" x="16" y="36" width="196" height="32" rx="4"/><text x="28" y="57">client request</text><text class="s m" x="224" y="57">wrong units, stale app version</text>
<path class="ln" d="M40,68 V76" marker-end="url(#t485b)"/>
<rect class="bx" x="16" y="76" width="196" height="32" rx="4"/><text x="28" y="97">gateway / auth</text><text class="s m" x="224" y="97">4xx, timeout, retry storm</text>
<path class="ln" d="M40,108 V116" marker-end="url(#t485b)"/>
<rect class="bx" x="16" y="116" width="196" height="32" rx="4"/><text x="28" y="137">feature lookup</text><text class="s m" x="224" y="137">stale cache, missing key, join</text>
<path class="ln" d="M40,148 V156" marker-end="url(#t485b)"/>
<rect class="bxa" x="16" y="156" width="196" height="32" rx="4"/><text x="28" y="177">preprocessing</text><text class="s m" x="224" y="177">impute, scale, tokenize</text>
<path class="ln" d="M40,188 V196" marker-end="url(#t485b)"/>
<rect class="bxa" x="16" y="196" width="196" height="32" rx="4"/><text x="28" y="217">model inference</text><text class="s m" x="224" y="217">OOM, wrong weights, warmup</text>
<path class="ln" d="M40,228 V236" marker-end="url(#t485b)"/>
<rect class="bx" x="16" y="236" width="196" height="32" rx="4"/><text x="28" y="257">postprocessing</text><text class="s m" x="224" y="257">threshold, business rule</text>
<path class="ln" d="M40,268 V276" marker-end="url(#t485b)"/>
<rect class="bx" x="16" y="276" width="196" height="32" rx="4"/><text x="28" y="297">response</text><text class="s m" x="224" y="297">silent fallback used</text>
<path class="ln" d="M40,308 V316" marker-end="url(#t485b)"/>
<rect class="bxw" x="16" y="316" width="196" height="32" rx="4"/><text x="28" y="337">logged outcome</text><text class="s m" x="224" y="337">label joined wrong, feedback</text>
<text class="s m" x="16" y="376">Check the layer that changed, not the layer that is interesting.</text>
</svg>
<figcaption>The model is one layer in the middle. A wrong answer can enter at any layer and leave at any layer.</figcaption>
</figure>

### Data and features (check first)

- **Schema:** missing/renamed column, type change, new enum value, timezone change (TFDV's schema skew; https://www.tensorflow.org/tfx/tutorials/data_validation/tfdv_basic).
- **Feature skew:** training computes a feature one way, serving another (same source, different code path). TFDV calls this feature skew; Rules of ML calls it training-serving skew.
- **Distribution skew:** the live distribution moved away from training. Compare with the training reference, not only with yesterday.
- **Freshness:** the join used yesterday's partition, or the cache key expired and nobody refilled it. A stale feature can be perfectly valid-looking.
- **Coverage:** new users/categories have no features; the default (0, null, "unknown") is silently substituted.
- **Duplicates and volume:** a double-run of the pipeline doubles rows; a dropped run halves them. Row count per partition is a one-line check that catches a lot.
- **Units and scale:** cents vs dollars, seconds vs milliseconds, Celsius vs Fahrenheit.
- **Leakage and point-in-time correctness:** a feature computed with future data inflates offline metrics and then collapses online. Point-in-time joins and source-delay handling exist precisely for this (Azure: https://learn.microsoft.com/en-us/azure/machine-learning/offline-retrieval-point-in-time-join-concepts).
- **Labels:** delayed, censored, mis-joined, or generated by a rule that changed.

Data validation tools exist because these checks should be declarative and automatic, not remembered at 2 AM: TFDV (schema and skew), Great Expectations ("Expectations are a verifiable assertion about your data"; https://docs.greatexpectations.io/docs/core/define_expectations/create_an_expectation), and Deequ (constraints checked at scale; https://cdn.amazon.science/9f/b6/15099d504c54bec20ec6a6c2eb3d/deequ-data-quality-validation-for-machine-learning-pipelines.pdf).

### Serving and preprocessing

- Does the online preprocessing match training exactly? Same imputation value, same scaler parameters, same category mapping, same tokenizer, same truncation, same padding side?
- Is the feature order stable? A dict that became a list in a different order is a classic silent bug.
- Is the model version the one you think? Check the response metadata.
- Is a fallback being used silently? A fallback that returns a prior or a cached answer can look like a bad model.
- Timeouts and retries: a partial feature vector built after a timeout is worse than a clean error.
- Batch vs online: the offline job uses a different SQL join, a different time zone, or a different default.
- Resource pressure: GPU OOM, CPU throttling, queueing. Latency degradation can change behavior if there are timeouts or dynamic batching.

### Model and training

- Load the artifact and compare a few predictions with the serving output for the same input. If they differ, the problem is serving, not the model.
- Check the checkpoint: wrong run, wrong step, wrong adapter, wrong tokenizer directory.
- NaN/Inf in weights or activations; loss explosion; learning-rate schedule accidentally near zero.
- BatchNorm/dropout in train mode during eval, or the reverse.
- Label mapping shuffled between train and eval.
- Sequence length truncation: the model never sees the end of long inputs.
- Class imbalance and threshold: the ranking may be fine while the threshold is wrong.
- For LLMs: sampling parameters, system prompt version, context overflow, tool-call parsing, stop sequences.

### Evaluation itself

Sometimes the model did not get worse; the measurement did.

- Metric code changed (denominator, macro vs micro, tie handling, `sklearn` version).
- Label definition changed, or the label join started including pending cases.
- Test set leaked into training, or the eval set was regenerated with different difficulty.
- LLM-as-judge drift: the judge model was upgraded, the rubric changed, or the judge is sensitive to answer length/format.
- Dashboard query changed (filter, time zone, aggregation).
- The population changed: more hard examples now, same model.

Rule: before declaring a model regression, reproduce the metric with the old code on the old data, and the new code on the old data. If the metric moves with the code, it is an evaluation bug.

## Phase 6: statistical debugging

Once the fault is localized to a layer, statistics decides whether the signal is real and how big it is.

### Compare distributions, not means

A mean can stay flat while the distribution changes shape. Use:

- **KS test** for continuous features (sensitive to any difference in CDF).
- **Chi-square / G-test** for categorical counts.
- **PSI** for a single interpretable drift number (bin-based; threshold folklore 0.1 / 0.25).
- **Wasserstein distance** for an interpretable "how far in feature units".
- **Jensen-Shannon divergence** for a symmetric, finite version of KL.
- **MMD** with a kernel for multivariate or embedding drift; it comes with a proper two-sample test (Gretton: http://www.gatsby.ucl.ac.uk/~gretton/mmd/mmd.htm).

Evidently's implementation is a useful reference for defaults: per-column test selection by type, 0.95 confidence, 0.1 distance threshold for large data (https://docs.evidentlyai.com/metrics/explainer_drift).

### Uncertainty, multiple comparisons, and peeking

- Report confidence intervals, not just point estimates. A drop from 0.78 to 0.76 on 200 examples may be noise.
- If you slice 30 ways, one slice will look significant at p < 0.05 by chance. Correct for multiple comparisons (Bonferroni or Benjamini-Hochberg) or treat slices as exploratory and confirm on fresh data.
- Do not peek at an A/B test and stop when it looks good. Sequential testing or a pre-registered horizon is required. The long read's A/B section covers the peeking problem; the same logic applies to incident dashboards.
- With huge n, everything is "significant". Always pair significance with an effect size that matters to the product.

### Performance when labels are missing

- **Proxy metrics:** input drift, prediction drift, confidence distribution, share of abstentions, business leading indicators.
- **CBPE (confidence-based performance estimation):** estimate accuracy from calibrated confidence. It assumes the calibration relationship still holds; it works under covariate shift and breaks under concept drift, where the model stays confident while being wrong (NannyML: https://nannyml.readthedocs.io/en/main/how_it_works/performance_estimation.html).
- **Calibration checks:** reliability diagram and ECE. Modern neural nets are often poorly calibrated, and temperature scaling is a cheap fix (Guo et al.: http://proceedings.mlr.press/v70/guo17a.html). If calibration moved, every threshold-based decision moved with it.
- **Selective prediction:** accuracy on the accepted set and coverage. If the model started abstaining more, accuracy can rise while user value falls.
- **Delayed-label backfill:** when labels arrive, attribute them to the prediction time, not to the label time, or the incident moves to the wrong window.

### Beware the seductive explanation

- **Confounding:** a holiday, a campaign, a competitor, a pricing change.
- **Selection:** only labeled cases are evaluated, and labels are more likely for disputed cases.
- **Survivorship:** the worst predictions are removed from the dataset by an upstream filter.
- **Regression to the mean:** an extreme week is followed by a less extreme one with no intervention.
- **Novelty:** a new model gets more attention/clicks because it is new.

The cure is the same each time: a control group, a pre-period, or an explicit causal design.

## Phase 7: tooling that makes the investigation possible

### Logs: one structured record per prediction

Log at least: request ID, timestamp, model name/version, feature vector or hash, raw score, threshold, final decision, abstention/fallback flag, latency per stage, experiment variant, user/tenant hash (not PII), and the prompt/response metadata for LLMs.

The feature vector is the debugging artifact. Without it you cannot reproduce; with a hash plus a queryable store you can find the record without storing everything forever.

### Metrics: histograms and slices, not averages

Prometheus's own guidance: averages hide tails; use histograms for latency (buckets chosen for the expected range), summaries only when you know the quantiles in advance, and native histograms when available (https://prometheus.io/docs/practices/histograms/). Track per-model-version and per-slice series, or you will be unable to attribute a change during a canary.

### Traces: follow one request across stages

Distributed tracing (Dapper: https://research.google.com/archive/papers/dapper-2010-1.pdf) gives you a waterfall for a single prediction: gateway → feature lookup → preprocess → inference → postprocess → response. When the complaint is "slow", the trace says which span. When the complaint is "wrong", the trace says which stage produced the value.

OpenTelemetry now defines GenAI semantic conventions for LLM spans (operation name, provider, model, token usage), which makes LLM calls first-class spans rather than logs with strings (OpenTelemetry: https://opentelemetry.io/docs/specs/semconv/gen-ai/). Langfuse and LangSmith build the same idea into LLM-specific views: traces, sessions, prompt versions, scores and evals (Langfuse: https://langfuse.com/docs; LangSmith: https://docs.langchain.com/langsmith/observability).

### Lineage and the model registry

The question "which data trained this artifact?" should be a query, not an archaeology project. Minimum viable lineage: model version → training dataset snapshot → feature definitions → code commit → pipeline run → deploy. Without it, a rollback is a guess and a root cause stops at "the model got worse".

### Dashboards that answer questions

A good incident dashboard answers, in one screen: is it up? is it fast? is it right? who is affected? what changed? Put the version, the slice selector, the deploy markers and the data freshness on the same time axis. A wall of 40 charts is not observability.

## Phase 8: LLM-specific debugging

LLM systems add new failure modes on top of everything above:

- **Nondeterminism:** temperature, sampling, GPU kernels, and dynamic batching mean the same input can give different outputs. Measure the variance before calling a difference a regression.
- **Prompt sensitivity:** a whitespace change, a system-prompt edit, a new tool schema, or a different context order changes behavior. Version prompts like code and log the version with every call.
- **Tokenization and context:** truncation, context overflow, stop sequences, special tokens, chat template mismatch between training and inference.
- **Retrieval (RAG):** the answer can be wrong because the document was never retrieved, was retrieved but ranked low, was chunked badly, was stale in the index, or was embedded with a different embedding model than the query. Debug retrieval separately from generation: measure recall@k of the retriever on the failing questions first.
- **Tool calls and agents:** malformed arguments, wrong tool, loop, timeout, partial state. Trace each step, not just the final answer.
- **Judge drift:** if your quality metric is LLM-as-judge, the judge is part of the production system. Pin its model and rubric, calibrate it against human labels, and re-check when it changes.
- **Safety and cost:** prompt injection, data exfiltration, runaway token spend, latency from long chains.

The debugging discipline is unchanged: contain (disable the feature or route to a safe model), scope (which prompt version, which retrieval index, which tenant), reproduce (exact prompt, documents, parameters), localize (retrieval vs generation vs postprocessing), and verify.

## Phase 9: root cause without storytelling

### Five Whys, used honestly

Toyoda's technique: start from the problem, ask "why?" five times, and stop when you reach something you can act on (https://link.springer.com/chapter/10.1007/978-981-10-0983-9_32). It is a thinking aid, not a proof. Two failure modes:

- **Stopping too early:** "human error" is never the root cause. Why was the action possible? Why was it not caught?
- **Stopping too late:** "capitalism" or "the model is complex" is not actionable. The last why should be a system change you can make.

For ML, a better chain often looks like: accuracy dropped → mobile features were null → the mobile SDK sent a new field name → the schema had no contract → the pipeline silently defaulted to zero → no alert on null-rate for a top feature → no canary on feature schema. The actionable causes are the last three, not the first.

### Differential debugging and bisection

- Bisect **time**: which deploy between good and bad?
- Bisect **data**: which date partition, which source, which shard?
- Bisect **features**: remove/permute one feature at a time; delta-debugging minimizes a failing input while preserving the failure (Zeller: https://www.st.cs.uni-saarland.de/dd).
- Bisect **code**: `git bisect` between the last known-good and the bad commit, with a reproducible check.
- Bisect **population**: which segment, which tenant, which device?

Each bisection halves the search space. It beats intuition because it cannot be seduced by a plausible story.

### Keep a hypothesis ledger

For each hypothesis write: statement, prediction, test, result, verdict. It prevents the classic incident failure where three people are each debugging a different theory and nobody notices that two were already refuted. It also gives the postmortem its timeline for free.

## Phase 10: mitigation, then the real fix

Short-term mitigation is about user harm: rollback, fallback, threshold change, disable, manual review, backfill.

The real fix depends on the diagnosis:

| Diagnosis | Durable fix |
|---|---|
| Upstream schema changed | data contract, schema validation, consumer-driven tests |
| Stale features | freshness SLI, cache invalidation, watermark checks |
| Serving skew | shared preprocessing code, parity tests, logged serving features |
| Concept drift | retrain on recent data, recalibrate, shorten window |
| Covariate shift | collect data for the new region, retrain, or gate the model |
| Prior shift | recalibrate thresholds, do not retrain blindly |
| Label bug | point-in-time joins, label audits, delayed-label reconciliation |
| Eval bug | golden set, eval code tests, pinned judge |
| Capacity | autoscaling, batching, quantization, admission control |
| Bad release process | canary, shadow, automated rollback on SLO burn |

Retraining is not a universal fix. If the problem is a broken join, retraining on broken data teaches the model the bug. Fix the data first, then retrain, then verify.

## Phase 11: verify the fix like you mean it

A fix is a claim; verify it on the same evidence that defined the problem:

1. Re-run the failing slice and the aggregate metric.
2. Confirm the metric returns to the pre-incident baseline (not just "better than during the incident").
3. Check guardrails: latency, cost, fairness, abstention, safety.
4. Canary or shadow before full rollout, with the same per-version breakdown that found the issue.
5. Confirm no new segment regressed: the fix for mobile may break desktop.
6. Backfill and re-check historical data if the bad period is already in training sets.
7. Keep the monitor that would have caught it; verify the alert fires on a replayed bad window.

This is the ML version of "measure the artifact, not the code". The repo's verification skill says the same thing: prove the promised result on real data before saying done.

## Phase 12: postmortem and prevention

Google's postmortem goals: document the incident, understand all contributing causes, and put effective preventive actions in place (https://sre.google/sre-book/postmortem-culture/). Blameless does not mean consequence-free; it means the analysis targets systems and information flow, not individuals.

A useful ML postmortem template:

- **Impact:** users, revenue, error budget, affected slices, duration.
- **Timeline:** first bad event, detection, declaration, containment, resolution, all with timestamps and sources.
- **Detection:** what alerted, what did not, how long the gap was.
- **Contributing causes:** data, model, serving, evaluation, process, each with evidence.
- **What went well / what went badly / where we got lucky.**
- **Action items:** each with owner, priority, and a verifiable done condition (a test, an alert, a contract, a runbook step).

Good preventive actions are specific: add a non-null check on a top feature, add a canary on the feature pipeline, pin the tokenizer version in the serving image, add a parity test between batch and online preprocessing, add a slice to the weekly quality report. "Be more careful" is not an action item.

The ML Test Score rubric is a good way to check whether the system is getting more production-ready rather than just less unlucky: 28 tests across four sections (data, model, infrastructure, monitoring), scored by the minimum across sections (Breck et al.: https://research.google.com/pubs/archive/45742.pdf).

## Case studies: what a real incident looks like

### Zillow Offers (2021)

Zillow's iBuying arm made offers on homes based on price forecasts, then tried to resell. When home prices kept rising, the model's forecasts were wrong in a way the business had not bounded. The Q3 2021 shareholder letter announced the wind-down of Zillow Offers and a reduction of roughly 25% of the workforce, and admitted: "We have been unable to accurately forecast future home prices at different times in both directions by much more than we modeled as possible", with unit economics swinging about 1,200 basis points from Q2 to an expected −500 to −700 basis points in Q4 2021 (Zillow: https://www.sec.gov/Archives/edgar/data/1617640/000161764021000085/exhibit993.htm). The lesson for debugging: the model metric was not the business metric; forecast error translated into inventory risk, and the feedback loop (buy high, sell into a market that moves) is a system property, not a model property.

### Amazon recruiting (2018)

A resume-ranking model trained on a decade of mostly male resumes learned to prefer male candidates and penalized words like "women's" and women's colleges. Amazon scrapped the project (Reuters via MIT Technology Review: https://www.technologyreview.com/2018/10/10/139858/amazon-ditched-ai-recruitment-software-because-it-was-biased-against-women). The fault was not a bug in the code; it was a label/proxy problem: the historical hiring decision was treated as ground truth. Debugging must include "what is the target actually measuring?"

### Apple Card (2019–2021)

Complaints alleged that women received lower credit limits than men with similar finances. NYDFS investigated and, after reviewing data and interviewing consumers, found no evidence of deliberate or disparate-impact discrimination in underwriting, while noting deficiencies in transparency and customer communication (NYDFS: https://www.dfs.ny.gov/reports_and_publications/202103_report_apple_card_investigation). The debugging lesson is subtle: "the model is unfair" is a hypothesis that must be tested against data, and "the model is fair" is not the same as "users can understand the decision". Both matter.

### Robodebt (Australia, 2016–2020)

An automated debt-recovery scheme compared welfare recipients' reported fortnightly income with annualized ATO income data, using averaging that did not match how welfare is actually reported. The Royal Commission found the scheme unlawful and recommended monitoring automated decision-making for fairness and impact (Royal Commission: https://robodebt.royalcommission.gov.au/system/files/2023-09/rrc-accessible-full-report.PDF). The fault was a semantic mismatch between two data definitions plus a process that treated generated debts as facts. It is the canonical example of a data join, not a model, causing harm at scale.

## The one-page checklist

**In the first 15 minutes**

1. Is production healthy? errors, latency, pods, GPU, disk.
2. Is the right model serving? version from the response, not the YAML.
3. What changed in the last 72 hours? deploys, flags, data runs, vendor, traffic.
4. Contain: rollback / disable / fallback. Preserve logs and versions.
5. Declare an incident and write the timeline doc.
6. Pull in a second person if the blast radius is unclear.

**In the first hour**

7. Slice the metric: version, device, region, cohort, input bucket, time.
8. Compare bad vs good window, and bad vs control.
9. Check data first: schema, nulls, ranges, freshness, volume, coverage, units.
10. Check the serving path: preprocessing parity, feature order, fallback, version.
11. Find the change point and overlay changes.
12. Reproduce with logged inputs, pinned environment.
13. Write hypotheses with predictions; bisect time, data, features, population.

**Before closing**

14. Fix the data/model/serving cause, not just the symptom.
15. Verify on the failing slice + aggregate + guardrails.
16. Canary or shadow the fix.
17. Postmortem with owners and verifiable action items.
18. Add the check that would have caught it earlier.

## Recall

1. Why do you contain before you diagnose?
2. You have a metric drop but no labels. Which three signals do you reach for, and what assumption does CBPE make?
3. Overall accuracy fell, but every segment's accuracy is flat. What is the likely explanation?
4. What must you log at prediction time to make reproduction possible?
5. Why is "the deploy at 7:45" not yet a root cause?
6. When is retraining the wrong fix?

<details><summary>Answers</summary>

1. Because users are still being harmed while you investigate, and because a stabilized system is easier to measure. SRE practice is to stop the bleeding, restore service, and preserve evidence first.
2. Input drift (KS/PSI/MMD), prediction/confidence distribution, and business leading indicators. CBPE assumes calibrated probabilities and that the calibration relationship still holds; it breaks under concept drift.
3. Simpson's paradox / population mix shift: a harder segment became a larger share of traffic. Check segment shares alongside segment metrics.
4. Request ID, model version, the exact feature vector (or a hash plus a queryable store), raw score, threshold, decision, latency breakdown, and experiment/fallback flags.
5. A time correlation is only a hypothesis. You still need differential evidence, dose-response, or reversal on rollback to establish causation.
6. When the cause is a data or serving bug, an evaluation bug, a prior-shift that needs recalibration, or concept drift that needs a different window. Retraining on broken data learns the bug.

</details>

## Key facts

- Most ML incidents are data/serving/infrastructure problems, not a sudden change in the model; check the cheap layers first.
- Silent failures return valid outputs, so you need quality signals (drift, proxies, delayed labels, business metrics), not just uptime.
- Containment precedes diagnosis; preserve the model version, feature vectors, and time window before changing anything.
- Aggregate metrics hide failing slices; always break down by version, segment, input bucket, and time.
- Reproduction requires pinned artifacts *and* logged serving-time features (Rules of ML #29).
- Drift is a symptom, not a diagnosis: data quality, schema skew, concept drift and prior shift need different fixes.
- A fix is verified only when the same failing slice and the guardrails pass, ideally in canary or shadow.
- Blameless postmortems with verifiable action items are how one incident becomes a permanent improvement.
