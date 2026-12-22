# 477 — The Silent Failure Problem

**Part:** 12 MLOps
**Section:** Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A **silent failure** is a model that keeps answering while its answers stop being right. The endpoint returns 200 OK, the JSON parses, latency is flat, the uptime dashboard is green — and the thing the model exists for quietly stops happening. There is no stack trace for "the world changed and the model did not notice", no exception for "this feature table is three days stale", no HTTP 500 for "we are recommending winter coats in July".

The asymmetry is the whole topic. Ordinary software usually announces its failures: a crash, a non-200, a timeout, a log line, a queue that stops draining. An ML system's output space stays *valid* no matter how wrong it is. A classifier still returns one of its classes, a regressor still returns a number, a ranker still returns a list. Correctness is a statistical property of a stream of predictions measured against a distribution that moves underneath it — not a property of any single response. So the monitoring question changes from **"is it up?"** to **"is it still right, and would I know if it stopped being right?"**

Three things make the second question hard:

1. **Correctness needs labels, and labels arrive late or never.** A click is minutes away, a chargeback is weeks away, a medical outcome can be years away.
2. **The world moves.** Inputs drift (new users, new devices, a pandemic), the relationship between inputs and outcomes drifts, and the mix of outcomes drifts. These are different failures and need different detectors.
3. **The model is the smallest part of the system.** Upstream pipelines, feature code, joins, dependencies and serving code can change under it. Sculley et al. call this the CACE principle: **C**hanging **A**nything **C**hanges **E**verything.

Monitoring is how you find out. Observability is what lets you find out *why*.

## Deep reads

### Google SRE: the four golden signals are the floor, not the ceiling

**URL:** https://sre.google/sre-book/monitoring-distributed-systems/

- "The four golden signals of monitoring are latency, traffic, errors, and saturation. If you can only measure four metrics of your user-facing system, focus on these four."
- Errors are defined broadly: "The rate of requests that fail, either explicitly (e.g., HTTP 500s), implicitly (for example, an HTTP 200 success response, but coupled with the wrong content), or by policy (for example, 'If you committed to one-second response times, any request over one second is an error')."
- The book draws the line that organises every monitoring discussion: "Symptoms Versus Causes — Your monitoring system should address two questions: what's broken, and why?"
- "Black-box monitoring: Testing externally visible behavior as a user would see it." White-box monitoring inspects the innards (logs, internal endpoints, JVM profiling, and so on).

The 200-with-wrong-content case is the hook the whole topic hangs on: even the canonical "classic" monitoring taxonomy admits that an HTTP status code cannot express all failure modes. ML is the extreme case where *most* failures are of exactly that kind. Note also that the golden signals describe the serving layer; they say nothing about whether the model is still accurate.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: a classic service's error-rate chart spikes and an alert fires. Bottom: an ML model's error rate stays flat and all uptime checks pass while its accuracy slowly decays from 78 percent to 61 percent, with no alert.">
<text class="h" x="16" y="22">Same green dashboard, two different failures</text>
<text class="s m" x="16" y="46">classic service</text>
<path class="gr" d="M16,144 H464"/>
<path class="gr" d="M16,72 V144"/>
<text class="s m" x="16" y="66">error rate</text>
<path class="lw" d="M16,138 H120 L128,82 L140,132 L160,138 H464"/>
<text class="s wa" x="166" y="78">spike → page fires</text>
<text class="s m" x="16" y="162">minutes</text>
<path class="gr dash" d="M16,180 H464"/>
<text class="s m" x="16" y="204">ML model</text>
<text class="s ok" x="464" y="204" text-anchor="end">uptime checks: all green</text>
<path class="gr" d="M16,286 H464"/>
<path class="gr" d="M16,222 V286"/>
<text class="s m" x="16" y="216">error rate / accuracy</text>
<path class="lo" d="M16,276 H464"/>
<path class="lw" d="M16,232 C150,232 320,250 464,266"/>
<text class="s wa" x="200" y="224">accuracy decays</text>
<text class="s m" x="16" y="304">days</text>
<text class="s m" x="464" y="304" text-anchor="end">green: error rate · orange: accuracy</text>
</svg>
<figcaption>A broken model still returns 200 OK; the error rate stays flat while accuracy decays underneath it.</figcaption>
</figure>

### The ML Test Score: seven monitoring tests

**URL:** https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45742.pdf

Breck et al. present "28 specific tests and monitoring needs" for ML production readiness, grouped into Data, Model, Infrastructure and Monitoring. The 7 monitoring tests (Table IV):

1. Dependency changes result in notification.
2. Data invariants hold for inputs.
3. Training and serving are not skewed.
4. Models are not too stale.
5. Models are numerically stable.
6. Computing performance has not regressed.
7. Prediction quality has not regressed.

The details are what make them useful:

- **Monitor 1** is not a metric but a process: subscribe to dependency announcement lists, and make sure the dependent team knows you use their data. A dependency can change a feature's *meaning* without producing values "strange enough to trigger other monitoring".
- **Monitor 2** validates inputs against the schema from the Data tests. "In practice, careful tuning of alerting thresholds is needed to achieve a useful balance between false positive and false negative rates to ensure these alerts remain useful and actionable."
- **Monitor 3** compares feature values computed on the training path with values logged from real serving traffic. Important metrics: the number of features exhibiting skew, and the number of examples exhibiting skew per feature.
- **Monitor 4** tracks the age of the model in production *and* the age of the model at each pipeline stage, so a stall is localised. Feature tables (top-n lists and the like) can themselves go stale.
- **Monitor 5**: "Explicitly monitor the initial occurrence of any NaNs or infinities", plus plausible bounds on weights and the fraction of dead ReLU units.
- **Monitor 6** watches training speed, serving latency, throughput and RAM for "dramatic or slow-leak regressions", sliced by code, data and model version.
- **Monitor 7** is the real one: prediction quality on served data. Validation data is always older than live data, and labels may be unknown, so the paper lists options: measure statistical bias of predictions per slice, use labels that arrive quickly, and periodically have humans annotate a sample of logged serving inputs.

Scoring is half a point for a manual test, a full point for an automated one; the final score is the **minimum** across the four areas, because a hole in any area matters. The interpretation table puts (3, 5] at "strong levels of automated testing and monitoring, appropriate for mission-critical systems".

The lesson: monitoring is a *set* of independent checks, and the weakest area sets your real readiness.

### Hidden Technical Debt and Rules of ML: the pipeline is part of the model

**URLs:** https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html · https://developers.google.com/machine-learning/guides/rules-of-ml

Sculley et al.'s *Hidden Technical Debt in Machine Learning Systems* is the source of the picture everyone quotes: in a real ML system, the learned model is a small box surrounded by data collection, verification, feature extraction, process management, serving infrastructure, monitoring and configuration. Its named debts are the ones monitoring has to cover: **glue code**, **pipeline jungles**, **dead experimental code paths**, **configuration debt**, and the **CACE principle**.

Zinkevich's *Rules of ML* turns that into practice for training/serving skew:

- "Rule #29: The best way to make sure that you train like you serve is to save the set of features used at serving time, and then pipe those features to a log to use them at training time."
- "Rule #31: Beware that if you join data from a table at training and serving time, the data in the table may change."
- "Rule #32: Re-use code between your training pipeline and your serving pipeline whenever possible."

The operational consequence: log the serving features, and compare them with the training computation. Without that log you cannot even detect the skew, let alone explain it.

### Data validation: the schema is the first monitor

**URL:** https://www.tensorflow.org/tfx/data_validation/get_started · https://mlsys.org/Conferences/2019/doc/2019/167.pdf

TFDV (TensorFlow Data Validation) "can analyze training and serving data to: compute descriptive statistics, infer a schema, detect data anomalies". The schema captures expected features, types, valency, presence and domains: "the schema describes the expectations for 'correct' data". Validation is then a stream of comparisons against it, with anomaly types for schema mismatches, training/serving skew and drift.

Breck et al.'s *Data Validation for Machine Learning* (MLSys 2019) explains the design and is worth reading for two experiments:

- **Training-serving skew has three shapes:** *feature skew* (the same feature computed differently on the two paths, often because a developer changed one path only), *distribution skew* (the distributions differ, e.g. a flawed sampling scheme), and *scoring/serving skew* (the serving side scores differently from training). "Time travel" is a lovely concrete cause: a feature queried from a live database at training time includes clicks that had not happened yet when the impression was served.
- **Why not just use a p-value?** On 100M points from N(0,1) with 10K points (0.01%) replaced by N(0,2), a chi-square test at 1% fired in 7 of 10 trials even though the change is negligible to a human. Because test-statistic variance is inversely related to sample size, large data makes every tiny difference "significant". Their answer is L-infinity distance between distributions, `max_i |p_i − q_i|`: it reads as "the largest change in probability for a value", is directly interpretable, and names a culprit value ("if the highest change is at value −1, maybe a backend is emitting a default").

That is the single most transferable lesson in this topic: **at production sample sizes, statistical significance is not practical significance.** Prefer effect sizes, tune thresholds against the false-positive rate you can live with, and make the alert name a culprit.

### The four artifacts: what actually changes in an ML system

**URL:** https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html

Chip Huyen frames it as expectations: "A failure happens when one or more expectations of the system is violated." Classic software has operational expectations (latency, throughput); "For an ML system, we care about both its operational metrics and its ML performance metrics."

She groups ML-specific metrics around four artifacts to monitor:

1. **Accuracy-related metrics** (the outcome you care about, when labels exist),
2. **Predictions** (the cheapest proxy; distribution, volume, class mix),
3. **Features** (how the model sees the world),
4. **Raw inputs** (the least specific but earliest signal: schema, ranges, missingness).

The ordering matters: raw inputs change first (upstream world), features next, predictions next, accuracy last. Each layer is a wider net that fires earlier but is less precise about impact. Monitoring is the art of choosing which layer to alert on and which to merely record.

### Governance: ongoing monitoring is part of model validation

**URLs:** https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm · https://artificialintelligenceact.eu/article/72/

SR 11-7 (Federal Reserve / OCC, 2011) defines model risk as "the potential for adverse consequences from decisions based on incorrect or misused model outputs and reports", and lists three core elements of validation:

- **Evaluation of Conceptual Soundness**
- **Ongoing Monitoring** — "done to confirm that the model is appropriately implemented and is being used and performing as intended … evaluate whether changes in products, exposures, activities, clients, or market conditions necessitate adjustment, redevelopment, or replacement of the model"
- **Outcomes Analysis** (back-testing against actual outcomes)

This is the banking-regulation version of the same point: monitoring is not a dashboard, it is evidence that the model still fits its purpose. The EU AI Act's Article 72 adds post-market monitoring for high-risk systems: providers must establish and document a monitoring system, collect and review performance data, and feed it back into the risk management system; Article 73 adds serious-incident reporting, and Article 15 requires accuracy, robustness and cybersecurity. Whatever one thinks of the regulation, it codifies the same engineering: keep the evidence, review it, and act on it.

### The metric pyramid and the drift vocabulary

**URLs:** https://www.evidentlyai.com/ml-in-production/model-monitoring · https://www.evidentlyai.com/blog/ml-monitoring-metrics

Evidently's framing is a pyramid over four "components" of an ML system: the software, the flowing data, the model, and the business reason for it. At the bottom: data quality. Then data drift and prediction drift. Then model quality (when labels exist). At the top: business KPIs. A monitoring strategy picks the highest layer it can actually measure and fills the gap with the layers below.

Two details matter for silent failures:

- **Ground-truth delay:** "When there is a long lag between prediction and feedback, you cannot calculate the quality itself. You might need to monitor proxy metrics such as data and prediction drift."
- **Feedback loops:** "The model might itself influence reality. For example, the recommendation system affects what users see and click on." The model changes the distribution it is later evaluated on, so a naive offline/A-B comparison can be self-confirming.

Drift vocabulary (details in 478): **covariate shift** = P(X) changes while P(Y|X) stays; **concept drift** = P(Y|X) changes; **prior probability / label shift** = P(Y) changes. Each implies a different detector and a different remedy, which is why "drift" alone is not a useful alert.

### Performance estimation without labels

**URL:** https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html

NannyML documents two ways to estimate a model's performance when labels have not arrived:

- **CBPE (Confidence-Based Performance Estimation)** for classifiers: use the model's calibrated probabilities to estimate the confusion-matrix elements, then any metric. Assumptions: the model returns well-calibrated probabilities (or scores that can be calibrated), the predicted scores are on the same scale as training, and the relationship P(Y|X) is unchanged. "CBPE will handle covariate shift well" but it does not cope with concept drift.
- **DLE (Direct Loss Estimation)** for regression: train a "nanny model" that estimates the loss of the monitored model for each observation.

The honest reading: these are **estimates with assumptions**, not labels. They fill the gap between "I see nothing" and "I see the real metric", and they must be validated against real labels whenever those arrive. In particular CBPE is exactly wrong in the case concept drift makes dangerous: if P(Y|X) changes, the confidence is no longer a valid predictor of correctness.

### The drift statistics

**URLs:** https://www.evidentlyai.com/blog/data-drift-detection-large-datasets · https://www.itl.nist.gov/div898/handbook/eda/section3/eda35g.htm · https://jmlr.org/papers/v13/gretton12a.html · https://mlmonitoring.report/posts/population-stability-index-explained/

- **Kolmogorov–Smirnov (KS)**, two-sample: the maximum gap between empirical CDFs. Great for continuous 1-D data, sensitive to any difference including the tails, and its p-value collapses with sample size (with 1M rows every trivial shift is "significant").
- **Chi-square**: compare observed and expected bin counts. Categorical/binned data; sensitive to binning and sample size.
- **PSI (Population Stability Index)**: bin both samples, then `Σ (actual% − expected%) × ln(actual% / expected%)`. Symmetric, non-negative, unbounded, no labels needed. The conventional bands: "Below 0.1 is conventionally stable, 0.1 to 0.25 is a moderate shift, and 0.25 or more is significant" — a credit-scorecard convention, not a law: "Published bands vary. Fiddler's upper band starts above 0.2."
- **KL divergence** `Σ p log(p/q)`: asymmetric, unbounded, undefined when q has zeros. **JS divergence** symmetrises and bounds it; with log base 2 the JS *distance* (square root) lies in [0, 1]. Vertex AI, for example, uses Jensen–Shannon divergence for numerical features and L-infinity for categorical ones.
- **Wasserstein (earth mover's) distance**: how much mass must move, in the units of the data. Intuitive for numeric shifts; scale-dependent.
- **MMD (maximum mean discrepancy)**: embed both samples in a reproducing-kernel Hilbert space and measure the distance between mean embeddings; with a characteristic kernel it detects any difference given enough samples, works for multivariate data and embeddings, and needs no density estimate (Gretton et al., *A Kernel Two-Sample Test*, JMLR 2012).
- **L-infinity**: the largest per-value probability gap. Interpretable, names a culprit, and (per the TFDV experiment) far more stable than chi-square at huge sample sizes.

Evidently's comparison of PSI, KS, Wasserstein, KL and JS on multimodal, right-tailed and categorical features is a good empirical tour: there is no universal winner, and the methods disagree about *which* shift is big.

## The layered map: what to monitor

No single metric covers a model. The useful mental model is a stack, from the business outcome down to the machine, where each layer answers a different question and needs different evidence.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="A six-layer stack, from serving and infrastructure at the bottom through data, features, predictions and model performance to business outcomes at the top. Lower layers detect earlier and point at causes; upper layers prove impact. Only model performance needs labels.">
<defs><marker id="r477b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">What to monitor: six layers</text>
<text class="s m" x="16" y="46">impact</text>
<text class="s m" x="16" y="374">root cause</text>
<path class="gr dash" d="M44,54 V366"/>
<rect class="bxo" x="64" y="44" width="400" height="46" rx="6"/>
<text x="78" y="64">Business outcomes</text>
<text class="s m" x="78" y="81">conversion, revenue, cost, retention</text>
<rect class="bxa" x="64" y="100" width="400" height="46" rx="6"/>
<text x="78" y="120">Model performance</text>
<text class="s m" x="78" y="137">accuracy, AUC, MAE, per slice, bias</text>
<text class="s wa" x="452" y="120" text-anchor="end">needs labels</text>
<rect class="bx" x="64" y="156" width="400" height="46" rx="6"/>
<text x="78" y="176">Predictions</text>
<text class="s m" x="78" y="193">score drift, class mix, calibration</text>
<rect class="bx" x="64" y="212" width="400" height="46" rx="6"/>
<text x="78" y="232">Features</text>
<text class="s m" x="78" y="249">skew, missing, range, importance</text>
<rect class="bx" x="64" y="268" width="400" height="46" rx="6"/>
<text x="78" y="288">Data &amp; inputs</text>
<text class="s m" x="78" y="305">schema, freshness, volume, drift</text>
<rect class="bx" x="64" y="324" width="400" height="46" rx="6"/>
<text x="78" y="344">Serving &amp; infrastructure</text>
<text class="s m" x="78" y="361">latency, errors, saturation, version</text>
</svg>
<figcaption>Lower layers fire earlier and point at causes; upper layers prove the damage. Only the performance layer needs labels.</figcaption>
</figure>

| Layer | What you watch | Example signals | The failure it catches | Labels? |
|---|---|---|---|---|
| Serving & infra | requests, latency, errors, saturation | p50/p95/p99, 5xx rate, GPU util, queue depth, OOM | outage, overload, serving regression | no |
| Data & inputs | schema, invariants, freshness, volume, distribution, lineage | row count, max timestamp, null %, PSI/KS per column, schema diff | broken pipeline, upstream change, stale table, bad join | no |
| Features | training/serving skew, coverage, defaults, missingness | skew counts per feature, % default values, feature drift | time travel, divergent code paths, feature-store lag | no |
| Predictions | score distribution, class mix, confidence, calibration | PSI of scores, mean score, ECE, per-segment mix | input changed, model changed, scoring bug | no |
| Model performance | accuracy, P/R, F1, AUC, MAE, slices, fairness, calibration | weekly accuracy, slice gaps, calibration error | real quality decay, bias, overfit to old world | yes, delayed |
| Business | the KPI the model exists for | conversion, revenue, cost per prediction, override rate | model no longer useful, bad integration, feedback loop | outcome data |
| Pipeline & assets | job health, model age, dependency versions, numerics | last successful train, model age, NaN count, loss | stale model, dependency break, silent training bug | no |
| Governance | inventory, approvals, audit trail, incidents | signed-off versions, validation evidence | regulatory / process failure | n/a |
| LLM application | tokens, cost, latency, quality evals, retrieval | TTFT, tokens/request, refusal rate, eval score, judge agreement | provider model swap, prompt drift, index staleness | evals |

### Serving and infrastructure: what the golden signals miss

The four golden signals are the minimum for the serving layer, and the USE method (Brendan Gregg) is the complement for resources: "For every resource, check utilization, saturation, and errors." Utilization is how busy it is, saturation is how much work is queued that it cannot serve, errors is the count of failures. Saturation is the one people forget: GPU utilization can read 100% while requests queue for seconds.

Prometheus's instrumentation guidance is the practical footnote: metrics are counters, gauges, histograms and summaries; label cardinality multiplies storage and query cost, so keep labelsets small and put high-cardinality dimensions (user id, request id) in logs or traces, not metric labels. Slicing latency by model version is cheap and valuable; slicing it by user id is a cardinality bomb.

What to add beyond the golden signals for ML serving:

- **Model version** as a label on every metric (latency, error rate, score distribution) so a bad deploy is visible as a version change.
- **Business-level request outcomes**: not just 200, but "returned a prediction", "returned a fallback", "returned an empty list".
- **Input validation at the edge**: malformed, out-of-range, or missing-field requests are the serving-side version of data invariants.

### Data and inputs: the first line of defence

The ML Test Score puts data invariants ahead of everything else because "analyzing and comparing data sets is the first line of defense for detecting problems where the world is changing in ways that can confuse an ML system".

The data-observability vocabulary gives five pillars:

- **Freshness** — is the data current? (age of the newest row vs expected cadence)
- **Volume** — is the expected amount there? (row counts, file counts, partition completeness)
- **Schema** — is the shape what downstream code assumes? (types, columns, nullability)
- **Distribution** — do values look like the reference? (nulls, ranges, categories, PSI/KS)
- **Lineage** — where did it come from, and what else uses it? (so you can find the blast radius)

Freshness and volume catch most pipeline breaks within minutes; distribution catches semantic changes that keep the shape intact (an upstream system starts emitting `-1` for missing values, a currency changes from USD to cents, a join silently multiplies rows). Lineage is what makes an alert actionable: it tells you which model and which dashboard downstream are now wrong.

The schema is the cheapest contract you can write. TFDV infers one from training data, you review it, and validation then catches both "the column disappeared" and "the column now has values outside its domain".

### Features: the skew layer

Training/serving skew is the canonical silent failure because the offline evaluation is honest and the online system is different. Detection requires logging a sample of serving features and comparing them with the training computation for the same examples (Rules of ML #29, #32; ML Test Score Monitor 3). The useful metrics:

- number of features exhibiting skew,
- number of examples exhibiting skew per feature,
- the fraction of values that are defaults or sentinels,
- the fraction of missing values per feature,
- feature drift against the training reference.

Feature stores exist partly to make this structural: one definition computes both paths. But a feature store does not remove time travel (a point-in-time join does) or the possibility that the stored feature itself is stale.

### Predictions: the cheapest proxy

Prediction drift is the first proxy for quality: if the distribution of scores or classes suddenly changes, something upstream did. It needs no labels, it is fast, and it is sensitive. It is also *ambiguous*: a shift can be good (more high-intent users) or bad (a broken feature). Treat it as a pointer to investigate, not as a verdict.

Calibration is the other half: does a score of 0.9 mean 90%? Guo et al. (*On Calibration of Modern Neural Networks*) showed modern deep networks are often miscalibrated and that temperature scaling is a cheap fix. Track calibration (reliability curves, ECE) whenever the score is used as a probability, because a model can stay accurate while becoming overconfident.

### Performance: the metric that matters, when it arrives

All other layers are proxies for this one. The measurement problem is the label lag, and the design questions are:

- What is the label? When does it arrive? Is the label itself delayed by a pipeline (and is that pipeline monitored)?
- What slices matter? Aggregate accuracy can be flat while a segment (new users, one geography, one class) collapses. The ML Test Score's Monitor 7 explicitly suggests measuring statistical bias in predictions per slice.
- Is the label the true outcome or a censored/biased version of it? (Only clicks on shown items can be observed; the model's own choices censor the data.)
- What is the reference? Launch-time quality, a rolling window, or the previous model version?

If labels exist, plot quality over time with the same tools as any time series, and alert on both step changes and slow leaks (Monitor 7 again).

### Business: the reason the system exists

The business KPI is the ultimate measure, and the one most easily forgotten in an ML monitoring dashboard. It is also the layer where feedback loops live: a recommender changes what users see, a fraud model changes what fraudsters do, a pricing model changes demand. When the model influences its own inputs, you need exploration (hold out a random slice), causal experiments, and long-horizon metrics, not just the next metric down.

### Pipeline and assets: the model is not the only artifact

Monitors 1, 4, 5 and 6 from the ML Test Score live here:

- **Dependency changes** (Monitor 1): versions of libraries, upstream schemas, the semantics of a joined table.
- **Staleness** (Monitor 4): model age in production and at each pipeline stage; age of the feature tables the model reads.
- **Numerical stability** (Monitor 5): NaNs, infinities, exploding weights, dead units.
- **Compute regressions** (Monitor 6): training time, serving latency, throughput, RAM, sliced by model and data version.

Plus the unglamorous basics: did the training job succeed, how long did it take, is the artifact the one you think is deployed, and can you trace a prediction back to the model hash and the data snapshot?

### Governance: monitoring as evidence

For regulated models, the monitoring output is also the audit trail: which version was approved, what was validated, what was monitored, what happened when it drifted, who decided to keep it. SR 11-7's "ongoing monitoring" and the EU AI Act's post-market monitoring make this explicit. The engineering and the compliance views are the same data with different retention requirements.

### LLM applications: the new silent failures

Generative systems inherit every failure above and add a few:

- **The provider changes the model under you.** A hosted model can be updated without a version bump in your code. Pin model versions where possible, and run a fixed evaluation set continuously so a swap shows up as an eval regression.
- **The prompt is code.** Prompt edits change behaviour as much as model changes; version them, review them, and regression-test them.
- **Retrieval goes stale.** A RAG index is a data pipeline: monitor corpus age, ingestion failures, retrieval hit rate, and embedding-version mismatch between index and query encoder.
- **Quality is fuzzy.** Use golden sets, rubric-based LLM-as-judge (calibrated against human labels), task-specific checks, and user feedback. Judge drift is itself a thing to monitor.
- **Cost and latency are first-class.** Tokens in/out, cost per request, time to first token, p95 latency, tool-call errors, rate-limit retries.
- **Safety is a distribution.** Refusal rate, guardrail triggers, jailbreak attempts, unsafe-output rate, and per-category trends.

OpenTelemetry's GenAI semantic conventions (`gen_ai.*` attributes for model, request, and input/output token usage) are the emerging standard way to record this on spans, which is why tracing matters more for LLM apps than for a single model endpoint: one user request fans out into retrieval, several model calls, and tool calls, and a metric cannot tell you which step was slow or wrong.

## Detection: statistics and change detection

No single test is best for every feature. The practical recipe:

1. **Numeric features:** KS for a quick general check; PSI when you want a stable binned score with a familiar threshold; Wasserstein when the magnitude of the shift in original units matters; JS when you need a bounded symmetric divergence.
2. **Categorical features:** chi-square for small/medium cardinality; L-infinity when you need an interpretable culprit; PSI on binned frequencies.
3. **Multivariate / embeddings / text:** MMD on the representation, or a classifier two-sample test (train a classifier to distinguish reference from live; AUC ≈ 0.5 means indistinguishable). *Failing Loudly* (Rabanser, Günnemann, Lipton, NeurIPS 2019) compares univariate tests, MMD and classifier-based detection, with and without dimensionality reduction, and finds no method consistently superior: the right choice depends on the shift and the data.
4. **Raw matrices/images:** reduce dimension first (PCA, autoencoder) and test the representation, or use a classifier test directly.

Two cautions that come up in every source:

- **Compare against a versioned reference.** The reference distribution is part of the monitoring configuration; if it silently changes, every alert changes meaning. Freeze it, name it, and update it deliberately.
- **Bin before you compare.** PSI, chi-square and JS all depend on binning. Fixed edges from the training data are the only way to compare across time.

### Change detection: static thresholds are not enough

A static threshold on a drift metric detects *big* changes and misses *slow leaks*. If accuracy falls 0.5% per week, no single week crosses a threshold, and after two months you are 4 points down. CUSUM and Page–Hinkley accumulate the deviation from a target and alarm when the accumulated evidence crosses a bound, which is exactly the right shape for slow drift.

- **CUSUM** keeps `S_t = max(0, S_{t-1} + (x_t − target − slack))` (one-sided form) and alarms when `S_t > h`. The slack is the tolerable deviation; `h` sets the false-alarm rate.
- **Page–Hinkley** is the same idea with a cumulative mean comparison; it has a drift tolerance `δ` and a threshold `λ`.

Use both: static thresholds for step changes (a deploy, a schema change) and CUSUM/Page–Hinkley for leaks. Tune them on historical data, and remember that an alarm means "the process changed", not "the model is bad" — it is a triage trigger.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top: a metric that decays slowly crosses a fixed threshold only at the far right. Bottom: the cumulative sum of the same deviations from target crosses its alarm bound much earlier, so the alarm fires sooner.">
<text class="h" x="16" y="22">A slow leak: static threshold vs CUSUM</text>
<text class="s m" x="16" y="46">metric value</text>
<path class="gr" d="M16,150 H464"/>
<path class="gr" d="M16,64 V150"/>
<path class="gr dash" d="M16,96 H464"/>
<text class="s m" x="20" y="92">target</text>
<path class="la dash" d="M16,126 H464"/>
<text class="s ac" x="460" y="122" text-anchor="end">threshold</text>
<path class="lw" d="M16,96 C120,96 220,100 300,112 C360,121 410,130 464,140"/>
<path class="gr dash" d="M390,64 V150"/>
<text class="s wa" x="390" y="58" text-anchor="middle">alarm: late</text>
<text class="s m" x="16" y="166">days</text>
<path class="gr dash" d="M16,184 H464"/>
<text class="s m" x="16" y="208">CUSUM: sum of (metric − target)</text>
<path class="gr" d="M16,306 H464"/>
<path class="gr" d="M16,226 V306"/>
<path class="lo" d="M16,300 H80 C160,298 200,286 250,262 C300,240 360,232 464,228"/>
<path class="lw dash" d="M16,258 H464"/>
<path class="gr dash" d="M265,226 V306"/>
<text class="s wa" x="265" y="220" text-anchor="middle">alarm: early</text>
<text class="s m" x="16" y="322">days</text>
</svg>
<figcaption>CUSUM accumulates small deviations, so a slow leak crosses its bound long before a fixed threshold on the raw metric.</figcaption>
</figure>

## Without ground truth: proxies, estimation, and honesty

The label problem is structural, not a tooling gap. Three strategies, in increasing order of assumption strength:

1. **Proxy monitoring** (no assumptions about the model, only about relevance): data drift, feature drift, prediction drift, confidence distribution, calibration, business KPIs, human overrides, downstream funnel metrics. Cheap, fast, ambiguous. Use them to *trigger investigation*.
2. **Performance estimation** (explicit assumptions): CBPE and DLE as above. Their estimates are only as good as their assumptions; validate them on the windows where labels exist, and watch the estimate-vs-actual gap. If the gap grows, the assumption (usually P(Y|X) stability) is breaking.
3. **Partial labels** (small but real): human annotation of a sample of served inputs, delayed labels for a subset, feedback from a slice. Slow and expensive but unbiased if the sample is random.

The discipline is to write down which strategy each metric belongs to, and to never let a proxy silently become the definition of quality. A good dashboard shows proxy, estimate and true metric side by side when all three exist.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="A timeline: the prediction happens at t0, quick feedback arrives an hour later, and the true label arrives about thirty days later. Raw signals are available immediately, proxy metrics immediately, and true accuracy only after the label arrives.">
<defs><marker id="r477c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Labels arrive late: what you can know when</text>
<path class="ln" d="M24,116 H456" marker-end="url(#r477c1)"/>
<path class="ln" d="M60,110 V122"/>
<path class="ln" d="M160,110 V122"/>
<path class="ln" d="M340,110 V122"/>
<rect class="bx" x="16" y="50" width="88" height="34" rx="5"/>
<text class="s" x="60" y="72" text-anchor="middle">prediction t0</text>
<rect class="bx" x="110" y="50" width="100" height="34" rx="5"/>
<text class="s" x="160" y="72" text-anchor="middle">feedback +1h</text>
<rect class="bx" x="280" y="50" width="120" height="34" rx="5"/>
<text class="s" x="340" y="72" text-anchor="middle">true label +30d</text>
<path class="gr dash" d="M60,84 V110"/>
<path class="gr dash" d="M160,84 V110"/>
<path class="gr dash" d="M340,84 V110"/>
<text class="s m" x="60" y="132" text-anchor="middle">t0</text>
<text class="s m" x="160" y="132" text-anchor="middle">+1h</text>
<text class="s m" x="340" y="132" text-anchor="middle">+30d</text>
<text class="s" x="24" y="148">raw signals</text>
<rect class="bxw" x="130" y="134" width="326" height="18"/>
<text class="s m" x="140" y="148">inputs, latency, errors, nulls</text>
<text class="s" x="24" y="176">proxies</text>
<rect class="bxa" x="130" y="162" width="326" height="18"/>
<text class="s" x="140" y="176">drift, confidence, class mix, business KPI</text>
<text class="s" x="24" y="204">true accuracy</text>
<rect class="bxo" x="340" y="190" width="116" height="18"/>
<text class="s" x="350" y="204">only after the label</text>
<text class="s m" x="24" y="238">The longer the lag, the more decisions rest on proxies.</text>
</svg>
<figcaption>Raw signals and proxies are available immediately; the true metric is not. Monitoring has to work in the gap.</figcaption>
</figure>

## Observability: logs, metrics, traces

Monitoring tells you *that* something is wrong; observability is whether the recorded signals let you find out *why*. The three pillars:

- **Logs** — per-event records. For a prediction: request id, timestamp, model name and version, input features (or a hash/reference), output, latency, upstream data versions, and any fallback/guardrail decision. Logs are the only way to reproduce a single bad prediction, and the reason to log serving features (Rules of ML #29). They are also where PII lives: redact, sample, and set retention deliberately.
- **Metrics** — aggregated time series. Counters, gauges, histograms. Cheap to store, expensive to label. Keep model version and a few meaningful dimensions; put the rest in logs/traces.
- **Traces** — the causal path of one request across components. Essential for multi-stage systems (retrieval → rerank → LLM → tools). OpenTelemetry's GenAI conventions standardise span attributes for model, tokens and request metadata.

A useful dashboard set:

1. **Service health** (golden signals, saturation, version),
2. **Data health** (freshness, volume, schema failures, null rates),
3. **Model health** (score distribution, drift metrics, calibration, slice metrics),
4. **Quality** (true or estimated performance, label lag),
5. **Business** (the KPI and its guardrail metrics).

Each panel needs an owner and a "what would I do if this moved" note; otherwise it is decoration.

## Alerting: symptoms, SLOs and burn rate

The SRE rule: page on **symptoms** (users are hurting), not on causes (CPU is high). A drift metric is a cause-level signal: it says "something changed", not "users are hurting". Route accordingly:

- **Page** (wake someone): SLO violation at a burn rate that will exhaust the error budget soon, or a hard outage.
- **Ticket / chat** (next business day): drift above threshold, data quality anomaly, a model approaching staleness, a proxy moving without an SLO impact yet.
- **Dashboard only**: informational metrics that support debugging.

The burn-rate framing gives the numbers: for a 99.9% SLO over 30 days, a burn rate of 1 (0.1% errors) exhausts the budget in 30 days, 2 in 15 days, 10 in 3 days, 1000 in 43 minutes. Multi-window (long window for precision, short window for detection speed) is the standard pattern.

For ML-specific alerts:

- Tune thresholds against the false-positive rate, not against intuition (ML Test Score Monitor 2 says this explicitly).
- Prefer effect-size thresholds (PSI, L-infinity, absolute accuracy drop) over p-values at large n.
- Alert on *combinations*: prediction drift + data freshness failure is actionable; either alone may not be.
- Every alert needs an owner, a runbook, a severity and a silence procedure. Alert fatigue is a reliability risk of its own: an ignored alert is worse than no alert because it creates false confidence.

## From alert to action

The response playbook:

1. **Triage the symptom.** Which layer? Check recent deploys, model version, data pipeline status, upstream dependency announcements.
2. **Compare slices.** Is it one region, one class, one device, one feature? A slice is usually the shortest path to a cause.
3. **Look at the input side first.** Freshness, schema, null rate, feature skew. Most "model" incidents are data incidents.
4. **Replay one bad prediction.** Can you reconstruct the exact features and model version? If not, that is the first thing to fix.
5. **Mitigate before you fix:** roll back the model (Infra 7), fall back to a heuristic, disable a feature, or serve the previous version.
6. **Fix the source, not the output.** Never patch the reported metric.
7. **Write the incident down.** What was detected by what, how long the lag was, what would have detected it sooner. Then add that check.

Safe rollout is part of monitoring: shadow mode (new model scores live traffic without serving), canary (small traffic slice, compare against champion), champion–challenger (long-running comparison), A/B test (randomised, with a pre-registered metric). Each is a different trade-off between realism and risk. The traps: peeking at A/B results and stopping when they look good, comparing on different populations, and forgetting that the challenger's data may be affected by the champion's decisions.

Retraining triggers should be decided in advance:

- **Scheduled** (weekly/monthly) for fast-moving domains,
- **Drift-triggered** when a monitored feature or prediction distribution moves beyond a bound,
- **Performance-triggered** when the true or estimated metric drops below a bound for k windows,
- **Business-triggered** when the KPI or the cost of error changes,
- **Data-triggered** when enough new labelled data exists.

And always: retrain → evaluate → shadow → canary → promote, with a rollback path. "Retrain on every drift alert" is how teams end up shipping worse models faster.

## The failure catalogue

| Silent failure | First detectable signal | Where to monitor |
|---|---|---|
| Feature table goes stale | freshness / volume of the table; feature drift; frozen values | data layer, Monitor 4 |
| Upstream dependency changes meaning | schema/invariant violation, sudden category change | data layer, Monitor 1 |
| Training and serving compute features differently | skew counts between logged serving and training values | feature layer, Monitor 3 |
| Model is stale relative to the world | model age; slow accuracy decay | performance, Monitor 4 |
| Slow accuracy leak | CUSUM on accuracy or proxies | performance, Monitor 7 |
| NaN / infinity in training or scores | NaN counters, dead units, score distribution collapse | pipeline, Monitor 5 |
| Latency / memory creep | p95 latency, throughput, RAM by version | serving, Monitor 6 |
| Label pipeline breaks | label volume/freshness drops; accuracy looks *better* | label monitoring |
| Prediction drift without quality loss | score distribution moves, business KPI stable | prediction layer |
| Quality loss without prediction drift | accuracy drops while score distribution is stable (concept drift) | performance layer |
| Feedback loop | holdout performance diverges from live; behaviour homogenises | business + holdout |
| Adversarial adaptation | error rate rises on the attacked slice | performance slices |
| Provider silently updates the LLM | eval-set score changes without a deploy | LLM evals, version pin |
| Prompt change regresses quality | eval score drops after a commit | prompt version + evals |
| Retrieval index stale | hit rate drops, answers cite missing docs | retrieval metrics |
| Cost blowup | tokens/request, cost per prediction | LLM cost metrics |
| Bias drift | slice gap widens on protected groups | fairness slices |
| Model used out of scope | input validation failures, override rate | serving + product |

The pattern in the table: most entries are detected *below* the performance layer, and the two "quality" entries are the only ones that need labels. That is why layered monitoring works: the lower layers buy you time until the truth arrives.

## Anti-patterns

- **Uptime-only monitoring.** "The server is up" is not "the model is right".
- **Alerting on every metric.** Noise hides the real incident; tie alerts to symptoms.
- **p-value-only drift detection.** At production n, everything is significant.
- **Retraining on every drift alert.** Drift is not degradation; investigate first.
- **Aggregate-only accuracy.** A flat mean can hide a collapsed slice.
- **No reference versioning.** An unversioned baseline makes every historical alert meaningless.
- **No label pipeline.** If you never get labels, you are flying on proxies forever.
- **Monitoring the model but not the data pipeline.**
- **Not logging inputs.** You cannot debug a prediction you cannot reproduce.
- **No rollback.** Detection without response is just anxiety.
- **Dashboard without an owner.** Nobody looks at it.
- **Treating a proxy as truth.** The proxy is a hypothesis about quality, not quality.
- **Monitoring in a notebook.** If it is not scheduled and alerting, it is not monitoring.

## Production checklist

Answer these before you call a model "monitored":

- Is it up? (golden signals, saturation, version)
- Is it fast enough? (latency SLO, p95/p99, queueing)
- Is the input valid? (schema, invariants, freshness, volume, distribution)
- Are training and serving features the same? (logged serving features compared)
- Is it still accurate? (labels, or a validated estimate/proxy, per slice)
- Would I know if it stopped being accurate? (alert + owner + runbook)
- Can I debug one bad prediction? (logged inputs, model hash, trace)
- Can I roll back? (previous version, rehearsed procedure)
- Can I retrain safely? (trigger, evaluation gate, shadow/canary)
- Is the business outcome visible? (KPI dashboard)
- Is the evidence kept? (audit trail, incident records, retention)
- For LLM apps: are the model and prompt versions pinned, is the index fresh, are evals running, are tokens and cost tracked?

The ML Test Score is a good scorecard for the first nine: data tests, model tests, infra tests, monitoring tests. A system that can answer all of the above is at the "strong" end; one that can only answer the first is at "research project".

## Source list

1. Google SRE Book, *Monitoring Distributed Systems* — https://sre.google/sre-book/monitoring-distributed-systems/
2. Google SRE Workbook, *Alerting on SLOs* — https://sre.google/workbook/alerting-on-slos/
3. Breck et al., *The ML Test Score* (NeurIPS 2017 ML Systems workshop) — https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45742.pdf
4. Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015) — https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
5. Zinkevich, *Rules of Machine Learning* — https://developers.google.com/machine-learning/guides/rules-of-ml
6. Breck et al., *Data Validation for Machine Learning* (MLSys 2019) — https://mlsys.org/Conferences/2019/doc/2019/167.pdf
7. TensorFlow Data Validation docs — https://www.tensorflow.org/tfx/data_validation/get_started
8. Huyen, *Data Distribution Shifts and Monitoring* — https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html
9. Federal Reserve / OCC, SR 11-7 *Guidance on Model Risk Management* — https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm
10. EU AI Act, Article 72 *Post-market monitoring* — https://artificialintelligenceact.eu/article/72/
11. EU AI Act, Article 15 *Accuracy, robustness and cybersecurity* — https://artificialintelligenceact.eu/article/15/
12. NIST *AI Risk Management Framework* (AI RMF 1.0) — https://www.nist.gov/itl/ai-risk-management-framework
13. Evidently AI, *Model monitoring for ML in production* — https://www.evidentlyai.com/ml-in-production/model-monitoring
14. Evidently AI, *ML Monitoring Metrics* — https://www.evidentlyai.com/blog/ml-monitoring-metrics
15. Evidently AI, *Which test is the best? Comparing drift detection methods* — https://www.evidentlyai.com/blog/data-drift-detection-large-datasets
16. NannyML docs, *Performance estimation* (CBPE / DLE) — https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html
17. NannyML docs, *Univariate drift comparison* — https://nannyml.readthedocs.io/en/stable/how_it_works/univariate_drift_comparison.html
18. *Population Stability Index (PSI): Formula and Thresholds* — https://mlmonitoring.report/posts/population-stability-index-explained/
19. Rabanser, Günnemann, Lipton, *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift* (NeurIPS 2019) — https://arxiv.org/abs/1810.11953
20. Gretton et al., *A Kernel Two-Sample Test* (JMLR 2012) — https://jmlr.org/papers/v13/gretton12a.html
21. NIST/SEMATECH e-Handbook: Kolmogorov–Smirnov test — https://www.itl.nist.gov/div898/handbook/eda/section3/eda35g.htm
22. NIST/SEMATECH e-Handbook: CUSUM control charts — https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm
23. NIST/SEMATECH e-Handbook: chi-square goodness-of-fit — https://www.itl.nist.gov/div898/handbook/eda/section3/eda35e.htm
24. Vertex AI Model Monitoring overview — https://cloud.google.com/vertex-ai/docs/model-monitoring/overview
25. Amazon SageMaker Model Monitor — https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html
26. Prometheus, *Instrumentation* — https://prometheus.io/docs/practices/instrumentation/
27. OpenTelemetry, *What is OpenTelemetry?* — https://opentelemetry.io/docs/what-is-opentelemetry/
28. OpenTelemetry, *GenAI semantic conventions* — https://opentelemetry.io/docs/specs/semconv/gen-ai/
29. Grafana Labs, *A complete guide to LLM observability with OpenTelemetry and Grafana Cloud* — https://grafana.com/blog/a-complete-guide-to-llm-observability-with-opentelemetry-and-grafana-cloud/
30. Gregg, *The USE Method* — https://www.brendangregg.com/usemethod.html
31. Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017) — https://arxiv.org/abs/1706.04599
32. Sato, *Canary Release* (Martin Fowler bliki) — https://martinfowler.com/bliki/CanaryRelease.html
33. Gama et al., *A survey on concept drift adaptation* (ACM CSUR 2014) — https://dl.acm.org/doi/10.1145/2523813
34. TechTarget, *The 5 pillars of data observability* — https://www.techtarget.com/data-technologies/tip/The-5-pillars-of-data-observability
35. Great Expectations docs — https://docs.greatexpectations.io/docs/
36. *The Silent Problem — Machine Learning Model Failure* (arXiv 2204.10227) — https://arxiv.org/abs/2204.10227
37. Conf42 ML 2022, Kuberski (NannyML), *How to detect silent failures in ML models* — https://www.conf42.com/Machine_Learning_2022_Wojtek_Kuberski_detect_silent_failures_ml_models
