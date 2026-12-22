# 486 — Choosing Your Tools

**Part:** 12 MLOps > Monitoring, Drift & Observability > Choosing Your Tools
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

"Choosing your tools" is usually taught as a list: Evidently, NannyML, WhyLabs, Prometheus + Grafana, Alibi Detect. That list is useful but it mixes categories. Evidently and NannyML are Python libraries that compute signals; Prometheus and Grafana store and route operational metrics; WhyLabs was a managed platform that wrapped a logging library; Alibi Detect is a statistics toolkit. Comparing them head to head is like comparing a thermometer, a spreadsheet and a hospital.

The useful question is not "which is best" but **which layer of the monitoring loop am I buying, and what happens when the vendor disappears?** As of December 2026 that second question is not hypothetical:

- WhyLabs, the managed platform named in the section long read, announced it is discontinuing operations; the platform was open sourced and the `whylogs` profiling library continues (WhyLabs homepage: https://whylabs.ai/).
- Amazon SageMaker Model Monitor is "no longer open to new customers." AWS's own replacement guidance points to open-source monitoring solutions plus QuickSight and CloudWatch, and the reference implementation uses Evidently AI and MLflow (SageMaker docs: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html, https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-availability-change.html).

Two of the default names in the tool conversation changed status in the same period. That alone argues for choosing **interfaces and formats** before choosing products.

## The single core idea

**Choose the layer, not the logo.** Every monitoring tool answers one of four questions:

1. **Collect** — what happened? (prediction logs, features, labels, metrics, spans)
2. **Measure** — did it change? (schema, drift, performance, slices)
3. **Decide** — does it matter? (thresholds, alerts, triage)
4. **Act** — what now? (recalibrate, retrain, shadow, roll back)

A library fills one box. A platform sells two or three boxes together. You only need a platform once the glue between boxes costs more than the platform.

<figure class="dg">
<svg viewBox="0 0 480 344" role="img" aria-label="Four stacked layers. Collect: prediction logs, labels and features. Measure: schema, drift, performance and slices. Decide: thresholds, alerts and triage. Act: recalibrate, retrain, shadow or roll back. Libraries fill one box; platforms sell the middle boxes together.">
<defs><marker id="p486a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One stack, four layers</text>
<rect class="bx" x="40" y="36" width="400" height="54" rx="6"/>
<text x="60" y="60">1 · Collect</text>
<text class="s m" x="60" y="79">prediction logs · labels · features</text>
<path class="ln" d="M240,90 V102" marker-end="url(#p486a)"/>
<rect class="bxa" x="40" y="104" width="400" height="54" rx="6"/>
<text x="60" y="128">2 · Measure</text>
<text class="s m" x="60" y="147">schema · drift · performance · slices</text>
<path class="ln" d="M240,158 V170" marker-end="url(#p486a)"/>
<rect class="bxw" x="40" y="172" width="400" height="54" rx="6"/>
<text x="60" y="196">3 · Decide</text>
<text class="s m" x="60" y="215">thresholds · alerts · triage</text>
<path class="ln" d="M240,226 V238" marker-end="url(#p486a)"/>
<rect class="bxo" x="40" y="240" width="400" height="54" rx="6"/>
<text x="60" y="264">4 · Act</text>
<text class="s m" x="60" y="283">recalibrate · retrain · shadow · roll back</text>
<text class="s m" x="20" y="318">Libraries fill one box. Platforms sell boxes 2–3 together.</text>
<text class="s m" x="20" y="336">The data format decides how easily you switch.</text>
</svg>
<figcaption>A monitoring system is a stack: collect signals, measure them, decide what matters, then act. Tools compete inside a layer more often than across layers.</figcaption>
</figure>

## Which question does each tool actually answer?

### Evidently AI — the evaluation and report layer

Evidently is an Apache 2.0 Python library for evaluating, testing and monitoring ML and LLM systems: reports, test suites with pass/fail conditions, 100+ built-in metrics, and a lightweight monitoring UI. It also ships a self-hosted platform edition, with a commercial edition alongside it (introduction: https://docs.evidentlyai.com/introduction; OSS vs. Cloud: https://docs.evidentlyai.com/faq/oss_vs_cloud).

Its defaults are worth knowing because they silently define "drift" for many teams:

- With **1,000 or fewer reference rows**: numeric columns use the two-sample Kolmogorov–Smirnov test, categorical columns use chi-square, binary columns use a z-test on proportions. Drift is a p-value at or below 0.05.
- With **more than 1,000 reference rows**: numeric columns use Wasserstein distance and categorical columns use Jensen–Shannon divergence. Drift is a distance of 0.1 or more.
- **Text** drift uses a domain classifier: it trains a model to tell reference text from current text and treats the ROC AUC as the drift score, with 0.55 as the default threshold for large data.
(Source: https://docs.evidentlyai.com/metrics/explainer_drift)

So "Evidently says drift" can mean a p-value, a distance, or a classifier AUC depending on column type and sample size. That is fine, as long as the dashboard says which one.

**Best fit:** batch and windowed monitoring, notebook exploration, CI data tests, a dashboard over stored reports.
**Weak fit:** it is report-first. Per-request streaming, alert routing and retention are still your pipeline's job (the section long read makes the same point).

### NannyML — the delayed-label layer

NannyML is Apache 2.0 and specialises in post-deployment performance when targets are late or absent (README: https://github.com/NannyML/nannyml).

- **CBPE** (confidence-based performance estimation) turns calibrated probabilities into estimated confusion-matrix elements, and from those into accuracy, F1, ROC AUC and the rest. It assumes the model returns well-calibrated probabilities, that drift does not enter regions unseen in training, that there is no concept drift, and that the sample is large enough (https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html).
- **DLE** (direct loss estimation) trains a "nanny model" on reference data to predict the monitored model's loss per row; the implementation uses LightGBM.
- **Multivariate drift** uses PCA reconstruction error: fit PCA on reference data, reconstruct current data, and watch the reconstruction error.

The assumption list is the tool's real documentation. CBPE handles covariate shift well because the model's confidence usually moves when inputs move. It cannot see concept drift: if the world changes while the model stays confident, the estimate stays high while reality drops. No unlabeled method can fix that; only labels or an intervention can.

**Best fit:** insurance, credit, health, any pipeline where labels arrive weeks later.
**Weak fit:** concept drift, or a badly calibrated model with no calibration step.

### Alibi Detect — the statistics toolkit

Alibi Detect (Seldon) is a drift-detection and outlier-detection library: univariate and multivariate tests, learned detectors, and online variants. It is a toolkit, not a platform: you bring storage, dashboards and alerting (docs: https://docs.seldon.ai/alibi-detect/cd).

Read its license before adopting it. The repository LICENSE is the **Business Source License 1.1**, not an OSI license: non-production use is granted, non-profit educational production use has an additional grant, and each version converts to Apache 2.0 four years after release (https://github.com/SeldonIO/alibi-detect/blob/master/LICENSE). For an internal experiment that may be fine; for a product, check with whoever owns licensing.

**Best fit:** you need a specific statistical detector (MMD, learned kernel, online detector) inside your own pipeline.
**Weak fit:** you want a dashboard, alerting or a UI.

### WhyLabs and whylogs — the logging-profile layer

`whylogs` (Apache 2.0) generates **profiles**: compact, mergeable statistical summaries of a dataset. Profiles are privacy-preserving by construction, work in Python, Spark and Java, and can be compared over time to detect drift (https://docs.whylabs.ai/docs/whylogs-overview).

The WhyLabs platform consumed those profiles. As of December 2026 the company is discontinuing operations and has open sourced the platform (`whylabs-oss`); `whylogs` and `langkit` continue as open-source projects (https://whylabs.ai/). The lesson is not "WhyLabs was bad." It is that a profile format outlived the product built on it.

**Best fit:** privacy-sensitive logging, very large data, a summary format you can store cheaply.
**Weak fit:** you want a supported managed product with a roadmap.

### Prometheus + Grafana — the operational metrics layer

Prometheus (Apache 2.0, CNCF) is a time-series database and alerting toolkit with a pull model over HTTP, PromQL, and Alertmanager for routing, grouping, deduplication and silences (https://prometheus.io/docs/introduction/overview/). Grafana (AGPLv3) is the dashboard layer (https://github.com/grafana/grafana/blob/main/LICENSE).

This is not a drift tool and should not become one. The ML-specific pattern is to compute PSI, KS or accuracy in a job and expose the result as a gauge; expose latency as a histogram, prediction counts as a counter, and let Prometheus alert on them.

Two facts worth remembering:

- **Histograms vs. summaries.** Histogram buckets are counters and can be aggregated across instances; summaries compute quantiles client-side and cannot be aggregated. If you need fleet-wide p99, use a histogram and `histogram_quantile` (https://prometheus.io/docs/practices/histograms/).
- **Alert on symptoms.** Grafana's alerting guidance says to prioritise user-facing failures over internal component behaviour, and to treat alerting as an evolving system, not a finished config (https://grafana.com/docs/grafana/latest/alerting/best-practices/).

**Best fit:** you already run an ops stack; latency, error rate, volume, resource use, and a few precomputed ML gauges.
**Weak fit:** storing raw predictions or running statistical tests. Prometheus is explicitly not for 100% accuracy (its docs say so about billing).

### OpenTelemetry + a tracing backend — the correlation layer

OpenTelemetry (Apache 2.0, CNCF) standardises traces, metrics and logs. A trace is a tree of spans; each span records a unit of work with timing and attributes (https://opentelemetry.io/docs/concepts/signals/traces/). The Collector receives, processes and exports telemetry, so instrumentation is decoupled from the backend: you can send the same spans to Jaeger (Apache 2.0), Tempo (AGPLv3) or a vendor (https://opentelemetry.io/docs/collector/).

For ML, the point is correlation: the prediction ID in the log is the trace ID in the span, and the metric dashboard points at both. GenAI semantic conventions now live in their own repository (`semantic-conventions-genai`), which is a sign of how fast this area is moving (https://opentelemetry.io/docs/specs/semconv/gen-ai/).

**Best fit:** latency debugging, per-request investigation, a vendor-neutral instrumentation you keep when the backend changes.
**Weak fit:** statistical drift and model quality. Traces tell you what happened to a request, not whether the prediction was right.

### LLM tracing and evaluation: Langfuse, Arize Phoenix, MLflow

LLM applications add a new layer: prompts, completions, retrieval, tool calls, token cost and answer quality. The tools look similar in a screenshot and differ in license and lock-in:

- **Langfuse** — MIT for everything outside its `ee/` directories (https://github.com/langfuse/langfuse/blob/main/LICENSE).
- **Arize Phoenix** — Elastic License 2.0, which forbids offering the software as a managed service (https://github.com/arize-ai/phoenix/blob/main/LICENSE).
- **MLflow** — Apache 2.0, with GenAI tracing and evaluation built into the same server you may already use for experiment tracking (https://mlflow.org/docs/latest/genai/tracing).

All three accept OpenTelemetry-style data to varying degrees, which is exactly why instrumenting with OTel first is the safer order.

### Cloud-native monitors: SageMaker and Vertex

- **SageMaker Model Monitor** monitored data quality, model quality, bias and explainability against a baseline, with scheduled jobs and ground-truth merging. It is closed to new customers and no longer gets features (https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html).
- **Vertex AI Model Monitoring** has a GA v1 on endpoints and a Preview v2. v1 uses TensorFlow Data Validation, L-infinity distance for categorical features and Jensen–Shannon divergence for numeric ones, with a default threshold of 0.3, a configurable sampling rate and email alerts (https://cloud.google.com/vertex-ai/docs/model-monitoring/overview).

Managed monitors are strongest when you already live in that cloud and need baseline drift with minimal setup. They are rarely the whole loop: alerting, investigation and retraining still connect outside them.

## A decision procedure

The order matters more than the tool list.

1. **Write the question and the action.** "Tell me when accuracy on new users drops, so we retrain" is a decision. "Monitor drift" is not. If no action follows a signal, do not build the signal yet.
2. **Check your labels.** Available now, delayed, or never? This single fact eliminates most of the tool space.
3. **Check your constraints.** Can raw data leave the network? Who is on call? What is the budget for licences, infrastructure and maintenance?
4. **Check what already exists.** Prometheus, Grafana and an OTel collector are often already paid for by the ops team.
5. **Pick the smallest tool per layer.** Add a platform only when the glue is the bottleneck.
6. **Set thresholds and an owner before the dashboard.** An unowned dashboard is decoration.

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="A decision tree. Do you have labels? Yes leads to the true metric: accuracy, F1 and AUC. No leads to: estimate performance, are probabilities calibrated? Yes leads to CBPE or DLE from NannyML. No leads to drift plus proxy signals from Evidently. A note says CBPE survives covariate shift but concept drift fools it.">
<defs><marker id="p486b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Labels decide the performance signal</text>
<rect class="bxa" x="20" y="30" width="170" height="40" rx="6"/>
<text x="105" y="55" text-anchor="middle">labels?</text>
<path class="ln" d="M105,70 V162"/>
<path class="ln" d="M105,106 H130" marker-end="url(#p486b)"/>
<path class="ln" d="M105,162 H130" marker-end="url(#p486b)"/>
<rect class="bxo" x="130" y="86" width="210" height="40" rx="6"/>
<text x="145" y="104">yes: true metric</text>
<text class="s m" x="145" y="119">accuracy · F1 · AUC, now</text>
<rect class="bxa" x="130" y="142" width="210" height="40" rx="6"/>
<text x="145" y="160">no: estimate it</text>
<text class="s m" x="145" y="175">are probabilities calibrated?</text>
<path class="ln" d="M235,182 V282"/>
<path class="ln" d="M235,222 H260" marker-end="url(#p486b)"/>
<path class="ln" d="M235,282 H260" marker-end="url(#p486b)"/>
<rect class="bxo" x="260" y="202" width="200" height="40" rx="6"/>
<text x="274" y="220">yes: CBPE / DLE</text>
<text class="s m" x="274" y="235">NannyML, no labels needed</text>
<rect class="bxw" x="260" y="262" width="200" height="40" rx="6"/>
<text x="274" y="280">no: drift + proxies</text>
<text class="s m" x="274" y="295">Evidently, why-slowly</text>
<text class="s m" x="20" y="326">CBPE survives covariate shift. Concept drift fools it.</text>
</svg>
<figcaption>Start from labels: with them you can compute the truth; without them you either estimate performance from calibrated confidence or fall back to drift and proxy signals.</figcaption>
</figure>

## Drift tests: pick by data size and type

The same word "drift" hides different statistics. The defaults below are Evidently's, and they are a reasonable baseline:

| Reference rows | Numeric | Categorical | Binary | Threshold |
|---|---|---|---|---|
| ≤ 1000 | Kolmogorov–Smirnov | chi-square | z-test on proportions | p ≤ 0.05 |
| > 1000 | Wasserstein distance | Jensen–Shannon divergence | (same z-test) | distance ≥ 0.1 |

Text is handled separately with a domain classifier and an ROC AUC threshold (0.55 for large data). (https://docs.evidentlyai.com/metrics/explainer_drift)

NannyML's comparison of univariate tests is the best short guide to their failure modes: KS has false positives and is insensitive to tail changes; chi-square also has false positives and depends on sample size; Wasserstein is sensitive to outliers; Jensen–Shannon does not separate strong from extreme drift; Hellinger breaks down on extreme shifts; L-infinity is dominated by one category (https://nannyml.readthedocs.io/en/stable/how_it_works/univariate_drift_comparison.html).

Two practical rules:

- **A p-value is not an effect size.** With a million rows, a meaningless shift is significant. Always pair significance with magnitude and with a slice of the data a human can inspect.
- **Schema checks come before statistics.** A renamed column or a new enum value is not drift; it is a bug. Validation (Great Expectations, a Feast data-quality monitor, or ten lines of pandas) catches it before the model does.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Two columns of drift tests. With 1000 or fewer reference rows: numeric uses the KS test with p below 0.05, categorical uses chi-square with p below 0.05, binary uses a z-test on proportions. With more than 1000 rows: numeric uses Wasserstein distance and categorical uses Jensen-Shannon, both with distance at least 0.1. Text drift uses a domain classifier with ROC AUC above 0.55.">
<text class="h" x="20" y="22">Which drift test?</text>
<text class="s ac" x="120" y="48" text-anchor="middle">≤ 1000 reference rows</text>
<text class="s ac" x="355" y="48" text-anchor="middle">&gt; 1000 reference rows</text>
<rect class="bx" x="20" y="58" width="200" height="40" rx="6"/>
<text x="34" y="76">numeric</text><text class="s m" x="34" y="91">KS test · p &lt; 0.05</text>
<rect class="bx" x="20" y="108" width="200" height="40" rx="6"/>
<text x="34" y="126">categorical</text><text class="s m" x="34" y="141">chi-square · p &lt; 0.05</text>
<rect class="bx" x="20" y="158" width="200" height="40" rx="6"/>
<text x="34" y="176">binary</text><text class="s m" x="34" y="191">z-test on proportions</text>
<rect class="bx" x="250" y="58" width="210" height="40" rx="6"/>
<text x="264" y="76">numeric</text><text class="s m" x="264" y="91">Wasserstein · ≥ 0.1</text>
<rect class="bx" x="250" y="108" width="210" height="40" rx="6"/>
<text x="264" y="126">categorical</text><text class="s m" x="264" y="141">Jensen-Shannon · ≥ 0.1</text>
<rect class="bxw" x="20" y="216" width="440" height="40" rx="6"/>
<text x="34" y="234">text</text><text class="s m" x="34" y="249">domain classifier · ROC AUC &gt; 0.55</text>
<text class="s m" x="20" y="284">Defaults from Evidently. Other libraries expose more tests;</text>
<text class="s m" x="20" y="302">check the statistic and threshold, not just the tool name.</text>
</svg>
<figcaption>Small samples get hypothesis tests with p-values; large samples get distances with fixed thresholds; text gets a classifier. The tool name matters less than which statistic is behind the alert.</figcaption>
</figure>

## Build vs buy

The honest split is not "open source vs. SaaS." It is **who owns the glue** and **who owns the pager**.

- **Build** when the signals are unique to your product, data cannot leave, monitoring is part of the product, or you already have the ops stack (Prometheus, Grafana, OTel) and one engineer who enjoys it.
- **Buy** when the problem is standard tabular monitoring, the team is small, and what you lack is dashboards, alert routing, collaboration and support rather than statistics.
- **Hybrid** is the common answer: an OSS library for the ML statistics, existing ops tooling for storage and alerting, and a managed platform only for the pieces that hurt.

The hidden costs are symmetric. Build costs maintenance and knowledge concentration: the person who wrote the PSI job leaves, and the dashboard rots. Buy costs lock-in and vendor lifecycle: the product may be discontinued, re-licensed or repriced, and your history may not export cleanly. The mitigation for the second is contractual and technical: demand export in an open format, and keep the raw logs yourself.

One more criterion that rarely appears in comparison tables: **time to first useful signal**. A platform that takes three weeks of integration before the first alert is worse than an Evidently report and one Grafana panel that take an afternoon, if the question is simple.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A two by two grid. The vertical axis is who runs it, from you at the bottom to a vendor at the top. The horizontal axis is scope, from one layer to the whole stack. Top left: managed point tool. Top right: managed platform. Bottom left: open-source library. Bottom right: self-hosted stack.">
<defs><marker id="p486d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Build or buy?</text>
<path class="ln" d="M60,260 V44" marker-end="url(#p486d)"/>
<path class="ln" d="M60,260 H450" marker-end="url(#p486d)"/>
<text class="s m" x="70" y="42">vendor runs it</text>
<text class="s m" x="70" y="276">you run it</text>
<text class="s m" x="64" y="250">one layer</text>
<text class="s m" x="446" y="276" text-anchor="end">whole stack</text>
<rect class="bxa" x="90" y="58" width="160" height="80" rx="6"/>
<text class="s" x="170" y="90" text-anchor="middle">managed point tool</text>
<text class="s m" x="170" y="110" text-anchor="middle">hosted drift or tracing</text>
<rect class="bxw" x="270" y="58" width="180" height="80" rx="6"/>
<text class="s" x="360" y="90" text-anchor="middle">managed platform</text>
<text class="s m" x="360" y="110" text-anchor="middle">buy the whole loop</text>
<rect class="bxo" x="90" y="170" width="160" height="80" rx="6"/>
<text class="s" x="170" y="202" text-anchor="middle">open-source library</text>
<text class="s m" x="170" y="222" text-anchor="middle">you own the glue</text>
<rect class="bx" x="270" y="170" width="180" height="80" rx="6"/>
<text class="s" x="360" y="202" text-anchor="middle">self-hosted stack</text>
<text class="s m" x="360" y="222" text-anchor="middle">you own all of it</text>
<text class="s m" x="20" y="304">Cost = licence + infrastructure + the people who keep it alive.</text>
</svg>
<figcaption>The choice is two-dimensional: how much of the stack, and who runs it. Most teams land in the bottom-left or bottom-right, and buy their way up only when the glue hurts.</figcaption>
</figure>

## A worked example: ShopFlow

ShopFlow is small: one recommendation model, a handful of engineers, labels that arrive when someone buys.

- **Drift and reports:** Evidently. It is free, Python-native, and produces something a stakeholder can read. Schedule it on a window of logged predictions and store the HTML/JSON.
- **Operational metrics:** Prometheus + Grafana, if the ops team already runs them. Expose latency, prediction volume, error rate and a PSI gauge per top feature.
- **Delayed labels:** add NannyML. CBPE gives an accuracy estimate within days instead of waiting for purchases; the moment labels arrive, compare the estimate with the truth and watch the gap.
- **Traces:** OpenTelemetry spans around feature lookup, preprocess, inference and post-process. Backend is a detail; the instrumentation is the asset.
- **LLM features later:** if ShopFlow adds a chat assistant, add a tracing/eval layer (Langfuse, Phoenix or MLflow) on top of the same OTel data, and evaluate answer quality separately from classic metrics.

What not to do: buy a platform before writing the three alert rules; use drift as a synonym for performance; or put raw user features in logs without a retention and PII plan.

The section long read's rough incident breakdown (40% data pipeline, 25% schema/feature change, 20% drift, 15% infrastructure) is a useful prior for where to look first, not a measured statistic. It does explain why schema validation deserves a tool before sophisticated drift detection does.

## Common traps

1. **The dashboard trap.** A dashboard with no owner and no action is a screensaver. Decide the action before the chart.
2. **The one-tool trap.** Expecting a drift library to also do alerting, storage and retraining. It will do none of those.
3. **The p-value trap.** Alerting on statistical significance with huge samples. Add magnitude, slices and a minimum effect size.
4. **The license trap.** "Open source" covers Apache, MIT, AGPL, ELv2 and BSL, which are very different for a product. Check `LICENSE`, not the README badge.
5. **The SaaS-forever trap.** No export, no retention of raw logs, no plan for discontinuation. WhyLabs and SageMaker Model Monitor are the current reminders.
6. **The PII trap.** Prediction logs are user data. Hash, sample, set retention, restrict access.
7. **The aggregate trap.** Overall accuracy is fine while one segment is on fire. Slice by device, country, cohort, source.
8. **The LLM blind spot.** Classic metrics cannot tell whether an answer is good. Use traces plus evaluations, and do not confuse "no errors" with "correct."

## Checklist before you commit

- [ ] The question and the action are written down, with an owner.
- [ ] Label availability is known (now / delayed / never).
- [ ] The tool can store and export raw history in an open format (Parquet, JSON, OTLP).
- [ ] The alert path reaches a human (PagerDuty, Slack, email) with dedupe and silences.
- [ ] Thresholds are set from a baseline, not from a vendor default you did not read.
- [ ] Schema validation exists before drift detection.
- [ ] Slices are defined before launch.
- [ ] The license is acceptable for how you will deploy it.
- [ ] Someone can maintain it, or someone is paid to.
- [ ] There is an exit plan: what you keep if the tool disappears tomorrow.

## The single fact

**There is no best monitoring tool; there are layers (collect, measure, decide, act), and the right choice is the smallest tool per layer, wired through open formats.** Evidently covers reports and tests, NannyML covers performance without labels (CBPE/DLE, calibrated probabilities, no concept drift), Alibi Detect covers statistical detectors (BSL license), whyLogs covers privacy-preserving profiles, Prometheus + Grafana cover ops metrics and alerting, and OpenTelemetry covers correlation. Platforms bundle layers; vendors change (WhyLabs discontinued, SageMaker Model Monitor closed to new customers), so keep the data in a format that outlives the product.

## References

- Evidently docs, introduction: https://docs.evidentlyai.com/introduction
- Evidently docs, data drift defaults: https://docs.evidentlyai.com/metrics/explainer_drift
- Evidently docs, OSS vs. Cloud: https://docs.evidentlyai.com/faq/oss_vs_cloud
- NannyML README: https://github.com/NannyML/nannyml
- NannyML docs, performance estimation: https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html
- NannyML docs, univariate test comparison: https://nannyml.readthedocs.io/en/stable/how_it_works/univariate_drift_comparison.html
- NannyML docs, multivariate drift (PCA): https://nannyml.readthedocs.io/en/stable/how_it_works/multivariate_drift.html
- Alibi Detect docs, drift detection: https://docs.seldon.ai/alibi-detect/cd
- Alibi Detect LICENSE (BSL 1.1): https://github.com/SeldonIO/alibi-detect/blob/master/LICENSE
- WhyLabs homepage (discontinuation notice): https://whylabs.ai/
- whylogs docs: https://docs.whylabs.ai/docs/whylogs-overview
- Prometheus overview: https://prometheus.io/docs/introduction/overview/
- Prometheus histograms and summaries: https://prometheus.io/docs/practices/histograms/
- Grafana alerting best practices: https://grafana.com/docs/grafana/latest/alerting/best-practices/
- OpenTelemetry traces: https://opentelemetry.io/docs/concepts/signals/traces/
- OpenTelemetry Collector: https://opentelemetry.io/docs/collector/
- OpenTelemetry GenAI semantic conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/
- Langfuse docs: https://langfuse.com/docs
- Arize Phoenix docs: https://arize.com/docs/phoenix
- MLflow GenAI tracing: https://mlflow.org/docs/latest/genai/tracing
- SageMaker Model Monitor: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html
- SageMaker Model Monitor availability change: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-availability-change.html
- Vertex AI Model Monitoring: https://cloud.google.com/vertex-ai/docs/model-monitoring/overview
- Great Expectations docs: https://docs.greatexpectations.io/docs/
- Feast feature monitoring: https://docs.feast.dev/how-to-guides/feature-monitoring
- Rabanser, Günnemann, Lipton, "Failing Loudly": https://arxiv.org/abs/1810.11953
- Paleyes, Urma, Lawrence, "Challenges in Deploying Machine Learning: a Survey of Case Studies": https://arxiv.org/abs/2011.09926
- Kreuzberger, Kühl, Hirschl, "Machine Learning Operations (MLOps): Overview, Definition, and Architecture": https://arxiv.org/abs/2205.02302
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems": https://papers.nips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
- Section long read, Monitoring & Observability: `content/book/ch15/06-monitoring-observability.md`
