# Band D — Monitoring, drift and LLMOps

Q41–Q52. How you find out a model went wrong before a user tells you, and what changes when the model is a foundation model.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="A U-shaped monitoring loop. Down the left: production traffic, logs metrics traces, PSI KS CBPE detectors, alerts with static thresholds and CUSUM. Across the bottom to triage, then up the right: rollback or fix data, retrain with an evaluation gate, shadow, canary.">
<defs><marker id="ib12Da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="40" y="18" width="170" height="38" rx="5"/>
<text class="s" x="125" y="42" text-anchor="middle">production traffic</text>
<rect class="bx" x="40" y="70" width="170" height="38" rx="5"/>
<text class="s" x="125" y="94" text-anchor="middle">logs · metrics · traces</text>
<rect class="bx" x="40" y="122" width="170" height="38" rx="5"/>
<text class="s" x="125" y="146" text-anchor="middle">PSI · KS · CBPE</text>
<rect class="bxw" x="40" y="174" width="170" height="38" rx="5"/>
<text class="s" x="125" y="198" text-anchor="middle">alert: static + CUSUM</text>
<path class="ln" d="M125,56 V66" marker-end="url(#ib12Da)"/>
<path class="ln" d="M125,108 V118" marker-end="url(#ib12Da)"/>
<path class="ln" d="M125,160 V170" marker-end="url(#ib12Da)"/>
<path class="ln" d="M210,193 H266" marker-end="url(#ib12Da)"/>
<rect class="bxa" x="270" y="174" width="170" height="38" rx="5"/>
<text class="s" x="355" y="198" text-anchor="middle">triage</text>
<rect class="bx" x="270" y="122" width="170" height="38" rx="5"/>
<text class="s" x="355" y="146" text-anchor="middle">rollback or fix data</text>
<rect class="bx" x="270" y="70" width="170" height="38" rx="5"/>
<text class="s" x="355" y="94" text-anchor="middle">retrain + gate</text>
<rect class="bxo" x="270" y="18" width="170" height="38" rx="5"/>
<text class="s" x="355" y="42" text-anchor="middle">shadow → canary</text>
<path class="ln" d="M355,174 V164" marker-end="url(#ib12Da)"/>
<path class="ln" d="M355,122 V112" marker-end="url(#ib12Da)"/>
<path class="ln" d="M355,70 V60" marker-end="url(#ib12Da)"/>
<text class="s m" x="240" y="232" text-anchor="middle">Retraining is the last resort: check the data and the last deploy first.</text>
</svg>
<figcaption>Alert, triage, fix, and only then retrain; ship the retrain through shadow and canary.</figcaption>
</figure>

### 41. Data drift, concept drift, label drift: define them and rank them by danger.

Data drift (covariate shift): `P(x)` changes, the inputs move (new device, new segment, an upstream pipeline change). Label drift (prior shift): `P(y)` changes, the fraud rate jumps. Concept drift: `P(y|x)` changes, the same input now means something different (fraudsters adapt, a price no longer predicts demand). Concept drift is the worst: the learned mapping is wrong and input monitoring can look perfectly normal. Covariate shift may be harmless if the model is robust, and prior shift can often be corrected by recalibration or a threshold change. Concept drift needs retraining with fresh labels.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 42. (math) PSI: formula, thresholds and what it measures.

PSI = Σ (Aᵢ − Eᵢ) · ln(Aᵢ / Eᵢ) over bins, where E is the reference (training) share and A the current share. It is symmetric KL: PSI = KL(A‖E) + KL(E‖A). Rules of thumb: below 0.1 no significant change; 0.1–0.25 moderate, investigate; above 0.25 major, act. Worked example: E = [0.5, 0.3, 0.2], A = [0.4, 0.35, 0.25] gives (−0.1)ln 0.8 + 0.05 ln 1.1667 + 0.05 ln 1.25 ≈ 0.0223 + 0.0077 + 0.0112 ≈ 0.041, no shift. With A = [0.2, 0.3, 0.5] it is ≈ 0.55, a major shift. Gotchas: bin on reference quantiles, clip empty bins with an epsilon, and only trust PSI on categories with a stable category set.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 43. KS test or PSI: when do you use which?

KS is the maximum gap between two empirical CDFs, D = max|F_ref(x) − F_cur(x)|, with a p-value under the null that both samples come from the same distribution. It uses the whole distribution, needs no bins, works on continuous features, and is sensitive to any difference in location, scale or shape. PSI needs binning (so it depends on the bins) but gives an interpretable magnitude, handles categories, and is the standard in credit-risk monitoring. Use KS as the statistical detector (with enough traffic everything is "significant", so also report effect size), and PSI as the tracked effect size with thresholds. Dashboards should show both plus mean and standard deviation shifts.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 44. Why is KL divergence asymmetric, and why does that matter?

KL(P‖Q) = Σ p log(p/q) is the expected surprise of Q when the truth is P. It punishes Q for assigning low probability where P has mass, but not the reverse: Q can be broad and get away cheaply. It is not a metric (no symmetry, no triangle inequality). The direction matters because it encodes what you penalize: KL(current‖reference) punishes the current distribution for surprising regions, while the reverse punishes missing regions. PSI sums both directions, which is why it is symmetric. KL is also unbounded when q = 0, hence clipping.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 45. How do you measure model quality when labels arrive weeks late?

Layer four options. Delayed-label evaluation: join labels as they arrive and report metrics on the lagged window. Proxy metrics: business signals correlated with the label. Confidence-based performance estimation (CBPE): calibrate confidence against correctness on a reference set, then estimate accuracy from predicted confidence on live traffic. Human review of a sample. Drift stays the early warning. CBPE is cheap but assumes the confidence–correctness relationship is stable, so it breaks under concept drift, exactly when you need it most. Use drift for "something changed now", proxies for "impact now", labels for "truth later".

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 46. Static thresholds or CUSUM for alerting?

A static threshold fires when one value crosses a line: simple, but either noisy (every normal fluctuation) or blind to small persistent shifts. CUSUM accumulates deviations from an expected mean: S⁺ = max(0, S⁺ + x − μ − slack), S⁻ = max(0, S⁻ − x + μ − slack), and alerts when either exceeds a threshold, then resets. It detects small sustained shifts much faster. Two knobs: slack (deviation tolerated) and threshold (evidence needed). The trade-off is the average run length between false alarms and detection delay. Calibrate on history and keep a static limit for sudden spikes.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 47. What should you log for observability of an ML service?

The three pillars plus ML-specific signals. Metrics: latency percentiles, QPS, errors, GPU utilization, queue depth, cost. Logs: request ID, model version, input summary, output score, errors. Traces: the request path through feature store, model and post-processing. ML adds the prediction distribution over time, feature values (with privacy care), label joins when they arrive, model version per prediction, and data freshness and lineage. Log enough to reconstruct a decision (an audit trail) but respect PII: hash or tokenize, sample, set retention. Dashboards by model version and slice, not just global.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 48. A model is wrong in production at 2 AM. Walk me through triage.

First: is it down or wrong? Check errors, latency and recent deploys; roll back if a deploy correlates. Then the inputs: data freshness (is the feature table stale?), upstream schema changes, null spikes, distribution shifts in top features. Then the prediction distribution (sudden change in score mean or positive rate) and the business metric (decline rate, conversion). Compare against the training baseline on the same inputs; slice by segment to see who is affected. If it is data, fix upstream and backfill; if it is the model, roll back to the previous version. Only then consider retraining. Finish with a timeline, root cause and a test that would have caught it.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 49. What is LLMOps, and what is genuinely new compared to classic MLOps?

LLMOps is the lifecycle for systems built on foundation models: prompt and version management, evaluation (much harder), retrieval and vector indexes, guardrails, cost and latency management, and monitoring of free-text outputs. New versus classic: the model itself is non-deterministic, outputs are text judged qualitatively (no simple accuracy), the "model" is often a vendor API you do not train, evaluation needs LLM-as-judge plus humans, cost scales with tokens and context, and safety or prompt injection are real attack surfaces. Unchanged: versioning, CI/CD, registries, monitoring, rollback and data quality.

**Learn:** [LLMOps](../parts/12-mlops.html#llmops-engineering-with-foundation-models) · [AI engineering long read](../notes/ai-engineering-with-foundation-models.html)

### 50. How do you evaluate an LLM application?

In layers. (1) Unit-style assertions on format, schema and refusal behavior. (2) An offline eval set of realistic tasks with reference answers or rubrics, scored by exact checks where possible, LLM-as-judge where not, and human review on a sample. (3) RAG-specific metrics: retrieval recall and precision, answer groundedness and citation correctness, context relevance. (4) Online metrics: thumbs, edit or accept rate, task success, latency, cost, escalation rate. (5) Safety and red-team sets: prompt injection, PII leakage, harmful content. Pin the judge model and prompt, report agreement with humans, and keep the suite as a regression test for every prompt or model change.

**Learn:** [LLMOps](../parts/12-mlops.html#llmops-engineering-with-foundation-models) · [AI engineering long read](../notes/ai-engineering-with-foundation-models.html)

### 51. What are LLM-as-judge biases, and how do you mitigate them?

Documented biases: position (prefers the first answer), verbosity (prefers longer), self-enhancement (prefers its own family's outputs), plus sycophancy and sensitivity to prompt wording. The MT-Bench and Chatbot Arena paper found a strong judge (GPT-4) agrees with humans over 80% of the time, about human–human agreement, but only after accounting for these biases. Mitigate: randomize and swap order then average, control for length, give reference answers and clear rubrics, use a judge from a different family than the candidates, calibrate against human labels, prefer pairwise comparisons, and never let the judge be the only gate for a high-stakes change.

**Learn:** [LLMOps](../parts/12-mlops.html#llmops-engineering-with-foundation-models) · [AI engineering long read](../notes/ai-engineering-with-foundation-models.html)

### 52. RAG, fine-tuning or prompting: how do you choose?

Prompt first: cheapest, fastest, often enough with good instructions and few-shot examples. RAG when the problem is knowledge: facts that change, private documents, citations, per-user access control, or a corpus too big for context. Fine-tuning when the problem is behavior: output format or style, a narrow task, tool-call conventions, latency and cost (a smaller fine-tuned model replaces a long prompt), or domain tone. It is not a reliable way to add facts. Combine them: fine-tune for format, RAG for knowledge. Decide with an eval set, not intuition, and compare cost, latency and maintenance.

**Learn:** [LLMOps](../parts/12-mlops.html#llmops-engineering-with-foundation-models) · [AI engineering long read](../notes/ai-engineering-with-foundation-models.html)
