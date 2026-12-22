# 500 — ML System Design Path

**Part:** 12 MLOps
**Section:** System Design & Optimization
**Status:** done
**Started:** 2026-12-22
**Method:** read the curriculum long read first, then primary sources (papers, official docs, engineering guides). A fact stays only when a source states it.

## What we are looking at

ML system design is the discipline of turning a business problem into a working prediction system: the problem statement, the requirements, the metrics, the data, the model, the serving path, and the loop that keeps all of it honest. Chip Huyen's course defines it as "defining the software architecture, infrastructure, algorithms, and data … to satisfy specified requirements" (<https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html>). The word *system* is doing the work: the model is a component, not the product.

Why this matters now: production ML has failed in the same places for a decade. Google's technical-debt paper named the risks in 2015, the 2022 Paleyes survey still finds them across every deployment stage, and MLOps practice (levels 0–2) is the industry's answer. The design path below is the order in which the decisions have to be made, because each one constrains the next.

## The Restaurant That Only Hired a Chef

The analogy from the curriculum long read: a restaurant with a world-class chef but no menu, no fridge, no waiter, no dishwasher and no customer feedback still fails in a week. The chef is the model. The restaurant is the system.

| Restaurant | ML system |
|---|---|
| Chef | model and training code |
| Menu | problem definition and product spec |
| Suppliers, fridge | data collection, storage, validation |
| Waiters | serving API, latency budget |
| Customer feedback | labels, online metrics |
| Health inspection | requirements, fairness, privacy, legal |
| Accounts | business metrics |

The empirical version of the analogy: in the NeurIPS 2015 paper *Hidden Technical Debt in Machine Learning Systems*, Sculley et al. show that the ML code is a small box in the middle of a much larger diagram of configuration, data collection, data verification, feature extraction, process management, serving infrastructure and monitoring. They also name the debt mechanisms that keep that diagram expensive: entanglement (the "Changing Anything Changes Everything" principle), undeclared consumers, data dependencies, configuration debt, changes in the external world, and hidden feedback loops (<https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html>).

Their 2014 workshop paper *Machine Learning: The High Interest Credit Card of Technical Debt* makes the same point in finance language: quick wins borrowed against future maintenance. It lists boundary erosion, entanglement, hidden feedback loops, undeclared consumers, data dependencies, changes in the external world, and system-level anti-patterns (<https://research.google/pubs/pub43146/>).

The Paleyes, Urma and Lawrence survey (*Challenges in Deploying Machine Learning*, 2022) organizes real case studies by deployment stage: data management, model learning, model verification, model deployment, plus cross-cutting ethics, law, end-user trust and security (<https://arxiv.org/abs/2011.09926>). That list is a good checklist for a design review: for each stage, who owns it, what artifact proves it, what happens when it fails?

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A small model box in the center surrounded by data collection, feature pipeline, serving, data verification, metadata, monitoring, feedback and configuration boxes.">
<text class="h" x="20" y="22">A real ML system</text>
<rect class="bx" x="20" y="44" width="130" height="34" rx="5"/><text class="s" x="85" y="65" text-anchor="middle">data collection</text>
<rect class="bx" x="175" y="44" width="130" height="34" rx="5"/><text class="s" x="240" y="65" text-anchor="middle">feature pipeline</text>
<rect class="bx" x="330" y="44" width="130" height="34" rx="5"/><text class="s" x="395" y="65" text-anchor="middle">serving</text>
<rect class="bx" x="20" y="108" width="130" height="34" rx="5"/><text class="s" x="85" y="129" text-anchor="middle">data verification</text>
<rect class="bxa" x="175" y="108" width="130" height="34" rx="5"/><text class="h" x="240" y="129" text-anchor="middle">model code</text>
<rect class="bx" x="330" y="108" width="130" height="34" rx="5"/><text class="s" x="395" y="129" text-anchor="middle">metadata</text>
<rect class="bx" x="20" y="172" width="130" height="34" rx="5"/><text class="s" x="85" y="193" text-anchor="middle">monitoring</text>
<rect class="bx" x="175" y="172" width="130" height="34" rx="5"/><text class="s" x="240" y="193" text-anchor="middle">feedback</text>
<rect class="bx" x="330" y="172" width="130" height="34" rx="5"/><text class="s" x="395" y="193" text-anchor="middle">configuration</text>
<text class="s m" x="240" y="232" text-anchor="middle">everything around the model decides whether it ships</text>
</svg>
<figcaption>The model is one box; the surrounding pipeline, serving path and feedback loop are the rest of the system.</figcaption>
</figure>

Google Cloud's MLOps guide turns this into three maturity levels (<https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning>):

- **Level 0, manual:** script-driven, data scientist hands a model to an ops team, releases a couple of times a year, no CI/CD, no active performance monitoring. The handoff itself creates training-serving skew.
- **Level 1, pipeline automation:** the training pipeline is automated and retrained with fresh data (continuous training, CT). Data and model validation become pipeline steps.
- **Level 2, CI/CD automation:** the pipeline itself is built, tested and deployed automatically, with source control, a model registry, a feature store, an ML metadata store and a pipeline orchestrator.

The same guide makes the distinction that matters for design: in ML, **CI also tests data, schemas and models**, **CD deploys a pipeline that deploys a service**, and **CT** (retraining on new data) is new relative to ordinary software.

## From Business Problem to ML Problem

The first step is deliberately not about models. Start from the business problem, then find the decision, then the prediction, then the signal.

The curriculum example: a streaming service says "people aren't finding movies they like". That is not an ML problem yet. The translation is:

- **Decision:** what goes on the homepage for this user, in what order?
- **ML task:** score every unseen movie for the user and rank by score.
- **Input:** (user, movie, context).
- **Output:** a relevance score per pair.
- **Consumer:** the homepage ranker.
- **Speed:** one request per page view, inside the page latency budget.
- **Cost of being wrong:** a bad row of recommendations. Annoying, not fatal. In fraud detection or medical triage the same step would demand a different design.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A chain from business problem to decision to ML task to signal, with the KPI, action, interface and label label each label beside its step.">
<defs><marker id="r500b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Translate, don't jump to a model</text>
<rect class="bx" x="30" y="40" width="270" height="38" rx="5"/><text class="s" x="45" y="64">Business: users can't find movies</text>
<text class="s m" x="320" y="64">the KPI</text>
<path class="ln" d="M165,78 V96" marker-end="url(#r500b)"/>
<rect class="bxa" x="30" y="98" width="270" height="38" rx="5"/><text class="s" x="45" y="122">Decision: what to show on the homepage</text>
<text class="s m" x="320" y="122">the action</text>
<path class="ln" d="M165,136 V154" marker-end="url(#r500b)"/>
<rect class="bxa" x="30" y="156" width="270" height="38" rx="5"/><text class="s" x="45" y="180">ML task: rank unseen movies per user</text>
<text class="s m" x="320" y="180">the interface</text>
<path class="ln" d="M165,194 V212" marker-end="url(#r500b)"/>
<rect class="bxo" x="30" y="214" width="270" height="38" rx="5"/><text class="s" x="45" y="238">Signal: watched, rated, skipped</text>
<text class="s m" x="320" y="238">the label</text>
</svg>
<figcaption>Each step narrows the problem: business goal, the decision it changes, the prediction that informs it, and the signal that can train it.</figcaption>
</figure>

A useful test before writing any model code: **is ML needed at all?** Martin Zinkevich's *Rules of ML* opens with "Don't be afraid to launch a product without machine learning" and "Design and implement metrics first" (<https://developers.google.com/machine-learning/guides/rules-of-ml>). If a small rule or a lookup table solves the problem, ship that and keep the ML for where it earns its keep. Google's problem-framing course asks the same question first: is ML a good approach here, and what would success look like (<https://developers.google.com/machine-learning/problem-framing>).

Huyen's project-setup section adds the questions that change the design: who are the users, how is the output used, what are the constraints (latency, cost, interpretability), what data exists, and how will it be evaluated (<https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html>). She stresses that the process is iterative: after looking at the data you may have to reframe the problem; after serving you may learn users behave differently from your assumption.

## Problem definition

The output of this phase is a one-page brief that a reviewer, an engineer and a product manager can all sign. The fields I use:

1. **Decision and action** — what changes in the world when the prediction arrives? Who does it?
2. **Prediction unit** — user, session, item, transaction, document?
3. **Target and label** — what exactly is predicted, how is it observed, with what delay?
4. **Horizon and observation window** — predict churn in the next 30 days, using only data up to day 0.
5. **Task type** — classification, regression, ranking, generation, sequence labeling, anomaly detection.
6. **Output contract** — score, class, top-k list, text? Calibrated probability or raw score?
7. **Baseline** — the current policy or heuristic, not zero.
8. **Error costs** — what does a false positive cost, what does a false negative cost? That asymmetry sets the threshold.
9. **Constraints** — latency, budget, privacy, fairness, explainability.
10. **Counterfactual** — what happens if we do nothing? Is the model better than that?

Task type is not cosmetic. A yes/no classifier outputs a probability that you threshold; a ranker outputs scores whose *order* matters and whose calibration may not; a generator outputs text that needs a different evaluation. The curriculum's warning is real: a team spent six months building "will this user like this movie, yes/no" when the product needed a ranked list. Different loss, different evaluation, different serving.

The label definition is where most problems are hidden. "Churn" could mean no login for 30 days, cancellation, or downgrade. Each choice creates a different learning problem, and each has a different delay before the label exists. If the label only exists *after* the action the model will influence (for example "did the customer accept the retention offer"), the model can learn to predict its own intervention instead of the underlying risk.

Two more disciplines at this stage:

- **Write down what would make you stop.** If the prediction cannot change a decision, or the label arrives after the decision, the project is research, not a product.
- **Specify the behavior, not just the average.** D'Amour et al. (*Underspecification Presents Challenges for Credibility in Modern ML*) show that models with equally good held-out accuracy can behave very differently under stress tests and on subpopulations; a single accuracy number does not specify a model (<https://arxiv.org/abs/2011.03395>). The brief should name the slices and stress conditions that matter before training starts.
- **Name the shortcuts you refuse to accept.** Geirhos et al. show that deep models readily learn spurious cues that happen to work on the i.i.d. test set but fail out of distribution (<https://arxiv.org/abs/2004.07780>). The brief should say which cues are legitimate (e.g., user history) and which are artifacts (e.g., position on the page, a watermark in the scan).

## Requirements specification

A requirement is a sentence someone can test. Vogelsang and Borg interviewed data scientists about requirements engineering for ML and found RE to be the activity where ML systems differ most from traditional software. Their categories (<https://arxiv.org/abs/1908.04674>):

- **Quantitative targets** (functional requirements): accuracy, latency, throughput, not just "it should work".
- **Explainability**: why this prediction, for users, auditors or regulators.
- **Freedom from discrimination**: fairness requirements, with groups and metrics named.
- **Legal and regulatory requirements**: data protection, domain rules, documentation.
- **Data requirements**: volume, quality, freshness, provenance, licensing.

Huyen's production-vs-research comparison adds the operational ones: latency, compute and cost, interpretability, fairness, privacy, robustness (<https://huyenchip.com/machine-learning-systems-design/research-vs-production.html>).

The SRE vocabulary makes requirements measurable. An **SLI** is a quantitative measure of service behavior (e.g., fraction of requests faster than 300 ms), an **SLO** is the target for that SLI (e.g., 99.9% over 28 days), and an **SLA** is the contract with consequences. The **error budget** is 100% minus the SLO: at 99.9%, you are allowed 0.1% failures. The Google SRE Workbook recommends a rolling window (four weeks is a common choice) and alerting on burn rate rather than on every blip (<https://sre.google/workbook/implementing-slos/>).

The arithmetic is worth memorizing:

- 99% availability over 30 days = 7.2 hours of downtime.
- 99.9% = 43.2 minutes.
- 99.95% = 21.6 minutes.

Latency is a distribution, not a number. Report p50/p95/p99, and define the SLI as the proportion of requests below a threshold. Little's law connects the numbers: concurrency = QPS × latency, so 50 QPS at 200 ms means about 10 requests in flight.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A vertical 250 millisecond budget bar split into network 20, parse 20, retrieval 50, model 120 and post-process 40 milliseconds.">
<text class="h" x="20" y="22">A 250 ms latency budget</text>
<text class="s m" x="60" y="120" text-anchor="middle">250 ms</text>
<path class="gr" d="M75,40 V190"/>
<rect class="bx" x="90" y="40" width="70" height="12"/>
<rect class="bx" x="90" y="52" width="70" height="12"/>
<rect class="bxa" x="90" y="64" width="70" height="30"/>
<rect class="bxa" x="90" y="94" width="70" height="72"/>
<rect class="bx" x="90" y="166" width="70" height="24"/>
<text class="s" x="180" y="51">network 20 ms</text>
<text class="s" x="180" y="63">parse 20 ms</text>
<text class="s" x="180" y="84">retrieval 50 ms</text>
<text class="s" x="180" y="135">model 120 ms</text>
<text class="s" x="180" y="183">post-process 40 ms</text>
<text class="s m" x="20" y="222">every stage must fit inside the end-to-end p99, not just the average</text>
</svg>
<figcaption>A latency requirement is a budget: split the end-to-end target across network, retrieval, model and post-processing before choosing any component.</figcaption>
</figure>

Write requirements in testable form: *"Under 50 QPS, p99 end-to-end latency shall be ≤ 250 ms, verified by a load test."* *"The model shall be retrained at least daily and features shall be no older than 15 minutes, verified by the freshness dashboard."* *"For the protected groups in the datasheet, the equalized-odds gap (<https://arxiv.org/abs/1610.02413>) shall be ≤ 2 points, verified by the fairness report."* *"No PII shall appear in prediction logs, verified by a schema scan."*

Breck et al.'s **ML Test Score** turns "production ready" into 28 concrete tests across data, model, ML infrastructure and monitoring (<https://research.google/pubs/pub46555/>). It is a good starting list for the verification column of the requirements table: each test either passes or it does not.

Risk and governance requirements belong here too. The NIST AI Risk Management Framework organizes them into four functions: **Govern, Map, Measure, Manage** (<https://www.nist.gov/itl/ai-risk-management-framework>). Map the system and its context, measure the risks you named, manage them with owners and mitigations, and govern the whole thing with policy and accountability.

Finally: requirements are trade-offs. Latency fights accuracy, cost fights freshness, interpretability fights model size, fairness fights some accuracy targets. The design brief should state which one wins when they collide, and who decided.

## Three Layers of Truth: Metrics That Matter

The curriculum names three layers, each owned by a different person:

1. **Offline / model metrics** (ML engineers): NDCG@k, precision@k, recall, F1, AUC, RMSE, calibration. Cheap, fast, computed on historical data.
2. **Online / product metrics** (product managers): click-through rate, watch-through rate, session length, conversion. Measured on live traffic with an experiment.
3. **Business metrics** (executives): revenue, retention, churn, margin, support cost. Lag by weeks or months.

Each layer is a **proxy** for the one above it. The offline metric is a proxy for the online metric, which is a proxy for the business outcome. The chain is only as good as its weakest link, and every link has to be tested rather than assumed.

The classic failure, from the long read: NDCG@10 is perfect on held-out data, so you ship. CTR ticks up because one heavy user clicks a familiar title, but retention drops because the recommendations are boring. Offline perfect, online slightly up, business down. If you only watch the layer you own, you ship the wrong thing.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="A metric tree with business metrics on the left, product metrics in the middle and model metrics on the right, plus a guardrail bar at the bottom.">
<defs><marker id="r500c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A metric tree with thresholds</text>
<text class="s m" x="83" y="48" text-anchor="middle">business</text>
<text class="s m" x="251" y="48" text-anchor="middle">product / online</text>
<text class="s m" x="419" y="48" text-anchor="middle">model / offline</text>
<rect class="bxo" x="20" y="58" width="126" height="36" rx="5"/><text class="s" x="83" y="81" text-anchor="middle">retention ≥ 90%</text>
<rect class="bx" x="20" y="112" width="126" height="36" rx="5"/><text class="s" x="83" y="135" text-anchor="middle">revenue</text>
<rect class="bx" x="20" y="166" width="126" height="36" rx="5"/><text class="s" x="83" y="189" text-anchor="middle">support cost</text>
<rect class="bxa" x="188" y="58" width="126" height="36" rx="5"/><text class="s" x="251" y="81" text-anchor="middle">CTR +2%</text>
<rect class="bxa" x="188" y="112" width="126" height="36" rx="5"/><text class="s" x="251" y="135" text-anchor="middle">watch-through</text>
<rect class="bxa" x="188" y="166" width="126" height="36" rx="5"/><text class="s" x="251" y="189" text-anchor="middle">session length</text>
<rect class="bx" x="356" y="58" width="126" height="36" rx="5"/><text class="s" x="419" y="81" text-anchor="middle">NDCG@10</text>
<rect class="bx" x="356" y="112" width="126" height="36" rx="5"/><text class="s" x="419" y="135" text-anchor="middle">recall@20</text>
<rect class="bx" x="356" y="166" width="126" height="36" rx="5"/><text class="s" x="419" y="189" text-anchor="middle">calibration ECE</text>
<path class="ln" d="M146,76 H180" marker-end="url(#r500c)"/>
<path class="ln" d="M146,130 H180" marker-end="url(#r500c)"/>
<path class="ln" d="M146,184 H180" marker-end="url(#r500c)"/>
<path class="ln" d="M314,76 H348" marker-end="url(#r500c)"/>
<path class="ln" d="M314,130 H348" marker-end="url(#r500c)"/>
<path class="ln" d="M314,184 H348" marker-end="url(#r500c)"/>
<rect class="bxw" x="20" y="214" width="462" height="28" rx="5"/><text class="s" x="251" y="233" text-anchor="middle">guardrails: latency, errors, fairness gap, cost</text>
</svg>
<figcaption>Every business metric should have a product metric and a model metric under it, plus guardrails that can veto a launch.</figcaption>
</figure>

Two additions make the three layers usable:

- **One primary online metric (the OEC).** Kohavi's experiment guide calls it the Overall Evaluation Criterion: the single metric the experiment is judged on. It must be a good proxy for the goal, sensitive enough to move in a reasonable sample, and hard to game (<https://experimentguide.com/>).
- **Guardrails and counter metrics.** Guardrails are metrics that must not get worse (latency, crash rate, unsubscribes, policy violations). Counter metrics explain *why* the primary moved. A launch decision is: OEC up, no guardrail breached.

Then the oldest warning in measurement applies. Goodhart's law: "Any observed statistical regularity will tend to collapse once pressure is placed upon it for control purposes." The popular paraphrase, often attributed to Marilyn Strathern, is "when a measure becomes a target, it ceases to be a good measure" (<https://en.wikipedia.org/wiki/Goodhart%27s_law>). Optimizing CTR produces clickbait; optimizing watch time produces long boring videos; optimizing NDCG produces a model that re-shows what users already watched. Guardrails and periodic re-validation against the layer above are the defense.

## Metrics and objectives

Three words that people use interchangeably and should not:

- **Objective:** what you actually want (happy, retained users).
- **Metric:** what you measure as a stand-in (CTR, NDCG, churn rate).
- **Loss:** what the training algorithm minimizes (log loss, pairwise ranking loss).

Zinkevich's rules on this: don't overthink which objective you choose to directly optimize, and choose a simple observable metric to optimize as a proxy for the objective (<https://developers.google.com/machine-learning/guides/rules-of-ml>). The proxy is a bet; the bet has to be checked.

**Offline evaluation protocol.** Fix a test set before you look at it. Split by time when the future differs from the past (the default in production), and by entity when rows share a user or document. Deduplicate near-identical rows across splits. Report confidence intervals, not just point estimates. Report per-slice metrics, not just the average. Run stress tests (synthetic corruptions, shifted subgroups) because average accuracy hides underspecification.

One more trap: logged data from one policy cannot directly evaluate a different policy. The logged clicks only exist for what the old policy showed. Counterfactual estimators (replay, importance sampling, doubly robust) are the standard fix, with the caveat that they need logged propensities and overlap (Li et al., <https://arxiv.org/abs/1003.5956>).

**The metric depends on the task.** For binary classification with rare positives, PR-AUC says more than ROC-AUC; calibration (reliability curve, ECE, Brier score) matters when the score is used as a probability. For ranking, NDCG and MAP care about order, recall@k cares about coverage, and MRR cares about the first hit. For generation, there is no single number: task success, human preference, faithfulness to sources, safety, latency and cost all have to be reported.

**Online evaluation.** An A/B test is the only routine way to see causal effect. Design choices that decide whether it is trustworthy (Kohavi's guide):

- **Randomization unit:** user, session, or request. It must match the metric's unit and avoid contamination.
- **Power:** with 80% power and 5% significance, the sample per arm is roughly `16 * variance / delta^2`. For a 10% conversion rate and a 1% relative lift (0.1 percentage point), that is about 1.4 million users per arm. Small effects are expensive to detect.
- **Novelty and primacy effects:** early results can fade or reverse; run long enough to cover a full cycle.
- **Interference:** social networks and marketplaces violate the assumption that one user's treatment doesn't affect another (SUTVA). Use cluster randomization or switchbacks.
- **Peeking and multiple testing:** looking repeatedly and stopping when significant inflates false positives; use sequential tests or a fixed horizon, and correct for many metrics.
- **Segments:** a flat average can hide a big win in one group and a big loss in another.

**Surrogate metrics.** When the business outcome takes months, measure a short-term proxy and validate it against the long-term outcome. A concrete, published example: Netflix evaluated a 14-day surrogate index against directly measured 63-day effects across 200 A/B tests (1,098 arms) and found the inferences agreed about 95% of the time; among tests that were launched on the 63-day effect, the surrogate recovered 79% and 65% recall in two settings (<https://arxiv.org/abs/2311.11922>). That is what a validated proxy looks like: a number, with a known failure rate, not a hope.

**When A/B testing is impossible:** observational causal inference (with its assumptions), uplift modeling, interleaving for ranking, switchback designs for time-dependent markets, or the surrogate index above.

**Metric contracts.** Every metric that can page someone or block a launch needs a contract: name, plain-language definition, numerator and denominator, data source, owner, threshold, and the action when it breaches. Without that, two teams will report different churn numbers in the same meeting.

Finally, monitor the inputs as well as the outputs: data freshness, null rate, schema violations, distribution drift, prediction drift, and delayed-label performance. A model that silently stops receiving one feature can look healthy on latency while being wrong on quality.

## Where Signal Lives: Data Strategy

The curriculum's three honesty checks before months of engineering:

1. **Do we have enough data?** Three users and five movies cannot train anything. (The long read suggests roughly 10 interactions per user and per item as a rule of thumb for recommenders.)
2. **Is the signal actually in the data?** If you only log clicks, you learn clickbait, not enjoyment. If you log watches to completion, you learn something closer to satisfaction.
3. **Can the organization act on the prediction?** If the homepage is hardcoded for six months, the best model is a warehouse ornament.

Then the data strategy itself. Huyen's framing: data is the part that decides whether the model can work at all, and the data loop (collect → label → train → deploy → collect) is the product's engine (<https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html>).

**Explicit vs implicit signal.** Ratings are explicit: sparse, high quality, biased toward people who bother to rate. Watch time, clicks, searches and skips are implicit: abundant, noisy, ambiguous (50% watched could mean bored or interrupted). The label definition has to say how ambiguous signals are resolved.

**Sampling and selection bias.** Production logs are generated by the current policy. A model trained on them learns what the old policy chose to show, not what users would like. The standard fixes are importance weighting (weight each logged example by the inverse probability that the old policy showed it), logging propensities, and keeping some exploration traffic. Zinkevich's rules cover the same ground for training data: train on data as similar as possible to serving data, use importance weighting for sampled data, and validate on time-based splits (<https://developers.google.com/machine-learning/guides/rules-of-ml>).

**Training-serving skew.** The model sees different feature values in training and serving because the code that computes them differs, the data changed, or the feedback loop moved. Zinkevich's advice: check for skew at first deployment, log the features used at serving time, and share the transformation code. The feature-store pattern is the structural fix: one definition, an offline store for training and a low-latency online store for serving, with **point-in-time joins** so a training row only sees feature values that existed at prediction time (<https://docs.feast.dev/getting-started/concepts/point-in-time-joins>). Google's MLOps guide lists the same benefit: avoid training-serving skew by using the feature store as the data source for experimentation, continuous training and online serving (<https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning>).

**Leakage.** Kaufman, Rosset and Perlich formalized leakage in data mining as information about the target that would not be available at prediction time; it inflates offline scores and collapses in production (<https://doi.org/10.1145/2020408.2020496>). Common forms: using the label's own future, joining a table that was written after the fact, splitting randomly when rows are duplicated or time-ordered, normalizing with statistics from the full dataset, and target encoding computed before the split.

**Feedback loops.** The model's own decisions shape the next training set. Recommenders show items, users see only those, the next model learns that those items are popular. Position bias is the ranking version. Zinkevich's rules warn about positional features and feedback loops; the practical defenses are to log position and propensity, hold out exploration traffic, and evaluate with counterfactual estimators. The technical-debt papers call these hidden feedback loops one of the main sources of long-term maintenance cost.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A four-step loop: model, what users see, logged data, labels and features, back to the model, with a warning that the loop learns from its own choices.">
<defs><marker id="r500e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The flywheel is also a bias loop</text>
<rect class="bxa" x="170" y="40" width="140" height="40" rx="6"/><text class="s" x="240" y="65" text-anchor="middle">model v1</text>
<rect class="bx" x="320" y="120" width="140" height="40" rx="6"/><text class="s" x="390" y="145" text-anchor="middle">what users see</text>
<rect class="bx" x="170" y="200" width="140" height="40" rx="6"/><text class="s" x="240" y="225" text-anchor="middle">logged data</text>
<rect class="bx" x="20" y="120" width="140" height="40" rx="6"/><text class="s" x="90" y="145" text-anchor="middle">labels + features</text>
<path class="la" d="M310,60 Q370,75 375,115" marker-end="url(#r500e)"/>
<path class="la" d="M390,160 Q385,190 315,212" marker-end="url(#r500e)"/>
<path class="la" d="M170,220 Q110,200 95,165" marker-end="url(#r500e)"/>
<path class="la" d="M90,120 Q105,80 165,62" marker-end="url(#r500e)"/>
<text class="s wa" x="240" y="150" text-anchor="middle">the loop learns from</text>
<text class="s wa" x="240" y="168" text-anchor="middle">its own choices</text>
<text class="s m" x="20" y="275">position bias · only shown items · delayed labels · self-fulfilling labels</text>
</svg>
<figcaption>Deployed models generate their own next training data, so the biases in what was shown get baked into the next model unless they are logged and corrected.</figcaption>
</figure>

**Labels.** Define positive, negative, horizon and delay. Check agreement between annotators. Expect missing-not-at-random labels: the cases that got reviewed are not a random sample. Confident learning (Northcutt et al.) estimates which labels are likely wrong from the model's own predicted probabilities, then prunes or ranks them rather than trusting every label (<https://arxiv.org/abs/1911.00068>).

**Documentation.** A datasheet (Gebru et al.) records motivation, composition, collection, preprocessing and labeling, uses, distribution and maintenance (<https://arxiv.org/abs/1803.09010>). A model card (Mitchell et al.) records model details, intended use, factors, metrics, evaluation and training data, quantitative analyses (disaggregated by group), ethical considerations and caveats (<https://arxiv.org/abs/1810.03993>). These are not bureaucracy: they are the requirements and the evidence in one place.

**Data cascades and governance.** Sambasivan et al.'s CHI 2021 paper *"Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI* names the pattern where small data problems compound downstream into model failures, while data work is undervalued relative to modeling (<https://doi.org/10.1145/3411764.3445518>). The design response is to treat data quality as a first-class requirement with owners and tests, not as an ETL detail. Privacy and security belong here too: minimize PII, tag it, restrict access, set retention, aggregate before logging, and check the legal basis for training on the data.

## Data design

Strategy says where signal lives; data design says how it is stored, joined, validated and versioned. The core objects:

- **Entities:** user, item, session, transaction, document. A stable key each.
- **Events:** what happened, when (`user_id`, `event_time`, `event_type`, payload). Immutable, append-only.
- **Labels:** `entity_id`, `prediction_time`, `label_time`, `label`, `label_source`.
- **Features:** `entity_id`, `event_time`, feature values. Time-stamped rows, not overwritten snapshots.
- **Predictions:** `entity_id`, `prediction_time`, `model_version`, the features actually used, score, decision, propensity. This table is how you debug and how you build honest next-generation training data.
- **Metadata:** dataset versions, schema versions, owners, lineage.

The grain and the timestamps are the design. A feature row stamped `t_event` may be used for a prediction at `t_pred` only if `t_event <= t_pred`; a label observed in `(t_pred, t_pred + h]` must never feed a feature. That is the point-in-time join, and getting it wrong is the most common silent leak.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="A timeline with feature events at Mar 1, Mar 20 and Apr 9, a prediction time at Apr 1 and a label window after it that must not be used.">
<defs><marker id="r500d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Point-in-time join: only the past</text>
<path class="ln" d="M30,170 H470" marker-end="url(#r500d)"/>
<path class="gr" d="M60,170 V162"/><path class="gr" d="M190,170 V162"/><path class="gr" d="M300,170 V162"/><path class="gr" d="M425,170 V162"/>
<text class="s m" x="60" y="190" text-anchor="middle">Mar 1</text>
<text class="s m" x="190" y="190" text-anchor="middle">Mar 20</text>
<text class="s m" x="425" y="190" text-anchor="middle">Apr 15</text>
<path class="lw dash" d="M300,60 V205"/>
<text class="s wa" x="306" y="220">prediction time t = Apr 1</text>
<path class="lw" d="M300,75 H425"/><path class="lw" d="M300,70 V80"/><path class="lw" d="M425,70 V80"/>
<text class="s wa" x="362" y="62" text-anchor="middle">label window (t, t+14d]</text>
<circle class="fa" cx="100" cy="145" r="5"/><text class="s" x="100" y="132" text-anchor="middle">price 10</text>
<circle class="fa" cx="210" cy="145" r="5"/><text class="s" x="210" y="132" text-anchor="middle">price 12</text>
<circle class="fw" cx="390" cy="145" r="5"/><text class="s wa" x="390" y="132" text-anchor="middle">price 9</text>
<path class="gr" d="M100,145 V170"/><path class="gr" d="M210,145 V170"/><path class="gr" d="M390,145 V170"/>
<text class="s ac" x="150" y="240">join at t uses the latest event with time ≤ t</text>
</svg>
<figcaption>At prediction time the join may see the Mar 20 price but never the Apr 9 one, even though the Apr 9 row exists in the warehouse today.</figcaption>
</figure>

A point-in-time join in SQL, the safest shape:

```sql
select l.entity_id, l.prediction_time, l.label, f.price_usd
from labels l
left join lateral (
  select price_usd
  from features f
  where f.entity_id = l.entity_id
    and f.event_time <= l.prediction_time
  order by f.event_time desc
  limit 1
) f on true
```

This picks the latest feature row at or before the prediction timestamp, per entity. A naive `join ... on entity_id` picks an arbitrary row and leaks the future.

**Schema rules that save time later:** UTC timestamps; units in names (`price_usd`, `latency_ms`); enums instead of free text; explicit nullability; no PII in feature tables (or tagged and access-controlled); one event table per fact, not one wide table per team's convenience.

**Validation.** TensorFlow Data Validation shows the pattern: infer a schema from statistics, validate new data against it, and get anomalies when types, ranges or required values change. It also has skew comparators between training and serving (L-infinity for categorical features, Jensen-Shannon divergence for both numeric and categorical) and drift comparators between days of training data. Schema *environments* exist because labels are present in training and absent in serving, which should not be an anomaly (<https://www.tensorflow.org/tfx/data_validation/get_started>). Every pipeline should have equivalent checks: expectations, freshness, null rate, row count, distribution shift, and a quarantine path for bad batches.

**Splits.** Random splits are wrong for temporal data and for grouped data (same user, same document). Use a time split (train on the past, validate on the future) and a group split (no entity in two splits), and deduplicate before splitting. This is the same advice as Zinkevich's time-based validation rule, applied at the data layer.

**Versioning and lineage.** Data must be immutable and versioned, or a 3 a.m. regression cannot be explained. Keep a hash or snapshot per dataset (DVC, lakeFS, Delta/Iceberg), a model registry entry that points at the exact training snapshot, and lineage from raw table → feature view → model → prediction. Google's MLOps guide records pipeline versions, parameters, artifacts and metrics in the metadata store for exactly this reason.

**Quality dimensions** to check explicitly: accuracy, completeness, consistency, timeliness, validity, uniqueness. They map to concrete tests: referential integrity, null fraction, duplicate keys, value ranges, freshness lag, schema conformance.

**Data contracts.** The producing team and the consuming model team agree on schema, semantics, freshness SLA, owner and on-call. Without a contract, an upstream rename is an outage.

**Back-of-envelope sizing.** `bytes ≈ rows × features × bytes_per_value`, plus overhead. A hundred million training rows with two hundred float32 features is roughly 80 GB before compression. Serving size is `QPS × payload × retention` for logs. These estimates decide whether the design is a laptop job or a cluster job, and they belong in the brief before anyone writes code.

## Putting the path together

The order matters because each step narrows the next:

1. **Business problem and decision.** Who hurts, what decision changes, what is the value? Artifact: a paragraph with a stakeholder.
2. **ML formulation.** Unit, target, horizon, output, consumer, speed, cost of error. Artifact: the translation chain.
3. **Problem definition.** The one-page brief with label definition, baseline, error costs and stop conditions. Artifact: a signed brief.
4. **Requirements.** Functional and non-functional, testable, with SLOs and error budgets, fairness, privacy, legal, explainability, cost. Artifact: a requirements table with verification methods.
5. **Metrics.** The tree from business → product → model → data quality, one OEC, guardrails, counter metrics, metric contracts. Artifact: a metric dictionary.
6. **Data strategy.** Enough data, signal present, org can act, sampling and feedback bias, labels, privacy, documentation. Artifact: a data strategy memo.
7. **Data design.** Entities, events, labels, features, predictions; point-in-time joins; schema; validation; splits; versioning; contracts. Artifact: a schema and a validation suite.
8. **Model and serving design.** Baseline first, then the simplest model that clears the requirement; batch vs online vs streaming; latency budget; fallback. Artifact: an architecture diagram and a model card.
9. **Monitoring and the loop.** Dashboards, alerts, drift, delayed-label evaluation, retrain triggers, experiment plan, runbook. Artifact: an on-call runbook.

A design review can then ask nine questions, one per step: *Whose decision changes? What exactly is predicted? How is it labeled? What must be true for it to ship? How would we know the offline win is real? Where does the data come from and what is it missing? Can we reproduce a training row? What breaks at 3 a.m.? Who gets paged?*

## Failure map

| Symptom | Root layer | Early warning | Fix |
|---|---|---|---|
| Offline metric up, online flat | metrics / proxy | A/B test shows no effect | Re-validate the proxy, change the offline metric |
| Online metric up, retention down | metrics / guardrails | Guardrail dashboard | Add guardrails, re-check the OEC |
| Great model, unusable latency | requirements | Load test before launch | Latency budget, smaller model, cache, cascade |
| Quality drops after deploy | data / skew | Training-serving parity check | One pipeline, feature store, log serving features |
| Retrain makes it worse | data / leakage or drift | Compare train vs serving distributions | Point-in-time joins, time-based split |
| Nobody uses the predictions | problem definition | No decision in the brief | Stop, reframe with the decision owner |
| Metrics disagree across teams | metric contracts | Two churn numbers | One definition, owner and source |

## Recall

1. **What is the difference between the business problem, the ML problem and the model?**
   The business problem is the outcome that hurts (retention); the ML problem is the prediction task that informs a decision (rank unseen movies for a user); the model is one implementation of that task (a scoring function). Each level constrains the next, and the metric tree connects them.

2. **Why are there three layers of metrics and why must each link be tested?**
   Offline metrics are cheap proxies for online behavior, and online behavior is a proxy for business value. A proxy can drift from the thing it stands for, so each link (offline → online, online → business) needs an A/B test or a validated surrogate before it is trusted.

3. **What belongs in a requirements specification for an ML system?**
   Testable functional targets (accuracy, latency, throughput), plus explainability, fairness, legal/regulatory, data requirements, privacy/security, cost and robustness. Each requirement needs a threshold and a verification method (load test, fairness report, schema scan).

4. **What is training-serving skew and what prevents it?**
   A difference between feature values (and therefore performance) in training and serving, caused by different code paths, changed data or feedback loops. Prevent it with one shared transformation definition, a feature store with offline/online parity, point-in-time joins, and logging the serving features.

5. **Why is a random train/test split often wrong?**
   It leaks the future (a row from tomorrow trains a model that predicts today) and leaks entities (the same user or near-duplicate document in both splits). Use time-based and group-based splits, and deduplicate first.

6. **What makes an A/B test trustworthy?**
   A randomization unit that matches the metric, enough power for the effect you care about, a fixed horizon or sequential method (no naive peeking), one pre-registered OEC, guardrails, and segment checks for interference and heterogeneity.

7. **What is the difference between data strategy and data design?**
   Strategy decides which data is worth collecting and whether the signal can support the decision; design decides how that data is keyed, joined, validated, split and versioned so the training and serving rows mean the same thing.

8. **Why can a perfect offline score be a bad model?**
   Because the offline metric is only a proxy, and it can be optimized in ways the product does not reward (re-showing already-watched items, exploiting position, fitting leaked labels). The average can also hide subgroup failures (underspecification), so slices and stress tests are part of the evaluation.

## Sources

- Sculley et al., *Hidden Technical Debt in ML Systems*, NeurIPS 2015: <https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html>
- Sculley et al., *Machine Learning: The High Interest Credit Card of Technical Debt*, 2014: <https://research.google/pubs/pub43146/>
- Paleyes, Urma, Lawrence, *Challenges in Deploying Machine Learning*, 2022: <https://arxiv.org/abs/2011.09926>
- Huyen, *ML Systems Design* course notes: <https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html>
- Zinkevich, *Rules of ML*: <https://developers.google.com/machine-learning/guides/rules-of-ml>
- Google Cloud, *MLOps: Continuous delivery and automation pipelines*: <https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning>
- Vogelsang, Borg, *Requirements Engineering for ML*, 2019: <https://arxiv.org/abs/1908.04674>
- Google SRE Workbook, *Implementing SLOs*: <https://sre.google/workbook/implementing-slos/>
- NIST, *AI Risk Management Framework*: <https://www.nist.gov/itl/ai-risk-management-framework>
- Kohavi et al., *Trustworthy Online Controlled Experiments*: <https://experimentguide.com/>
- Zhang et al., *Evaluating the Surrogate Index ... 200 A/B Tests at Netflix*, 2023: <https://arxiv.org/abs/2311.11922>
- Feast docs, *Point-in-time joins*: <https://docs.feast.dev/getting-started/concepts/point-in-time-joins>
- TensorFlow Data Validation, *Get started*: <https://www.tensorflow.org/tfx/data_validation/get_started>
- Breck et al., *The ML Test Score*, IEEE Big Data 2017: <https://research.google/pubs/pub46555/>
- D'Amour et al., *Underspecification*, 2020: <https://arxiv.org/abs/2011.03395>
- Geirhos et al., *Shortcut Learning in Deep Neural Networks*, 2020: <https://arxiv.org/abs/2004.07780>
- Mitchell et al., *Model Cards for Model Reporting*, 2019: <https://arxiv.org/abs/1810.03993>
- Gebru et al., *Datasheets for Datasets*, 2018: <https://arxiv.org/abs/1803.09010>
- Northcutt et al., *Confident Learning*, 2019: <https://arxiv.org/abs/1911.00068>
- Kaufman, Rosset, Perlich, *Leakage in Data Mining*, KDD 2011: <https://doi.org/10.1145/2020408.2020496>
- Sambasivan et al., *Data Cascades in High-Stakes AI*, CHI 2021: <https://doi.org/10.1145/3411764.3445518>
- Hardt et al., *Equality of Opportunity in Supervised Learning*, 2016: <https://arxiv.org/abs/1610.02413>
- Li et al., *Unbiased Offline Evaluation of Contextual-Bandit-Based News Article Recommendation*, 2010: <https://arxiv.org/abs/1003.5956>
- Wikipedia, *Goodhart's law*: <https://en.wikipedia.org/wiki/Goodhart%27s_law>
