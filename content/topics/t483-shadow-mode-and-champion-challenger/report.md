# 483 — Shadow Mode and the Champion-Challenger Pattern

**Part:** 12 MLOps > Monitoring, Drift & Observability > Shadow Mode and the Champion-Challenger Pattern
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The decision behind the pattern

A trained model is not a deployed model. Deployment is a decision under uncertainty: the candidate may be more accurate on the holdout set and still lose money in production, because the holdout is not the world. Traffic changes, users adapt, upstream features break, the candidate is slower, or it is better on average and worse for the segment that matters.

Google's *Rules of ML* states the discipline in one line: **"Measure the delta between models"** (Rule #24, https://developers.google.com/machine-learning/guides/rules-of-ml). The delta that matters is not the difference between two offline scores; it is the difference between what the current model does and what the candidate would do on the same live requests, ideally with the same users, at the same time.

Shadow mode and champion-challenger are the two names this idea goes by in practice:

- **Shadow mode** (also *dark launch*, *shadow deployment*, *traffic mirroring*) runs the candidate on a copy of live traffic while users keep seeing the champion's output.
- **Champion-challenger** is the organizational loop around that: the champion is the model in production, challengers compete against it through a series of gates (offline, shadow, canary, A/B), and exactly one gets promoted.

Related patterns fill the space between "nobody sees the new model" and "everybody does": canary releases, A/B tests, interleaving, multi-armed bandits and off-policy evaluation.

## The pattern family at a glance

| Pattern | Who sees the candidate's output | What you can learn | Typical cost | Main risk |
|---|---|---|---|---|
| Off-policy evaluation (OPE) | Nobody | Estimated value of a policy from logs | Cheap | Assumption-heavy; garbage without overlap |
| Shadow / dark launch | Nobody | Latency, errors, resource use, agreement, quality on delayed labels | 2× inference | Doubled load; no user-impact signal |
| Canary | A small slice (1–5%) | Operational health plus early quality signals | Low | Small n; needs fast rollback |
| A/B test | A randomized split | Causal effect on user and business metrics | Statistical + product cost | Peeking, low power, interference |
| Interleaving | Both, blended in one list | Which ranker users prefer | Low | Ranking systems only |
| Multi-armed bandit | Adaptive share | Cumulative reward while learning | Medium | Adaptive data complicates inference |
| Champion-challenger | Depends on the gate | A standing process that promotes the best validated model | Organizational | Process theater; stale champion |

The rest of this note takes each one apart, then puts them back together as a lifecycle.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Four levels of exposure. Shadow exposes zero percent of users, canary one to five percent, an A/B test a randomized split, and a full rollout everyone. Evidence gets stronger and risk grows from left to right.">
<defs><marker id="p483a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Exposure vs evidence</text>
<rect class="bxo" x="18" y="44" width="102" height="72" rx="6"/>
<text class="h" x="69" y="66" text-anchor="middle">Shadow</text>
<text class="s" x="69" y="86" text-anchor="middle">0% see output</text>
<text class="s m" x="69" y="104" text-anchor="middle">ops + agreement</text>
<rect class="bxa" x="132" y="44" width="102" height="72" rx="6"/>
<text class="h" x="183" y="66" text-anchor="middle">Canary</text>
<text class="s" x="183" y="86" text-anchor="middle">1–5% exposed</text>
<text class="s m" x="183" y="104" text-anchor="middle">ops + early signal</text>
<rect class="bxa" x="246" y="44" width="102" height="72" rx="6"/>
<text class="h" x="297" y="66" text-anchor="middle">A/B test</text>
<text class="s" x="297" y="86" text-anchor="middle">randomized split</text>
<text class="s m" x="297" y="104" text-anchor="middle">causal quality</text>
<rect class="bxw" x="360" y="44" width="102" height="72" rx="6"/>
<text class="h" x="411" y="66" text-anchor="middle">Full rollout</text>
<text class="s" x="411" y="86" text-anchor="middle">100% exposed</text>
<text class="s m" x="411" y="104" text-anchor="middle">no comparison</text>
<path class="ln" d="M30,150 H448" marker-end="url(#p483a)"/>
<text class="s" x="30" y="172">cheap, safe, weak user evidence</text>
<text class="s" x="448" y="172" text-anchor="end">expensive, risky, strong user evidence</text>
</svg>
<figcaption>Moving right buys stronger evidence and pays for it with user exposure: shadow learns everything except user impact.</figcaption>
</figure>

## Shadow mode: the candidate works, nobody sees it

### Definition and origin

Google's CRE team defines a dark launch precisely: "A dark launch sends a copy of real user-generated traffic to your new service, and discards the result from the new service before it's returned to the user" (https://cloud.google.com/blog/products/gcp/cre-life-lessons-what-is-a-dark-launch-and-what-does-it-do-for-me). Two things follow from that definition:

1. You can verify the new service handles realistic queries the same way the old one does, so you don't introduce a regression.
2. You can measure how it performs under realistic load.

Martin Fowler's bliki entry on *DarkLaunching* makes the same point: the feature is exercised by real traffic before it is visible (https://martinfowler.com/bliki/DarkLaunching.html). The name is older than ML; it comes from continuous delivery, where the "dark" part means hidden from users.

### Architecture: where the copy is made

There are three common places to fork traffic:

- **At the proxy or service mesh.** Istio's mirroring task configures a route that sends 100% of traffic to `v1` and also mirrors it to `v2`; mirrored requests arrive with the Host/Authority header suffixed `-shadow` (https://istio.io/latest/docs/tasks/traffic-management/mirroring). Envoy's request mirror policy is the underlying primitive: a second upstream receives a copy, and the response is discarded.
- **In the application layer.** The serving code calls both models and returns only the champion's answer. This is what most ML platforms document: Seldon says shadow traffic is duplicated to both a main and a shadow model, "the responses to requests that reach the end user are only from the main model, not the shadow," and the shadow requests can be logged and monitored (https://docs.seldon.ai/seldon-enterprise-platform/product-tour/rollout-strategies/shadow).
- **By replaying logs.** Capture requests in production, run them later against the candidate in batch. Amazon's shadow-deployment write-up lists exactly this offline option: capture requests and responses with Model Monitor, then invoke the new model with batch transform and compare (https://aws.amazon.com/blogs/machine-learning/deploy-shadow-ml-models-in-amazon-sagemaker/).

SageMaker's shadow tests are the managed version of the same idea: compare the new model, container or instance against the deployed one "without any end user impact," to evaluate operational metrics such as latency and error rate before promotion (https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html). Azure ML's safe-rollout docs describe the adjacent blue-green strategy: send a small subset of requests to the new version before rolling it out completely (https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A request goes from the user to the gateway, which sends it to the champion. The champion's answer returns to the user. The gateway also copies the request to the challenger, whose answer goes only to a log and comparison store, never back to the user.">
<defs><marker id="p483b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Shadow traffic flow</text>
<rect class="bx" x="20" y="96" width="70" height="44" rx="6"/>
<text x="55" y="123" text-anchor="middle">User</text>
<rect class="bx" x="120" y="96" width="92" height="44" rx="6"/>
<text x="166" y="123" text-anchor="middle">Gateway</text>
<rect class="bxo" x="260" y="44" width="110" height="44" rx="6"/>
<text x="315" y="71" text-anchor="middle">Champion v1</text>
<rect class="bxa" x="260" y="164" width="110" height="44" rx="6"/>
<text x="315" y="191" text-anchor="middle">Challenger v2</text>
<rect class="bx" x="390" y="96" width="70" height="44" rx="6"/>
<text class="s" x="425" y="116" text-anchor="middle">Log +</text>
<text class="s" x="425" y="132" text-anchor="middle">compare</text>
<path class="ln" d="M90,118 H118" marker-end="url(#p483b)"/>
<path class="ln" d="M212,112 H228 V66 H258" marker-end="url(#p483b)"/>
<text class="s" x="222" y="94" text-anchor="middle">serve</text>
<path class="ln dash" d="M212,124 H228 V186 H258" marker-end="url(#p483b)"/>
<text class="s m" x="222" y="160" text-anchor="middle">mirror</text>
<path class="lo" d="M315,44 V22 H55 V94" marker-end="url(#p483b)"/>
<text class="s ok" x="180" y="16">response to the user</text>
<path class="ln" d="M370,66 H386 V108 H388" marker-end="url(#p483b)"/>
<path class="ln" d="M370,186 H386 V130 H388" marker-end="url(#p483b)"/>
<text class="s wa" x="315" y="228" text-anchor="middle">answer discarded, never served</text>
</svg>
<figcaption>The user's request is served once by the champion; the challenger receives a copy and writes only to logs.</figcaption>
</figure>

### What shadow mode can and cannot tell you

**Can:**

- **Operational health:** p50/p99 latency, timeout rate, error codes, CPU/GPU/memory, throughput, cost per request. This is exactly what SageMaker's shadow tests are for.
- **Behavioral agreement:** how often the candidate's prediction equals the champion's; score distributions; top-k overlap for ranking; calibration; refusal or abstention rate for LLMs; output length.
- **Quality against delayed labels:** once ground truth arrives, score both models on the same logged requests. This is a paired comparison, so it is much more sensitive than comparing two different time windows.
- **Failure archaeology:** you can inspect every disagreement, which is often worth more than the aggregate metric.

**Cannot:**

- **Measure user impact.** Together AI's write-up says it directly: shadow traffic "can't answer" the quality question because responses are discarded and "no user ever acts on them." Shadowing tells you the candidate is operationally sound, but quality needs real exposure where a cut of users get model B (https://www.together.ai/blog/a-b-test-models-in-production).
- **See feedback effects.** If the candidate would have changed what users click, buy or write, that counterfactual never happens in shadow.
- **Detect certain regressions.** A model that is wrong in a new way but equally often wrong as the champion can look fine on agreement. Agreement is not accuracy.

### Cost and engineering hazards

Shadow mode is not free: every request is inferred twice. At 100% mirroring that is 2× GPU cost plus storage for both outputs. Common mitigations are sampling (mirror 5–20%), asynchronous queues with backpressure, and dropping mirrors under load rather than slowing the user path.

The hazards are mostly about *side effects*:

- **Writes must be suppressed.** A shadow model that writes to the same database, cache, queue or third-party API can corrupt production. Use a read-only sandbox, stubs, or a separate namespace.
- **The shadow must be warmed.** Cold caches, lazy model loading and JIT compilation make the first shadow requests look slow; measure after warm-up.
- **Feature parity must be checked.** If the shadow reads a feature store at a different time or with different defaults, it is not the same experiment.
- **Privacy doubles.** Mirrored traffic contains the same PII as production. Apply the same redaction, access control and retention.
- **Mirroring can cause the incident.** If the copy saturates a shared dependency, the "safe" test takes down the champion.

## Champion-challenger: the standing competition

### Where it comes from

The term is older than MLOps. In credit scoring, the **champion** is the scorecard currently used for decisions and the **challenger** is an alternative model kept in parallel; if the challenger proves better over a monitoring period, it becomes the champion. Regulated industries treat this as part of model risk management, not as an experiment: the Fed's model-risk guidance (SR 11-7 from 2011, superseded by SR 26-2 in April 2026) expects ongoing monitoring, validation and outcomes analysis for models in use (https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm).

Market-risk teams run it as a standing process: keep one or two challengers beside the production VaR model, store their daily forecasts next to the champion's, and review at a fixed interval, often annually (https://riskhub.org/blogs/challenger-models-in-market-risk). The comparison is paired by day, which is the same statistical trick as shadowing by request.

### The modern ML version

A champion-challenger setup needs four pieces:

1. **A registry with mutable aliases.** MLflow's model registry is explicit about this: an alias is a mutable named reference, and `models:/MyModel@champion` always resolves to the version the alias points at. Reassigning the alias is a deployment; `challenger` can point at a different version at the same time, and a version can carry several aliases (https://mlflow.org/docs/latest/ml/model-registry/). Unlike the old fixed stages, aliases support champion/challenger and A/B rollout directly.
2. **A challenger pipeline.** Train, log, register, tag with validation evidence. Registering is not deploying: the version gets an alias only when a gate passes.
3. **A promotion gate.** A policy, ideally as code, over quality, calibration/drift, latency, memory, fairness, cost and safety. One published gate example uses: primary quality metric new ≥ old, calibration PSI < 0.2, p99 latency ≤ 1.1× old, memory ≤ 1.2× old, and blocks promotion if any fails (https://neuronshieldlabs.com/blog/champion-challenger-mlflow). MLflow's own write-up argues that automated promotion without automated rollback is half a system: both directions must live in the same pipeline (https://mlflow.org/articles/automating-ai-model-registry-updates).
4. **A rollback path.** Keep a `previous` alias (or the old version number) so reverting is one atomic pointer move, not a redeploy.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A challenger passes through four gates left to right: offline evaluation, shadow, canary and A/B test. After the A/B gate it is either promoted to champion or retired. Any gate can stop it.">
<defs><marker id="p483c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The challenger gauntlet</text>
<rect class="bx" x="12" y="56" width="105" height="50" rx="6"/>
<text class="s" x="64" y="78" text-anchor="middle">Offline</text>
<text class="s" x="64" y="94" text-anchor="middle">eval</text>
<rect class="bxa" x="124" y="56" width="105" height="50" rx="6"/>
<text class="s" x="176" y="78" text-anchor="middle">Shadow</text>
<text class="s m" x="176" y="94" text-anchor="middle">0% exposed</text>
<rect class="bxa" x="236" y="56" width="105" height="50" rx="6"/>
<text class="s" x="288" y="78" text-anchor="middle">Canary</text>
<text class="s m" x="288" y="94" text-anchor="middle">1–5%</text>
<rect class="bxa" x="348" y="56" width="105" height="50" rx="6"/>
<text class="s" x="400" y="78" text-anchor="middle">A/B test</text>
<text class="s m" x="400" y="94" text-anchor="middle">randomized</text>
<path class="ln" d="M117,81 H122" marker-end="url(#p483c)"/>
<path class="ln" d="M229,81 H234" marker-end="url(#p483c)"/>
<path class="ln" d="M341,81 H346" marker-end="url(#p483c)"/>
<rect class="bxo" x="300" y="164" width="130" height="44" rx="6"/>
<text class="s" x="365" y="190" text-anchor="middle">Promote @champion</text>
<rect class="bxw" x="130" y="164" width="130" height="44" rx="6"/>
<text class="s" x="195" y="190" text-anchor="middle">Retire / iterate</text>
<path class="lo" d="M388,106 V162" marker-end="url(#p483c)"/>
<path class="lw dash" d="M360,106 L220,162" marker-end="url(#p483c)"/>
<text class="s m" x="20" y="224">Any gate can stop the challenger; the champion alias moves only after the last one.</text>
</svg>
<figcaption>Each gate is cheaper and safer than the next, so a challenger climbs only as far as the evidence justifies.</figcaption>
</figure>

### Champion-challenger is a process, not a model

The failure mode is **process theater**: a challenger exists, dashboards compare it, and nothing is ever promoted because the gate is vague, the owner is missing, or the champion is politically protected. The opposite failure is promotion on a single holdout win. Good programs pre-register the metric, the minimum detectable effect, the guardrails and the review date *before* the challenger runs. That is the same discipline as a pre-registered A/B test, just at model granularity.

## Canary releases: a little real exposure

A canary release rolls a new version out to a small subset of users or requests, watches it, and then widens or rolls back. Fowler describes it as the pattern where you deploy to a small group first and use their behavior as the early warning signal (https://martinfowler.com/bliki/CanaryRelease.html). Azure's safe-rollout documentation frames the same thing as blue-green deployment: shift a small subset of traffic to the green version before shifting everything (https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints).

Canary is *not* shadow: canary users see the new output and can be harmed by it. It is also not automatically an A/B test: a canary is usually a short operational check with a rollback decision, often without a control group, while an A/B test is a controlled comparison with pre-computed power. A canary at 1% of traffic will rarely have power to detect a small quality change; it is good for crashes, latency and gross errors.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Canary traffic ramps from zero to one percent, five percent and twenty-five percent. At twenty-five percent a guardrail breach triggers a rollback to zero. A dashed planned path continues to fifty and one hundred percent.">
<defs><marker id="p483d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Canary ramp with rollback</text>
<path class="gr" d="M50,40 H450"/>
<text class="s" x="44" y="44" text-anchor="end">100%</text>
<path class="gr" d="M50,80 H450"/>
<text class="s" x="44" y="84" text-anchor="end">50%</text>
<path class="gr" d="M50,110 H450"/>
<text class="s" x="44" y="114" text-anchor="end">25%</text>
<path class="gr" d="M50,150 H450"/>
<text class="s" x="44" y="154" text-anchor="end">5%</text>
<path class="gr" d="M50,170 H450"/>
<text class="s" x="44" y="174" text-anchor="end">1%</text>
<path class="ln" d="M50,36 V186 H452"/>
<path class="la" d="M60,186 H100 V170 H170 V150 H250 V110 H330 V186"/>
<path class="ln dash" d="M330,110 H390 V80 H440 V40"/>
<text class="s ac" x="60" y="206">actual: 1% → 5% → 25%</text>
<text class="s m" x="440" y="206" text-anchor="end">planned: 50% → 100%</text>
<circle class="fw" cx="330" cy="110" r="4"/>
<text class="s wa" x="336" y="104">guardrail breach → roll back</text>
</svg>
<figcaption>A canary is a sequence of decisions, not one percentage: each step either widens or rolls back.</figcaption>
</figure>

## A/B testing: the gold standard for user impact

An A/B test randomizes users (or sessions, or requests) into control and treatment, measures pre-specified metrics, and estimates the causal effect. Netflix's experimentation platform describes the basics: every member belongs to exactly one cell, one cell is the default control, and metrics such as streaming hours and retention are tracked (https://netflixtechblog.com/its-all-a-bout-testing-the-netflix-experimentation-platform-4e1ca458c15). Uber's XP platform plays the same role at Uber (https://www.uber.com/blog/xp/).

The statistical discipline is where most programs fail:

- **Pre-register the primary metric, guardrails and MDE.** Otherwise every result is a story.
- **Power the test.** With a small effect and a noisy metric, an underpowered test is a coin flip with extra steps.
- **Do not peek naively.** Johari, Koomen, Pekelis and Walsh show that repeatedly checking a fixed-horizon p-value and stopping when it crosses 0.05 inflates the false-positive rate badly; sequential or always-valid inference fixes it (KDD 2017, https://dl.acm.org/doi/10.1145/3097983.3097992).
- **Reduce variance with pre-experiment data.** CUPED uses covariates from before the experiment; at Bing it cut variance by about 50%, equivalent to halving users or duration for the same power (Deng, Xu, Kohavi, Walker, WSDM 2013, https://dl.acm.org/doi/10.1145/2433396.2433413).
- **Watch for interference.** Marketplace and social products violate the assumption that one user's treatment doesn't affect another; cluster randomization or switchback designs are the fix.
- **Check the assignment.** A sample-ratio mismatch usually means a logging or bucketing bug, not a miracle.
- **Guardrails veto.** Latency, errors, revenue, safety and fairness can kill a treatment that wins on the primary metric.

For ML specifically, the treatment is a bundle: model + prompt + fallback + serving config. A/B tells you the bundle is better; it does not tell you which part did it. That is why shadow comparisons (which can hold everything but the model fixed) and A/B (which measures the product effect) are complements.

## Interleaving: a sharper instrument for ranking

When the product is a ranked list, you can blend the two rankers' results into one list and attribute clicks to the ranker that contributed each item. This is **interleaving**. It removes the between-user variance that dominates A/B tests on ranking metrics, so it needs far less traffic. Airbnb's 2025 KDD paper on interleaving and counterfactual evaluation for search ranking reports sensitivity improvements of up to 100× compared with traditional A/B testing, depending on approach and metric, and uses the result to screen candidates before A/B (https://dl.acm.org/doi/10.1145/3711896.3737232).

The catch: interleaving only works for the ranking layer. It cannot evaluate a fraud model, a price, or a generated answer.

## Bandits: learn while you earn

Multi-armed bandits (epsilon-greedy, UCB, Thompson sampling) allocate traffic adaptively: arms that look better get more traffic, so the cumulative reward during the test is higher than in a fixed A/B split. The price is that the data is adaptive, which breaks the simple A/B inference. A KDD 2022 comparison of MAB and A/B in e-commerce analyzes this trade-off through confidence intervals and hypothesis-test power as functions of traffic split and sample size (https://dl.acm.org/doi/10.1145/3534678.3539144).

Use a bandit when the goal is to maximize reward during the test (personalization, ranking many candidates, minimizing losses from a bad arm), and an A/B test when the goal is a clean causal estimate that a decision can cite. Non-stationarity, delayed rewards and winner's curse all make bandit results harder to trust than they look.

## Off-policy evaluation: the offline member of the family

If you have logged bandit data (context, action taken, propensity, reward), OPE estimates what a new policy would have earned without deploying it. The standard estimators:

- **IPS** (inverse propensity scoring): weight each logged reward by `π_new(a|x) / π_log(a|x)`. Unbiased if the logging policy has full support (every action the new policy takes had non-zero probability) and rewards are observed.
- **SNIPS**: self-normalized IPS, lower variance, small bias.
- **DR** (doubly robust): combine a reward model with the IPS correction; consistent if either the model or the propensities are right.

The Vowpal Wabbit OPE tutorial walks through these estimators and the diagnostics (https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/off_policy_evaluation.html). OPE's weakness is exactly what makes shadow mode attractive: no overlap means no evidence, and logged propensities are often unknown or wrong in production logs. Always inspect the effective sample size and the weight distribution before believing an OPE number.

## Delayed labels and feedback loops

Shadow and challenger comparisons need outcomes, and outcomes arrive late. Fraud labels may land hours after the transaction; churn labels take weeks (Snowflake's model-serving write-up gives exactly these examples, https://www.snowflake.com/en/blog/engineering/operationalizing-model-serving-snowflake/). Until they do, you are monitoring proxies, not accuracy.

Two tools help in the gap:

- **Drift and proxy monitors** (input drift, prediction drift, calibration).
- **CBPE** (confidence-based performance estimation): if the model's probabilities are calibrated, the expected confusion matrix can be reconstructed from confidence scores alone, giving an unbiased estimate of accuracy, F1, ROC AUC and friends without targets (NannyML docs, https://nannyml.readthedocs.io/en/main/how_it_works/performance_estimation.html). CBPE breaks exactly when concept drift breaks calibration.

The deeper hazard is the **feedback loop**: the model's decisions shape the labels you later collect. If the champion approves only 20% of loan applications, you never observe defaults on the rejected 80%, so a challenger evaluated on the champion's approved population can look great and fail on the population it would actually see. Fixes are exploration (random holdouts), propensity logging, and evaluating on the policy's own action distribution rather than the logged one.

## Shadowing LLMs

For LLM systems, shadowing means running the same prompts through the candidate model or prompt version and logging both outputs. What changes:

- **The metric is often a judge.** LLM-as-a-judge is now standard, and MT-Bench showed why it can be trusted with care: a strong judge such as GPT-4 reached over 80% agreement with human preferences, roughly the agreement between two humans (Zheng et al., NeurIPS 2023, https://arxiv.org/abs/2306.05685). The same paper documents the biases that break shadow comparisons: position bias, verbosity bias, self-enhancement bias and weak reasoning. Swap positions, use rubrics, and calibrate the judge against human labels before trusting it.
- **Pairwise beats absolute scoring.** Chatbot Arena's success (240K+ crowd votes, pairwise comparisons, Elo/Bradley-Terry style ranking) comes from asking "which is better?" rather than "score this out of 10" (Chiang et al., ICML 2024, https://proceedings.mlr.press/v235/chiang24b.html).
- **Nondeterminism.** Temperature sampling means one output per request is a sample. Compare distributions or run k samples.
- **Cost and latency.** LLM shadowing doubles token spend; sample, cache and batch.
- **Safety.** The shadow output is logged, not served, but logs can contain everything the model generated. Apply the same safety filters and access controls to shadow logs as to production.

A practical LLM gate combines: task success on a rubric, groundedness/hallucination rate, safety violations, refusal rate, judge win rate with confidence interval, p95 latency and cost per request. Human review of a sample remains the calibration anchor.

## Statistics of comparison: the traps

Most "the challenger is better" claims die on one of these:

1. **Unpaired comparison.** Comparing the challenger's holdout score with the champion's live score mixes model quality with dataset quality. Shadow mode and challenger processes exist to make the comparison paired.
2. **Peeking / optional stopping.** Inflates false positives unless the procedure is sequential (see Johari et al. above).
3. **Winner's curse.** The best of many challengers regresses on a fresh sample. Confirm before promoting.
4. **Multiple comparisons.** Slice-level wins are cheap; correct or pre-register.
5. **Practical significance.** A 0.001 AUC gain with 3× latency is not a win.
6. **Metric gaming.** Optimizing a proxy (engagement) can degrade the goal (retention); guardrails exist for this.
7. **Non-stationarity.** A test run during a holiday or an incident does not generalize; compare within time blocks and repeat.
8. **Judge and label noise.** Both add variance and bias; measure agreement with humans.

## Failure modes and anti-patterns

- **Shadow without outcomes.** Calling an ops check a quality check. Shadow proves the candidate runs; it does not prove it is better.
- **Unsafe shadow.** Writes to shared state, doubled load, PII sprawl.
- **Champion forever.** A challenger pipeline with no promotion path, or a gate so strict nothing passes.
- **Promotion on one holdout.** No live confirmation, no rollback.
- **Canary as decoration.** No automatic rollback, no guardrail, no owner.
- **A/B peeking and stopping on a win.** The most common way to ship noise.
- **Bandit used for a decision.** Adaptive allocation answers "how do I earn most now?", not "which is better?".
- **OPE with no overlap.** The new policy takes actions the logs never contain; IPS weights explode.
- **Delayed-label mirage.** The challenger looks better because its outcomes haven't matured yet.
- **Feedback-loop bias.** The challenger was evaluated on traffic the champion selected.
- **LLM judge monoculture.** Same model judges itself, or position/verbosity bias drives the result.

## Putting it together: a lifecycle

A defensible rollout looks like this:

1. **Offline:** evaluate on a held-out set that matches production; slice; calibrate. Screen many candidates cheaply (or with OPE if logged bandit data exists).
2. **Shadow:** mirror a sample of live traffic. Check latency, errors, resource use, agreement, and quality on any labels that arrive. Fix side effects and feature-parity bugs here.
3. **Canary:** expose 1–5%. Watch operational guardrails and gross quality signals. Automate rollback.
4. **A/B:** randomized, powered, pre-registered. Primary metric plus guardrails. Sequential inference if you must look early.
5. **Promote or retire:** move the `@champion` alias only after the gate passes; keep `@previous` for rollback. For ranking, consider interleaving before the A/B; for many-candidate settings, consider a bandit after the decision.
6. **Keep the challenger process running:** in regulated settings it is a standing requirement, and in fast-moving ones the champion ages quickly.

The pattern is not "shadow mode OR A/B testing". It is a ladder: each rung answers the question the previous one cannot, and each rung costs more than the one below it.

## Sources

- Google Rules of ML, Rule #24 "Measure the delta between models": https://developers.google.com/machine-learning/guides/rules-of-ml
- Google CRE, dark launches: https://cloud.google.com/blog/products/gcp/cre-life-lessons-what-is-a-dark-launch-and-what-does-it-do-for-me
- Martin Fowler, DarkLaunching: https://martinfowler.com/bliki/DarkLaunching.html
- Martin Fowler, CanaryRelease: https://martinfowler.com/bliki/CanaryRelease.html
- Istio traffic mirroring: https://istio.io/latest/docs/tasks/traffic-management/mirroring
- Envoy request mirror policy (via Mark Vincze): https://blog.markvincze.com/shadow-mirroring-with-envoy
- Amazon SageMaker shadow tests: https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html
- AWS, deploy shadow ML models in SageMaker: https://aws.amazon.com/blogs/machine-learning/deploy-shadow-ml-models-in-amazon-sagemaker/
- Seldon, shadow rollout: https://docs.seldon.ai/seldon-enterprise-platform/product-tour/rollout-strategies/shadow
- Azure ML safe rollout: https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints
- Together AI, A/B test models in production: https://www.together.ai/blog/a-b-test-models-in-production
- Snowflake, champion-challenger deployment guide: https://www.snowflake.com/en/developers/guides/ml-champion-challenger-model-deployment
- MLflow model registry and aliases: https://mlflow.org/docs/latest/ml/model-registry/
- MLflow, automating model registry updates: https://mlflow.org/articles/automating-ai-model-registry-updates
- NeuronShield, champion/challenger promotion gates: https://neuronshieldlabs.com/blog/champion-challenger-mlflow
- Fed SR 26-2 (supersedes SR 11-7): https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Riskhub, challenger models in market risk: https://riskhub.org/blogs/challenger-models-in-market-risk
- Netflix experimentation platform: https://netflixtechblog.com/its-all-a-bout-testing-the-netflix-experimentation-platform-4e1ca458c15
- Uber XP: https://www.uber.com/blog/xp/
- Johari et al., Peeking at A/B Tests (KDD 2017): https://dl.acm.org/doi/10.1145/3097983.3097992
- Deng et al., CUPED (WSDM 2013): https://dl.acm.org/doi/10.1145/2433396.2433413
- Airbnb, interleaving and counterfactual evaluation (KDD 2025): https://dl.acm.org/doi/10.1145/3711896.3737232
- MAB vs A/B in e-commerce (KDD 2022): https://dl.acm.org/doi/10.1145/3534678.3539144
- Vowpal Wabbit OPE tutorial: https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/off_policy_evaluation.html
- Anytime-valid OPE for contextual bandits: https://dl.acm.org/doi/10.1145/3643693
- Snowflake, operationalizing model serving (delayed labels): https://www.snowflake.com/en/blog/engineering/operationalizing-model-serving-snowflake/
- NannyML, performance estimation (CBPE/DLE): https://nannyml.readthedocs.io/en/main/how_it_works/performance_estimation.html
- Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena: https://arxiv.org/abs/2306.05685
- Chiang et al., Chatbot Arena (ICML 2024): https://proceedings.mlr.press/v235/chiang24b.html
