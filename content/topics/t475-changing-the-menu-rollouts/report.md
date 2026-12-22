# 475 — Changing the Menu Without Closing the Restaurant

**Part:** 12 MLOps > Deployment & Serving
**Status:** done
**Date:** 2026-12-22
**Method:** long read (ch15/04) → primary sources → notes

## What we are looking at

The restaurant metaphor from the book's chapter: the chef has a better pasta recipe, and the question is how to serve it during dinner rush without betting the whole restaurant on it. Deployment is that moment for a model. The chapter's framing is the right one: *get the new model in front of users without breaking things*.

The thing being released is bigger than the weights. A served model is a bundle: the model artifact, the preprocessing and postprocessing code, the tokenizer, the feature definitions, thresholds and calibration, the container image, the runtime flags, and the traffic rule that points at all of it. If any two of those drift apart, the model can be "deployed" and still be wrong. So the unit of rollout is the whole bundle, versioned and pinned together.

Every strategy answers two questions differently:

- **Blast radius** — how much traffic can a bad version touch before we notice?
- **Evidence** — how much do we need before we believe the new version is good?

They also cost different things: extra capacity, extra engineering, extra time. There is no free strategy, only a trade you choose on purpose.

## The base layer: what Kubernetes gives you for free

A Kubernetes `Deployment` already has a rollout mechanism. It is worth knowing exactly what it does and does not give you.

- **`Recreate`** kills every old pod before creating new ones. There is downtime. It is the right choice only when old and new cannot coexist: an incompatible state format, a one-way schema change, a singleton with an exclusive lock.
- **`RollingUpdate`** is the default. New pods come up while old pods go away, bounded by `maxUnavailable` and `maxSurge` (both default to 25%, and they cannot both be 0). For 3 replicas that means at least 3 and at most 4 pods are available during the update.
- Kubernetes keeps old ReplicaSets around, `revisionHistoryLimit` defaults to 10, and `kubectl rollout undo` rolls back to a previous revision.

The important limitation for ML: a Deployment only knows whether a pod is *ready*, and readiness is a probe. A probe can only check that the process answers, that a health endpoint returns 200, or that a trivial request succeeds. It cannot check that predictions are still accurate. A rolling update of a model can therefore complete successfully while quietly degrading every prediction. That is why the strategies below exist: they add a *quality gate* that Kubernetes does not have.

## Blue-green: two complete kitchens

In a blue-green deployment you run two production environments that are as identical as possible. One (say blue) is live. You deploy and test the new version in the other (green). When you trust it, you switch the router so that all traffic goes to green. Blue stays idle, still warm, as the rollback target.

The origin is Martin Fowler's 2010 note, which credits the name to a foggy combination of Daniel Terhorst-North and Jez Humble:

> "The blue-green deployment approach does this by ensuring you have two production environments, as identical as possible. At any time one of them, let's say blue for the example, is live."

What it gives you:

- **No downtime** at cutover.
- **Instant rollback in both directions** — the switch is one routing rule, not a redeploy.
- A **preview endpoint**: green can be tested with real requests before it gets the main traffic.
- A **hot standby for free** if your failover mechanism is the same switch.

What it costs:

- **Roughly twice the resources** while both stacks are up. The SRE workbook is blunt about this: blue/green "uses twice as many resources as a more traditional deployment."
- **All-or-nothing exposure.** There is no gradual ramp. If your pre-production checks missed something, 100% of users meet it at once.
- **Database and state compatibility.** Fowler's advice is to separate schema deployment from application deployment: first make the schema support both versions, deploy that, verify, then deploy the new application. The same applies to feature stores, embedding indexes and log formats.

For models, blue-green has an extra cost that web services do not: a second copy of a large model can mean a second set of GPUs, and loading it can take minutes. The green stack must be fully warm before the switch, or the "instant" cutover becomes a latency cliff. On the other hand, keeping the old stack warm is exactly what makes rollback fast, so the cost buys you something real.

## Canary: one table gets the new dish

A canary release sends the new version to a small subset of traffic, watches it, and widens the subset only if the evidence is good. Danilo Sato's 2014 article defines it as a technique

> "to reduce the risk of introducing a new software version in production by slowly rolling out the change to a small subset of users before rolling it out to the entire infrastructure and making it available to everybody."

The name comes from miners carrying a canary into the mine: the bird dies from toxic gas before the miners do. The canary version is the early warning.

Mechanics:

1. Deploy the new version next to the old one, initially with 0% of traffic.
2. Route a small slice (5% is the usual illustration) to it.
3. Compare canary metrics against the control, not just global metrics.
4. If clean, raise the weight: 5% → 25% → 50% → 100%. If not, set it back to 0%.
5. Keep the old version serving until the new one has proven itself for a full window.

The SRE workbook's chapter on canarying is the best practical treatment. Its central points:

- A canary is a **partial and time-limited deployment plus an evaluation**. Without an evaluation that can say "bad", a canary is just a slow rollout.
- The canary and the control must be **measured separately**. A 20% error rate on a 5% canary shows up as 1% overall error rate, which looks like noise in a global dashboard.
- Choose a **representative** canary: enough traffic, enough duration, right time of day, right request mix. A canary that gets only trivial requests proves nothing.
- **Before/after is risky** because time is a confounder: compare canary against a simultaneous control instead.
- Metrics should be attributable to the change, not to shared infrastructure or a noisy neighbour.
- Metric windows must be **shorter than the canary duration**, or the evaluation mixes old and new data.

For ML the evaluation is the hard part, because "bad" is not only a 5xx. There are three layers of evidence, and they arrive at very different speeds:

- **Technical**: error rate, timeouts, p95/p99 latency, GPU memory, queue depth. These fire in seconds to minutes and catch broken serving, not bad predictions.
- **Model quality**: prediction distribution drift, confidence distribution, agreement with a replay set, delayed labels, calibration. These take minutes to days.
- **Business**: conversion, click-through, revenue, retention. These take days to weeks and need an A/B test design, not a canary.

This is exactly the distinction Sato draws: a canary is there to detect problems and regressions, while A/B testing tests a hypothesis about which variant is better. The SRE workbook notes that canarying is statistically an A/B comparison, which is true; the difference is the purpose and the time budget. A canary should finish in minutes or hours, an A/B test needs enough data for significance.

Automated canary analysis is what turns the ramp into a gate. Argo Rollouts does it with an `AnalysisTemplate` that queries Prometheus and fails the rollout when `successCondition` is violated for `failureLimit` measurements; Flagger does it with `threshold`, `stepWeight`, `maxWeight` and metric checks on each interval. Both will abort and send traffic back to the stable version.

## Shadow (dark launch): the secret kitchen

Shadow deployment mirrors real traffic to the new version and throws its answers away. Users only ever see the old model's response; the new model's output is logged and compared offline.

Istio's traffic-mirroring task describes the mechanics: the `mirror` stanza copies requests to another service, `mirrorPercentage` controls how many, mirrored requests are "fire and forget" with responses discarded, and the Host header gets a `-shadow` suffix so the mirrored service can tell them apart.

What it is good for:

- Testing on **real inputs** with **zero user risk**.
- Comparing outputs, latency and resource use between versions before any user sees the new one.
- High-stakes models (fraud, medical, safety) where you want a long evidence window.

What it costs:

- **Double compute** for the duration. For an LLM, that is double GPUs.
- It cannot tell you how users react, because no user sees the output.
- Side effects must be disabled: don't write to the same database, don't send emails, don't charge cards from the shadow path.
- Logged payloads need privacy care; shadow traffic is real user data.

## A/B testing: is the new dish actually better?

A canary asks "is it safe?". An A/B test asks "is it better?". They share plumbing and should not share conclusions.

The discipline (Kohavi, Tang and Xu's *Trustworthy Online Controlled Experiments* is the reference):

- Define the hypothesis, the **Overall Evaluation Criterion** (OEC) and the minimum detectable effect *before* the experiment.
- Compute the required sample size and run for the planned duration.
- **Do not peek** and stop when the numbers look good; that inflates false positives.
- Split by the right unit. For user-facing models, split **users**, not requests: the same user must always get the same version, or the experiment is contaminated.
- Check for sample-ratio mismatch and novelty effects; segment by cohort.

The user-versus-request split is a classic error, and it is worth seeing why:

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left panel: splitting by request sends user U1 to both version A and version B within the same session, so the same user contaminates both arms. Right panel: splitting by user sends all of U1's requests to A and all of U2's requests to B, keeping the arms clean.">
<text class="h" x="20" y="24">split by request</text>
<text class="h" x="270" y="24">split by user</text>
<text class="s" x="20" y="62">U1</text>
<rect class="bxa" x="50" y="44" width="42" height="28" rx="3"/><text class="s mono" x="71" y="63" text-anchor="middle">A</text>
<rect class="bx" x="98" y="44" width="42" height="28" rx="3"/><text class="s mono" x="119" y="63" text-anchor="middle">B</text>
<rect class="bxa" x="146" y="44" width="42" height="28" rx="3"/><text class="s mono" x="167" y="63" text-anchor="middle">A</text>
<rect class="bx" x="194" y="44" width="42" height="28" rx="3"/><text class="s mono" x="215" y="63" text-anchor="middle">B</text>
<text class="s" x="20" y="108">U2</text>
<rect class="bxa" x="50" y="90" width="42" height="28" rx="3"/><text class="s mono" x="71" y="109" text-anchor="middle">A</text>
<rect class="bxa" x="98" y="90" width="42" height="28" rx="3"/><text class="s mono" x="119" y="109" text-anchor="middle">A</text>
<rect class="bx" x="146" y="90" width="42" height="28" rx="3"/><text class="s mono" x="167" y="109" text-anchor="middle">B</text>
<rect class="bxa" x="194" y="90" width="42" height="28" rx="3"/><text class="s mono" x="215" y="109" text-anchor="middle">A</text>
<text class="s wa" x="20" y="142">same user sees both</text>
<text class="s" x="270" y="62">U1</text>
<rect class="bxa" x="300" y="44" width="42" height="28" rx="3"/><text class="s mono" x="321" y="63" text-anchor="middle">A</text>
<rect class="bxa" x="348" y="44" width="42" height="28" rx="3"/><text class="s mono" x="369" y="63" text-anchor="middle">A</text>
<rect class="bxa" x="396" y="44" width="42" height="28" rx="3"/><text class="s mono" x="417" y="63" text-anchor="middle">A</text>
<text class="s" x="270" y="108">U2</text>
<rect class="bx" x="300" y="90" width="42" height="28" rx="3"/><text class="s mono" x="321" y="109" text-anchor="middle">B</text>
<rect class="bx" x="348" y="90" width="42" height="28" rx="3"/><text class="s mono" x="369" y="109" text-anchor="middle">B</text>
<rect class="bx" x="396" y="90" width="42" height="28" rx="3"/><text class="s mono" x="417" y="109" text-anchor="middle">B</text>
<text class="s ok" x="270" y="142">one user, one arm</text>
<path class="gr" d="M245,30 V160"/>
<text class="s m" x="20" y="190">Assignment is a hash of user id + experiment name, so the same</text>
<text class="s m" x="20" y="212">user stays in the same arm across sessions and devices.</text>
</svg>
<figcaption>Splitting per request lets one user experience both versions; splitting per user keeps each arm clean.</figcaption>
</figure>

## Feature flags: deploy and release are different verbs

A feature flag separates **deploying** code from **releasing** behavior. Pete Hodgson's article (on martinfowler.com) sorts flags into four kinds, and the sorting matters because they have different lifetimes and different owners:

- **Release toggles** hide unfinished work; short-lived (weeks).
- **Experiment toggles** assign users to A/B cohorts; must stay stable until the experiment ends.
- **Ops toggles** let operators degrade or disable features during an incident; some are long-lived kill switches.
- **Permissioning toggles** change what a user is allowed to see; can live for years.

For model serving, flags are how you get a **kill switch** that does not require a rollout: flip the flag, traffic goes back to the previous model or to a safe fallback. They also let you run a canary and an A/B test on the same infrastructure: the traffic split chooses the version, the flag chooses the behavior. Hodgson's warning applies: flags are code paths and they accumulate. Retire release flags, or the codebase fills with toggles nobody remembers.

## Rollback is a feature, not an afterthought

The strategy that cannot roll back is not a strategy. Rollback speed is determined before the incident:

- **Artifacts are immutable and pinned.** `model:v3` must mean the same bytes forever. No `latest`.
- **The old version stays deployed and warm.** A cold start for a large model can be minutes; a rollback that has to schedule GPUs is not a rollback.
- **One alias flip.** A model registry with aliases (`@champion`, `@challenger`) gives you a single mutable pointer; promoting or demoting is an API call, not a rebuild. MLflow describes exactly this use: `models:/MyModel@champion`.
- **Schemas are backward compatible.** If v2 writes a new log format or a new feature-store column, v1 must still be able to read it. Parallel change: expand, migrate, contract.
- **The rollback is rehearsed.** A rollback drill in staging is the only proof that the procedure works.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A router sends 100 percent of traffic to model v2 while model v1 stays warm but receives 0 percent. Rolling back means flipping the routing rule so v1 gets the traffic; v1 is already loaded, so there is no cold start.">
<text class="h" x="20" y="24">Rollback: the old kitchen stays warm</text>
<rect class="bxo" x="20" y="46" width="150" height="50" rx="5"/>
<text class="s" x="95" y="68" text-anchor="middle">v1: warm</text>
<text class="s m" x="95" y="86" text-anchor="middle">0% traffic</text>
<rect class="bxa" x="20" y="126" width="150" height="50" rx="5"/>
<text class="s" x="95" y="148" text-anchor="middle">v2: live</text>
<text class="s m" x="95" y="166" text-anchor="middle">100% traffic</text>
<rect class="bx" x="290" y="80" width="100" height="60" rx="5"/>
<text class="s" x="340" y="115" text-anchor="middle">router</text>
<path class="la" d="M290,125 C250,125 220,151 170,151" marker-end="url(#t475d1)"/>
<path class="ln dash" d="M290,95 C250,95 220,71 170,71" marker-end="url(#t475d2)"/>
<text class="s ac" x="230" y="140">100%</text>
<text class="s m" x="230" y="86">0%</text>
<text class="s" x="20" y="205">Flip one rule to roll back. No rebuild, no cold start.</text>
<defs>
<marker id="t475d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="t475d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
</defs>
</svg>
<figcaption>Rolling back is cheap only when the old version is still loaded and the routing rule can be flipped.</figcaption>
</figure>

## What is different when the artifact is a model

Most deployment advice is written for stateless web services. Models add:

1. **The quality signal is delayed.** Errors are immediate; accuracy needs labels. You need proxy metrics (drift, confidence, replay sets) and you must be honest that they are proxies.
2. **The model and its preprocessing are one unit.** A new tokenizer with old weights, or a new feature definition with an old model, is a silent bug. Version the whole bundle.
3. **Resources are heavy and coarse.** GPUs are expensive and slow to load; blue-green and canary can both double capacity. Plan the capacity cost before choosing.
4. **State is sneaky.** Embedding indexes, caches, feature stores, conversation sessions and feedback logs are state. A canary sharing a cache with the control can contaminate both.
5. **Feedback loops.** If the new model's predictions influence the data used to evaluate it, an A/B test can be self-fulfilling. Hold out a fixed evaluation set.
6. **Silent failure is the norm.** A model that returns 200 with garbage is worse than one that crashes. Guardrail metrics and distribution checks are not optional.

## Choosing a strategy

| Strategy | User exposure | Extra capacity | Rollback | Best for |
|---|---|---|---|---|
| Recreate | Downtime | 1x | Slow (redeploy) | Incompatible state; dev only |
| Rolling update | Mixed versions during rollout | Up to 1.25x (default) | Slow-ish (`undo`) | Stateless services with good probes |
| Blue-green | 0% then 100% | ~2x | Instant (router) | Strong pre-prod tests; fast rollback matters |
| Canary | Small slice, then ramp | Up to 2x | Fast (set weight 0) | Default for models with good metrics |
| Shadow | None (answers discarded) | ~2x | N/A | High-stakes models; output comparison |
| A/B test | Deliberate split | ~2x (or split) | Fast (end experiment) | Proving the new version is better |

A practical default: shadow first when the model is high-stakes or the metrics are weak, canary with automated analysis for the ramp, blue-green when you need an instant switch or the two stacks are already cheap to keep, and A/B testing when the question is business impact rather than safety.

## The ladder in one picture

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Five rungs from registry to full promotion: registry with weights, preprocessing and config; deploy candidate at zero percent; shadow and compare; canary at 5, 25 and 50 percent with quality gates; promote to 100 percent and keep v1 warm. A failed gate aborts back to the candidate step.">
<text class="h" x="20" y="24">From registry to 100%: five rungs</text>
<rect class="bx" x="20" y="50" width="320" height="36" rx="4"/><text class="s" x="34" y="73">1 Registry: weights + preprocessing + config</text>
<rect class="bx" x="20" y="105" width="320" height="36" rx="4"/><text class="s" x="34" y="128">2 Deploy candidate at 0% traffic</text>
<rect class="bx" x="20" y="160" width="320" height="36" rx="4"/><text class="s" x="34" y="183">3 Shadow: mirror real traffic, compare</text>
<rect class="bxa" x="20" y="215" width="320" height="36" rx="4"/><text class="s" x="34" y="238">4 Canary: 5% → 25% → 50%, gates</text>
<rect class="bxo" x="20" y="270" width="320" height="36" rx="4"/><text class="s" x="34" y="293">5 Promote to 100%, keep v1 warm</text>
<path class="ln" d="M180,86 V105" marker-end="url(#t475d3)"/>
<path class="ln" d="M180,141 V160" marker-end="url(#t475d3)"/>
<path class="ln" d="M180,196 V215" marker-end="url(#t475d3)"/>
<path class="ln" d="M180,251 V270" marker-end="url(#t475d3)"/>
<path class="lw dash" d="M340,233 H380 V123 H340" marker-end="url(#t475d4)"/>
<text class="s wa" x="386" y="182">abort</text>
<text class="s m" x="20" y="336">Each rung is a gate: no metric, no promotion.</text>
<text class="s m" x="20" y="358">v1 stays deployed until v2 has served a full window.</text>
<defs>
<marker id="t475d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="t475d4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
</defs>
</svg>
<figcaption>The promotion ladder: each rung adds evidence, and a failed gate drops back to the last good state.</figcaption>
</figure>

## Common ways it goes wrong

- **Canary too small or too short.** At 10 requests per minute, a 5% canary sees 30 requests in 10 minutes. That cannot distinguish a 2% error rate from a 5% one. Either raise the share, lengthen the window, or evaluate on a metric with less variance.
- **Watching aggregates.** The canary's errors disappear into the global average. Break metrics down by version.
- **Shared fate.** Same database, same cache, same queue, same GPU node: the canary can hurt the control, and the control can make the canary look bad.
- **Sticky routing.** Session affinity or a cookie sends the canary only to internal users or only to one region, so the sample is not representative.
- **Warm-up skew.** The first requests to a fresh model are slow (GPU allocation, kernel compilation, cache fills). Without warm-up, latency comparisons are wrong.
- **Promoting on technical metrics only.** 200 OK and low latency while quality drops. Add a model-quality guardrail.
- **Unrehearsed rollback.** The old image was garbage-collected, the alias points at the new version, and the schema moved forward. Rollback becomes a rebuild under pressure.
- **Autoscaling during a canary.** The HPA scales both versions, so replica counts no longer reflect the traffic split.
- **Comparing different populations.** The canary gets a different request mix (bots, health checks, a different route) and the comparison is invalid.

## Sources

- Martin Fowler, [Blue Green Deployment](https://martinfowler.com/bliki/BlueGreenDeployment.html), 1 March 2010.
- Danilo Sato, [Canary Release](https://martinfowler.com/bliki/CanaryRelease.html), martinfowler.com, 25 June 2014.
- Alec Warner and Štěpán Davidovič, [Canarying Releases](https://sre.google/workbook/canarying-releases/), *The Site Reliability Workbook*, Google, 2018.
- [Kubernetes: Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/).
- [Argo Rollouts: Canary](https://argo-rollouts.readthedocs.io/en/stable/features/canary/), [BlueGreen](https://argo-rollouts.readthedocs.io/en/stable/features/bluegreen/), [Analysis](https://argo-rollouts.readthedocs.io/en/stable/features/analysis/).
- [Flagger: Introduction](https://docs.flagger.app/) and [How it works](https://docs.flagger.app/usage/how-it-works).
- [Istio: Traffic Mirroring](https://istio.io/latest/docs/tasks/traffic-management/mirroring/).
- Pete Hodgson, [Feature Toggles (aka Feature Flags)](https://martinfowler.com/articles/feature-toggles.html), 9 October 2017.
- Ron Kohavi, Diane Tang and Ya Xu, [Trustworthy Online Controlled Experiments](https://experimentguide.com/), Cambridge University Press, 2020.
- [MLflow Model Registry](https://mlflow.org/docs/latest/classic-ml/model-registry/index.html).
- [KServe: Canary Rollout Strategy](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary).
- [SageMaker: Testing models with production variants](https://docs.aws.amazon.com/sagemaker/latest/dg/model-ab-testing.html).
