# 488 — Chaos Engineering for ML

**Part:** 12 MLOps › Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** primary docs → cross-check → fault taxonomy → experiment design → tool survey → ML-specific evidence

## What we are looking at

Chaos engineering is "the discipline of experimenting on a system in order to build confidence in the system's capability to withstand turbulent conditions in production" [S1]. The long read in this section (*Monitoring & Observability*) is about noticing when a deployed model goes wrong. Chaos engineering is the other half of that loop: before something goes wrong for real, break one thing on purpose, in a controlled way, and watch what the system actually does.

In a normal service the interesting failures are infrastructure-shaped: a pod dies, a link slows down, a dependency returns 500. A machine-learning system has all of that plus a second failure surface. The data can be late, duplicated or wrong. A feature can drift, leak the future, or be computed differently offline and online. A checkpoint can be corrupted. An LLM behind an agent can return a plausible but truncated answer with HTTP 200. None of these crash anything. They change what the system outputs, which is exactly the class of failure that tests and dashboards miss.

So "chaos engineering for ML" means two things at once:

1. The classic discipline, applied to the infrastructure an ML system runs on (pods, GPUs, networks, cloud APIs).
2. The same discipline extended to the ML-specific surface: data, features, model artifacts, training runs, inference responses, and the humans who configure them.

## 1. Foundations: from fire drills to fault injection

The canonical statement is the *Principles of Chaos* site (last updated March 2019) [S1]. It defines chaos engineering as above and describes an experiment in four steps:

1. **Define steady state** as some measurable output of the system that indicates normal behavior.
2. **Hypothesize** that this steady state will continue in both the control group and the experimental group.
3. **Introduce variables** that reflect real-world events: servers that crash, disks that fail, network connections that are severed.
4. **Try to disprove the hypothesis** by looking for a difference in steady state between the control group and the experimental group.

The site then lists five "advanced principles" [S1]:

- **Build a hypothesis around steady-state behavior.** Measure the system's output, not its internals. Throughput, error rate and latency percentiles are better steady-state metrics than CPU usage.
- **Vary real-world events.** Prioritize by impact or frequency. Include hardware failures, malformed responses, and non-failure events such as traffic spikes or scaling events.
- **Run experiments in production.** Staging does not reproduce real traffic, so production is where authenticity lives.
- **Automate experiments to run continuously.** Manual experiments do not scale.
- **Minimize blast radius.** Short-term negative impact may be acceptable; unbounded customer pain is not.

That last principle is what separates chaos engineering from vandalism. An experiment is a hypothesis, a measured steady state, a control group, a bounded fault, and an abort condition. Random killing of pods with no measurement is just an unplanned outage with extra steps.

### A short history

- **2003, Amazon.** Jesse Robbins started "GameDay" at Amazon: regular exercises that deliberately created major failures to test the response [S4]. It was inspired by firefighter training and by lessons from complex-systems and reliability research.
- **2006, Google.** Kripa Krishnan started DiRT (Disaster Recovery Testing), a cross-team program at Google [S4]. Her USENIX LISA15 bio says she led Google's Disaster Recovery program and related efforts for about nine years [S5]. The Google SRE book's "Testing for Reliability" chapter describes the general philosophy behind disaster testing [S6].
- **2011, Netflix.** Chaos Monkey was created to kill instances in production during the cloud migration [S4]. It was open-sourced in 2012 and grew into the Simian Army, which eventually included Chaos Gorilla (drops an availability zone) and Chaos Kong (drops a whole region) [S4].
- **2017, IEEE Software.** Basiri, Rosenthal et al. published "Chaos Engineering" in IEEE Software (DOI 10.1109/MS.2016.60), the paper that gave the practice a formal definition [S2].
- **2019.** The *Principles of Chaos* statement was last revised [S1].
- **2020.** Casey Rosenthal and Nora Jones published *Chaos Engineering* (O'Reilly), the book that connects the practice to resilience engineering and human factors [S3].

### How it differs from neighbors

| Practice | What it varies | What it has that chaos usually does not |
|---|---|---|
| Fuzzing | The input | Massively automated search; no steady-state hypothesis |
| Fault injection | One mechanism | Often no hypothesis or control group; used in tests |
| Load testing | Traffic volume | Measures capacity, not failure behavior |
| Canary release | The code version | A real change, not an injected fault |
| Game day | People and scenario | Human response, runbooks, cross-team communication |
| Chaos engineering | A realistic fault | Steady-state hypothesis + control group + blast-radius control |

The boundaries are soft, and good programs borrow from all of them. The Google SRE book makes a useful caution: Chaos Monkey and Jepsen-style tests are not necessarily repeatable, so rerunning them after a fix does not definitively prove the fault is gone [S6]. That is why experiment records (seed, config, version, timestamp) matter.

## 2. Why ML needs its own chaos engineering

### 2.1 ML systems fail silently

A web server that cannot reach its database returns 500. A model that gets a corrupted feature returns a well-formed 200 with a confidently wrong prediction. The *Monitoring & Observability* long read covers the detection side of this. Chaos engineering is how you find out in advance which silent failures exist, what downstream effect each one has, and whether your fallbacks actually fall back.

### 2.2 The failure surface is larger than the code

*Hidden Technical Debt in Machine Learning Systems* (Sculley et al., NeurIPS 2015) lists the parts that are not the model: data dependencies, configuration debt, glue code, pipeline jungles, dead experimental paths, and the **CACE principle** ("Changing Anything Changes Everything") [S20]. A chaos experiment that only kills pods tests the smallest part of that list.

### 2.3 Data problems are the norm, not the exception

*Data Cascades in High-Stakes AI* (Sambasivan et al., CHI 2021) interviewed 53 AI practitioners in India, East and West Africa, and the USA. The authors define data cascades as compounding events that cause negative downstream effects from data issues, and report **92% prevalence** among the practitioners, with the problems being invisible, delayed, and often avoidable [S21]. If 92% of practitioners hit data cascades, then data-layer chaos is not exotic. It is the main event.

### 2.4 "It works" is a distribution, not a boolean

The ML Test Score paper (Breck et al., 2017) proposes **28 specific tests and monitoring needs** across data, model, infrastructure and monitoring, precisely because specifying model behavior a priori is hard [S22]. Chaos engineering is the adversarial complement: the ML Test Score asks whether the system is right now; chaos asks whether it stays right when the world misbehaves.

Input-dependent faults are especially nasty. DriveFI, a Bayesian fault-injection engine for autonomous-vehicle stacks, found **561 safety-critical faults in less than 4 hours** on two industry-grade AV stacks (NVIDIA and Baidu), while random injection over several weeks found none [S17]. Uniform random testing misses rare-but-critical inputs. A good fault model is worth more than a lot of random faults.

### 2.5 Regulated and high-stakes settings want evidence

If a model touches credit, hiring, insurance or safety, "we tested the happy path" is not evidence of robustness. A chaos program produces exactly the artifact auditors and reviewers ask for: a fault, a hypothesis, the observed behavior, the fix, and the rerun.

## 3. The ML failure surface

<figure class="dg">
<svg viewBox="0 0 520 440" role="img" aria-label="Seven layers of an ML system that can fail, from the serving API at the top down to the platform at the bottom. The top five layers usually fail silently with HTTP 200 and a wrong answer; the bottom two usually fail loudly with errors.">
<text class="h" x="20" y="24">Where an ML system can fail</text>
<text class="s m" x="20" y="44">Top: what the user sees. Bottom: what it all runs on.</text>
<rect class="bxw" x="20" y="60" width="460" height="40" rx="5"/>
<text x="32" y="85">Serving API</text>
<text class="s" x="170" y="85">timeout, 5xx, partial output</text>
<rect class="bxw" x="20" y="106" width="460" height="40" rx="5"/>
<text x="32" y="131">Model artifact</text>
<text class="s" x="170" y="131">wrong checkpoint, tokenizer mismatch</text>
<rect class="bxw" x="20" y="152" width="460" height="40" rx="5"/>
<text x="32" y="177">Features</text>
<text class="s" x="170" y="177">skew, nulls, window bug, PIT leak</text>
<rect class="bxw" x="20" y="198" width="460" height="40" rx="5"/>
<text x="32" y="223">Data</text>
<text class="s" x="170" y="223">late, duplicate, schema change, label lag</text>
<rect class="bxw" x="20" y="244" width="460" height="40" rx="5"/>
<text x="32" y="269">Training</text>
<text class="s" x="170" y="269">NaN, silent corruption, straggler</text>
<rect class="bx" x="20" y="290" width="460" height="40" rx="5"/>
<text x="32" y="315">Dependencies</text>
<text class="s" x="170" y="315">LLM 429, vector DB down, DNS, clock skew</text>
<rect class="bx" x="20" y="336" width="460" height="40" rx="5"/>
<text x="32" y="361">Platform</text>
<text class="s" x="170" y="361">GPU, disk, network, OOM, spot reclaim</text>
<line class="gr" x1="20" y1="394" x2="480" y2="394"/>
<text class="s wa" x="20" y="416">The five orange layers fail quietly: HTTP 200, wrong answer.</text>
<text class="s m" x="20" y="434">The two grey layers usually fail loudly, which is the easy case.</text>
</svg>
<figcaption>The hard part of ML chaos is the orange half, where nothing raises an exception.</figcaption>
</figure>

Walk the layers:

- **Data.** Late or missing partitions, duplicates, unit changes, schema drift, label delay, bad joins, a backfill that overwrites yesterday.
- **Features.** Offline/online skew, wrong time windows, nulls encoded as zero, target leakage, a changed default in the feature store.
- **Training.** NaN loss, a lost rank, a straggler, a corrupted batch, silent data corruption, preemption, a checkpoint that never finished writing.
- **Model artifact.** Wrong checkpoint loaded, tokenizer version mismatch, a quantization step that shifted outputs, a stale model behind a fresh version string.
- **Serving.** Timeouts, cold starts, OOM, batching bugs, truncated responses, fallbacks that return the wrong shape, schema drift in tool output.
- **Dependencies.** LLM API rate limits and 5xx, vector database outages, tool errors, DNS, clock skew.
- **Platform.** GPU errors, disk full, network partition, spot reclaim, scheduler preemption.

## 4. A fault taxonomy for ML

<figure class="dg">
<svg viewBox="0 0 520 400" role="img" aria-label="Nine fault families: crash, hang, slow, corrupt, omit, reorder or duplicate, dependency, resource, and human or config error. The silent families are the ones that need assertions, not just error rates.">
<text class="h" x="20" y="24">Nine fault families</text>
<rect class="bx" x="20" y="44" width="150" height="90" rx="6"/>
<text class="h" x="95" y="70" text-anchor="middle">Crash</text>
<text class="s" x="95" y="94" text-anchor="middle">exits, exception</text>
<text class="s m" x="95" y="114" text-anchor="middle">loud and easy</text>
<rect class="bxw" x="185" y="44" width="150" height="90" rx="6"/>
<text class="h" x="260" y="70" text-anchor="middle">Hang</text>
<text class="s" x="260" y="94" text-anchor="middle">hang, retry storm</text>
<text class="s m" x="260" y="114" text-anchor="middle">a timeout hides it</text>
<rect class="bxw" x="350" y="44" width="150" height="90" rx="6"/>
<text class="h" x="425" y="70" text-anchor="middle">Slow</text>
<text class="s" x="425" y="94" text-anchor="middle">latency, straggler</text>
<text class="s m" x="425" y="114" text-anchor="middle">burns the SLO</text>
<rect class="bxw" x="20" y="150" width="150" height="90" rx="6"/>
<text class="h" x="95" y="176" text-anchor="middle">Corrupt</text>
<text class="s" x="95" y="200" text-anchor="middle">wrong value, bitflip</text>
<text class="s m" x="95" y="220" text-anchor="middle">silent</text>
<rect class="bxw" x="185" y="150" width="150" height="90" rx="6"/>
<text class="h" x="260" y="176" text-anchor="middle">Omit</text>
<text class="s" x="260" y="200" text-anchor="middle">missing field</text>
<text class="s m" x="260" y="220" text-anchor="middle">silent</text>
<rect class="bxw" x="350" y="150" width="150" height="90" rx="6"/>
<text class="h" x="425" y="176" text-anchor="middle">Duplicate</text>
<text class="s" x="425" y="200" text-anchor="middle">replay, reorder</text>
<text class="s m" x="425" y="220" text-anchor="middle">silent</text>
<rect class="bx" x="20" y="256" width="150" height="90" rx="6"/>
<text class="h" x="95" y="282" text-anchor="middle">Dependency</text>
<text class="s" x="95" y="306" text-anchor="middle">API, DB, DNS, clock</text>
<text class="s m" x="95" y="326" text-anchor="middle">cascades</text>
<rect class="bx" x="185" y="256" width="150" height="90" rx="6"/>
<text class="h" x="260" y="282" text-anchor="middle">Resource</text>
<text class="s" x="260" y="306" text-anchor="middle">OOM, disk full, FDs</text>
<text class="s m" x="260" y="326" text-anchor="middle">slow, then crash</text>
<rect class="bx" x="350" y="256" width="150" height="90" rx="6"/>
<text class="h" x="425" y="282" text-anchor="middle">Human / config</text>
<text class="s" x="425" y="306" text-anchor="middle">wrong env var</text>
<text class="s m" x="425" y="326" text-anchor="middle">most incidents</text>
<text class="s m" x="20" y="376">Orange families fail without an exception. They need assertions,</text>
<text class="s m" x="20" y="394">not just error rates. Inject one family at a time.</text>
</svg>
<figcaption>Crash is the easy case. Corrupt, omit and duplicate are the ones that need a quality check to notice.</figcaption>
</figure>

| Family | Inject with | Watch |
|---|---|---|
| Crash | kill a pod or rank; raise in the client | error rate, restarts, fallback rate |
| Hang | SIGSTOP, block a port, deadlock | p99, queue depth, timeout rate |
| Slow | tc latency, CPU stress, sleep | p99, throughput, cost per request |
| Corrupt | mutate payload, batch, or checkpoint | golden-set quality, checksums, NaN count |
| Omit | drop a field, record, or response | schema errors, null rate, coverage |
| Duplicate / reorder | replay a message, shuffle events | idempotency, dedupe count, ordering |
| Dependency | 429/500 from an API, DNS fail, clock jump | retry rate, circuit state, staleness |
| Resource | OOM, fill disk, leak file descriptors | saturation, OOM kills, disk watermark |
| Human / config | wrong env var, bad deploy, stale config | config diff, canary metrics |

The taxonomy matters because each family needs a different observable. A crash shows up in error rate. A corruption only shows up if you assert something about the output. If your experiment cannot detect its own fault, it proves nothing.

## 5. Experiment design for ML

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="The chaos experiment loop: define steady state, state a hypothesis, inject one real-world fault, compare the control and experimental groups, then learn and loop.">
<defs><marker id="d488a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One chaos experiment</text>
<rect class="bxa" x="20" y="40" width="150" height="62" rx="6"/>
<text class="h" x="95" y="64" text-anchor="middle">1 Steady state</text>
<text class="s" x="95" y="84" text-anchor="middle">quality, p99, cost</text>
<text class="s" x="95" y="98" text-anchor="middle">fallback rate</text>
<path class="la" d="M170,71 H183" marker-end="url(#d488a)"/>
<rect class="bxa" x="185" y="40" width="150" height="62" rx="6"/>
<text class="h" x="260" y="64" text-anchor="middle">2 Hypothesis</text>
<text class="s" x="260" y="84" text-anchor="middle">steady state holds</text>
<text class="s" x="260" y="98" text-anchor="middle">in both groups</text>
<path class="la" d="M335,71 H348" marker-end="url(#d488a)"/>
<rect class="bxa" x="350" y="40" width="150" height="62" rx="6"/>
<text class="h" x="425" y="64" text-anchor="middle">3 Inject</text>
<text class="s" x="425" y="84" text-anchor="middle">one real fault:</text>
<text class="s" x="425" y="98" text-anchor="middle">kill, slow, corrupt</text>
<path class="la" d="M425,102 V128" marker-end="url(#d488a)"/>
<rect class="bxa" x="350" y="130" width="150" height="62" rx="6"/>
<text class="h" x="425" y="154" text-anchor="middle">4 Compare</text>
<text class="s" x="425" y="174" text-anchor="middle">control group vs</text>
<text class="s" x="425" y="188" text-anchor="middle">experimental group</text>
<path class="la" d="M350,161 H337" marker-end="url(#d488a)"/>
<rect class="bxa" x="185" y="130" width="150" height="62" rx="6"/>
<text class="h" x="260" y="154" text-anchor="middle">5 Learn</text>
<text class="s" x="260" y="174" text-anchor="middle">steady state broke?</text>
<text class="s" x="260" y="188" text-anchor="middle">that is a finding</text>
<path class="la dash" d="M185,161 H95 V102" marker-end="url(#d488a)"/>
<text class="s m" x="100" y="182">next experiment</text>
<text class="s m" x="20" y="230">Keep the experiment small: one variable, one hypothesis,</text>
<text class="s m" x="20" y="248">a control group, and an abort condition.</text>
<text class="s wa" x="20" y="280">Stop early if error budget, safety or data integrity is hit.</text>
<text class="s m" x="20" y="312">A broken hypothesis is a success: you found it before a customer.</text>
</svg>
<figcaption>Chaos engineering is a loop with a hypothesis and a control group, not random destruction.</figcaption>
</figure>

### 5.1 Define steady state in ML terms

The classic steady-state signals are latency, error rate and throughput. For ML, add quality and cost proxies that are available *during* the experiment, not two weeks later when labels arrive:

- **Quality proxy:** accuracy or F1 on a frozen golden set, retrieval recall@k, LLM-judge score, groundedness, refusal rate.
- **Calibration:** expected calibration error on a held-out slice.
- **Behavioral:** fallback rate, empty-answer rate, schema-validation failure rate, retry count.
- **Latency:** p50, p95, p99 end to end, and per stage (retrieval, rerank, LLM, tools).
- **Cost:** tokens and dollars per 1,000 requests.
- **Safety:** policy violations, PII leaks, harmful-content rate.
- **Freshness:** feature staleness, index age.

A steady-state definition must be a *number with a tolerance*: "golden-set accuracy 0.91 ± 0.02", "p99 < 900 ms", "fallback rate < 1%". "The system looks fine" is not a steady state.

### 5.2 Write the hypothesis before touching the tool

A usable hypothesis has the form: *when [fault] happens to [component] for [duration] at [intensity], [steady-state metric] stays within [tolerance] because [mechanism].*

Example: "When the reranker times out on 100% of requests for 10 minutes, p99 stays under 900 ms and golden-set answer quality drops by less than 2 points, because retrieval falls back to first-stage ranking and the answer prompt tolerates the shorter context."

That hypothesis is falsifiable, and it names the fallback you believe exists. Most chaos findings are of the form "the fallback you believed in does not exist" or "it exists but returns the wrong shape".

### 5.3 Keep a control group

The strongest version compares two cohorts of *the same traffic*: a control group with no fault and an experimental group with the fault, split by request ID or tenant. If you cannot split traffic, compare the experimental window against the same time-of-day baseline. Without a control, drift and the fault get confounded, and ML metrics drift anyway.

### 5.4 An experiment card

```
Question:   does the answer survive when the reranker dies?
Hypothesis: reranker timeout 100% for 10 min -> p99 < 900 ms,
            golden-set quality drop < 2 points, fallback rate < 5%.
Fault:      timeout at the reranker client (not a pod kill).
Blast:      canary 1% of traffic, synthetic tenants only.
Steady:     golden-set quality, p99, fallback rate, cost per 1k.
Stop:       p99 > 2 s, quality drop > 5 points, any safety violation,
            or error budget burn > 2x.
Record:     experiment id, commit, model + prompt version, seed, start/end.
Result:     ...
Follow-up:  ...
```

### 5.5 Statistical care

- **Enough samples.** A 2-point quality difference on 20 examples is noise. Use a confidence interval or a paired test on the same examples.
- **Paired comparisons.** Run in both groups on the same golden examples, not two different samples.
- **Repeat.** A rare fault may only show up in one of five runs. Agents are especially variable: use pass^k (did it succeed k times in a row) rather than a single pass.
- **One variable.** If you change the fault and the prompt and the model, you learn nothing about which caused the difference.
- **Record the seed.** Non-deterministic systems need the seed and the sampling settings to be reproducible.
- **Beware the drift confound.** Real traffic changes during a long experiment. Short windows and a control group help.

### 5.6 Abort conditions are part of the design

Before injecting anything, wire the stop condition to an alarm: error budget, p99, quality drop, safety violation, data-integrity check. A kill switch that the on-call person can hit without asking is mandatory for production experiments. The advanced principles put it plainly: minimize blast radius [S1].

## 6. Blast radius

<figure class="dg">
<svg viewBox="0 0 520 400" role="img" aria-label="The blast radius ladder: local test, CI or ephemeral environment, staging and shadow, one percent canary, production subset, then production-wide. Guardrails and cost grow as you go up.">
<text class="h" x="20" y="24">The blast radius ladder</text>
<rect class="bx" x="20" y="52" width="470" height="44" rx="5"/>
<text x="32" y="70">Production-wide / game day</text>
<text class="s m" x="32" y="88">change freeze, approval, kill switch</text>
<rect class="bx" x="20" y="108" width="410" height="44" rx="5"/>
<text x="32" y="126">Production subset</text>
<text class="s m" x="32" y="144">one tenant or region, time-boxed</text>
<rect class="bx" x="20" y="164" width="340" height="44" rx="5"/>
<text x="32" y="182">Canary</text>
<text class="s m" x="32" y="200">stop conditions on SLO and quality</text>
<rect class="bx" x="20" y="220" width="270" height="44" rx="5"/>
<text x="32" y="238">Staging + shadow</text>
<text class="s m" x="32" y="256">real code, shadow traffic</text>
<rect class="bx" x="20" y="276" width="200" height="44" rx="5"/>
<text x="32" y="294">CI / ephemeral</text>
<text class="s m" x="32" y="312">synthetic data, minutes</text>
<rect class="bxa" x="20" y="332" width="130" height="44" rx="5"/>
<text x="32" y="350">Local test</text>
<text class="s m" x="32" y="368">fake model, ms</text>
<text class="s m" x="440" y="70">more</text>
<text class="s m" x="440" y="88">risk</text>
<text class="s m" x="440" y="200">start</text>
<text class="s m" x="440" y="218">here</text>
</svg>
<figcaption>Move up only when the step below is boring. Every step needs a stop condition, a time box, and a kill switch.</figcaption>
</figure>

Practical containment mechanisms:

- **Target selectors:** labels, namespaces, tenant IDs, a percentage mode, one pod, one rank.
- **Time box:** a duration in the experiment spec, enforced by the tool, not by a human remembering.
- **Stop conditions:** CloudWatch alarms in AWS FIS [S7], steady-state probes in Litmus [S11], status checks in Chaos Mesh workflows [S10].
- **Feature flags and fallbacks:** so the system can degrade instead of dying.
- **Backups and reversibility:** never inject a fault that can persist (deleted data, sent emails, charged cards, a corrupted checkpoint that overwrites the good one).
- **Synthetic users or tenants:** for end-to-end experiments where real user data is not appropriate.
- **Off-peak windows and change freezes:** production chaos during a launch is its own incident.
- **A human safety officer:** someone whose only job is to watch the stop condition.

**Ethics.** Do not experiment on real customers without consent and a way out. Do not inject faults that can corrupt real data or trigger real side effects (email, payments, physical actions). Privacy applies to experiment logs too: they contain user inputs. And if an experiment escapes its blast radius, treat it as a real incident: page, mitigate, and write it up honestly.

## 7. Tooling

| Tool | Layer | Model | Good for | Watch |
|---|---|---|---|---|
| AWS Fault Injection Service (FIS) | Cloud / infra | Managed templates: actions + targets + stop conditions | AWS-native experiments, IAM, CloudWatch alarms | Per action-minute pricing [S8]; AWS only |
| Azure Chaos Studio | Cloud / infra | Workspaces + scenarios; service-direct or agent-based faults | Azure services, game days, DORA evidence | Classic experiments are legacy |
| Chaos Mesh | Kubernetes | CRDs + controller manager + daemon + dashboard | Pod, network, DNS, HTTP, IO, time, stress, JVM faults; workflows and schedules | Needs privileged daemon; cluster only |
| LitmusChaos | Kubernetes | ChaosExperiment + ChaosEngine + ChaosResult; hub of experiments | Steady-state probes, reusable experiment library | Requires probe design |
| Gremlin | Commercial | Agent/SaaS attack library | Managed chaos across clouds | Vendor research should not be read as independent evidence |
| Chaos Toolkit | Python | Declarative JSON experiment + drivers | CI-friendly, cloud-agnostic orchestration | You bring the fault drivers |
| Toxiproxy | Network | TCP proxy with toxics | Deterministic latency, bandwidth, reset, timeout in tests | One connection at a time |

### AWS FIS

FIS runs an **experiment template**: a set of **actions**, a set of **targets**, and optional **stop conditions** (CloudWatch alarms). The action catalog is large and includes things an ML team actually cares about [S7]:

- `aws:ec2:stop-instances`, `aws:ec2:terminate-instances`, `aws:ec2:send-spot-instance-interruptions`
- `aws:eks:pod-delete`, `aws:eks:pod-cpu-stress`, `aws:eks:pod-network-latency`
- `aws:ecs:task-kill-process`, `aws:ecs:task-network-latency`
- `aws:rds:failover-db-cluster`
- `aws:s3:bucket-pause-replication`
- `aws:lambda:invocation-error`
- `aws:network:disrupt-connectivity`
- `aws:cloudwatch:assert-alarm-state`

That list is a good reminder that "chaos" in the cloud is mostly managing the dependencies your model was never tested against. Pricing is per action-minute [S8], so long experiments with many targets cost real money.

### Azure Chaos Studio

Azure Chaos Studio uses **workspaces** and **scenarios** in its current model, with **experiments** as the classic model. Faults are either **service-direct** (the platform injects into an Azure resource) or **agent-based** (an agent on the VM or AKS pod runs the fault). Scenario names include things like compute zone down and DNS outage. Microsoft positions it for game days, incident reproduction, CI/CD gates and DORA evidence [S9].

### Chaos Mesh

Chaos Mesh is a CNCF project for Kubernetes. Its CRDs cover PodChaos, NetworkChaos, DNSChaos, HTTPChaos, IOChaos, TimeChaos, StressChaos, JVMChaos, KernelChaos, BlockChaos, PhysicalMachineChaos and cloud-provider chaos. The control plane has a controller manager, a privileged chaos daemon, and a dashboard. Workflows and schedules turn single experiments into pipelines, and status checks can gate them [S10].

A minimal PodChaos (from the official docs) [S10]:

```yaml
apiVersion: chaos-mesh.org/v1alpha1
kind: PodChaos
metadata:
  name: pod-kill-example
  namespace: chaos-mesh
spec:
  action: pod-kill
  mode: one
  selector:
    namespaces: [tidb-cluster-demo]
    labelSelectors:
      app.kubernetes.io/component: tikv
```

For an ML cluster, the same CRD can kill one trainer pod, stress a CPU on a serving pod, add network latency between workers, or skew time inside a pod (`TimeChaos`), which is a great way to expose timestamp-dependent feature bugs.

### LitmusChaos

LitmusChaos is also a CNCF project. Its model is `ChaosExperiment` (what to run), `ChaosEngine` (which apps and which steady-state probes), and `ChaosResult` (what happened). Experiments live in a hub (hub.litmuschaos.io). The steady-state probe is the interesting part: the engine can assert that a service stays healthy during the fault, which is exactly the control-group idea implemented in the tool [S11].

### The rest

- **Gremlin** is commercial failure-as-a-service with a broad attack library. Its *State of Chaos Engineering* report (2021) claims frequent experimenters have over 99.9% availability. That is a vendor survey of its own customers: useful as a signal, not as independent evidence [S12].
- **Chaos Toolkit** is a Python CLI and library for declarative experiments (JSON/YAML) with pluggable drivers, so you can bring your own fault [S13].
- **Toxiproxy** is a TCP proxy with "toxics" (latency, bandwidth, timeout, reset, slicing) that makes network faults deterministic and testable in CI [S14]. It is the easiest way to start.
- **ML-specific fault injection** lives mostly in research: DriveFI [S17] for AV stacks, FIUL-Data [S18] for data faults, and the LLM-agent frameworks in section 10 [S23][S24][S25].

## 8. Chaos in training

Large training runs are a fault-injection environment whether you want one or not. The Llama 3 paper's 405B training section reports a **54-day snapshot** with **466 job interruptions**: **47 planned** (maintenance, config or dataset updates) and **419 unexpected**[S15]. About **78%** of the unexpected interruptions were attributed to confirmed or suspected hardware issues, and **GPU issues** alone were **58.7%**[S15]. The paper's target is over 90% effective training time, and it notes that automated maintenance caused at least one interruption daily [S15].

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="A 54-day Llama 3 405B pretraining snapshot had 466 interruptions: 47 planned and 419 unexpected. About 78 percent of the unexpected ones were confirmed or suspected hardware, and GPU issues were 58.7 percent. One interruption forces a replay from the last checkpoint.">
<defs><marker id="d488e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">A 54-day training run is a chaos experiment</text>
<rect class="bx" x="20" y="52" width="46" height="40"/>
<rect class="bxw" x="66" y="52" width="414" height="40"/>
<text class="s m" x="20" y="44">47 planned</text>
<text class="s m" x="280" y="44">419 unexpected</text>
<text class="s" x="43" y="77" text-anchor="middle">47</text>
<text class="s" x="273" y="77" text-anchor="middle">419</text>
<text class="s m" x="20" y="116">466 interruptions total: 47 planned and 419 unexpected.</text>
<text class="s m" x="20" y="134">About 78% of the unexpected: confirmed or suspected hardware.</text>
<text class="s m" x="20" y="152">GPU issues alone: 58.7%.</text>
<line class="gr" x1="20" y1="172" x2="480" y2="172"/>
<text class="h" x="20" y="196">What one interruption costs</text>
<rect class="bx" x="20" y="212" width="120" height="36" rx="4"/>
<text class="s" x="80" y="234" text-anchor="middle">last checkpoint</text>
<rect class="bxw" x="170" y="212" width="90" height="36" rx="4"/>
<text class="s" x="215" y="234" text-anchor="middle">fault</text>
<rect class="bx" x="290" y="212" width="90" height="36" rx="4"/>
<text class="s" x="335" y="234" text-anchor="middle">restart</text>
<rect class="bx" x="410" y="212" width="70" height="36" rx="4"/>
<text class="s" x="445" y="234" text-anchor="middle">replay</text>
<path class="ln" d="M140,230 H166" marker-end="url(#d488e)"/>
<path class="ln" d="M260,230 H286" marker-end="url(#d488e)"/>
<path class="ln" d="M380,230 H406" marker-end="url(#d488e)"/>
<text class="s m" x="20" y="278">All work after the last checkpoint is lost and replayed.</text>
<text class="s m" x="20" y="296">Checkpoint frequency trades wasted compute for recovery time.</text>
<text class="s m" x="20" y="314">Spot capacity adds a two-minute interruption notice to plan it.</text>
</svg>
<figcaption>Training chaos is not optional: hardware injects faults continuously. The question is whether your run survives them.</figcaption>
</figure>

### 8.1 The fault menu for training

| Fault | Symptom | Guardrail |
|---|---|---|
| Kill one rank | NCCL timeout, job aborts | Elastic restart, frequent checkpoints [S30] |
| GPU Xid / ECC error | Job abort or bad numerics | Node health check, drain, reschedule [S31] |
| Silent data corruption | Loss spike or a quietly different optimum | Deterministic replay, checksums, golden run [S16] |
| Straggler | Tokens/sec collapse | Detect slow rank, evict or restart |
| Disk full | Checkpoint write fails | Watermark alerts, rotate old checkpoints |
| Spot reclaim | Two-minute warning, then gone | Handle the notice, checkpoint, drain [S29] |
| Bad batch / NaN | Loss becomes NaN | Validate batches, skip and roll back |
| Preemption | Job pending | Quota, priority, multi-cluster |

### 8.2 Restart and checkpoint

`torch.distributed.elastic` is PyTorch's answer to the first row: it manages rendezvous and membership, restarts the worker group when a worker fails, and supports elasticity when the number of workers changes [S30]. The operational details matter more than the feature list:

- Write checkpoints atomically (temp file, fsync, rename). A crash during a write must not destroy the last good checkpoint.
- Track checkpoint age, not just checkpoint count.
- Replay is deterministic only if the data order and RNG state are saved. Save them.
- Health-check nodes before reusing them; a GPU that produced a bad result once will do it again.

### 8.3 Silent data corruption

SDC is the scariest training fault: the hardware produces an incorrect computation with no failure signal [S16]. A 2025 study compared healthy production nodes with unhealthy nodes that automated fleet management had swept out of production, using deterministic execution and synchronization to isolate the effect at submodule, step and training-period level. The impact varied by node. Perturbations were often small, but SDC led models to converge to different optima with different weights, and sometimes caused loss spikes [S16].

Practical detection: run a known-input/known-output check on each node, compare gradients across replicas for the same batch, watch for loss spikes followed by recovery, and keep a golden-run baseline. Practical mitigation: isolate the node, roll back, and do not trust a run that has an unexplained loss excursion.

### 8.4 Experiment ideas for training

- Kill rank 0 during a checkpoint write.
- `SIGSTOP` one rank for 60 seconds (a straggler without a crash).
- Throttle the interconnect between two nodes.
- Corrupt one data shard and see whether validation catches it.
- Fill the checkpoint disk to 99%.
- Drop the dataloader process.
- Inject a NaN into one gradient.
- Replay a checkpoint from an older step and confirm loss continues as expected.

Steady state for training: tokens/sec, loss versus baseline at the same step, gradient norm, checkpoint age, effective training time, and the count of restarts.

## 9. Chaos in data pipelines

Data faults are the most under-tested and the most common [S21]. The injection points are the source, the warehouse, the feature store, and the orchestrator.

### 9.1 Fault menu

- **Late partition:** yesterday's data arrives at noon.
- **Missing partition:** a day is absent, and the join silently produces zeros.
- **Duplicates:** the same event appears twice after a retry.
- **Schema drift:** an int becomes a float or a string; a new nullable column appears.
- **Encoding change:** UTF-8 becomes cp1252 (see the long read on strings for why that is expensive).
- **Unit change:** cents become dollars, or seconds become milliseconds.
- **Null spike:** 30% of a critical column is null.
- **Label delay or noise:** labels arrive late or wrong.
- **Join key change:** an ID changes format.
- **Backfill overlap:** a backfill overwrites newer data.
- **Point-in-time leak:** the offline feature join uses the future. Feast's docs on point-in-time joins explain why the offline query must reproduce exactly what was known at prediction time [S28].

### 9.2 Experiment design for data

Steady state: freshness, row count, schema, null rate, distribution tests, and model quality on a frozen golden set. Abort: if the model's quality drops more than X points or a downstream table is overwritten.

An example experiment: change only the offline feature query (not the online one), then check whether the offline/online parity test catches the skew before the next retrain does. If it does not, you just found a real gap.

### 9.3 Tooling

- **dbt tests** for not-null, unique, accepted values and relationships.
- **Great Expectations** or **pandera** for distribution and schema assertions.
- **Freshness and volume alerts** in the orchestrator.
- **A frozen golden dataset** with known predictions, to detect pipeline changes.

The chaos part is not the test library. It is deliberately breaking the input and checking that the tests, alerts, and fallbacks behave as you believed.

## 10. Chaos in serving, LLM and agent systems

### 10.1 Serving faults

Pod kill, OOM, cold start, CPU/GPU stress, network latency, DNS failure, disk latency, clock skew, 5xx from a dependency, rate limits, and version skew between the model and the tokenizer. Most are covered by Chaos Mesh or FIS. The ML-specific ones are the ones that return 200:

- Truncated or partial response.
- Valid JSON with a missing field.
- Wrong schema version.
- A prompt template change with no model change.
- A retrieval index that is stale but healthy.
- A fallback model with a different output format.
- A tokenizer mismatch that turns text into garbage tokens rather than an error.

### 10.2 LLM steady state

Task success rate, pass^k, judge score, groundedness, refusal rate, schema-valid rate, tokens per request, cost per 1k, p99, fallback rate, safety violations. Ground truth is expensive, so use a small curated golden set plus a judge, and keep the judge fixed during the experiment.

### 10.3 Agent fault injection: what the research shows

**AgentChaos** (2608.06790) injects faults at the LLM HTTP API layer, without modifying the agent's source. It defines **crash, omission and value** faults on both **content** and **tool-call** fields, intercepts responses at runtime, and verifies that each fault was actually triggered. Across agent systems, benchmarks and backbone models under **65 fault configurations**, every system degraded, with **pass@1 dropping by up to 50 percentage points**. The ranking was consistent across models, which suggests robustness depends on the system implementation rather than the model. Existing fault-diagnosis methods were below **53%** accuracy on fault type and below **56%** on fault step [S23].

**ReliabilityBench** (2601.06112) evaluates agents on three axes: consistency under repeated runs (**pass^k**), robustness to semantically equivalent perturbations at intensity **ε**, and fault tolerance under controlled tool/API failures at intensity **λ**. It defines a reliability surface **R(k, ε, λ)**, action metamorphic relations (correctness by end-state equivalence, not text similarity), and a chaos-style fault framework covering **timeouts, rate limits, partial responses and schema drift**. Over **1,280 episodes** with Gemini 2.0 Flash and GPT-4o on ReAct and Reflexion, perturbations alone reduced success from **96.9% at ε=0 to 88.1% at ε=0.2**. Rate limiting was the most damaging fault in ablations, and ReAct was more robust than Reflexion under combined stress [S24].

**MAS-FIRE** (2602.19843) targets multi-agent systems, where failures are semantic and propagate silently. It defines **15 fault types** across intra-agent cognitive errors and inter-agent coordination failures, injected through **three non-invasive mechanisms**: prompt modification, response rewriting, and message routing manipulation. Across three architectures it found a tiered set of fault-tolerant behaviors (mechanism, rule, prompt, reasoning). Stronger foundation models did not uniformly improve robustness, and topology mattered: iterative, closed-loop designs **neutralized over 40%** of the faults that caused catastrophic collapse in linear workflows [S25].

An earlier study, "Assessing and Enhancing the Robustness of LLM-based Multi-Agent Systems Through Chaos Engineering" (2505.03096), frames the same problem and proposes a chaos framework for LLM-MAS [S26].

The reverse direction is also active: LLM-powered chaos automation. ChaosEater (2501.11107) and a later "fully automated chaos engineering" paper (2511.07865) use LLMs to generate and run experiments, which is promising but should be treated with the same skepticism as any generated test: verify the fault actually happened [S27].

### 10.4 Patterns to test

- Timeout + retry with jitter + circuit breaker on every LLM and tool call.
- Structured output validation, with a repair step or a fallback.
- Schema versioning for tool calls and responses.
- Idempotency keys for side effects.
- Bulkheads so one slow tool does not starve every request.
- A degraded mode that still answers usefully (shorter context, smaller model, cached answer).
- Prompt and model version in the response metadata, so an experiment can attribute a change.

## 11. Observability: you cannot chaos what you cannot see

Every experiment needs its own telemetry, separate from production dashboards:

- **Experiment identity:** id, hypothesis, fault type, target, intensity, start/end, operator, commit.
- **Group identity:** control vs experiment, on every request log and trace.
- **Steady-state metrics:** the exact numbers from the hypothesis, charted live.
- **Stop-condition state:** the alarm that would abort the experiment, visible to the safety officer.
- **Findings:** what broke, what did not, what was surprising.

For ML specifically, trace the whole path: data fetch → feature computation → retrieval → rerank → LLM → tools → post-processing. A latency regression in the reranker is invisible if you only measure the end-to-end p99; it looks like "the LLM got slower".

Log inputs and outputs with care. They are user data. Hash or redact where possible, restrict access, and set a retention period.

The ML Test Score's 28 tests [S22] make a good pre-flight checklist: if you do not monitor a signal in normal operation, you cannot use it as a steady state in an experiment.

## 12. Game days and the human side

A **game day** is a planned exercise: a scenario, a facilitator, responders, and observers, run against a real or simulated environment. Two flavors:

- **Tabletop:** the team walks through a scenario ("the primary region is gone at 3 a.m.") and checks runbooks, escalation, and decision-making. Cheap, safe, and surprisingly good at finding "who owns this?" gaps.
- **Live:** the fault is actually injected, ideally in staging or a bounded production subset.

Google's DiRT is the canonical large-scale version: cross-team disaster exercises that test tooling, runbooks, communication, and people, not just software [S4][S5]. The SRE book's "Testing for Reliability" chapter describes the discipline behind it [S6].

Roles that make a game day work: a facilitator (runs the scenario), an injector (runs the fault), a safety officer (can stop it), observers (take a timeline), and responders (who actually debug, without being told the answer). The output is not "pass/fail". The output is a timeline, a list of surprises, and action items with owners.

Measure the program, not just the tool:

- experiments per quarter and services covered;
- findings opened, closed, and re-verified;
- detection time and MTTR for injected faults;
- percentage of real incidents that a prior experiment had predicted;
- runbook steps that failed;
- time from finding to fix.

Keep it blameless. If a team is punished for what chaos finds, the next game day finds nothing.

## 13. Automation and CI/CD

The maturity path is: manual script → scheduled experiment → experiment in CI → continuous experiments in production.

- **Experiment as code.** Keep the experiment definition (YAML/JSON/Python) in the repo, reviewed like code, tagged with the service and the risk it covers.
- **CI gate.** Run a bounded experiment in an ephemeral environment on every PR that touches the serving path or the feature code. Fail the build on a steady-state breach, not on a flaky fault.
- **Canary + chaos.** Inject the fault into the canary cohort and compare it with the baseline cohort. This is the most realistic production setup with a built-in control group.
- **Nightly suite.** Longer experiments on a schedule, with results posted to a dashboard and tickets opened automatically.
- **Continuous.** A small percentage of production traffic, continuously, with automatic abort. This is where FIS, Chaos Mesh workflows and Litmus engines fit naturally.
- **Determinism.** Seed the fault, record the version, and make the experiment reproducible; otherwise the suite becomes flaky and people ignore it.

A useful rule: an experiment that cannot fail the build is documentation, not a test.

## 14. Maturity model

| Level | Name | What it looks like | Evidence of progress |
|---|---|---|---|
| 0 | Ad hoc | Outages are the only chaos | Postmortems |
| 1 | Manual | Game days, staging, no hypothesis | Findings with owners |
| 2 | Tooled | One service, one tool, experiments recorded | Repeatable experiment cards |
| 3 | Automated | Scheduled experiments, steady-state probes, production canary with abort | Detection time, MTTR |
| 4 | ML-aware | Data, model, training and LLM/agent faults; golden sets; CI gates | Quality regressions caught before users |
| 5 | Continuous | Shared platform, experiment library, incident-to-experiment loop, measured confidence | % of incidents predicted by a prior experiment |

Most teams are at 1 or 2. Jumping to 4 without 3 produces impressive demos and no fixes.

## 15. Pitfalls and ethics

- **Chaos theater.** Running a tool, posting a screenshot, fixing nothing. The finding and the fix are the product.
- **No steady state.** Without a measurable hypothesis, you cannot tell whether the experiment did anything.
- **Blast-radius creep.** A production experiment with no stop condition is an incident waiting for a reason.
- **Irreversible faults.** Corrupting real data, sending real email, charging real cards, deleting the only good checkpoint.
- **Privacy.** Experiment logs are full of user data.
- **Vendor claims as evidence.** The 99.9% availability claim from Gremlin's survey is a vendor survey [S12].
- **Confusing chaos with load testing or fuzzing.** Different questions, different designs.
- **Blame.** Teams hide findings when findings hurt.
- **Tool sprawl.** One platform and one experiment format beats five tools.
- **Vanity metrics.** The number of experiments is not the value; the number of fixed findings is.
- **Irreproducible experiments.** No seed, no version, no record: no lesson.
- **Cost.** FIS charges per action-minute [S8], and GPU time is not free.

## 16. A 30-minute lab

**Lab A: network chaos with Toxiproxy.** Run a tiny model server on port 8001, put Toxiproxy in front on 8000, add a 2-second latency toxic, and watch your client's timeout and fallback behavior. Steady state: answer quality on 10 fixed requests and p99. Hypothesis: p99 stays under 3 seconds and quality does not drop, because the client falls back to a cached answer.

**Lab B: data fault.** Copy a CSV, inject 1% nulls and change one column from int to string, then run the pipeline. Did the schema check catch it? Did the model silently train on zeros? Compare a golden-set prediction before and after.

**Lab C: agent chaos.** Monkeypatch the LLM client to return (a) a 500, (b) a truncated JSON tool call, (c) an empty content string. Assert that the agent validates the schema, retries once, and then degrades gracefully instead of looping forever.

The page for this topic has a compact pytest version of Lab C.

## 17. Open questions

- What is the ML equivalent of a standard "steady state" for generative models, where correctness is graded and expensive?
- How do you chaos-test a training run without wasting GPU hours? Short proxy runs that share the failure mode?
- Can fault taxonomies from agent research (crash/omission/value) be reused for classical ML pipelines? The shape looks right; the field names differ.
- How much of "robustness" is topology and fallback design versus model capability? The MAS-FIRE and AgentChaos results both point toward implementation over model.
- What is the right cadence for production chaos in a regulated ML system: continuous, weekly, or per release?

## Sources

- [S1] *Principles of Chaos Engineering*, https://principlesofchaos.org/ (2019).
- [S2] A. Basiri, N. Behnam, R. de Rooij, L. Hochstein, L. Kosewski, J. Reynolds, C. Rosenthal, "Chaos Engineering", *IEEE Software* 34(3), 2017. https://arxiv.org/abs/1702.05843, DOI 10.1109/MS.2016.60.
- [S3] C. Rosenthal, N. Jones, *Chaos Engineering: System Resiliency in Practice*, O'Reilly, 2020.
- [S4] Wikipedia, "Chaos engineering" (history, Chaos Monkey, Simian Army). https://en.wikipedia.org/wiki/Chaos_engineering (secondary; used for dates, cross-checked against [S5] and the primary docs).
- [S5] USENIX LISA15, Kripa Krishnan presentation page and bio. https://www.usenix.org/conference/lisa15/conference-program/presentation/krishnan
- [S6] Google SRE Book, "Testing for Reliability". https://sre.google/sre-book/testing-reliability/
- [S7] AWS Fault Injection Service User Guide, actions reference. https://docs.aws.amazon.com/fis/latest/userguide/fis-actions-reference.html
- [S8] AWS Fault Injection Service pricing. https://aws.amazon.com/fis/pricing/
- [S9] Azure Chaos Studio documentation. https://learn.microsoft.com/en-us/azure/chaos-studio/
- [S10] Chaos Mesh documentation. https://chaos-mesh.org/docs/
- [S11] LitmusChaos documentation. https://docs.litmuschaos.io/
- [S12] Gremlin, *State of Chaos Engineering* 2021 (vendor survey). https://www.gremlin.com/state-of-chaos-engineering/
- [S13] Chaos Toolkit. https://chaostoolkit.org/
- [S14] Toxiproxy README. https://github.com/Shopify/toxiproxy
- [S15] Llama Team, "The Llama 3 Herd of Models". https://arxiv.org/abs/2407.21783
- [S16] "Understanding Silent Data Corruption in LLM Training". https://arxiv.org/abs/2502.12340
- [S17] "ML-based Fault Injection for Autonomous Vehicles: A Case for Bayesian Fault Injection" (DriveFI). https://arxiv.org/abs/1907.01051
- [S18] "Software Framework for Data Fault Injection to Test Machine Learning Systems" (FIUL-Data). https://arxiv.org/abs/2309.11274
- [S19] "Debugging Machine Learning Pipelines". https://arxiv.org/abs/2002.04640
- [S20] D. Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015.
- [S21] N. Sambasivan et al., "'Everyone wants to do the model work, not the data work': Data Cascades in High-Stakes AI", CHI 2021, DOI 10.1145/3411764.3445518.
- [S22] E. Breck et al., "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction", IEEE BigData 2017, DOI 10.1109/BigData.2017.8258038.
- [S23] "AgentChaos: Chaos Engineering for Agent Systems via Programmatic Fault Injection". https://arxiv.org/abs/2608.06790
- [S24] "ReliabilityBench: Evaluating LLM Agent Reliability Under Production-Like Stress Conditions". https://arxiv.org/abs/2601.06112
- [S25] "MAS-FIRE: Fault Injection and Reliability Evaluation for LLM-Based Multi-Agent Systems". https://arxiv.org/abs/2602.19843
- [S26] "Assessing and Enhancing the Robustness of LLM-based Multi-Agent Systems Through Chaos Engineering". https://arxiv.org/abs/2505.03096
- [S27] "ChaosEater: Fully Automating Chaos Engineering with Large Language Models". https://arxiv.org/abs/2501.11107
- [S28] Feast documentation, "Point-in-time joins". https://docs.feast.dev/getting-started/concepts/point-in-time-joins
- [S29] AWS EC2 User Guide, "Spot Instance interruptions". https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html
- [S30] PyTorch documentation, "Distributed elastic". https://docs.pytorch.org/docs/stable/distributed.elastic.html
- [S31] NVIDIA documentation, "Xid errors". https://docs.nvidia.com/deploy/xid-errors/index.html

*Source note:* tool behavior comes from the vendor's own documentation; research claims come from the papers' abstracts and full text; history dates are from [S4] cross-checked with [S5] and the primary docs. Where a number has only one source, it is quoted as that source's claim.
