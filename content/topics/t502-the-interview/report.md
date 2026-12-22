# 502 — The interview

**Part:** 12 MLOps · System Design & Optimization
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The ML interview is a system too: a 45–60 minute conversation, a rubric, and a candidate who has to turn a vague product sentence into a measurable ML problem, then defend the design three levels down. This note covers the whole loop, then the ML system design round in detail: clarification, requirements and contracts, metrics, deep dives, scaling math, trade-offs and whiteboard communication.

Two claims run through everything:

- **The interviewer grades the process, not the architecture.** There is no one right design. What gets recorded is a decision with a reason, a trade-off stated in both directions, a number that changed a choice, and a failure mode named before it was asked for.
- **Every answer is a chain of proxies.** Business goal → online metric → offline metric → label. Each arrow is an assumption that must be tested, not assumed.

---

## Deep reads

### Source 1: Chip Huyen — Introduction to Machine Learning Interviews (MLIB)
**URL:** https://huyenchip.com/ml-interviews-book/

- The book has two parts: the interview process (roles, skills, question types, and what interviewers look for), then 200+ knowledge questions graded by difficulty.
- Common formats: resume screen, recruiter screen, phone screen, technical phone screen, then the onsite loop (coding, ML knowledge, ML system design, behavioral), plus take-homes and presentations at some companies.
- The chapter on signals is humbling: companies can only evaluate you as well as their interviewers understand the topic, so they lean on proxies (pedigree, prior company, publications). You cannot control those proxies. You can control how clearly you show the underlying reasoning.
- Takeaway: prepare for the **question types**, not for a lucky interviewer.

### Source 2: Chip Huyen — Machine Learning Systems Design (the ML systems booklet)
**URL:** https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html

- Designing a system is iterative, with four components: **project setup, data pipeline, modeling, serving**.
- The loop goes backwards as often as forwards: after looking at data you reframe the problem; after training you need more labels; after serving you learn users behave differently than assumed.
- Project setup comes first: goals, users, constraints, and how the model's output is consumed. "Before you even say neural network."
- Takeaway: this four-part skeleton is a safe high-level structure for any design answer.

### Source 3: Aminian & Xu — Machine Learning System Design Interview
**URL:** https://www.aliaminian.com/books

- Offers a 7-step framework for any ML design question, 10 worked questions, and 211 diagrams.
- Its pitch is "an insider's take on what interviewers really look for": the process (clarify, frame, data, features, model, evaluate, serve) matters more than reciting a correct architecture.
- Takeaway: the framework is a checklist so you never leave a layer out, not a script to read out loud.

### Source 4: Alex Xu — System Design Interview, Chapter 2 (back-of-the-envelope)
**URL:** https://tooclarity-production.s3.ap-south-1.amazonaws.com/uploads/1793002901168-System%20Design%20Interview%20by%20Alex%20Xu.pdf

- Quoting Jeff Dean: back-of-the-envelope estimates are "estimates you create using a combination of thought experiments and common performance numbers to get a good feel for which designs will meet your requirements."
- Tips: round aggressively, write your assumptions down, keep units on every number, and practice the powers-of-two table.
- The process matters more than the exact result: a reasonable 200 ms is worth more than a wrong 187 ms.

### Source 5: Hello Interview / Codemia / GCC Engineer delivery guides
**URLs:** https://www.hellointerview.com/learn/system-design/in-a-hurry/delivery · https://codemia.io/courses/ml_system_design_interviews/mli_the_ml_design_round · https://thegccengineer.com/guides/ml-system-design-interview

- Hello Interview's delivery framework for general system design: requirements → core entities → API → high-level design → deep dives, with the candidate driving.
- Codemia's ML design course names six signals that interviewers score: problem framing, data and labels, model selection and training, offline and online evaluation, serving and monitoring, and driving/communication.
- Codemia's line worth memorizing: evidence that counts is "a decision with a reason, a trade-off stated in both directions, a number that changes a choice, a failure mode named before it was asked for, and a correction you made when new information arrived." Evidence that does not count: vocabulary without a decision, a list of models with no selection.
- GCC Engineer's guide gives a 6-step ML framework (clarify, metrics, data, model, serving, iterate) and stresses the most common failure: jumping to a model in the first two minutes.

### Source 6: Martin Zinkevich — Rules of Machine Learning (Google)
**URL:** https://developers.google.com/machine-learning/guides/rules-of-ml

- **Rule #1: Don't be afraid to launch a product without machine learning.** If ML gives 100% boost, a heuristic gets 50%.
- **Rule #2: First, design and implement metrics.**
- **Rule #4: Keep the first model simple and get the infrastructure right.**
- **Rule #33:** train on data until January 5th, test on January 6th and after (time-based split).
- **Rule #34:** in filtering tasks, sacrifice a little short-term performance for clean data; hold out ~1% of traffic so you can train on unbiased examples.
- **Rule #36: Avoid feedback loops with positional features.** **Rule #37: Measure training/serving skew.**
- Takeaway: most of the rules are about the system around the model. So is the interview.

### Source 7: Sculley et al. — Hidden Technical Debt in ML Systems (NeurIPS 2015)
**URL:** https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf

- The famous diagram: "ML Code" is a tiny box inside data collection, feature extraction, configuration, serving, monitoring.
- Debt types: glue code, pipeline jungles, configuration debt, entanglement (CACE: changing anything changes everything), undeclared consumers, hidden feedback loops, data dependencies, external-world changes.
- Takeaway: a design answer that only covers the model is answering about the tiny box.

### Source 8: Breck, Cai, Nielsen, Salib, Sculley — The ML Test Score (IEEE BigData 2017)
**URL:** https://ieeexplore.ieee.org/document/8258038

- 28 tests in four sections of seven: **features and data, model development, ML infrastructure, monitoring**.
- Scoring: half a point if a test is done manually with documented results, one point if automated and repeated. Sum each section, then take the **minimum** of the four sections.
- The minimum is deliberate: excellent model tests cannot compensate for no monitoring.
- Examples: feature expectations in a schema; training reproducible; training and serving compute the same feature values; canarying and rollback; data invariants hold in training and serving; no latency/throughput regressions.
- Takeaway: this is a ready-made checklist for the "what could go wrong" part of a design answer.

### Source 9: Latency numbers every programmer should know
**URLs:** https://gist.github.com/jboner/2841832 · https://shedletsky.com/notes/latency-numbers-every-programmer-should-know

- Memory reference ~100 ns. SSD random 4K read ~150 µs. Round trip inside one datacenter ~500 µs. Disk seek ~10 ms. Packet from California to the Netherlands and back ~150 ms.
- Takeaway: remote calls dominate latency; every extra network hop is worth ~5,000 memory references. Count round trips in a design the way you count layers in a model.

### Source 10: Ray LLM numbers
**URL:** https://github.com/ray-project/llm-numbers

- A collection of orders of magnitude for LLM work: parameter memory, tokens per second, GPU cost, context length effects.
- Anchor facts worth remembering: fp16 weights are 2 bytes per parameter, so 1B params ≈ 2 GB and a 70B model ≈ 140 GB. Decode is memory-bandwidth bound: it re-reads the weights for every token, so batching is what buys throughput.
- Takeaway: in an LLM design, quote memory and throughput as formulas with units, not as vibes.

### Source 11: AWS Prescriptive Guidance — right-sizing an inference system
**URL:** https://docs.aws.amazon.com/prescriptive-guidance/latest/gen-ai-inference-architecture-and-best-practices-on-aws/right-sizing-and-auto-scaling.html

- Inference memory has three parts: weights and activations, **KV cache**, and runtime overhead.
- The KV cache formula:
  `KV cache = 2 × kv_dtype × num_layers × num_kv_heads × head_dim × context_length × batch_size`
  (the leading 2 is one copy for keys, one for values).
- Takeaway: context length × concurrency is the memory term that surprises people. It grows linearly in both.

### Source 12: Kohavi, Tang, Xu — Trustworthy Online Controlled Experiments (Cambridge, 2020)

- The OEC (overall evaluation criterion) is one metric that trades off what you care about; guardrails are metrics that must not get worse (latency, crashes, revenue, complaints, unsubscribes).
- Why A/B tests lie: sample ratio mismatch, novelty and primacy effects, interference between users, peeking and multiple testing, wrong randomization unit, missing exposure logging.
- Takeaway: in the interview, "we'd A/B test it" is only half a sentence. Finish it: what is randomized, for how long, what is the OEC, what are the guardrails.

### Source 13: Microsoft Learn — RAG solution design and evaluation
**URL:** https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide

- Separate the ingestion path from the query path; chunking depends on document structure; enrich chunks with metadata; version the index.
- Evaluate retrieval and generation separately, or you cannot tell which part failed.
- Takeaway: RAG is the default "modern" design question. It is still retrieve → rank → generate, with the same old questions about labels, freshness, ACLs and evaluation.

### Source 14: Behavioral and project deep-dive guidance
**URLs:** https://stackscholar.com/ai-ml-engineer-interview/questions/ml-behavioral-and-project-deep-dive · https://studyeasy.org/blog/post/ml-engineer-interview-loop-five-rounds

- Project deep dive: business context and why it mattered, your specific role and decisions, the two or three hardest technical decisions with rejected alternatives, the measured outcome in business terms, what you would do differently. Two minutes of narrative, then let them steer.
- Failure questions: pick a real failure with real consequences, explain root cause honestly, what you did to detect and fix it, and the systemic change that prevented recurrence. The systemic change is the seniority signal.
- Behavioral rounds: STAR (situation, task, action, result), but the result must be measured and the story must be about your actions.

---

## The loop: what each round is testing

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Five rounds mapped to what they test: coding tests correct clean code under pressure; ML breadth and depth tests whether you understand what you use; ML system design tests framing a vague goal and defending trade-offs; project deep dive tests whether you owned the decisions; behavioral tests how you work with people.">
<defs><marker id="r502a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">The loop: round → what it really tests</text>
<rect class="bx" x="16" y="36" width="130" height="34" rx="5"/><text class="s" x="81" y="58" text-anchor="middle">coding</text>
<path class="ln" d="M146,53 H166" marker-end="url(#r502a)"/>
<rect class="bxa" x="168" y="36" width="296" height="34" rx="5"/><text class="s" x="316" y="58" text-anchor="middle">correct, clean code under pressure</text>
<rect class="bx" x="16" y="86" width="130" height="34" rx="5"/><text class="s" x="81" y="108" text-anchor="middle">ML breadth / depth</text>
<path class="ln" d="M146,103 H166" marker-end="url(#r502a)"/>
<rect class="bxa" x="168" y="86" width="296" height="34" rx="5"/><text class="s" x="316" y="108" text-anchor="middle">do you understand what you use?</text>
<rect class="bx" x="16" y="136" width="130" height="34" rx="5"/><text class="s" x="81" y="158" text-anchor="middle">ML system design</text>
<path class="ln" d="M146,153 H166" marker-end="url(#r502a)"/>
<rect class="bxa" x="168" y="136" width="296" height="34" rx="5"/><text class="s" x="316" y="158" text-anchor="middle">frame a vague goal, defend trade-offs</text>
<rect class="bx" x="16" y="186" width="130" height="34" rx="5"/><text class="s" x="81" y="208" text-anchor="middle">project deep dive</text>
<path class="ln" d="M146,203 H166" marker-end="url(#r502a)"/>
<rect class="bxa" x="168" y="186" width="296" height="34" rx="5"/><text class="s" x="316" y="208" text-anchor="middle">did you own the decisions?</text>
<rect class="bx" x="16" y="236" width="130" height="34" rx="5"/><text class="s" x="81" y="258" text-anchor="middle">behavioral</text>
<path class="ln" d="M146,253 H166" marker-end="url(#r502a)"/>
<rect class="bxa" x="168" y="236" width="296" height="34" rx="5"/><text class="s" x="316" y="258" text-anchor="middle">how you work with people</text>
</svg>
<figcaption>Same candidate, five lenses: each round asks a different question about how you think.</figcaption>
</figure>

Two practical notes about the loop:

- **Each round is a different skill.** Coding is fluency under time pressure. Breadth/depth is recall and explanation. Design is structuring ambiguity. Project dive is ownership. Behavioral is judgement with people. Preparing for one does not prepare you for the others.
- **The design round is where seniority shows most**, because it is the only round where you generate the structure yourself. A junior answer lists components; a senior answer decides between them and says what would change the decision.

---

## The ML system design round: the 45-minute shape

The round is usually 45–60 minutes, one open question ("design a fraud system", "design a RAG assistant", "design the feed"). The interviewer's rubric is largely the six signals above, so the safest strategy is to make each signal visible early and often, and to leave time for one real deep dive.

A workable time budget (synthesis of the frameworks, not from one source):

| Minutes | Phase | What you produce on the board |
|---|---|---|
| 0–2 | Restate and plan | one-sentence restatement, the agenda, "tell me if you want a different order" |
| 2–7 | Clarify | users, decision, scale, latency, cost of errors, data available, constraints |
| 7–11 | Metrics | offline gate, online north star, 2–3 guardrails |
| 11–20 | Data and features | sources, label definition, splits, freshness, leakage audit |
| 20–29 | Model and baseline | baseline first, then the model; training and iteration loop |
| 29–37 | Serving and evaluation | batch/online, latency budget, offline→shadow→A/B, monitoring, fallback |
| 37–43 | Deep dive | whatever the interviewer picks, three levels down |
| 43–45 | Wrap | design in one sentence, risks, next steps |

The budget is not sacred; the point is that **you** hold it. If the interviewer wants to spend 20 minutes on data, follow them and say what you are dropping.

---

## Phase 1: Clarification

The goal is not to gather every fact. It is to convert an open prompt into a bounded problem, and to show that you know which facts would change the design.

The questions that usually pay for themselves:

1. **Who is the user, and what decision does the prediction change?** A model that nobody acts on is not a system. For fraud: block a transaction. For feed: order items. For RAG: answer or escalate.
2. **What is the product surface?** Request-time (chat, feed, fraud) or batch (nightly email, monthly scores)? This decides the serving architecture before any model is chosen.
3. **What scale?** DAU, requests per user, items in the corpus, events per day. Enough to do one estimate.
4. **What are the latency and availability constraints?** A p95 target and a fallback expectation.
5. **What does each kind of error cost?** False positive vs false negative. This is the question that sets thresholds and metrics.
6. **What data and labels exist today?** Especially: how quickly do labels arrive?
7. **Any hard constraints?** Privacy, regulation, on-device, a cloud you must use, an existing feature store.

Separate requirements into two lists, since interviewers expect the words:

- **Functional requirements:** what the system must do (rank unseen items, explain a flag, return k results, support a filter).
- **Non-functional requirements:** how well (p95 latency, availability, freshness, cost per request, fairness, privacy, explainability).

Then say the magic sentence: **"I'll assume X, Y and Z for the rest; tell me if any of those is wrong."** It shows you can bound a problem without spending the hour on it. The opposite failure is real too: 20 minutes of questions with no design is a fail.

---

## Phase 2: Requirements and contracts

This is the part that separates an ML engineer from a model person. A contract is what the ML component promises the rest of the product, and what it needs in return. In a real system it is where silent failures live; in an interview it is a cheap way to show production instincts.

Four contracts worth naming:

**1. The prediction API contract**

```
POST /rank
in : {"user_id": "...", "context": {"device": "ios", "hour": 21}, "k": 20}
out: {"items": [{"id": "v17", "score": 0.83}], "model": "rank-42", "fallback": false}
p95 < 120 ms · timeout 200 ms → popular-items fallback
```

- Input schema: fields, types, units, required vs optional, null semantics.
- Output schema: is `score` a probability or a logit? Is the list ordered? What does a missing item mean?
- Metadata: model version on every response, so a bad list can be traced to a model.
- Failure behavior: fail-open with a fallback, or fail-closed? Fraud blocks; a feed serves something.

**2. The performance envelope.** p50/p95/p99 latency, QPS, timeout, retry policy, and what degrades first when you are over capacity.

**3. The data contract.** What an event means, what a label means ("fraud" = chargeback confirmed, not "suspicious"), when it is known, and how it is joined point-in-time. Label semantics are the most common silent bug in the whole system: two teams can disagree about what a "positive" is for a year.

**4. The ownership contract.** Who is on call, what the SLA is, who approves a model rollout. In an interview: "the model owner is on call for quality; the platform owns latency". It signals you have seen a pager.

Why interviewers like this: it proves you know a model is a component inside a product, and it gives you natural places to name failure modes later (schema drift, skew, timeout, fallback).

---

## Phase 3: Metrics definition

Never pick one metric. Pick a stack, and say how each layer relates to the next.

- **Offline metric (the gate):** cheap, on held-out data. AUC, PR-AUC, log loss, NDCG@k, recall@k, MAE, calibration error. It must match the decision: if you show top 20, measure NDCG@20 or recall@50, not accuracy.
- **Online metric (the north star):** measured in an A/B test on real users. CTR, watch time, task success, fraud loss per dollar, deflection, conversion. It must be the thing the product actually wants.
- **Business metric (the reason):** revenue, retention, churn, loss, cost per case. It moves slowly and often lags the launch.
- **Guardrails (the veto):** latency p95, error rate, complaint rate, unsubscribe rate, false-decline rate, review load, cost per request, harm to a specific segment.

The chain is a set of hypotheses: offline → online → business. Each arrow needs evidence. A model with perfect NDCG can still lower retention (the same-section read's StreamFlix example). Say explicitly which link you would test first and how.

Example stacks:

| Problem | Offline gate | Online north star | Guardrails |
|---|---|---|---|
| Feed recommendation | recall@50 retrieval, NDCG@20 ranking | CTR, watch time | p95 latency, unsubscribe, diversity |
| Fraud detection | PR-AUC, recall at fixed FPR | fraud loss per $ processed | false-decline rate, review load, p99 |
| RAG assistant | retrieval recall@k, groundedness | task success / deflection | hallucination rate, TTFT, cost per query |
| Churn outreach | AUC, calibration | saved subscribers | wasted-offer cost, contact fatigue |

Three metric traps to name out loud:

- **Accuracy on imbalanced data.** At 1% positives, always saying "legit" is 99% accurate. Use precision/recall at the operating threshold, or PR-AUC.
- **A proxy that drifts.** Offline metrics are proxies for online, which are proxies for business. When the proxy stops predicting the target, the metric is lying, not the model.
- **An invalid experiment.** Sample ratio mismatch, novelty effects, interference between users, peeking, multiple comparisons, the wrong randomization unit. "We'd A/B test it" is only half a sentence; finish it.

---

## Phase 4: Data and features (the part most candidates skip)

The questions to answer, in order:

- **Where does data come from?** Event logs, transactions, documents, third-party feeds. What is the source of truth?
- **What is the label, exactly?** Who produced it, how noisy is it, how long does it take to arrive? Fraud labels take days to weeks; churn takes months; clicks are instant but biased. Label delay changes the whole training design (staggered labels, holdout windows, correction when truth arrives).
- **Is the sample biased?** You only see outcomes for what you showed. Position bias in ranking, "shown" bias in moderation, survivorship in churn. Positional features are the classic feedback-loop trap (Rules of ML #36).
- **How do you split?** By time for anything temporal (Rules of ML #33), by user or group when rows from one entity leak between splits. Random splits on time-series data are a silent 10-point offline gain that evaporates in production.
- **Is there leakage?** The classic: features computed with data from after the prediction moment. Point-in-time joins in training fix it, and logging the serving feature vector lets you reconcile.
- **Which features exist at serving time?** A feature that is only available in the warehouse is not a feature (Rules of ML: features must be available at serving). Batch-computed vs request-time is a latency/staleness trade.
- **How fresh do features need to be?** A user's last action may matter in seconds (fraud) or not at all (churn).
- **Is the feature logic computed once?** Training-serving skew comes from writing it twice. A feature store is the standard answer; the interview version is "one definition, two access patterns, and I log both to compare".

Data quality deserves a sentence of its own: data cascades (Sambasivan et al., CHI 2021; 53 practitioners, 92% had seen cascades) are compounding data errors that pass every schema check because the values are technically valid. In a design answer: "I'd add data invariants and distribution monitors, not just schema checks" (ML Test Score data tests).

---

## Phase 5: Model and baseline

The order is fixed: **baseline → simple model → complex model only when the simple one plateaus.**

- **Baseline:** rules or the most popular item. It is the fallback in production and the floor for the model. "Most popular this week" is a real system.
- **Simple learned model:** logistic regression / GBDT on tabular features; two-tower retrieval for large catalogs; a small transformer for text; a frozen embedding + kNN for cold-start.
- **Then** the bigger model, and only with a reason tied to a metric: "collaborative filtering has a cold-start hole, so I add a content tower".

Match model complexity to data and serving constraints: a 500M-parameter ranker for 10k users is absurd; logistic regression for 200M users is too weak. The right model is the one where extra complexity stops moving the *online* metric.

Say what you train on and how often: rolling 90-day window, nightly retrain, quality gate against the current production model, register the artifact with its data version. Mention a registry and a rollback path; it is two sentences and it sounds like production.

---

## Phase 6: Serving and evaluation

**Serving.** Decide with one question: if the user's behavior changed five minutes ago, must the prediction change? If yes, real-time; if no, batch.

- **Batch:** precompute and store in a KV store. Sub-millisecond reads, cheap, stale.
- **Online:** compute at request time. Fresh, needs always-on servers and a latency budget.
- **Streaming:** for aggregates that must be fresh (velocity features) but are expensive per request.
- **Hybrid** is what real systems do: batch candidate generation, real-time ranking. Say the split and why ("economics: expensive work doesn't need to run per request").

**The latency budget** is the most useful whiteboard number. Example for 200 ms p95: 20 ms network + 5 ms auth/routing + 10 ms feature lookup + 5 ms ANN retrieval + 50 ms ranker + 10 ms business rules + 20 ms response/overhead = 120 ms, leaving 80 ms of headroom for the tail. Name the tail: a slow feature store call, a cold cache, a model reload.

**Patterns that survive production** (from the same-section read): retrieve → rank → business rules; cascade (cheap sieve first); shadow mode; human-in-the-loop. In an interview, one of these named at the right moment is worth a lot.

**Evaluation path.** Offline eval on a time-based holdout → error analysis by slice → shadow (log, don't serve) → canary 1% → A/B test with OEC and guardrails → full rollout with a rollback plan. Each stage answers a different question: "does it fit?" then "does it work?" then "is it better for users?".

**Monitoring after launch.** Input drift (PSI/KL on features), prediction drift, data invariants, latency/errors, and quality when labels arrive. Without labels you monitor proxies (confidence distribution, human review rate, downstream outcomes). And watch for feedback loops: if the model's own output becomes its next training data, you need exploration traffic and concentration alarms.

---

## Phase 7: Deep dive analysis

The interviewer picks one box on your diagram and asks "tell me more". This is where the level is decided: can you go three levels down on *something*, and are you honest about the rest?

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A deep dive has five moves: restate the problem with numbers, list two or three real options, choose one tied to the constraint, name how it fails, then detect, mitigate and monitor.">
<defs><marker id="r502b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">The shape of a good deep dive</text>
<rect class="bxa" x="70" y="36" width="340" height="40" rx="6"/><text x="240" y="61" text-anchor="middle">1 · restate the problem, with numbers</text>
<path class="la" d="M240,76 V88" marker-end="url(#r502b)"/>
<rect class="bxa" x="70" y="90" width="340" height="40" rx="6"/><text x="240" y="115" text-anchor="middle">2 · list 2–3 real options</text>
<path class="la" d="M240,130 V142" marker-end="url(#r502b)"/>
<rect class="bxa" x="70" y="144" width="340" height="40" rx="6"/><text x="240" y="169" text-anchor="middle">3 · choose one, tied to the constraint</text>
<path class="la" d="M240,184 V196" marker-end="url(#r502b)"/>
<rect class="bxw" x="70" y="198" width="340" height="40" rx="6"/><text x="240" y="223" text-anchor="middle">4 · name how it fails</text>
<path class="la" d="M240,238 V250" marker-end="url(#r502b)"/>
<rect class="bxo" x="70" y="252" width="340" height="40" rx="6"/><text x="240" y="277" text-anchor="middle">5 · detect, mitigate, monitor</text>
</svg>
<figcaption>Depth somewhere beats shallow everywhere: five moves take a deep dive from a slogan to a decision.</figcaption>
</figure>

Worked example: **"How do you get features to the model in 10 ms?"**

1. Restate: 200 features per user-item pair, p95 budget for features is 10 ms, 174 QPS peak.
2. Options: (a) batch precompute into Redis → 1–5 ms lookup, staleness bounded by the batch interval; (b) compute on request from the event store → fresh, 50–200 ms; (c) hybrid: heavy aggregates precomputed, light request-time features computed inline.
3. Choose (c), because 10 ms rules out (b) and the product needs the last action (rules out (a)).
4. Failure modes: online store down; stale features; training/serving skew; hot keys.
5. Mitigate: batch snapshot fallback, feature freshness metric, log serving vectors and reconcile with training, key sharding. Monitor: p99 lookup, staleness, skew.

Worked example: **"How do you evaluate a RAG assistant?"**

- Retrieval: recall@k on a labelled question→docs set, plus MRR.
- Generation: groundedness (every claim supported by context), answer correctness against a golden set, refusal when the context does not contain the answer.
- Judge: LLM-as-judge calibrated against ~100 human labels; report agreement, not just the score.
- Online: task success, thumbs, escalation rate; A/B with latency and cost guardrails.
- Failure modes: stale index, ACL leak, chunking that splits the answer, prompt injection from documents.

Worked example: **"Fraud labels arrive 14 days late. How do you train?"**

- Mature window with delayed correction; provisional negatives after 7 days; retrain as chargebacks land.
- Evaluate on fully matured cohorts only, so offline metrics are not optimistic.
- Keep a fixed holdout of recent fully-matured transactions to compare models honestly.
- Track label delay as a metric; when it changes, the model's apparent performance changes for free.

The honesty move: if they go somewhere you are thin, say so and reason from first principles. "I have not run a GPU cluster; here's how I'd reason about it" beats bluffing, which is visible.

---

## Scaling calculations

Back-of-envelope is a skill with a method:

1. **Round to powers of 10.** 86,400 s/day → 1e5. 1 GB → 1e9 bytes.
2. **Keep units on every number.** Requests/s, bytes/token, GB.
3. **Write the formula before the numbers**, so the interviewer can correct one term instead of the result.
4. **Sanity-check against an anchor** (one known number: 2 bytes/param, 100 ns memory, 0.5 ms same-DC RTT).
5. **Only compute what changes a decision.** If both options fit, the estimate was not needed.

The core formulas:

**Traffic.** `QPS = DAU × actions per user per day / 86,400 × peak factor (2–3)`.
Example: 1M DAU × 5 actions = 58 QPS average; × 3 peak = ~174 QPS.

**Concurrency (Little's law).** `in flight = QPS × latency`.
At 174 QPS and 200 ms: ~35 requests. At 2 s per LLM call: ~350.

**Storage.** `bytes = events/day × bytes/event × retention × replicas`.
1M × 5 × 1 KB = 5 GB/day → ~1.8 TB/year → ~5.5 TB with 3 replicas.

**Vector index.** `vectors × dims × bytes` + graph overhead. 10M docs × 768 dims × 4 B ≈ 31 GB fp32 (half in fp16).

**Model memory.** `weights = params × bytes/param`: fp16 = 2 B, int8 = 1 B, int4 = 0.5 B. 7B → 14 GB, 70B → 140 GB.

**KV cache.** `2 × kv_bytes × layers × kv_heads × head_dim × tokens × batch`.
For 32 layers, 8 KV heads, head_dim 128, fp16, 1,000 tokens: 131 MB per sequence. 64 concurrent sequences: ~8.4 GB. This is why long context and high concurrency fight over the same memory.

**Decode throughput.** Decode re-reads the weights for every token, so per-sequence speed ≈ `HBM bandwidth / bytes read per step`. An A100 (~2 TB/s) with 14 GB of fp16 weights is ~140 tokens/s for one sequence; batching amortizes the weight read and raises total throughput into the thousands of tokens/s. Prefill (and training) is compute-bound: `FLOPs ≈ 2 × N × tokens` for a forward pass, `≈ 6 × N × tokens` for training (forward + backward).

**Cost.** `$ per 1M tokens = GPU $/h ÷ (tokens/s × 3,600 / 1e6)`.
At 3,000 tokens/s and $3/GPU-hour: ~$0.28 per million tokens.

**Availability.** 99.9% = ~8.8 hours down per year; 99.99% = ~53 minutes.

The latency ladder for sanity checks (from Source 9):

| Operation | Order of magnitude |
|---|---|
| Memory reference | 100 ns |
| SSD random 4K read | 150 µs |
| Round trip, same datacenter | 500 µs |
| Disk seek | 10 ms |
| Round trip California ↔ Netherlands | 150 ms |

Two worked shapes you can reproduce on a whiteboard:

- **Feed ranking, 10M DAU, 20 requests/day:** ~2,300 QPS average, ~7,000 peak. 500 candidates × 0.1 ms = 50 ms ranking; 10 ms retrieval; 10 ms features; ~75 ms compute, fits a 120 ms p95 with room for the tail.
- **LLM assistant, 1M DAU, 5 requests/day, 800 in + 200 out tokens:** 174 QPS peak. If a call takes 2 s, ~350 sequences in flight; at 131 MB of KV per 1,000-token sequence that is ~45 GB of KV, plus 14 GB of weights for a 7B model → at least two 80 GB GPUs for memory. Throughput check: 350 × 200 tokens/2 s ≈ 35k output tokens/s; at ~3k tokens/s per GPU that is ~12 GPUs. Take the max of the two estimates, and say so: memory sets the floor, throughput sets the real bill.

---

## Trade-off analysis

Every design answer is a sequence of choices. The format that scores:

> "Given **constraint**, I choose **X** over **Y**: X buys **benefit**, and I pay **cost**. I would flip to Y if **condition**."

Naming the condition is what separates a memorized answer from a decision. The recurring axes:

| Choice | Buys | Costs | Flip when |
|---|---|---|---|
| Batch precompute | ms latency, low cost | staleness | behavior must be reflected now (fraud, chat) |
| Real-time serving | freshness | cost, complexity, latency | requests are rare or stateful |
| Bigger model | quality | latency, GPU cost | quality saturates or the budget is tight |
| Cascade | cost at fixed quality | complexity, a hard tail | most traffic is easy and the tail is small |
| Cache | latency, cost | staleness, invalidation | queries repeat |
| More features | accuracy | latency, maintenance | feature cost exceeds its gain |
| LLM | flexibility, no labels | cost, latency, non-determinism | the task is narrow and data is plentiful |
| Exploration traffic | long-term metric | short-term metric | you have no feedback loop |
| Human review | safety on the tail | cost, delay | errors are cheap or reversible |

Two habits:

- **Always state the trade in both directions.** "Lower latency but higher cost" is half an answer. "At 50 ms we can afford the small model; at 200 ms the big one; the product needs 80 ms, so small model plus a cascade."
- **Update when the interviewer moves a constraint.** They often do it on purpose ("what if it must run on device?"). Say what changes and what does not. That is the whole test.

---

## Whiteboard communication

The whiteboard is the interface between your reasoning and the interviewer's notes. Everything that is not written down did not happen.

- **Open with the plan.** Write the agenda in a corner and say it: "requirements, metrics, data, model, serving, then I'll go deep wherever you want." It signals structure before you have shown any.
- **Draw the same diagram every time.** Left to right: client → API/gateway → retrieval/feature layer → model → rules → response. Data plane underneath: warehouse, feature store, logs, training pipeline, registry, monitoring. Label arrows with what flows and rough sizes ("~200 features, 5 ms").
- **Write numbers on the board.** QPS, latency budget, storage, KV memory. A number that changes a choice is the strongest evidence there is.
- **Narrate decisions, not mechanics.** "I'm putting retrieval before ranking because scoring all 10M items doesn't fit 100 ms" beats "here I call FAISS".
- **Check in every 5–8 minutes.** "Does this direction work, or do you want me to go deeper on serving?" It is collaborative, and it also resets your time budget.
- **When redirected, drop your plan.** Say "good point", go there, and come back: "can I return to the monitoring piece?". Interviewers test whether you can be steered without ego.
- **Silence is not failure.** The interviewer is often writing. Keep driving; if truly stuck, restate the constraint, list two options, pick one.
- **Close with a summary.** One sentence for the design, two risks, two next steps (A/B test, monitor). It is the last thing they write down, so make it quotable.

What gets recorded in the debrief is not "candidate knows XGBoost". It is: did they frame it, did they decide, did they quantify, did they know where it breaks, could I follow them. Optimize for those five sentences.

---

## One question, end to end

"Design an assistant that answers questions over a company's internal documents." The same 45 minutes, compressed:

- **Clarify (5 min):** who uses it (employees), what success is (answer or escalate), scale (10k employees, 2M docs, ~100k queries/day), latency (first token < 1 s, full answer < 5 s), errors (a wrong answer is worse than "I don't know"), constraints (ACLs, PII, on-prem vs cloud).
- **Metrics (3 min):** offline retrieval recall@5, groundedness, answer correctness on a golden set; online task success and escalation rate; guardrails: hallucination rate, TTFT, cost/query, ACL violations (zero tolerance).
- **Data (8 min):** ingestion from Drive/Confluence, parsing and chunking by structure, metadata and ACLs, embeddings, index versioning; a golden question set built from real tickets; labels for "answerable?" from humans.
- **Model (8 min):** baseline: BM25 + extractive answer or a small model. Then hybrid retrieval (BM25 + dense) → rerank → LLM with citations. Frozen embeddings first; fine-tune only if the retrieval recall is the bottleneck.
- **Serving and evaluation (8 min):** offline eval per stage → shadow over real questions → A/B on task success with latency and cost guardrails. Online: retrieve 20 → rerank 5 → generate with citations → post-check (grounding, PII, ACL) → log everything. Cache frequent queries. Fallback: "I couldn't find it; here are the closest documents; escalate to a human."
- **Deep dive (10 min):** "How do you stop hallucinations?" Grounding check against retrieved context, citation requirement, refusal threshold calibrated on the golden set, and an LLM-judge calibrated to humans; measure the rate, don't just claim it.
- **Wrap (2 min):** "Hybrid retrieval with reranking and grounded generation, measured by task success with hallucination and cost guardrails. Risks: stale index and ACL leaks. Next: golden-set expansion and an A/B."

That is the whole round in one paragraph. The interviewer can stop anywhere; you have a map.

---

## The other rounds, briefly

- **Coding:** clarify input/output, do an example, brute force first, then optimize, then test. ML-flavored versions: implement k-means, softmax with stability, attention, a metric, a data-processing pipeline, a streaming average.
- **ML breadth/depth:** answer in four beats: definition → why it exists → an example → a trade-off. Expect three follow-ups ("what if the distribution shifts?", "why not just..."). Know every claim on your resume cold.
- **Project deep dive:** two-minute narrative: context, your role, the hard decisions and the alternatives you rejected, the measured outcome, what you would do differently. Prepare three projects at increasing depth.
- **Behavioral:** STAR, with a measured result and your actions (not your team's). Have six stories ready: conflict, failure, ambiguity, leadership, deadline, disagreement with a manager. Two minutes each.

A four-to-six week prep plan that fits this part of the curriculum: read this chapter's long reads (ML System Design, Nice to Know), then two designs per week out loud and timed, one mock per week, and one week on projects plus behavioral. Record yourself: the gap between what you thought you said and what you said is usually the whole problem.

---

## Failure modes (the debrief's negative space)

- Jumping to a model in the first two minutes.
- Twenty minutes of questions, no design.
- Metrics as an afterthought; no business metric; no guardrails.
- No baseline; State-of-the-Art as v1.
- Ignoring serving, monitoring, fallback, and cost.
- Hand-waving scale ("it will scale").
- Not stating assumptions, then designing for an unstated scale.
- Monologue; not checking in; not updating when prompted.
- Defending a bad idea instead of correcting it.
- Running out of time before any deep dive.

---

## Recall

1. What are the three metric layers, and what tests each link between them?
2. What is a contract in an ML system, and name two things it pins down?
3. Why split a design into retrieve → rank → rules?
4. Why do you take time-based splits for temporal data?
5. What is the KV cache formula, and why does it matter for concurrency?

<details><summary>Answers</summary>

1. Offline model metric, online product metric, business metric. Each link is validated with an A/B test: offline improvement must move online, and online must move business.
2. The promise between the ML component and the product: prediction API schema (in/out, score semantics), latency/throughput envelope and failure behavior, versioning, data/label definitions, and ownership.
3. Scoring the whole catalog with the expensive ranker does not fit the latency budget. Cheap retrieval narrows the catalog with high recall, the ranker scores only the shortlist, and business rules fix diversity and policy.
4. A random split lets future data leak into training and inflates offline scores. Train on the past, test on the future, like production does.
5. KV = 2 × kv_bytes × layers × kv_heads × head_dim × context × batch. It grows with both context and concurrency, so it often sets the GPU memory limit before the weights do.

</details>

---

## What is still missing

- Company-specific rubrics and level expectations. Public guides describe the shape; the bar for senior vs staff is not written down anywhere I can read.
- Pass rates and hiring bars are not public, so "good enough" is calibrated by mocks, not numbers.
- I have not run recorded mock interviews yet; that is the next practice step.
- The general system design round (topic 501) and the ML system design path (topic 500) overlap with this note; the deep mechanics of distributed systems belong there.

## Next targets

- 500: ML system design path
- 501: General system design
- Back to the long reads: `content/book/ch15/01-ml-system-design.md`, `content/book/ch15/09-nice-to-know.md`
