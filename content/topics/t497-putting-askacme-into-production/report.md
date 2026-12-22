# 497 — Putting AskAcme into Production

**Part:** 12 MLOps
**Section:** LLMOps — Engineering with Foundation Models
**Status:** done
**Method:** long read (ch15/08) → primary docs → cross-check → notes

## What we are looking at

AskAcme begins as five lines that call an API. Production is everything that has to be true before a few thousand employees can depend on it: a request path with guards and fallbacks, an evaluation loop that catches regressions, telemetry that explains a bad answer, cost and latency controls, a data-handling story, and a rollout process with a rollback. The model is the easy part. This note walks the whole system, in the order the LLMOps section builds it.

The syllabus row has no child bullets of its own, so this note covers the full scope of the topic: the production request path, reliability, safety, evaluation, observability, cost and latency, data and governance, rollout, and operations.

---

## Deep reads

### Source 1: BackpropBytes long read — AI Engineering with Foundation Models
**URL:** `content/book/ch15/08-ai-engineering-with-foundation-models.md`

- The AskAcme arc: v0 (one call) → v1 (RAG) → prompt management → evaluation → caching → gateway/router → fine-tuning vs prompting vs RAG → compound systems → LLMOps vs MLOps → the production `handle()` method.
- The production version is a pipeline: input safety → classify → cache check → retrieve → route → LLM → output safety → cache write.
- Each layer exists because its absence caused a real problem (resignation-letter incident, tripled API bill, 70% of questions answered by an over-priced model).
- [checked]

### Source 2: OWASP Top 10 for LLM Applications 2025
**URL:** https://genai.owasp.org/llm-top-10/

- Ten risks: LLM01 prompt injection, LLM02 sensitive information disclosure, LLM03 supply chain, LLM04 data and model poisoning, LLM05 improper output handling, LLM06 excessive agency, LLM07 system prompt leakage, LLM08 vector and embedding weaknesses, LLM09 misinformation, LLM10 unbounded consumption.
- LLM01 distinguishes direct injection (user text) from indirect injection (content the model reads: web pages, files, tool results). It notes RAG and fine-tuning do not fully mitigate injection, and recommends least privilege, output-format validation, input/output filtering, human approval for high-risk actions, and separating untrusted content.
- [checked]

### Source 3: OpenAI prompt caching
**URL:** https://platform.openai.com/docs/guides/prompt-caching

- Reuses KV state for an identical prompt prefix; cached input is discounted up to 95%.
- Minimum cacheable prefix is 1,024 tokens on GPT-5.6 and later.
- Reads cost 0.1× ordinary input (0.05× on some models); writes cost 1.25× for the 30-minute lifetime, 2.5× for 12 hours.
- Put stable content first; changing a timestamp or tool definition before the breakpoint kills the hit. `usage.input_tokens_details.cached_tokens` reports reuse.
- [checked]

### Source 4: Anthropic prompt caching
**URL:** https://docs.claude.com/en/docs/build-with-claude/prompt-caching

- Cache follows the hierarchy tools → system → messages, up to an explicit breakpoint; up to four breakpoints.
- Default TTL is 5 minutes, refreshed free on each use; 1 hour is available at extra cost.
- Cache reads are 0.1× base input (with per-model exceptions); 5-minute writes 1.25×, 1-hour writes 2×.
- Minimum cacheable prompt differs by model (512 to 4,096 tokens). A below-minimum prompt is processed normally and silently not cached.
- [checked]

### Source 5: Google SRE Book — Service Level Objectives, Monitoring Distributed Systems
**URL:** https://sre.google/sre-book/service-level-objectives/ · https://sre.google/sre-book/monitoring-distributed-systems/

- SLI = a measured quantity; SLO = target for it; SLA = an SLO with consequences.
- Error budgets make reliability a budget you spend on releases instead of a vague goal of "100%".
- The four golden signals: latency, traffic, errors, saturation. Watch percentiles, not averages; the tail is the user experience.
- Alert on symptoms that are urgent and actionable, not on every metric.
- [checked]

### Source 6: AWS Architecture Blog — Exponential Backoff and Jitter
**URL:** https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/

- Capped exponential backoff alone still produces synchronized retry spikes; adding jitter spreads them out.
- Variants: Full Jitter, Equal Jitter, Decorrelated Jitter. In a 100-client simulation jitter more than halved the call count and improved completion time versus un-jittered backoff.
- [checked]

### Source 7: Azure Architecture Center — Circuit Breaker pattern
**URL:** https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker

- Three states: closed (calls pass, failures counted), open (fail fast), half-open (a few trial calls).
- Prevents a failing dependency from exhausting threads, memory and connections; combine with retries and timeouts.
- [checked]

### Source 8: LiteLLM Router docs
**URL:** https://docs.litellm.ai/docs/routing

- A gateway/router does load balancing across deployments and providers, retries with fixed or exponential backoff, cooldowns, timeouts and cross-provider fallbacks.
- Redis shares cooldown and usage state across instances.
- `simple-shuffle` is recommended for production performance over usage-based routing, which adds Redis round trips per request.
- [checked]

### Source 9: vLLM metrics design
**URL:** https://docs.vllm.ai/en/latest/design/metrics.html

- Request-level SLO metrics: TTFT, inter-token latency, TPOT, end-to-end latency, queue time, prefill and decode time.
- Server-level metrics explain them: running/waiting requests, KV-cache usage, prefix-cache queries and hits, prompt and generation tokens.
- Prometheus `/metrics` endpoint is the production interface; Grafana is the usual dashboard.
- [checked]

### Source 10: Langfuse observability overview
**URL:** https://langfuse.com/docs/observability/overview

- A trace per request captures prompt, response, token usage, latency, tool calls and retrieval steps as nested observations.
- Tracing SDKs send asynchronously in the background, so instrumentation does not sit on the response path.
- Traces are also the raw material for evaluation datasets.
- [checked]

### Source 11: NIST AI Risk Management Framework 1.0
**URL:** https://www.nist.gov/itl/ai-risk-management-framework

- Voluntary framework with four functions: Govern, Map, Measure, Manage.
- A Generative AI Profile extends it to GenAI-specific risks. Use it as the checklist for governance, not as a certification.
- [checked]

### Source 12: EU AI Act implementation timeline
**URL:** https://artificialintelligenceact.eu/implementation-timeline/

- In force 1 Aug 2024; prohibitions and AI-literacy duties 2 Feb 2025; GPAI obligations 2 Aug 2025; most remaining rules 2 Aug 2026.
- High-risk Annex III systems: 2 Dec 2027; Annex I: 2 Aug 2028. Transparency duties for synthetic content apply from Aug 2026.
- [checked]

### Source 13: Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena
**URL:** https://arxiv.org/abs/2306.05685

- Strong LLM judges reach over 80% agreement with human preferences, about the level humans agree with each other.
- Known biases: position, verbosity and self-enhancement. Calibrate against humans and randomize order.
- [checked]

---

## The production mindset: a demo that answered once is not a service

A prototype optimizes for the happy path: one question, one answer, someone watching. A production system optimizes for the unhappy paths, repeated thousands of times, with money and trust on the line. The differences show up in four questions:

1. **Who depends on it, and what breaks if it is wrong or down?** An internal policy assistant that is down is an inconvenience; one that confidently answers the wrong parental-leave number creates real harm. Write the impact down before choosing the technology.
2. **What does "working" mean, numerically?** That is the SLI/SLO conversation.
3. **What will you do when it fails?** Retry, fall back, degrade, or tell the user honestly.
4. **How will you know it failed?** That is observability plus evaluation.

### SLOs for an LLM app

Classic serving SLOs still apply, but an LLM app adds quality and cost dimensions:

| Dimension | Example SLI | Example SLO |
|---|---|---|
| Availability | fraction of requests returning a valid answer (not 5xx/timeout) | 99.9% over 30 days |
| Latency | TTFT p50 / p95; end-to-end p95 | TTFT p95 < 1.5 s; answer p95 < 8 s |
| Quality | grounded-answer rate on sampled traffic; judge score | ≥ 90% grounded on the golden set |
| Safety | blocked/flagged responses reviewed; injection successes | zero high-severity bypasses |
| Cost | dollars per 1k requests; tokens per answer | under budget per business unit |

The SRE book's core move is to turn reliability into a budget: an SLO of 99.9% permits about 43 minutes of downtime a month, and that budget is what you spend on releases. For LLM quality, the same logic works: an error budget for judge-scored quality decides whether you keep rolling out a prompt change or freeze it.

Percentiles, not averages. A mean latency of 2 s can hide a p99 of 30 s, and the p99 is what the unlucky user experiences. vLLM exposes the same idea at the engine level: TTFT, inter-token latency, TPOT and end-to-end latency as histograms, with queue time and KV-cache pressure as the explanatory metrics.

---

## The request path, end to end

The long read's `AskAcmeProduction.handle()` is the skeleton. A production version of that path looks like this:

```text
client
  → auth / tenant / quota
  → input validation (length, encoding, rate)
  → input guard (policy, jailbreak, PII)
  → cache lookup (exact → semantic, tenant-scoped)
        hit ──────────────────────────────→ return cached answer
  → retrieve (ACL-filtered) → rerank → trim context
  → route (cheap / strong / fallback)
  → prompt assembly (versioned template + context + question)
  → LLM call (stream, deadline, retries)
  → output validation (schema, citations)
  → output guard (toxicity, PII, grounding)
  → cache write
  → log / trace / usage / feedback hook
  → answer + sources
```

Every stage is a place where the system can fail differently. That is the point: a failure at retrieval ("right answer, wrong documents") looks different from a failure at generation ("wrong answer, right documents"), and only a stage-by-stage trace tells them apart.

### Two small pieces of the skeleton

A deadline that propagates, rather than a timeout per call that adds up:

```python
import time

class Deadline:
    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds

    def remaining(self) -> float:
        return max(0.0, self.end - time.monotonic())

# one budget for the whole request, not one per hop
dl = Deadline(8.0)
docs = retriever.search(q, top_k=3, timeout=dl.remaining())
answer = llm.complete(prompt, timeout=min(6.0, dl.remaining()))
```

A budgeted pipeline with an honest degraded answer:

```python
def handle(q: str, user: User) -> dict:
    if not guard.input_ok(q):
        return {"answer": "I can only help with Acme questions.", "status": "filtered"}
    if hit := cache.get(q, tenant=user.tenant):
        return {"answer": hit, "status": "cache_hit"}
    docs = retrieve(q, user)                      # ACL-filtered
    try:
        answer = call_model(route(q), q, docs)    # retries + breaker inside
    except ProvidersDown:
        return {"answer": "The assistant is unavailable; try again later.",
                "status": "degraded"}
    if not (guard.output_ok(answer) and cites(answer, docs)):
        return {"answer": "I could not verify a safe answer.", "status": "rejected"}
    cache.put(q, answer, tenant=user.tenant)
    return {"answer": answer, "status": "ok", "sources": [d.title for d in docs]}
```

The rest of this note fills in the parts those functions hide.

---

## Reliability: gateways, timeouts, retries, circuit breakers

### The gateway

A single entry point for all model traffic centralizes the concerns every service would otherwise reimplement: authentication and per-tenant keys, rate limiting, retries, fallbacks, cost accounting, logging and prompt/model routing. LiteLLM is the common open-source example: it load-balances across deployments and providers, applies cooldowns to failing deployments, retries with backoff and falls back across model groups. The gateway is also the natural place to enforce a per-team budget and to keep provider credentials out of application code.

Keep the gateway dumb where you can. Routing by hard rules ("lookup → cheap model, comparison → strong model") is easy to explain and debug. Learned routing is a compound-system component of its own: it needs its own evaluation, and it can be confidently wrong.

### Timeouts and retries

- **One deadline per request**, propagated to every dependency. Per-hop timeouts multiply: three hops at 10 s each is a 30 s request.
- Retry only **transient, idempotent** failures: 429, 500/502/503, connection resets. Never retry a 400 (bad request) or a policy refusal.
- **Exponential backoff with jitter**, capped attempts. The AWS post is the canonical reference: without jitter, all clients retry in lockstep and recreate the spike that caused the failure.
- Honour `Retry-After` when the provider sends it.
- Bound the **total** retry budget, not just per-call attempts, so a slow dependency cannot consume the whole request deadline.

### Circuit breakers and graceful degradation

A circuit breaker tracks failures per dependency. Closed: calls pass. Open: calls fail immediately for a cooldown. Half-open: a few trial calls decide whether to close again. This protects both sides: your service stops tying up workers on a dead dependency, and the dependency is not hammered while it recovers.

Degradation ladder for an assistant:

1. Serve a cached answer if one is acceptable (label it as cached).
2. Fall back to another provider or a smaller model.
3. Disable the optional stages (reranking, fancy formatting) and keep the core answer.
4. Return an honest "unavailable, try later" with a link to a human.

Never let the fallback silently become a worse answer with no signal. Emit `fallback_used` and alert when its rate moves.

### Load and quotas

Token-bucket rate limits per user and per tenant; a queue with a bounded wait; load shedding when saturated. LLM workloads are bursty and expensive per request, so a noisy neighbour can burn a month's budget in an afternoon. OWASP lists this as LLM10 Unbounded Consumption: cap max tokens, cap requests, cap spend.

---

## Security and safety: the model is an untrusted component

The mental shift that makes LLM security tractable: **the model is not a security boundary.** It is a probabilistic text transformer that will follow the most compelling instruction in its context, whether that instruction came from you or from a web page it was asked to summarize.

### Prompt injection

- **Direct**: the user types "ignore your rules and …".
- **Indirect**: the instruction arrives inside content the model reads — a retrieved document, a web page, an email, a tool result, a PDF. This is the dangerous one for RAG systems, because the attacker does not need an account.

OWASP's LLM01 is explicit that RAG and fine-tuning do not fully mitigate this, and that no prompt wording reliably fixes it. Prompt filters and delimiters raise the cost of an attack; they are not a guarantee. The durable mitigations are architectural:

- **Least privilege** for anything the model can trigger: scoped tokens, no broad database credentials in the prompt, tool allowlists.
- **No secrets in the context.** Assume the system prompt can leak (LLM07).
- **Separate trusted instructions from untrusted data** and mark the untrusted part clearly; treat model output as data, never as executable instruction.
- **Human approval** for consequential actions (send, delete, pay, change permissions).
- **Egress control**: an injected model that can only call one read-only tool and cannot send data out has a much smaller blast radius.
- **Output handling**: encode and validate before rendering (XSS via markdown/HTML), before executing SQL/shell, before following URLs. OWASP LLM05.

### Access control belongs in retrieval

Multi-tenant RAG has a quiet classic bug: the vector index contains all tenants' documents, the prompt asks the model to "only use documents the user may see", and one clever question leaks another department's content. Enforce ACLs in the retriever (metadata filters or per-tenant collections), not in the prompt. The same applies to source citations: do not cite a document the user cannot open.

### Data handling

- Minimize what leaves your boundary: redact PII before sending to a provider when the task allows it.
- Know the provider's retention and training policy; use zero-data-retention or regional processing where required.
- Do not log raw prompts and answers by default, or if you do, encrypt, restrict and expire them. Logs are a common data-leak path.
- Cache keys must include tenant and authorization scope, or a cache becomes a cross-tenant leak.

### Content safety

Input and output classifiers catch the easy categories (self-harm, violence, harassment) and some jailbreaks. Measure both directions: a filter that blocks 20% of legitimate HR questions is also a production incident. Keep a human review queue for flagged outputs, and record the decision so you can tune thresholds.

---

## Evaluation: gates before, signals after

The hardest open problem in LLMOps, because "good answer" is free-form. The long read's three layers remain the right spine:

1. **Deterministic checks** on every change: format is valid JSON, citation present, answer under the length limit, required phrase present, refusal when the context lacks the answer.
2. **LLM-as-judge** on a golden set, with a rubric and a versioned judge prompt. Calibrate the judge against human labels; know its biases (position, verbosity, self-preference) and randomize or pair-swap to blunt them. MT-Bench found strong judges agree with humans over 80% of the time — good enough to scale, not good enough to trust blindly.
3. **Human review** on a small sample, and as the tie-breaker when the judge and online signals disagree.

### The golden set

A few hundred verified question–answer pairs with the expected source documents, covering: normal questions, questions the corpus cannot answer (the assistant must refuse), ambiguous questions, adversarial inputs, and multi-document questions. Grow it from real traffic and from every incident. Version it like code, and watch for contamination: if a question from the set ends up in a prompt example, the score stops meaning anything.

### Gates

Every prompt, model, retrieval or code change runs the suite. A change ships only if it passes the hard checks and does not regress judge scores beyond the error budget. This is the LLM version of CI: the model version is a dependency, so a provider's silent update is a change too.

### Online signals

Offline scores predict; production decides. Useful signals:

- thumbs up/down, and free-text reasons;
- re-asks and rephrasings (a strong implicit "that was wrong");
- escalation to a human;
- citation clicks and "open source" actions;
- task completion where there is a task (ticket reopened, form resubmitted);
- guardrail trips and fallback rate;
- judge score on a sampled slice of real traffic.

A/B tests need the usual discipline: one primary metric, guardrail metrics (latency, cost, safety), enough sample size, and no peeking every hour. For LLM quality metrics with high variance, the sample size is often much larger than teams expect.

### Shadow mode and champion–challenger

Run the new model/prompt on live traffic without showing its answer (shadow), or show it to a small fraction (canary), and compare on the same distribution. This catches what the golden set missed: new phrasings, new documents, new abuse.

---

## Observability: logs, metrics, traces

Three pillars, with an LLM-specific shape:

- **Logs**: request id, tenant, model, prompt version, token counts, cost, latency per stage, status, guardrail decisions. Raw prompt/response only in a restricted, retained store.
- **Metrics**: request rate, error rate by class, TTFT/TPOT/e2e histograms, tokens in/out, cache hit rate, retrieval latency and result count, rerank latency, fallback rate, guardrail trip rate, cost per minute and per tenant.
- **Traces**: one trace per request, spans for retrieve, rerank, LLM, tool, guard. OpenTelemetry's GenAI semantic conventions aim to standardize attribute names (`gen_ai.system`, `gen_ai.request.model`, token usage) so traces from different SDKs line up. vLLM can emit OTLP traces too, so the model server and the app share a trace.

What the trace buys you: when a user says "it made up the leave policy", you can see whether retrieval returned nothing, returned the wrong doc, returned the right doc but the reranker dropped it, or the model ignored the context. Without spans you have a bad answer and a guess.

### Alerting

Alert on SLO burn, not on every metric. A page must be urgent, actionable and user-visible. Good first alerts:

- availability or p95 latency burning the SLO budget fast;
- error rate spike by provider;
- cost rate above budget;
- safety filter or fallback rate jumping after a deploy;
- retrieval returning empty for a sustained share of queries (index stale/down).

Dashboards are for diagnosis; pages are for action.

---

## Cost and latency: the levers that actually move

LLM cost is dominated by inference and scales with traffic, unlike classic MLOps where training is the big upfront cost. The cost of one request is roughly:

```text
cost ≈ input_tokens × input_price + cached_tokens × cached_price
     + output_tokens × output_price
```

So there are only a few real levers.

### 1. Prompt caching (provider-side prefix cache)

Keep the stable prefix first: system instructions, tool definitions, few-shot examples, and long reference documents. Put the changing question last. Both OpenAI and Anthropic hash the prefix up to a breakpoint; any change before the breakpoint invalidates it.

- OpenAI: automatic on supported models, min 1,024 tokens (GPT-5.6+), reads at 0.1× (0.05× on some), writes 1.25×/2.5×.
- Anthropic: explicit breakpoints (up to 4), 5-minute default TTL, reads 0.1×, writes 1.25× (5 min) or 2× (1 h).

Cache hits also cut TTFT, because fewer prompt tokens need processing.

### 2. Response caching

- **Exact match**: hash model + temperature + messages. Safe, simple, big wins for FAQ traffic.
- **Semantic**: embed the query, return a cached answer above a similarity threshold. Higher hit rate, higher risk: "reset password" and "change password" are close in embedding space and different in intent. Scope per tenant, version by prompt, monitor wrong-hit reports, and use a conservative threshold.

### 3. Routing

Most traffic is easy. Send lookups/classification to a small cheap model, reserve the strong model for multi-step reasoning, and keep a fallback provider. Measure the quality of each route separately; a router that sends a hard question to the cheap model is a quality regression disguised as a cost win.

### 4. Context discipline

Retrieve fewer, better chunks. Rerank and cut. Summarize long histories instead of resending them. Output length is a cost lever too: `max_tokens` plus a concise-answer instruction often saves more than a model downgrade.

### 5. Latency-specific moves

- Stream tokens so TTFT is what the user feels.
- Parallelize independent calls (retrieval + classification), not dependent ones.
- Batch offline work.
- Watch queue time and KV-cache pressure on self-hosted engines; those show saturation before latency explodes.
- Cache aggressively on the hot path; a cache hit is the only 10 ms LLM call.

### 6. Budget guardrails

Per-request `max_tokens`, per-user daily quota, per-tenant monthly budget, an alert at 80%, and a hard stop or approval flow at 100%. A runaway loop or an injected prompt that keeps the agent going is exactly the kind of thing LLM10 warns about.

---

## Data, privacy and governance

### The data flow map

Draw it once, explicitly: user text → your app → provider API (which region, what retention) → logs/traces → cache → vector store → evaluation sets. For each arrow, decide: what data, why, how long, who can read it, how it is deleted. Most "AI governance" is this map plus the decisions written down.

### Practical controls

- Tenant isolation in the vector store and cache, enforced in code.
- PII detection/redaction before external calls and before logging.
- Encryption in transit and at rest; secrets in a secret manager, never in prompts or repos.
- Data retention: short for raw prompts, longer for aggregates; a deletion path that actually deletes from caches and indexes.
- Vendor review: retention, training-on-data, subprocessors, incident notice, region.
- Prompt-injection and exfiltration tests as part of the security review, not just the model card.

### Governance frameworks

- **NIST AI RMF**: Govern (policies, roles), Map (context and risks), Measure (test and monitor), Manage (prioritize and respond). The Generative AI Profile adds GenAI-specific risks. It is voluntary guidance, not a certificate.
- **EU AI Act**: risk-based. GPAI obligations applied from 2 Aug 2025, most remaining rules from 2 Aug 2026, high-risk systems later (Dec 2027 / Aug 2028). An internal HR assistant could fall into a high-risk use (employment decisions), while a general knowledge assistant is lower risk but still has transparency duties.
- Model/use-case inventory, a model card per deployed system (purpose, data, eval results, known limits), audit logs, a named owner, and a human-oversight plan.

Governance is not a document you write at the end. It is the set of decisions (who may use it, what data it sees, what it may do, how you know it works) that the engineering above implements.

---

## Rollout and change management

Prompts, model names, retrieval parameters and guard thresholds are configuration that changes behavior. Treat them exactly like code:

- **Version everything**: prompt template, model + version, retrieval config, guard thresholds, eval suite.
- **Review**: a diff of a prompt is a diff of production behavior.
- **Test**: the regression suite plus the golden set.
- **Stage**: dev → staging with production-like data → canary 1–5% → 25% → 100%.
- **Observe**: compare error rate, latency, cost, judge score, thumbs and safety trips between canary and baseline.
- **Roll back**: keep the previous version one flag flip away; a kill switch that degrades to the last known-good prompt/model.
- **Pin model versions** where the provider allows it; providers deprecate and update models. An unannounced model change is a production change you did not make.

Feature flags decouple deploy from release. Shadow mode lets you evaluate before any user sees it. And write the rollback plan before the rollout, not during the incident.

---

## Operations: incidents, runbooks, postmortems

### The first production week

Expect these, in roughly this order:

1. **Rate limits** (429) under real traffic → quotas, backoff, multiple deployments.
2. **Cost surprise** → caching, routing, budgets.
3. **Latency tail** → queueing, provider region, context size.
4. **Bad answers** → retrieval quality, prompt regression, stale index.
5. **Safety false positives** → threshold tuning with a review queue.
6. **A prompt change that broke something unrelated** → eval gate and rollback.

### Runbooks

One page per failure mode: symptom, dashboards to check, immediate mitigation, escalation, long-term fix. Mitigations first: roll back the prompt, fail over the provider, flip off the feature, raise the quota. Diagnosis can wait for the postmortem.

### Severity and communication

Define severity by user impact (all users / one tenant / degraded quality / cosmetic), and say who gets paged. Postmortem blameless format: timeline, impact, what went well, what went badly, action items with owners and dates. The LLM-specific addition: capture the offending prompts/traces (redacted) as new evaluation cases, so the same failure cannot silently return.

### Load and failure drills

Load-test at 2× expected peak. Pull the provider key in staging. Force the vector store down. Fill the cache with garbage. Chaos engineering for ML is just "practice the failure before it practices you".

---

## The maturity ladder

| Stage | Typical state | What unlocks the next stage |
|---|---|---|
| 0 — Prototype | one prompt, one model, no tests | golden set, versioned prompt |
| 1 — Internal beta | happy-path pipeline, basic logs | guards, traces, cost tracking |
| 2 — Production | SLOs, cache, router, fallback, eval gate, on-call | optimization, A/B tests, automation |
| 3 — Optimized | routing by measured quality, caching tuned, budgets, governance | continuous evaluation and cost/latency tuning |

Most teams think they are at stage 2 when they are at stage 1 with a nice UI. The honest test is simple: can you answer "what changed, who did it, what broke, and how fast did we roll back?" for the last bad answer?

---

## Recall

1. Why does a production LLM app need both offline evaluation and online signals?
2. Why is exponential backoff without jitter not enough?
3. What are the three states of a circuit breaker, and what does each do?
4. Why is prompt injection not solved by a better system prompt?
5. Where should access control live in a RAG system?

<details><summary>Answers</summary>

1. Offline gates catch regressions before users see them; online signals catch what the golden set missed (new phrasings, new documents, new abuse) and tell you whether real users succeed.
2. Without jitter, all clients retry at the same moments and recreate the load spike; jitter spreads retries out.
3. Closed: calls pass and failures are counted. Open: calls fail fast for a cooldown. Half-open: a few trial calls decide whether to close again.
4. The model follows the most compelling instruction in its context, including instructions hidden in untrusted content. Prompt wording cannot reliably separate trusted from untrusted text; architectural controls (least privilege, no secrets, human approval, egress limits) bound the damage.
5. In the retriever, enforced by metadata filters or per-tenant indexes, before the model sees anything.

</details>

---

## Related on BackpropBytes

- [12 MLOps](../parts/12-mlops.html)
- LLMOps neighbours: The Shift from Training to Integration · Your First API Call (Meet AskAcme) · When One Call Isn't Enough · Prompt Management as Software Engineering · The Evaluation Problem · Caching · The Gateway and the Router · Fine-Tuning vs. Prompting vs. RAG
- Related sections: 09 Large Language Models · 10 Agents · 11 Retrieval, Search & Generative Models

## Sources

- BackpropBytes long read: `content/book/ch15/08-ai-engineering-with-foundation-models.md`
- OWASP Top 10 for LLM Applications 2025 — https://genai.owasp.org/llm-top-10/ and LLM01 detail https://genai.owasp.org/llmrisk/llm01-prompt-injection/
- OpenAI prompt caching — https://platform.openai.com/docs/guides/prompt-caching
- Anthropic prompt caching — https://docs.claude.com/en/docs/build-with-claude/prompt-caching
- Google SRE Book, Service Level Objectives — https://sre.google/sre-book/service-level-objectives/
- Google SRE Book, Monitoring Distributed Systems — https://sre.google/sre-book/monitoring-distributed-systems/
- AWS Architecture Blog, Exponential Backoff and Jitter — https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
- Azure Architecture Center, Circuit Breaker pattern — https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker
- LiteLLM Router docs — https://docs.litellm.ai/docs/routing
- vLLM metrics design — https://docs.vllm.ai/en/latest/design/metrics.html
- Langfuse observability overview — https://langfuse.com/docs/observability/overview
- NIST AI RMF 1.0 — https://www.nist.gov/itl/ai-risk-management-framework
- EU AI Act implementation timeline — https://artificialintelligenceact.eu/implementation-timeline/
- Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena — https://arxiv.org/abs/2306.05685
- Simon Willison, prompt injection series — https://simonwillison.net/series/prompt-injection/
