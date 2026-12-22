# 495 — The Gateway and the Router

**Part:** MLOps > LLMOps — Engineering with Foundation Models
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read primary sources (vendor docs, papers, SRE book) → source notes → report

## The short version

A **gateway** is the single front door for every model call: one API shape, one key store, one place for quotas, retries, fallbacks, caching, guardrails, logs and cost. A **router** is the decision inside it that maps each request to a deployment, model or provider. The gateway makes model traffic governable; the router makes it cheap, fast and reliable without giving up quality.

AskAcme starts with one key in an environment variable and one model. The gateway appears the day there is a second provider, a second team, a second model, or the first outage.

## Why the gateway appears

Without a gateway, every service grows its own copy of the same code: read the key, call the provider, retry on 429, count tokens, log the prompt, redact PII, handle the provider's error shape. The copies drift. One service retries three times, another not at all; one logs prompts, another logs nothing; each team holds its own provider key.

This is the same pressure that produced the **API gateway** in microservices: clients should not know how the backend is decomposed, and cross-cutting concerns should live at one edge instead of in every service (https://microservices.io/patterns/apigateway.html). An LLM gateway is that pattern specialised for model traffic. It adds the concerns APIs do not have: token accounting, streaming responses, provider-specific request and response schemas, model fallbacks, and prompt/response logging with its own privacy rules.

There are two shapes:

- **Embedded library** (the router runs in-process, e.g. LiteLLM's `Router`): one less network hop, but every app still needs its own key and config.
- **Central proxy** (LiteLLM Proxy, Portkey, Kong AI Gateway, Cloudflare AI Gateway, Agent Router): one deployment, one key store, one policy, one log. It costs a hop and becomes critical infrastructure.

Most teams end up with the central proxy, because governance is the point. Managed gateways get you running in minutes; self-hosted ones keep prompts and keys inside your network.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Apps send every request to one gateway. The gateway holds keys and budgets, rate limits, guardrails, cache, retry and fallback, and logging and cost. Its router sends each request to a small model, a large model, or a backup from another provider.">
<defs><marker id="r495d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r495d1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">One front door, one decision</text>
<rect class="bx" x="16" y="116" width="76" height="60" rx="6"/>
<text x="54" y="141" text-anchor="middle">apps</text>
<text class="s m" x="54" y="160" text-anchor="middle">SDKs</text>
<path class="la" d="M92,146 H126" marker-end="url(#r495d1b)"/>
<rect class="bx" x="128" y="40" width="176" height="236" rx="8"/>
<text class="h" x="140" y="62">gateway</text>
<text class="s" x="140" y="86">keys, budgets</text>
<text class="s" x="140" y="106">rate limits</text>
<text class="s" x="140" y="126">guardrails</text>
<text class="s" x="140" y="146">cache</text>
<text class="s" x="140" y="166">retry, fallback</text>
<text class="s" x="140" y="186">logs, cost</text>
<rect class="bxa" x="140" y="204" width="152" height="52" rx="6"/>
<text x="216" y="226" text-anchor="middle">router</text>
<text class="s m" x="216" y="244" text-anchor="middle">model + replica</text>
<rect class="bxo" x="340" y="46" width="124" height="46" rx="6"/>
<text x="402" y="66" text-anchor="middle">small model</text>
<text class="s mono m" x="402" y="82" text-anchor="middle">cheap, fast</text>
<rect class="bxa" x="340" y="122" width="124" height="46" rx="6"/>
<text x="402" y="142" text-anchor="middle">large model</text>
<text class="s mono m" x="402" y="158" text-anchor="middle">strong, costly</text>
<rect class="bx dash" x="340" y="198" width="124" height="46" rx="6"/>
<text x="402" y="218" text-anchor="middle">backup</text>
<text class="s mono m" x="402" y="234" text-anchor="middle">other provider</text>
<path class="lo" d="M292,216 L338,82" marker-end="url(#r495d1a)"/>
<path class="la" d="M292,226 L338,145" marker-end="url(#r495d1b)"/>
<path class="ln dash" d="M292,238 L338,216" marker-end="url(#r495d1a)"/>
<text class="s m" x="16" y="200">one key</text>
<text class="s m" x="16" y="218">one schema</text>
</svg>
<figcaption>Every app talks to one gateway; the router inside it picks the model and the replica, while the gateway owns everything around that call.</figcaption>
</figure>

## What the gateway owns

### One API

The gateway exposes one request schema (OpenAI-style chat completions is the de facto common tongue) and translates:

- **request fields** — system vs developer messages, tools, JSON mode, reasoning effort;
- **responses and stream chunks** — normalising server-sent events so the app sees one stream format;
- **errors** — one taxonomy: auth, rate limit, context length, content policy, timeout, server error.

The payoff is that application code stops importing a provider SDK. Switching from one model to another becomes a config change, and a fallback can cross providers without the caller knowing. Modern gateways also front embeddings, images, audio, and agent protocols such as MCP and A2A (https://developer.konghq.com/ai-gateway/; https://aigateway.envoyproxy.io/).

### Keys, budgets, quotas

A master key administers **virtual keys**. Each virtual key can carry: allowed models, a budget, requests and tokens per minute, an expiry, a team and a spend counter. Apps hold a gateway key and never a provider key, so provider secrets live in exactly one place (https://docs.litellm.ai/docs/proxy/virtual_keys).

Quotas are enforced per key, team, model and provider. Token limits are harder than request limits because the cost is only known after generation: gateways reserve an estimate, then reconcile against actual usage. When a limit is hit, decide explicitly between rejecting with 429 and queueing. Queueing protects the caller but hides overload; rejecting is honest but pushes the problem to the client.

### Reliability: retries, fallbacks, circuit breakers

This is where a gateway earns its keep.

- **Retry only retryable errors.** A 429, a 5xx or a connection reset can succeed later; a 400, a 401 or a content-policy rejection cannot.
- **Back off exponentially, with jitter.** AWS's classic result: `sleep = random(0, min(cap, base * 2^attempt))` ("full jitter") spreads retries and finishes faster than a fixed exponential delay (https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/).
- **Fall back in a planned order.** LiteLLM distinguishes plain `fallbacks` (model group to model group), `context_window_fallbacks` (the backup can hold a longer prompt) and `content_policy_fallbacks` (a different provider may accept the content) (https://docs.litellm.ai/docs/proxy/reliability). A fallback that silently changes capabilities is a quality outage, not availability.
- **Cool down bad deployments.** After `allowed_fails` failures, eject a deployment for `cooldown_time` instead of sending it more traffic.
- **Break the circuit.** Closed → open → half-open (https://martinfowler.com/bliki/CircuitBreaker.html). Open fails fast, which protects both the caller's latency and the sick provider.
- **Set one deadline for the whole request.** Per-attempt timeouts plus backoff must fit inside it, or the gateway keeps working after the caller has given up.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Circuit breaker states. Closed allows traffic. After enough failures it opens and rejects requests fast. After a cooldown it becomes half-open and lets one probe through. A successful probe closes it; a failed probe opens it again.">
<defs><marker id="r495d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="r495d3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r495d3c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Circuit breaker</text>
<rect class="bxo" x="30" y="90" width="110" height="54" rx="6"/>
<text x="85" y="114" text-anchor="middle">closed</text>
<text class="s m" x="85" y="132" text-anchor="middle">traffic flows</text>
<rect class="bxw" x="185" y="90" width="110" height="54" rx="6"/>
<text x="240" y="114" text-anchor="middle">open</text>
<text class="s m" x="240" y="132" text-anchor="middle">reject fast</text>
<rect class="bxa" x="340" y="90" width="110" height="54" rx="6"/>
<text x="395" y="114" text-anchor="middle">half-open</text>
<text class="s m" x="395" y="132" text-anchor="middle">one probe</text>
<path class="lw" d="M140,110 H183" marker-end="url(#r495d3a)"/>
<text class="s wa" x="162" y="102" text-anchor="middle">fails</text>
<path class="ln" d="M295,110 H338" marker-end="url(#r495d3b)"/>
<text class="s m" x="317" y="102" text-anchor="middle">cooldown</text>
<path class="lo" d="M395,144 V190 H85 V146" marker-end="url(#r495d3c)"/>
<text class="s ok" x="240" y="208" text-anchor="middle">probe succeeds</text>
<path class="lw" d="M370,90 V46 H240 V88" marker-end="url(#r495d3a)"/>
<text class="s wa" x="305" y="38" text-anchor="middle">probe fails</text>
</svg>
<figcaption>The three states of a circuit breaker: normal traffic, fast rejection after failures, and a single probe that decides whether to recover or stay open.</figcaption>
</figure>

Retries have a dark side. If every layer retries, attempts multiply: 4 retries at 3 layers is 4³ = 64 requests to a service that is already failing. Google's SRE book calls this out in its chapter on cascading failures and recommends a **server-wide retry budget** (their example: 60 retries per minute) rather than unbounded per-client retries (https://sre.google/sre-book/addressing-cascading-failures/).

### Caching

Three different things share the word:

1. **Exact response cache** — the same normalised request returns the stored answer.
2. **Semantic cache** — a similar request (embedding distance under a threshold) returns a stored answer. Cheaper hit rate, but a false hit answers a different question confidently.
3. **Provider prompt/prefix cache** — the provider keeps the KV state of a shared prefix and charges less for those input tokens on later calls. The gateway's job here is to pass the right cache keys and to route to the replica that holds the prefix.

Cache keys must include the tenant and the model; a shared cache across tenants is a data leak. Track hit rate, saved tokens and a sample of semantic hits for review.

### Guardrails

Input checks (prompt injection, PII, denied topics, length) and output checks (moderation, PII, JSON schema, groundedness) run as hooks before and after the model call (https://docs.litellm.ai/docs/proxy/guardrails/quick_start). Each has a mode: block, mask or log. They add latency, so run independent checks in parallel, and think about failure policy: failing closed on every guardrail outage takes the product down for traffic that was never risky.

### Observability and cost

For every request, record: request id, tenant, key, model requested and model chosen, provider, input/output/cached tokens, cost, time to first token, total latency, retries, fallback reason, guardrail verdict, status. Emit OpenTelemetry GenAI spans with the standard attributes (`gen_ai.system`, request model, usage input/output tokens) so traces join the rest of the app's telemetry (https://github.com/open-telemetry/semantic-conventions-genai).

This log is not just for dashboards. It is the training and evaluation data for the router: which model was chosen, what it cost, how long it took, and whether the answer was accepted.

### Governance

Provider allow and deny lists, region, zero data retention, data-collection flags, model approval, audit trail, retention. OpenRouter exposes these as routing preferences (`only`, `ignore`, `zdr`, `data_collection`), which shows the point: governance inputs and routing inputs are the same fields (https://openrouter.ai/docs/guides/routing/provider-routing).

## What the router decides

"Routing" covers two different questions that often run in sequence:

- **A. Which deployment of the same model?** Replica, provider or region. This is load balancing.
- **B. Which model for this request?** Small vs large, cheap vs strong. This is model selection.

A request may pass both: first choose the model class, then choose a healthy replica of it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Router inputs in three groups: the request (task, length, tools, tenant, deadline), the models (context, price, quality, region), and live state (in-flight requests, latency, errors, cache). Hard filters remove impossible candidates, a score combines quality, cost and latency, and the result is a pick that is executed and logged.">
<defs><marker id="r495d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">What the router knows</text>
<rect class="bx" x="16" y="44" width="150" height="54" rx="5"/>
<text x="91" y="66" text-anchor="middle">request</text>
<text class="s m" x="91" y="84" text-anchor="middle">task, length, tools, tenant</text>
<rect class="bx" x="16" y="112" width="150" height="54" rx="5"/>
<text x="91" y="134" text-anchor="middle">models</text>
<text class="s m" x="91" y="152" text-anchor="middle">context, price, quality, region</text>
<rect class="bx" x="16" y="180" width="150" height="54" rx="5"/>
<text x="91" y="202" text-anchor="middle">live state</text>
<text class="s m" x="91" y="220" text-anchor="middle">load, latency, errors, cache</text>
<path class="ln" d="M166,71 H206" marker-end="url(#r495d4a)"/>
<path class="ln" d="M166,139 H206" marker-end="url(#r495d4a)"/>
<path class="ln" d="M166,207 H206" marker-end="url(#r495d4a)"/>
<rect class="bxw" x="208" y="58" width="112" height="58" rx="5"/>
<text x="264" y="80" text-anchor="middle">hard filters</text>
<text class="s m" x="264" y="99" text-anchor="middle">capability, policy, budget</text>
<rect class="bxa" x="208" y="132" width="112" height="58" rx="5"/>
<text x="264" y="154" text-anchor="middle">score</text>
<text class="s mono m" x="264" y="173" text-anchor="middle">q − λ·cost − μ·lat</text>
<rect class="bxo" x="208" y="206" width="112" height="48" rx="5"/>
<text x="264" y="227" text-anchor="middle">pick</text>
<text class="s m" x="264" y="244" text-anchor="middle">argmax</text>
<path class="ln" d="M264,116 V130" marker-end="url(#r495d4a)"/>
<path class="ln" d="M264,190 V204" marker-end="url(#r495d4a)"/>
<path class="ln" d="M320,230 H356" marker-end="url(#r495d4a)"/>
<rect class="bx" x="358" y="210" width="106" height="40" rx="5"/>
<text x="411" y="235" text-anchor="middle">execute, log</text>
<text class="s m" x="16" y="270">hard filters remove candidates; the score ranks the rest.</text>
<text class="s m" x="16" y="288">λ and μ are the prices of cost and latency.</text>
</svg>
<figcaption>A router is a small decision system: candidate-generating filters, a scoring function, and a choice that is recorded for later evaluation.</figcaption>
</figure>

### Static policy

The simplest router is configuration: a model alias maps to an ordered list, and the first healthy entry wins. The vocabulary most gateways share:

- **priority/order** — try these in this order;
- **allow/deny** (`only`, `ignore`) and **parameter requirements** (only providers that support tools or JSON mode);
- **price and performance constraints** — `max_price`, `preferred_min_throughput`, `preferred_max_latency`, `sort`;
- **data constraints** — `zdr`, `data_collection`;
- **shortcuts** — `:nitro` (throughput) and `:floor` (price) on OpenRouter.

OpenRouter's default provider routing weighs effective price, throughput, time to first token, rate-limit headroom, reliability and quality (https://openrouter.ai/docs/guides/routing/provider-routing). A **conditional** policy goes further and branches on request metadata: user plan, model parameter, region, temperature, environment (https://docs.portkey.ai/docs/product/ai-gateway/conditional-routing). Cloudflare AI Gateway offers aliases, dynamic routes and an auto router in the same spirit (https://developers.cloudflare.com/ai-gateway/features/routing/).

Static policy is underrated: it is explainable, testable, and covers most real needs. A router you cannot debug is worse than a rule you can.

### Load balancing

Once several replicas serve the same model, the choice is an old scheduling problem:

| Policy | Good when | Cost |
|---|---|---|
| simple shuffle | replicas are uniform | no state |
| round robin / weighted | known capacity differences | ignores load |
| least busy / least connections | latency varies, high concurrency | needs in-flight counts |
| lowest latency (TPOT or end-to-end) | fast replicas are stable | can herd |
| usage-based (RPM/TPM) | provider rate limits bind | needs token estimates |
| cost-based | deployments differ in price | needs price metadata |
| consistent hashing | cache affinity matters | can imbalance |
| priority | premium tenants first | needs classes |

LiteLLM ships `simple-shuffle` as its default and recommended policy, plus `least-busy`, `usage-based-routing` (v2 async recommended), `latency-based-routing` and `cost-based-routing` (https://docs.litellm.ai/docs/proxy/load_balancing). Kong AI Gateway offers weighted round-robin, consistent hashing, least connections, lowest usage, lowest latency, semantic and priority balancers, with retry/fallback criteria and circuit-breaker health checks (https://developer.konghq.com/ai-gateway/load-balancing/).

Count the right unit of load. A 4,000-token generation holds a slot for many seconds while a classification holds it for milliseconds; tokens in flight or expected decode time beats a raw request count. A useful trick is **power of two choices**: sample two candidates and take the less loaded one. It needs almost no state and avoids the herding of pure least-latency.

### Complexity routing and cascades

Model selection is where the big savings are. Three levels of sophistication:

**Tiers.** Classify the request as simple / medium / complex / reasoning and pin a model per tier. LiteLLM's auto-routing uses exactly these tiers, with heuristics, an LLM classifier, keyword rules or a custom classifier plugin choosing the tier (https://docs.litellm.ai/docs/proxy/auto_routing).

**Cascade.** Call the cheap model first, score the answer, and escalate only if the score is below a threshold. FrugalGPT showed the shape: a cascade of LLM APIs with a scorer can match GPT-4 quality at up to 98% lower cost, or gain about 4% accuracy at the same cost (https://arxiv.org/abs/2305.05176). Expected cost is `c_small + p·c_large`, where `p` is the escalation rate; expected quality is `q_small + p·(q_large − q_small)`. The scorer is the whole product: if it is too lenient, quality drops; too strict, and you pay for both models.

**Learned router.** Predict which model will win directly from the request, trained on preference data. RouteLLM learns from Chatbot Arena comparisons with classifiers (BERT, matrix factorization) and similarity-weighted ranking, and reports over 85% cost reduction on MT-Bench, 45% on MMLU and 35% on GSM8K while keeping 95% of GPT-4 quality (https://arxiv.org/abs/2406.18665; https://lmsys.org/blog/2024-07-01-routellm/). Hybrid LLM trains a query-complexity router and cuts large-model calls by up to 40% with no quality drop (https://arxiv.org/abs/2404.14618). RouterBench collects over 405,000 inference outcomes so routers can be compared on a cost-quality curve instead of a single number (https://arxiv.org/abs/2403.12031).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A cascade: the request goes to a small cheap model, a scorer checks the answer, good answers return, weak ones escalate to a large expensive model and then return.">
<defs><marker id="r495d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r495d5b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Cascade: pay for the big model only when needed</text>
<rect class="bx" x="160" y="36" width="140" height="34" rx="5"/>
<text x="230" y="58" text-anchor="middle">request</text>
<path class="ln" d="M230,70 V86" marker-end="url(#r495d5a)"/>
<rect class="bxo" x="160" y="88" width="140" height="34" rx="5"/>
<text x="230" y="110" text-anchor="middle">small model</text>
<path class="ln" d="M230,122 V138" marker-end="url(#r495d5a)"/>
<rect class="bxa" x="160" y="140" width="140" height="34" rx="5"/>
<text x="230" y="162" text-anchor="middle">score the answer</text>
<path class="lo" d="M300,157 H350" marker-end="url(#r495d5b)"/>
<text class="s ok" x="356" y="161">good: return</text>
<path class="ln" d="M230,174 V200" marker-end="url(#r495d5a)"/>
<text class="s m" x="240" y="192">weak</text>
<rect class="bxw" x="160" y="202" width="140" height="34" rx="5"/>
<text x="230" y="224" text-anchor="middle">large model</text>
<path class="lw" d="M300,219 H350" marker-end="url(#r495d5a)"/>
<text class="s" x="356" y="223">return</text>
<text class="s m" x="20" y="110">cheap</text>
<text class="s m" x="20" y="224">expensive</text>
</svg>
<figcaption>The cascade buys quality only when the cheap answer is judged weak; the escalation rate decides both the bill and the quality.</figcaption>
</figure>

The learned-router risks are ordinary ML risks: distribution shift when traffic changes, the classifier's own latency and cost, feedback loops (you only see answers from the model you picked), and optimising a proxy metric instead of user satisfaction. Evaluate on traffic you did not train on, with both models' outputs and costs, and keep a quality floor that the router may not cross.

### Semantic routing

Embed the request, compare it with a handful of example utterances per intent, and route to the nearest intent above a threshold. This is good for dispatch ("billing" vs "technical" vs "churn") and for choosing a prompt or tool set, not for deciding cheap vs strong. Note the name collision: Kong's "semantic" balancer matches requests to deployments, while semantic-router libraries classify intent.

### Cache-aware routing

Prompt prefix caching changes the arithmetic of replica choice. If replica B already holds an 8k-token system prompt and three few-shot examples in its KV cache, sending the request to B skips prefill for those tokens; sending it to A recomputes them. The more shared prefix, the bigger the gap.

llm-d's Endpoint Picker does prefix-cache-aware scoring in two modes: **approximate**, rolling hashes over 64-token blocks using character ratios, and **precise**, with the real tokenizer plus KV events over ZMQ and a KV index (https://llm-d.ai/docs/architecture/kv-management/prefix-cache-aware-routing). SGLang's RadixAttention makes prefix reuse natural by keeping a radix tree of KV blocks shared across requests, reporting up to 6.4× higher throughput on prefix-heavy workloads (https://arxiv.org/abs/2312.07104).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two replicas each hold KV cache blocks. A new request shares its system prompt and two examples with both, but its document matches only replica B, so the router sends it to B. Replica A would have to recompute the document.">
<defs><marker id="r495d6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r495d6b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Route to the replica that already holds the prefix</text>
<rect class="bxa" x="120" y="36" width="240" height="34" rx="5"/>
<text x="240" y="58" text-anchor="middle">request: system + 2 examples + doc Y</text>
<rect class="bx" x="30" y="96" width="190" height="120" rx="6"/>
<text class="h" x="42" y="118">replica A</text>
<text class="s" x="42" y="140">cached blocks</text>
<rect class="bxo" x="42" y="150" width="30" height="26"/>
<rect class="bxo" x="78" y="150" width="30" height="26"/>
<rect class="bxo" x="114" y="150" width="30" height="26"/>
<rect class="bx dash" x="150" y="150" width="30" height="26"/>
<text class="s m" x="57" y="192" text-anchor="middle">sys</text>
<text class="s m" x="93" y="192" text-anchor="middle">ex</text>
<text class="s m" x="129" y="192" text-anchor="middle">ex</text>
<text class="s m" x="165" y="192" text-anchor="middle">doc</text>
<text class="s wa" x="125" y="208" text-anchor="middle">doc Y missing</text>
<rect class="bx" x="260" y="96" width="190" height="120" rx="6"/>
<text class="h" x="272" y="118">replica B</text>
<text class="s" x="272" y="140">cached blocks</text>
<rect class="bxo" x="272" y="150" width="30" height="26"/>
<rect class="bxo" x="308" y="150" width="30" height="26"/>
<rect class="bxo" x="344" y="150" width="30" height="26"/>
<rect class="bxo" x="380" y="150" width="30" height="26"/>
<text class="s m" x="287" y="192" text-anchor="middle">sys</text>
<text class="s m" x="323" y="192" text-anchor="middle">ex</text>
<text class="s m" x="359" y="192" text-anchor="middle">ex</text>
<text class="s m" x="395" y="192" text-anchor="middle">doc</text>
<text class="s ok" x="355" y="208" text-anchor="middle">4/4 cached</text>
<path class="lo" d="M300,70 L330,94" marker-end="url(#r495d6a)"/>
<path class="ln dash" d="M180,70 L140,94" marker-end="url(#r495d6b)"/>
<text class="s m" x="16" y="250">score = cached tokens − load penalty</text>
</svg>
<figcaption>Same model, two replicas: the request goes where its prefix is already in KV cache, unless that replica is overloaded.</figcaption>
</figure>

The trade-off is affinity versus balance. Pure cache routing creates hot replicas; pure balancing throws away the cache. A combined score, cached tokens minus a load penalty, is the usual compromise, and session affinity is the poor man's version of the same idea.

### Region and policy routing

Data residency, tenant isolation and provider allowlists are routing constraints, not paperwork. They belong in the hard-filter stage, before any score is computed.

## The decision pipeline

A robust router runs the same stages in the same order:

1. **Hard filters** — capabilities (tools, vision, JSON), context window, region, data policy, budget, allowlist. Remove candidates; never "penalise" an illegal one.
2. **Affinity** — session or prefix-cache match, if that candidate is still healthy.
3. **Score** — estimated quality for this request, cost, latency, load, error rate.
4. **Pick** — argmax of a utility such as `q̂ − λ·cost − μ·latency`, or a tier rule when there is no reliable quality estimate.
5. **Execute** — deadline, retries, fallback, circuit breaker.
6. **Record** — decision, reason, outcome, tokens, cost, latency.
7. **Evaluate** — shadow decisions, A/B tests, offline replay; update the policy or the classifier.

## Failure modes

| Failure | What it looks like | Fix |
|---|---|---|
| Retry storm | all clients retry together, the sick provider gets worse | jitter, retry budget, circuit breaker |
| Fallback mismatch | backup has a smaller context, no tools or a different JSON schema | check capabilities before falling back; fail loudly |
| Silent quality drop | the provider updates a model, no error, answers get worse | pinned versions, canary evals, per-route quality monitors |
| Sticky hot spot | session affinity sends every heavy user to one replica | bounded affinity, rebalance on load |
| Semantic cache false hit | a confident answer to a different question | threshold, tenant scoping, sampled review |
| Cost blowout | the auto-router learns "expensive = good" | budgets, price-aware utility, per-tenant caps |
| Circuit flap | threshold too low or cooldown too short | half-open probe limits, backoff on reopen |
| Guardrail outage | fail-closed takes the whole product down | risk-tiered failure policy |
| Key leak / cross-tenant cache | the gateway is the vault | redaction, isolation, rotation |
| Router feedback loop | only the chosen model ever gets feedback | shadow traffic, counterfactual logs |

## Measuring the router

- **Golden signals per model and provider:** request rate, error rate, latency p50/p95/p99, TTFT, TPOT, tokens/s, queue time.
- **Router behaviour:** route distribution, fallback rate, retry rate, circuit state, cache hit rate.
- **Money:** cost per request and cost per successful answer (not per call).
- **Quality per route:** eval score, thumbs, refusal rate, format errors, escalation rate for cascades.
- **Experiments:** shadow mode (log what the router would have chosen), canary policy, A/B by user, offline replay on a RouterBench-style dataset.

A router without its own evaluation is just a random number generator with good marketing.

## When to use what

- One model, one provider, one team: the provider SDK is enough.
- A second provider, team or model: add a gateway.
- One model, many replicas: load balancing (least busy, latency, or cache-aware when prefixes repeat).
- Many models with clear task types: static rules first.
- Real traffic and eval data: classifier or cascade, in shadow mode first.
- A learned router: only with continuous evaluation and a hard quality floor.
- Self-hosted vs managed: decide by data policy and where the traffic already lives. LiteLLM, Kong and Agent Router are self-hostable; OpenRouter, Portkey and Cloudflare are managed; llm-d and the Kubernetes Gateway API Inference Extension are the platform layer if you serve your own models on Kubernetes.

## Summary

- The gateway is a control plane and a data plane: keys, quotas, retries, fallbacks, cache, guardrails, logs, cost.
- The router answers two questions: which replica of this model, and which model for this request.
- Filter first, then score, then pick; log the decision so it can be evaluated.
- Retries, fallbacks and circuit breakers are one system: unbounded retries at several layers turn an outage into a meltdown.
- Routing is the biggest cost lever once there is more than one model, but every smart router needs static policy, a quality floor and a shadow mode.

## Sources

- Microservices API Gateway pattern — https://microservices.io/patterns/apigateway.html
- Martin Fowler, CircuitBreaker — https://martinfowler.com/bliki/CircuitBreaker.html
- AWS Architecture Blog, Exponential Backoff and Jitter — https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
- Google SRE Book, Addressing Cascading Failures — https://sre.google/sre-book/addressing-cascading-failures/
- LiteLLM, Fallbacks (Provider Failover) — https://docs.litellm.ai/docs/proxy/reliability
- LiteLLM, Proxy Load Balancing — https://docs.litellm.ai/docs/proxy/load_balancing
- LiteLLM, Auto Routing — https://docs.litellm.ai/docs/proxy/auto_routing
- LiteLLM, Guardrails Quick Start — https://docs.litellm.ai/docs/proxy/guardrails/quick_start
- LiteLLM, Virtual Keys — https://docs.litellm.ai/docs/proxy/virtual_keys
- OpenRouter, Provider Routing — https://openrouter.ai/docs/guides/routing/provider-routing
- OpenRouter, Auto Router — https://openrouter.ai/docs/guides/routing/routers/auto-router
- Portkey, Conditional Routing — https://docs.portkey.ai/docs/product/ai-gateway/conditional-routing
- Cloudflare AI Gateway, Routing — https://developers.cloudflare.com/ai-gateway/features/routing/
- Kong AI Gateway, Load Balancing — https://developer.konghq.com/ai-gateway/load-balancing/
- Agent Router (formerly Envoy AI Gateway) — https://aigateway.envoyproxy.io/
- Kubernetes Gateway API Inference Extension — https://gateway-api-inference-extension.sigs.k8s.io/
- llm-d architecture and prefix-cache-aware routing — https://llm-d.ai/docs/architecture; https://llm-d.ai/docs/architecture/kv-management/prefix-cache-aware-routing
- vLLM Production Stack — https://github.com/vllm-project/production-stack
- SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) — https://arxiv.org/abs/2312.07104
- RouteLLM: Learning to Route LLMs with Preference Data — https://arxiv.org/abs/2406.18665
- LMSYS, RouteLLM announcement — https://lmsys.org/blog/2024-07-01-routellm/
- FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance — https://arxiv.org/abs/2305.05176
- Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing — https://arxiv.org/abs/2404.14618
- RouterBench: A Benchmark for Multi-LLM Routing System — https://arxiv.org/abs/2403.12031
- OpenTelemetry GenAI semantic conventions — https://github.com/open-telemetry/semantic-conventions-genai
