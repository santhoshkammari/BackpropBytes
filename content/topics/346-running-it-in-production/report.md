# Running it in production

**Part:** 09 Large Language Models > Inference & Serving > Running it in production
**Status:** done
**Started:** 2026-12-20
**Method:** primary docs (vLLM, Kubernetes, nginx, OpenAI, Anthropic, Google SRE, OWASP) → notes → report

Getting tokens out of a model on your laptop is the easy half. Production is the rest of the sentence: a user you do not control, a network you do not control, a bill you do, and a model that is wrong in ways that are expensive. This note is about the system around the engine: the request path, the streaming contract, the queue, the money, the guardrails, and the day-2 reality of running all of it.

## Bringing it all together: one request, end to end

Every production LLM request walks the same path.

1. **Client.** An app, an SDK, or a browser opens a request. For chat it asks for a stream.
2. **Edge.** TLS terminates, the caller is authenticated, quota is checked, the body is size-capped. This is where per-tenant rate limits live, usually as a token bucket keyed on requests per minute **and** tokens per minute, because one 100K-token request is not one unit of load.
3. **Input guard.** Cheap checks before any GPU is touched: context-length cap, schema validation, injection heuristics, policy classification, PII redaction.
4. **Router.** Pick a replica. A naive load balancer picks round-robin and ruins you; the useful signals are outstanding requests, queue depth, and KV-cache occupancy per replica.
5. **Engine.** The vLLM-style server tokenizes, schedules (continuous batching), prefills the prompt, then decodes token by token. This is where TTFT and TPOT are made.
6. **Output guard and stream.** Tokens pass a policy check and are flushed to the client as server-sent events. The finish reason, token usage and cost are recorded at the end.
7. **Response.** The client renders deltas. If the client disconnects, the engine should stop generating: you pay for GPU time, not for delivered bytes.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="One request end to end: client, edge with auth and quota, input guard, router, engine with prefill and decode, output guard, then the streamed response back to the client. A side lane records request id, tenant rate limits, input tokens, queue and KV state, TTFT and TPOT, output tokens, and usage and cost.">
<defs><marker id="t346a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">One request, end to end</text>
<rect class="bx" x="60" y="36" width="250" height="32" rx="5"/><text x="185" y="57" text-anchor="middle">client: app, SDK, browser</text>
<path class="ln" d="M185,68 V84" marker-end="url(#t346a1)"/>
<rect class="bxa" x="60" y="88" width="250" height="32" rx="5"/><text x="185" y="109" text-anchor="middle">edge: TLS, auth, quota</text>
<path class="ln" d="M185,120 V136" marker-end="url(#t346a1)"/>
<rect class="bx" x="60" y="140" width="250" height="32" rx="5"/><text x="185" y="161" text-anchor="middle">input guard: length, policy</text>
<path class="ln" d="M185,172 V188" marker-end="url(#t346a1)"/>
<rect class="bx" x="60" y="192" width="250" height="32" rx="5"/><text x="185" y="213" text-anchor="middle">router: queue + KV aware</text>
<path class="ln" d="M185,224 V240" marker-end="url(#t346a1)"/>
<rect class="bxa" x="60" y="244" width="250" height="32" rx="5"/><text x="185" y="265" text-anchor="middle">engine: prefill, then decode</text>
<path class="ln" d="M185,276 V292" marker-end="url(#t346a1)"/>
<rect class="bx" x="60" y="296" width="250" height="32" rx="5"/><text x="185" y="317" text-anchor="middle">output guard: stream check</text>
<path class="lo" d="M185,328 V344" marker-end="url(#t346a1)"/>
<rect class="bxo" x="60" y="348" width="250" height="32" rx="5"/><text x="185" y="369" text-anchor="middle">SSE chunks back to the client</text>
<path class="gr dash" d="M310,52 H322"/><text class="s m" x="326" y="57">request id</text>
<path class="gr dash" d="M310,104 H322"/><text class="s m" x="326" y="109">tenant, RPM/TPM</text>
<path class="gr dash" d="M310,156 H322"/><text class="s m" x="326" y="161">tokens in</text>
<path class="gr dash" d="M310,208 H322"/><text class="s m" x="326" y="213">queue, KV %</text>
<path class="gr dash" d="M310,260 H322"/><text class="s m" x="326" y="265">TTFT, TPOT</text>
<path class="gr dash" d="M310,312 H322"/><text class="s m" x="326" y="317">tokens out</text>
<path class="gr dash" d="M310,364 H322"/><text class="s m" x="326" y="369">usage, cost</text>
<text class="s m" x="14" y="396">data plane moves tokens; control plane sets replicas, model, prompt, policy</text>
</svg>
<figcaption>Every hop is a place to enforce something, measure something, or drop the request cheaply.</figcaption>
</figure>

The split that keeps this manageable is **data plane vs control plane**. The data plane is the path above: it must be fast, stateless-ish, and boring. The control plane is everything that decides what the data plane looks like: autoscaling, model rollouts, prompt versions, guardrail policy, eval gates, dashboards, budgets. Most production incidents are control-plane mistakes showing up in the data plane: a bad prompt shipped, a model swapped without an eval, a replica limit set too low, a timeout left at its default.

## Streaming and API design

A 500-token answer at 40 ms per token takes 20 seconds. Nobody stares at a blank screen for 20 seconds; they assume the app is broken. Streaming does not make the answer faster, it makes the wait legible: the first token lands at TTFT, and the rest arrive while the user reads. Perceived latency is TTFT, not total.

The transport is **Server-Sent Events** (SSE): a long-lived HTTP response with `Content-Type: text/event-stream`. The wire format is a few fields, each `name: value`, dispatched as one event when a blank line arrives: `data:` carries the payload, `event:` names the type, `id:` sets the last event id, `retry:` suggests a reconnect delay, and a line starting with `:` is a comment (useful as a keep-alive). The stream is UTF-8, and `EventSource` reconnects automatically, sending `Last-Event-ID` on resume (WHATWG HTML standard, 9.2 Server-sent events).

The de facto payload shape is the OpenAI chat-completions chunk: each `data:` line is a JSON object with `choices[0].delta.content`, and the stream ends with `data: [DONE]`. Anthropic's streaming uses named events instead (`message_start`, `content_block_delta`, `message_stop`, plus `ping`), but the transport is the same SSE. Every major engine (vLLM, TGI, SGLang) exposes an OpenAI-compatible endpoint, which is the quiet standardization win of this era: you can swap the backend without touching client code.

The part that bites is everything between the engine and the client:

- **Buffering proxies.** nginx has `proxy_buffering on` by default. It will happily collect your stream and deliver it at the end, turning a 20-second stream into a 20-second blank wait. For SSE you set `proxy_buffering off` (and often `gzip off`, since compression can buffer too).
- **Timeouts.** nginx `proxy_read_timeout` defaults to 60 s, and an AWS ALB idle timeout defaults to 60 s. A streaming response that sends a chunk every 40 ms keeps resetting an idle timer, so it survives; a **non-streaming** request, or a stream stuck behind a buffering proxy, or a very long prefill with no bytes yet, does not. Cloudflare returns **524** when the origin does not answer within its proxy read timeout (100 s by default), which is another ceiling in front of you.
- **Mid-stream errors.** Once you have sent `200 OK` and 246 tokens, you cannot change the status code. You need an in-stream error event, a terminal marker, and a client that treats a truncated stream as a partial answer rather than a complete one.
- **Cancellation.** When the client disconnects, propagate it: abort the request, free the KV blocks, stop the decode. Otherwise you keep paying for an answer nobody will read.
- **Accounting.** Token usage arrives at the end (or is counted as you stream). Bill on completion, keep an idempotency key so a retried request is not billed twice.
- **Backpressure.** A bounded queue and an early `429` with `Retry-After` is kinder than an unbounded wait that eventually times out.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A 0 to 90 second timeline with a 60 second timeout line. A non-streaming 80 second answer is cut at 60 seconds. A streaming answer sends a chunk every 40 milliseconds, keeps the connection alive and finishes. A streaming answer behind a buffering proxy behaves like the non-streaming one and is cut at 60 seconds.">
<defs><marker id="t346b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">What the 60 s timeout actually kills</text>
<text class="s" x="14" y="66">no stream</text>
<rect class="bxa" x="90" y="48" width="230" height="24"/>
<rect class="bx dash" x="320" y="48" width="80" height="24"/>
<text class="s wa" x="244" y="64" text-anchor="middle">80 s answer</text>
<text class="s" x="14" y="126">stream</text>
<rect class="bxo" x="90" y="108" width="310" height="24"/>
<text class="s ok" x="245" y="124" text-anchor="middle">a chunk every 40 ms keeps it alive</text>
<text class="s" x="14" y="186">stream,</text>
<text class="s" x="14" y="202">buffered</text>
<rect class="bxa" x="90" y="168" width="230" height="24"/>
<rect class="bx dash" x="320" y="168" width="80" height="24"/>
<text class="s wa" x="244" y="184" text-anchor="middle">client sees nothing</text>
<path class="lw" d="M320,40 V210"/>
<text class="s wa" x="324" y="238">60 s: nginx read, ALB idle</text>
<text class="s m" x="90" y="238">0</text>
<text class="s m" x="440" y="238" text-anchor="end">90 s</text>
<text class="s m" x="14" y="260">long prefill also delays the first byte: raise the timeout or send a comment</text>
</svg>
<figcaption>Streaming only saves you if the bytes actually flow; a buffering proxy or a long prefill puts you back on the 60-second clock.</figcaption>
</figure>

## Autoscaling and queue management

The instinct is to scale on CPU or GPU utilization. For LLM serving that is close to useless: the GPU process can be saturated at a low CPU number, and a replica with a full KV cache is "busy" while a replica with an empty queue is idle. The signals that matter are **queue depth**, **KV-cache usage**, **TTFT**, and **tokens waiting**.

vLLM exposes exactly these as Prometheus metrics: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_queue_time_seconds`, `vllm:prefix_cache_queries` / `_hits`, and `vllm:admission_rejections_total`. A horizontal pod autoscaler can read them through the Prometheus adapter, and a queue-aware autoscaler (KEDA, Ray Serve, or the llm-d / Gateway API Inference Extension stack) can do better: scale on the number of requests waiting, route to the replica with the shortest queue and the most reusable KV prefix, and treat the whole fleet as one scheduler.

The defaults are worth knowing because they explain the lag you will feel. Kubernetes HPA syncs every **15 s**, keeps a **10%** tolerance band (no scaling for small fluctuations), scales up aggressively (100% or 4 pods per 15 s by default), and stabilizes scale-down for **300 s**. That 5-minute downscale window is a feature: without it, a brief lull kills replicas that a burst will need 3 minutes later. KEDA adds event-driven scaling and can scale to zero, which only makes sense if your cold start is short; loading tens of GB of weights is not short. Ray Serve's autoscaler uses `target_ongoing_requests` per replica (`max_ongoing_requests` is the hard cap), with separate upscale and downscale delays.

Two pieces of queueing math make the behavior predictable:

- **Little's law:** concurrency = arrival rate × time in system. At 20 requests/s and 2 s each, you need 40 concurrent requests' worth of capacity.
- **The M/M/1 curve:** for a single server, the number in system is `L = ρ/(1−ρ)` and response time is `1/(μ−λ)`, where `ρ` is utilization. At 50% busy a request takes 2× its service time; at 90%, 10×; at 99%, 100×. The curve is flat until it is not. This is why you plan for 70–80% utilization rather than 95%: the last 15% of utilization costs you most of your latency.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="M/M/1 response time relative to service time against utilization. The curve is flat until about 80 percent, reaches 10 times at 90 percent, and 20 times at 95 percent, then goes off the chart. The curve is clipped at 20 times.">
<text class="h" x="14" y="22">Latency explodes near full utilization</text>
<line class="gr" x1="70" y1="210" x2="450" y2="210"/>
<line class="gr" x1="70" y1="210" x2="70" y2="40"/>
<path class="la" d="M 70,202 L 146,199 L 222,196 L 260,193 L 298,189 L 336,182 L 355,176 L 374,168 L 393,153 L 404,139 L 412,125 L 420,104 L 423,89 L 427,68 L 431,40"/>
<line class="ln dash" x1="412" y1="125" x2="412" y2="210"/>
<line class="ln dash" x1="431" y1="40" x2="431" y2="210"/>
<text class="s m" x="70" y="230" text-anchor="middle">0%</text>
<text class="s m" x="260" y="230" text-anchor="middle">50%</text>
<text class="s m" x="412" y="230" text-anchor="middle">90%</text>
<text class="s m" x="450" y="230" text-anchor="end">100%</text>
<text class="s m" x="14" y="204">1×</text>
<text class="s m" x="14" y="168">5×</text>
<text class="s m" x="14" y="125">10×</text>
<text class="s m" x="14" y="44">20×</text>
<text class="s ac" x="382" y="148" text-anchor="end">90% busy: 10× wait</text>
<text class="s wa" x="428" y="60" text-anchor="end">95%: 20×</text>
<text class="s m" x="70" y="255">utilization ρ = arrival rate / service rate</text>
</svg>
<figcaption>The queue is cheap until it is not: the last few percent of utilization own most of the latency.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Closed autoscaling loop: signals such as queue depth, KV cache and TTFT feed a policy such as HPA, KEDA, Ray Serve or llm-d, which changes the replica count, which changes capacity in tokens per second, which feeds the signals again. Below, HPA defaults: 15 second sync, 10 percent tolerance, fast scale-up, 300 second scale-down stabilization. Cold start of image, weights and graphs takes minutes, so keep warm replicas.">
<defs><marker id="t346c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Scale on the SLO, not on CPU</text>
<rect class="bxa" x="40" y="50" width="170" height="44" rx="6"/><text x="125" y="70" text-anchor="middle">signals</text><text class="s m" x="125" y="86" text-anchor="middle">queue, KV %, TTFT p95</text>
<rect class="bx" x="270" y="50" width="170" height="44" rx="6"/><text x="355" y="70" text-anchor="middle">policy</text><text class="s m" x="355" y="86" text-anchor="middle">HPA, KEDA, Ray, llm-d</text>
<rect class="bx" x="270" y="150" width="170" height="44" rx="6"/><text x="355" y="170" text-anchor="middle">replicas</text><text class="s m" x="355" y="186" text-anchor="middle">add / drain / remove</text>
<rect class="bxo" x="40" y="150" width="170" height="44" rx="6"/><text x="125" y="170" text-anchor="middle">capacity</text><text class="s m" x="125" y="186" text-anchor="middle">tokens per second</text>
<path class="la" d="M210,72 H266" marker-end="url(#t346c1)"/>
<path class="la" d="M355,94 V146" marker-end="url(#t346c1)"/>
<path class="la" d="M270,172 H214" marker-end="url(#t346c1)"/>
<path class="la" d="M125,150 V98" marker-end="url(#t346c1)"/>
<text class="s m" x="14" y="232">HPA defaults: sync 15 s · tolerance 10% · scale up fast · downscale 300 s</text>
<text class="s m" x="14" y="252">cold start (image, weights, graphs) is minutes: keep warm replicas</text>
<text class="s m" x="14" y="272">scale to zero only for batch or spiky, never for chat</text>
<text class="s m" x="14" y="292">drain before kill: a terminating pod cuts live streams</text>
</svg>
<figcaption>The loop is only as good as its signal: queue and KV state predict latency; CPU does not.</figcaption>
</figure>

Admission control is the other half. Every engine has a cap (`--max-num-seqs`, the KV pool); when the cap is reached, the choice is queue or reject. Queueing is fine up to the latency SLO; past it, you are just converting a fast failure into a slow one. Good production systems use a bounded queue, a deadline per request, priority classes (interactive chat before batch summarization), and load shedding that returns `429` early. Google's SRE book describes **adaptive throttling** for exactly this: each client tracks `requests` and `accepts` over the last two minutes and starts rejecting locally once `requests > K × accepts`, which stops a retry storm from finishing off an overloaded backend. Add exponential backoff with jitter on the client side, and never retry a non-idempotent generation blindly.

## The money: token economics and cost optimization

LLM pricing is per token, and input and output are not the same product. Output tokens are generated one at a time, each needing a full forward pass, so they cost several times more than input tokens: on the pricing pages I read, a mid-tier model was $2 per million input and $10 per million output, and Anthropic and Google list the same asymmetry. Cached input is cheaper still, because the prefill was already done: the same page listed cached input at $0.10 per million, a 95% discount, and Anthropic's cache reads are 0.1× the input price (cache writes cost 1.25× for the 5-minute cache and 2× for the 1-hour cache).

That single asymmetry drives most cost decisions:

- **Chat is output-dominated.** 500 input tokens and 500 output tokens cost $0.001 + $0.005 = $0.006; 83% of it is output. Shorter answers, answer caching and cheaper models for easy turns matter more than trimming the prompt.
- **RAG and long context are input-dominated.** 20K retrieved tokens for a 200-token answer is $0.04 + $0.002; the input is 95% of the bill. Retrieval discipline, reranking to fewer chunks, and prompt caching are the levers.
- **Conversations grow.** If you resend the whole history every turn, a 10-turn chat with 500 tokens per turn sends 500 + 1,000 + … + 5,000 = 27,500 input tokens, 5.5× the last turn alone. Trim, summarize, or cache the prefix.
- **Agents multiply.** A 20-step agent at 5K input tokens per step reads 100K input tokens per task before it does anything clever. Cache the system prompt and tool schemas; cap the steps.

The other levers, roughly in order of payoff:

- **Prompt caching.** Put the stable prefix (system prompt, tools, few-shot examples, retrieved documents that repeat) first, unchanged, and let the provider cache it. A cache hit is near-free input. The catch: any change early in the prompt invalidates everything after it, so do not interpolate a timestamp at the top.
- **Batch API.** Asynchronous jobs usually get 50% off (OpenAI's Batch API is half price with a 24-hour completion window). Evals, backfills, classification and embedding jobs should not pay interactive prices.
- **Model cascading.** Route easy requests to a small model and hard ones to a big one. A router that sends 70–80% of traffic to the small model can cut cost by more than half with a measured quality delta.
- **Quantization.** FP8 or INT4 weights and KV cache mean fewer GPUs for the same model, and often more tokens per second. Validate quality on your own eval set; the loss is task-dependent.
- **Utilization.** A GPU costs the same whether it is busy or idle. At 30% utilization your effective cost per token is 3× what it is at 90%. Bursty traffic is expensive; batching, queueing and batch tiers smooth it.
- **Response caching and deduplication.** Exact-match caches are safe. Semantic caches are a product decision: a wrong cached answer is a wrong answer, delivered confidently.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Cost per 1,000 requests, stacked into input and output. Baseline 9 dollars: 4 dollars input and 5 output. With prompt caching 5.58: 0.58 input and 5 output. With batch 50 percent off 4.50: 2 input and 2.50 output. With both 2.79: 0.29 input and 2.50 output. Output dominates every bar.">
<text class="h" x="14" y="22">Cost per 1,000 requests</text>
<text class="s m" x="150" y="42">input</text><rect class="bxa" x="190" y="32" width="14" height="10"/><text class="s m" x="212" y="42">output</text><rect class="bxo" x="260" y="32" width="14" height="10"/>
<text class="s" x="140" y="72" text-anchor="end">baseline</text>
<rect class="bxa" x="150" y="56" width="120" height="24"/><rect class="bxo" x="270" y="56" width="150" height="24"/>
<text class="s" x="426" y="73">$9.00</text>
<text class="s" x="140" y="117" text-anchor="end">+ cache</text>
<rect class="bxa" x="150" y="101" width="17" height="24"/><rect class="bxo" x="167" y="101" width="150" height="24"/>
<text class="s" x="323" y="118">$5.58</text>
<text class="s" x="140" y="162" text-anchor="end">+ batch</text>
<rect class="bxa" x="150" y="146" width="60" height="24"/><rect class="bxo" x="210" y="146" width="75" height="24"/>
<text class="s" x="291" y="163">$4.50</text>
<text class="s" x="140" y="207" text-anchor="end">both</text>
<rect class="bxa" x="150" y="191" width="9" height="24"/><rect class="bxo" x="159" y="191" width="75" height="24"/>
<text class="s ok" x="240" y="208">$2.79</text>
<text class="s m" x="14" y="242">per 1,000 requests: 2,000 input + 500 output tokens</text>
<text class="s m" x="14" y="262">input $2/M · output $10/M · cached $0.10/M · batch −50%</text>
</svg>
<figcaption>Output tokens dominate the bill, so caching and batching the input helps, but shorter answers and cheaper models help more.</figcaption>
</figure>

Self-host or buy? Do the arithmetic honestly. One rented A100-class GPU at $2–3/hour is $1,440–2,160/month whether it works or not. A well-batched 7B model can push a few thousand tokens per second, which at high utilization is far cheaper per token than any API. But the API has no fixed cost, no procurement, no idle capacity, no on-call, and it absorbs your burst. The crossover is a utilization question, not a token-volume one: below steady, predictable load the API wins on total cost; above it, self-hosting wins on marginal cost but you now own the pager. The 50M/500M tokens-per-month heuristic in the section long read is a reasonable smell test, not a law.

Track the unit that pays you: cost per 1,000 requests, per active user, per successful task, per tenant. Attribute tokens by feature and tenant, alert on budget burn, and put a hard cap on tenants who can generate unbounded output.

## Guardrails in production

Guardrails are the answer to "should we serve these tokens at all". They are also a latency tax, so they need to be designed like any other part of the path: fast checks inline, slow checks async.

**Input rails** run before the GPU: a hard context-length cap (a 100K-token prompt is a KV-cache and cost decision, not just a UX one), schema validation, prompt-injection heuristics, PII redaction, and a policy classifier. The cheap ones are CPU classifiers that cost a few milliseconds; a moderation API or a Llama Guard forward pass costs 100 ms or more, which is real money against a 500 ms TTFT target.

**Output rails** run while the answer streams, which makes them harder: you cannot un-send tokens. The usual pattern is a fast deterministic pass (regex for secrets and PII, JSON-schema validation, a blocked-phrase list) plus a model-based check every N tokens that can stop generation and replace the rest with a refusal. Anything expensive (a full groundedness or toxicity audit) runs after the fact on the stored transcript and feeds evals and review, not the live stream.

**Rate limits** belong to this section because they are guardrails for your wallet: per-tenant RPM and TPM, concurrency caps, and a queue. One request can hold a GPU for seconds, so request count alone is the wrong meter; token volume is the other half.

**Tool-using agents** need the most care. The OWASP Top 10 for LLM applications (2025) lists prompt injection as LLM01, sensitive information disclosure as LLM02, improper output handling as LLM05, excessive agency as LLM06, and unbounded consumption as LLM10. The mitigations are not model prompts: treat model output as untrusted input, never `eval` it, validate tool arguments against a schema, give tools least privilege and human approval for destructive actions, sandbox code execution, cap loops and spend, and keep secrets out of the context window.

Two design decisions that people skip:

- **Fail open or closed?** If the moderation service is down, do you block all traffic or let it through? Decide per rail: fail closed for legal/policy rails, fail open for enrichments (a reranker timeout should not take the site down), and always log the decision.
- **False positives are a product cost.** Measure the refusal rate on a canary set, keep a way to appeal or retry, and review blocked samples weekly. A guardrail that blocks 5% of legitimate answers is a bug, not a safety win.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Rails around the model, top to bottom: rate limit at the edge, input policy check on CPU, the model, a streaming output check every N tokens, a PII and secret regex pass, and an async audit off the hot path. A blocked request returns a typed refusal, logs the reason, and spends no GPU. Policy rails fail closed; enrichments fail open.">
<defs><marker id="t346d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Rails around the model</text>
<rect class="bx" x="60" y="36" width="250" height="30" rx="5"/><text x="185" y="56" text-anchor="middle">rate limit: RPM + TPM</text>
<path class="ln" d="M185,66 V80" marker-end="url(#t346d1)"/>
<rect class="bx" x="60" y="82" width="250" height="30" rx="5"/><text x="185" y="102" text-anchor="middle">input policy check</text>
<path class="ln" d="M185,112 V126" marker-end="url(#t346d1)"/>
<rect class="bxa" x="60" y="128" width="250" height="30" rx="5"/><text x="185" y="148" text-anchor="middle">the model: prefill + decode</text>
<path class="ln" d="M185,158 V172" marker-end="url(#t346d1)"/>
<rect class="bx" x="60" y="174" width="250" height="30" rx="5"/><text x="185" y="194" text-anchor="middle">streaming output check</text>
<path class="ln" d="M185,204 V218" marker-end="url(#t346d1)"/>
<rect class="bx" x="60" y="220" width="250" height="30" rx="5"/><text x="185" y="240" text-anchor="middle">PII and secret regex</text>
<path class="ln dash" d="M185,250 V264" marker-end="url(#t346d1)"/>
<rect class="bx dash" x="60" y="266" width="250" height="30" rx="5"/><text class="m" x="185" y="286" text-anchor="middle">async audit, evals, review</text>
<text class="s m" x="326" y="56">gateway</text>
<text class="s m" x="326" y="102">5–20 ms, CPU</text>
<text class="s m" x="326" y="148">seconds</text>
<text class="s m" x="326" y="194">every N tokens</text>
<text class="s m" x="326" y="240">~1 ms</text>
<text class="s m" x="326" y="286">off the path</text>
<text class="s wa" x="14" y="318">blocked: typed refusal, logged reason, no GPU spent</text>
<text class="s m" x="14" y="336">fail closed for policy; fail open for enrichments</text>
</svg>
<figcaption>Cheap deterministic checks inline, expensive model-based checks off the hot path, and a refusal path that costs nothing.</figcaption>
</figure>

## Real deployment integration

The reference stack for a serious deployment, assembled from the pieces above:

- **Serving:** vLLM (or TensorRT-LLM / SGLang / TGI) in a container, one model per deployment, weights on local NVMe or a fast object-store cache, engine flags in config (`--max-num-seqs`, `--max-num-batched-tokens`, `--gpu-memory-utilization`, `--enable-prefix-caching`). Probe it properly: liveness on `/health`, readiness on `/health_generate?timeout_s=20` with the Kubernetes `timeoutSeconds` raised above 20 (the default 1 s is too short and will flap).
- **Routing and scaling:** a gateway (Envoy, Gateway API with the Inference Extension, llm-d) in front of an InferencePool, HPA or KEDA on queue/KV/TTFT metrics, and a warm minimum replica count. The scheduler's job is **goodput**: tokens per second that actually meet the latency SLO, not raw throughput.
- **The app layer:** a stateless API service that does auth, quota, prompt assembly, guardrails, retrieval, tool calls, streaming and usage accounting. Keep it separate from the model server so you can deploy each on its own cadence.
- **State:** Redis for quota and response cache, Postgres for usage and billing, object storage for transcripts and eval sets, a vector store if you do RAG.
- **Observability:** OpenTelemetry traces across guard → router → engine → tools, with the GenAI semantic conventions (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`), Prometheus for the engine metrics, Grafana dashboards, structured logs keyed by request id. Watch TTFT and TPOT at p50/p95/p99, not the average: the tail is what users feel and what pages you.
- **Release machinery:** model revision, engine flags, prompt templates, guardrail policy and autoscaling config all in git, one release artifact, a canary that compares latency, error rate, eval score, refusal rate and cost against the baseline before promotion.

The SLO discipline is what separates a demo from a service. Define the SLI at the edge (a request counts as good if it succeeds, within latency, with a well-formed answer), not at the pod. 99.9% availability sounds generous until you count: it is **43.2 minutes of downtime per month**. Use an error budget: if you burn it, stop shipping features and fix reliability. Alert on burn rate, not on every spike.

Capacity planning starts with a measurement, not a guess: run `vllm bench serve` at the concurrency you expect, read TTFT/TPOT and tokens/s, then size for peak × (1 + headroom) plus N+1 for a failed replica. GPU procurement has a lead time measured in weeks; the queue of "we need another node" is a control-plane problem you should start before it is urgent.

Write the degradation ladder down before you need it: a replica dies → queue rises → shed batch traffic → disable the reranker → switch to the small model → return a static "try again" with a Retry-After. Each rung is a config flag, not a hotfix. Keep a kill switch for a bad model or prompt version, and practice the rollback once, on a Tuesday, not at 2 a.m.

Finally, tenancy and privacy. API keys per tenant, quotas per tenant, and care with shared caches: a prefix cache keyed only by token content can leak one tenant's prompt into another's response. Partition or hash tenant identity into the cache key. Redact logs, set retention, and encrypt prompts and transcripts at rest. This is the unglamorous part that decides whether the product is allowed to exist.

↪ **See also:** 12 MLOps › Deployment & Serving for the general deployment stack (containers, Kubernetes, canaries, monitoring) that this topic specializes for LLMs.

## Sources

- WHATWG HTML Standard, 9.2 Server-sent events: https://html.spec.whatwg.org/multipage/server-sent-events.html
- MDN, Using server-sent events: https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
- OpenAI, Chat Completions streaming reference: https://platform.openai.com/docs/api-reference/chat-streaming
- Anthropic, Streaming messages: https://docs.anthropic.com/en/docs/build-with-claude/streaming
- nginx, ngx_http_proxy_module (`proxy_buffering`, `proxy_read_timeout`): https://nginx.org/en/docs/http/ngx_http_proxy_module.html
- AWS, Application Load Balancer idle timeout: https://docs.aws.amazon.com/elasticloadbalancing/latest/application/application-load-balancers.html
- Cloudflare, Error 524: https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-5xx-errors/error-524/
- Kubernetes, Horizontal Pod Autoscaling: https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- KEDA, Scaling deployments: https://keda.sh/docs/2.17/concepts/scaling-deployments/
- Ray Serve, Autoscaling guide: https://docs.ray.io/en/latest/serve/autoscaling-guide.html
- Gateway API Inference Extension: https://gateway-api-inference-extension.sigs.k8s.io/
- llm-d architecture: https://llm-d.ai/docs/architecture
- vLLM, Metrics: https://docs.vllm.ai/en/latest/usage/metrics.html
- vLLM, Engine arguments: https://docs.vllm.ai/en/latest/configuration/engine_args.html
- vLLM, Automatic prefix caching: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
- vLLM, Kubernetes deployment: https://docs.vllm.ai/en/latest/deployment/k8s.html
- vLLM, Benchmarking CLI: https://docs.vllm.ai/en/latest/benchmarking/cli.html
- Kwon et al., PagedAttention / vLLM (SOSP 2023): https://arxiv.org/abs/2309.06180
- Yu et al., Orca (OSDI 2022): https://www.usenix.org/conference/osdi22/presentation/yu
- Google SRE Book, Handling overload: https://sre.google/sre-book/handling-overload/
- Google SRE Workbook, Managing load: https://sre.google/workbook/managing-load/
- Google SRE Book, Service level objectives: https://sre.google/sre-book/service-level-objectives/
- AWS Builders' Library, Timeouts, retries and backoff with jitter: https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/
- Little's law: https://en.wikipedia.org/wiki/Little%27s_law
- M/M/1 queue: https://en.wikipedia.org/wiki/M/M/1_queue
- OpenAI, Pricing: https://platform.openai.com/docs/pricing
- OpenAI, Batch API: https://platform.openai.com/docs/guides/batch
- OpenAI, Prompt caching: https://platform.openai.com/docs/guides/prompt-caching
- OpenAI, Rate limits: https://platform.openai.com/docs/guides/rate-limits
- Anthropic, Prompt caching: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
- Anthropic, Pricing: https://www.anthropic.com/pricing
- Google, Gemini API pricing: https://ai.google.dev/gemini-api/docs/pricing
- OWASP Top 10 for LLM Applications: https://genai.owasp.org/llm-top-10/
- Meta, Llama Guard: https://ai.meta.com/research/publications/llama-guard-llm-based-input-output-safeguard-for-human-ai-conversations/
- NVIDIA NeMo Guardrails: https://docs.nvidia.com/nemo/guardrails/
- OpenTelemetry GenAI semantic conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/
- LiteLLM gateway: https://docs.litellm.ai/docs/
