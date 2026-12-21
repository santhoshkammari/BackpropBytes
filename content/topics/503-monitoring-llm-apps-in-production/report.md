# 503 — LLMOps: monitoring LLM apps in production

**Part:** 12 MLOps > LLMOps — Engineering with Foundation Models > monitoring
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## Why LLM monitoring is not model monitoring

Classic ML monitoring watches features, predictions and, once labels arrive, accuracy; drift detectors compare distributions. An LLM app breaks that shape: the output is free text, so a wrong answer looks like a right answer; the same input can produce different outputs; cost and latency scale with tokens, not requests; and most quality changes come from a prompt edit, a model swap or a retrieval change, not a retrain. Monitoring therefore moves from the model to the request: one trace per request, version tags on every trace, and a judge for quality (Langfuse evaluation concepts: https://langfuse.com/docs/evaluation/core-concepts).

The four golden signals still hold (Google SRE, https://sre.google/sre-book/monitoring-distributed-systems/). They just get LLM meanings:

| Golden signal | What it means for an LLM app |
|---|---|
| Latency | TTFT, time per output token, end-to-end |
| Traffic | requests, input tokens, output tokens |
| Errors | provider 5xx/429, timeouts, bad JSON, refusals |
| Saturation | queue depth, KV-cache usage, preemptions |

## One request = one trace

The vocabulary is small and shared across tools (Langfuse data model: https://langfuse.com/docs/observability/data-model):

- **Observation** (span): one step of the app, such as a retrieval, a rerank, an LLM call or a tool call. Observations nest.
- **Generation**: an observation that is an LLM call, carrying model, prompt, token usage and cost.
- **Trace**: everything one request did, from user input to final answer.
- **Session**: many traces grouped as one conversation (a thread in LangSmith, https://docs.langchain.com/langsmith/observability-concepts).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One trace shown as a tree: the root chat request has child spans for retrieve, rerank, the LLM answer generation and an output guardrail. The generation is annotated with model, input and output tokens and cost.">
<text class="h" x="20" y="22">One trace = one request</text>
<rect class="bxa" x="20" y="36" width="420" height="30" rx="4"/>
<text class="s mono" x="30" y="55">trace: chat request (user 42, session s7)</text>
<path class="ln" d="M45,66 V206"/>
<rect class="bx" x="60" y="76" width="250" height="26" rx="4"/>
<text class="s mono" x="70" y="93">span retrieve · 120 ms</text>
<rect class="bx" x="60" y="110" width="250" height="26" rx="4"/>
<text class="s mono" x="70" y="127">span rerank · 40 ms</text>
<rect class="bxo" x="60" y="144" width="380" height="42" rx="4"/>
<text class="s mono" x="70" y="161">generation llm.answer · 2.1 s</text>
<text class="s m mono" x="70" y="177">model gpt-x · 1240 in / 380 out · $0.0068</text>
<rect class="bxw" x="60" y="192" width="250" height="26" rx="4"/>
<text class="s mono" x="70" y="209">span guardrail.output · 18 ms</text>
<text class="s m" x="20" y="238">spans nest; the generation carries tokens and cost</text>
</svg>
<figcaption>The trace is the unit you debug, the span is the unit you time, and the generation is where tokens and cost live.</figcaption>
</figure>

Span names and attributes should follow the OpenTelemetry GenAI semantic conventions (https://github.com/open-telemetry/semantic-conventions-genai): a chat call is named `chat {model}`, with `gen_ai.provider.name`, `gen_ai.operation.name`, `gen_ai.request.model` and `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`. Prompt and completion text is **opt-in**; the default captures no content. One warning from the spec: token usage belongs on the client inference span, so do not sum nested spans twice.

A good trace is also a design choice (Langfuse trace best practices: https://langfuse.com/docs/observability/best-practices): one trace per request, stable span names (`retrieve`, `rerank`, `llm.answer`), meaningful input/output at each level, and metadata for prompt version, model and release. Stable names matter because evaluators, dashboards and saved views filter by name; renaming a span silently breaks them.

## The telemetry pipeline

Traces leave the app as OTLP, pass through an OpenTelemetry Collector and land in a backend (Langfuse, LangSmith, Phoenix, Datadog or your own store). The collector is where you batch, redact, sample and fan out (https://opentelemetry.io/docs/collector/). Phoenix, for example, exposes OTLP on port 6006 for HTTP and 4317 for gRPC (https://docs.arize.com/phoenix/tracing/concepts-tracing).

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Telemetry pipeline: the app and its OTel SDK send traces, metrics, logs and scores to an OTel Collector, which batches, masks and samples them, then exports to a backend that feeds dashboards and alerts. Masking happens before export.">
<defs><marker id="m621a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">From request to dashboard</text>
<rect class="bxa" x="20" y="44" width="140" height="54" rx="5"/>
<text class="s mono" x="90" y="66" text-anchor="middle">app + OTel SDK</text>
<text class="s m" x="90" y="84" text-anchor="middle">spans + scores</text>
<path class="la" d="M160,71 H186" marker-end="url(#m621a)"/>
<rect class="bx" x="190" y="44" width="160" height="54" rx="5"/>
<text class="s mono" x="270" y="66" text-anchor="middle">OTel Collector</text>
<text class="s m" x="270" y="84" text-anchor="middle">batch · mask · sample</text>
<path class="la" d="M350,71 H376" marker-end="url(#m621a)"/>
<rect class="bxo" x="380" y="44" width="120" height="54" rx="5"/>
<text class="s mono" x="440" y="66" text-anchor="middle">backend</text>
<text class="s m" x="440" y="84" text-anchor="middle">store + query</text>
<path class="ln" d="M440,98 V128" marker-end="url(#m621a)"/>
<rect class="bx" x="360" y="132" width="160" height="46" rx="5"/>
<text class="s mono" x="440" y="151" text-anchor="middle">dashboards</text>
<text class="s m" x="440" y="168" text-anchor="middle">alerts · eval scores</text>
<rect class="bx" x="20" y="132" width="140" height="46" rx="5"/>
<text class="s mono" x="90" y="151" text-anchor="middle">traces</text>
<text class="s m" x="90" y="168" text-anchor="middle">one per request</text>
<rect class="bx" x="176" y="132" width="140" height="50" rx="5"/>
<text class="s mono" x="246" y="151" text-anchor="middle">metrics</text>
<text class="s m" x="246" y="166" text-anchor="middle">latency · cost</text>
<text class="s m" x="246" y="178" text-anchor="middle">errors · tokens</text>
<path class="ln dash" d="M90,132 V104" marker-end="url(#m621a)"/>
<path class="ln dash" d="M246,132 V104" marker-end="url(#m621a)"/>
<text class="s wa" x="20" y="206">mask PII before export, not in the backend</text>
<text class="s m" x="20" y="226">tail sampling: keep 100% of errors and slow traces, 5% of the rest</text>
<text class="s m" x="20" y="244">sampling is per trace: spans and scores stay together</text>
</svg>
<figcaption>The collector is the one place that sees every span: mask, sample and fan out there, before data leaves your boundary.</figcaption>
</figure>

**Privacy is a pipeline decision, not a backend setting.** The GenAI conventions default to no content capture. Masking hooks in the SDK run before data leaves the process (https://langfuse.com/docs/observability/features/masking). Datadog's LLM observability offers PII redaction on ingest (https://docs.datadoghq.com/llm_observability/). Then choose retention: sample traces (Langfuse samples at trace level, so a kept trace keeps all its observations and scores, https://langfuse.com/docs/observability/features/sampling) and keep raw prompts for days, aggregates for months.

**Sampling strategy.** Head sampling at the SDK is cheap but blind. Tail sampling in the collector waits for the whole trace and can keep 100% of errors and slow traces plus a small share of the rest (https://github.com/open-telemetry/opentelemetry-collector-contrib/blob/main/processor/tailsamplingprocessor/README.md). Its catch: all spans of a trace must reach the same collector instance, so route by trace id.

## Latency: TTFT, TPOT, and why the mean lies

For a streamed answer, split latency into three numbers:

- **TTFT** (time to first token) = queue time + prefill.
- **TPOT** (time per output token, a.k.a. inter-token latency) = decode time per token.
- **End to end** ≈ TTFT + (output tokens − 1) × TPOT.

Worked example: TTFT 300 ms, TPOT 30 ms, 800 output tokens → 0.3 s + 799 × 0.03 s ≈ **24.3 s**. If TPOT doubles to 60 ms, end-to-end becomes ≈ **48.2 s** while TTFT is unchanged. A dashboard that shows only TTFT sees nothing.

On a self-hosted engine the same split is exported by vLLM (https://docs.vllm.ai/en/latest/usage/metrics.html): `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:e2e_request_latency_seconds`, `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:num_preemptions_total` and the GPU prefix-cache hit rate. Waiting requests rising while KV-cache usage sits near 1 is saturation: TTFT grows and throughput does not.

Report **percentiles, not means**. One 60 s request among 999 fast ones barely moves the mean, but it is the request the user remembers. Alert on p95/p99.

## Cost: tokens × price, with cache discounts

    cost = input_tokens/1e6 × p_in + output_tokens/1e6 × p_out + cache terms

Worked example with p_in = $3 and p_out = $15 per million tokens: 10,000 requests/day, 1,500 input and 400 output tokens on average.

- Input: 10,000 × 1,500 = 15M tokens → 15 × $3 = **$45/day**
- Output: 10,000 × 400 = 4M tokens → 4 × $15 = **$60/day**
- Total **$105/day ≈ $3,150/month**

Prompt caching changes the input term (https://platform.claude.com/docs/en/build-with-claude/prompt-caching): a cache read costs 0.1× the input price, a 5-minute cache write 1.25×, a 1-hour write 2×. If 80% of that input is a stable cached prefix: 12M read at $0.30/M = $3.60, plus 3M uncached at $3 = $9 → **$12.60** instead of $45, so $72.60/day (ignoring the one-time 1.25× write premium on the first fill). The catch is that the prefix must be byte-identical and the cache expires (5 minutes by default), and the order is tools → system → messages.

Attribution matters as much as the total: tag every request with user, team, feature and tenant, then aggregate (LiteLLM spend tracking: https://docs.litellm.ai/docs/proxy/cost_tracking). Watch **cost per successful request**, not only cost per day: a retry bug triples spend at constant traffic.

## Quality: online evals

Offline evals run a fixed dataset before deploy; online evals score live traffic after it (https://langfuse.com/docs/evaluation/core-concepts, https://docs.langchain.com/langsmith/online-evaluations). An online eval is three pieces:

1. **Evaluator** — LLM-as-judge with a rubric, a heuristic (JSON valid, refusal regex, length), or code (retrieval hit rate).
2. **Rule** — which traces it runs on (span name, version, error, user), what share (sampling), and a spend cap.
3. **Score** — numeric, boolean or categorical, attached to the trace or observation, charted over time and sliced by version.

Judges are biased, and the MT-Bench paper measured the big three (https://arxiv.org/abs/2306.05685): position bias, verbosity bias and self-enhancement bias; a strong judge agrees with humans more than 80% of the time on chat. Defenses: randomize answer order, hide the model name, calibrate against a few hundred human labels, and re-calibrate whenever the judge model changes.

Start with cheap, robust metrics: faithfulness for RAG = supported claims / total claims (Ragas, https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/), retrieval recall@k, schema validity, refusal rate, and thumbs feedback.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The eval loop: production traces are sampled, an LLM judge scores them, scores go to dashboards and alerts, bad traces become an eval dataset, an offline eval compares prompt versions, and the winning version is released back to production.">
<defs><marker id="m621b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="m621c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The eval loop</text>
<rect class="bxa" x="90" y="36" width="300" height="30" rx="4"/>
<text class="s mono" x="240" y="56" text-anchor="middle">production traces</text>
<path class="la" d="M240,66 V78" marker-end="url(#m621b)"/>
<rect class="bx" x="90" y="82" width="300" height="30" rx="4"/>
<text class="s mono" x="240" y="102" text-anchor="middle">sample + rule (10%, errors always)</text>
<path class="la" d="M240,112 V124" marker-end="url(#m621b)"/>
<rect class="bx" x="90" y="128" width="300" height="30" rx="4"/>
<text class="s mono" x="240" y="148" text-anchor="middle">LLM judge scores each trace</text>
<path class="la" d="M240,158 V170" marker-end="url(#m621b)"/>
<rect class="bx" x="90" y="174" width="300" height="30" rx="4"/>
<text class="s mono" x="240" y="194" text-anchor="middle">dashboard + alert on score drop</text>
<path class="la" d="M240,204 V216" marker-end="url(#m621b)"/>
<rect class="bx" x="90" y="220" width="300" height="30" rx="4"/>
<text class="s mono" x="240" y="240" text-anchor="middle">bad traces become an eval dataset</text>
<path class="la" d="M240,250 V262" marker-end="url(#m621b)"/>
<rect class="bx" x="90" y="266" width="300" height="30" rx="4"/>
<text class="s mono" x="240" y="286" text-anchor="middle">offline eval: v12 vs v13</text>
<path class="lo" d="M60,281 H30 V51 H86" marker-end="url(#m621c)"/>
<text class="s ok" x="20" y="320">ship the winning prompt version</text>
<text class="s m" x="300" y="320">never judge everything</text>
</svg>
<figcaption>Online evals find the failures, offline evals prove the fix, and the release closes the loop back into production traffic.</figcaption>
</figure>

## Prompt and model versions: the dimensions of every metric

Every trace should carry three tags: **prompt name + version** (or label), **model**, and **app release** (git SHA). Langfuse prompt management versions prompts immutably and points labels such as `production` or `staging` at a version; the SDK fetches by label (https://langfuse.com/docs/prompt-management/features/prompt-version-control). The rule that keeps this honest: fetch by label, and **never silently fall back** to the latest version when the label is missing. Releases and versions are different axes (https://langfuse.com/docs/observability/features/releases-and-versioning): a release is the whole app, a version is one prompt or observation.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Prompt versions v10, v11 and v12 as immutable boxes. The production label points to v11 and the staging label points to v12. A trace below carries the tags prompt v11, model gpt-x and release 9fd32ce.">
<defs><marker id="m621d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Versions are immutable, labels move</text>
<rect class="bx" x="20" y="40" width="120" height="34" rx="4"/>
<text class="s mono" x="80" y="61" text-anchor="middle">v10</text>
<rect class="bxo" x="170" y="40" width="120" height="34" rx="4"/>
<text class="s mono" x="230" y="61" text-anchor="middle">v11</text>
<rect class="bx" x="320" y="40" width="120" height="34" rx="4"/>
<text class="s mono" x="380" y="61" text-anchor="middle">v12</text>
<rect class="bxa" x="40" y="98" width="110" height="28" rx="14"/>
<text class="s" x="95" y="117" text-anchor="middle">production</text>
<path class="la" d="M95,98 V78" marker-end="url(#m621d)"/>
<rect class="bxa" x="190" y="98" width="110" height="28" rx="14"/>
<text class="s" x="245" y="117" text-anchor="middle">staging</text>
<path class="la" d="M245,98 V78" marker-end="url(#m621d)"/>
<text class="s m" x="320" y="117">v12 never runs in prod</text>
<text class="s m" x="320" y="134">until its label moves</text>
<rect class="bx" x="20" y="160" width="480" height="60" rx="5"/>
<text class="s mono" x="32" y="180">trace t-9f1 · prompt qa-answer v11 · model gpt-x</text>
<text class="s mono" x="32" y="202">release 9fd32ce · user 42 · $0.0068 · p95 2.4 s</text>
<text class="s m" x="20" y="240">every metric can be sliced by these three tags</text>
</svg>
<figcaption>Without the tags you cannot answer “why did cost double on Tuesday”; with them every dashboard gets a breakdown and every change becomes an A/B test.</figcaption>
</figure>

## Guardrails: monitors that can say no

Guardrails run around the model (NeMo Guardrails, https://docs.nvidia.com/nemo/guardrails/):

- **Input rails** — prompt injection and jailbreak detection, PII, topic control, max input length.
- **Output rails** — toxicity, PII, groundedness, format and schema, competitor mentions.
- **Tool rails** — validate tool arguments and tool results; in an agent this is the real risk surface.

Llama Guard is an example of an LLM-based input-output safeguard trained on a safety taxonomy (https://arxiv.org/abs/2312.06674). Two design rules matter more than the tool choice:

1. **Every block is a metric.** Track block rate per rail and per version. A rail blocking 20% of traffic is a product bug or a policy decision, never noise.
2. **Budget the latency.** Inline rails add their latency to every request; asynchronous rails only log. Put cheap deterministic checks inline, expensive model checks on a sample, and decide up front whether the rail fails open or closed.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Guardrail checkpoints around a model call: user input passes an input rail before the LLM, the output passes an output rail before the response, and a tool call passes a tool rail on both arguments and results.">
<defs><marker id="m621e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where guardrails check</text>
<rect class="bx" x="40" y="40" width="160" height="28" rx="4"/>
<text class="s mono" x="120" y="59" text-anchor="middle">input</text>
<path class="ln" d="M120,68 V78" marker-end="url(#m621e)"/>
<rect class="bxa" x="40" y="82" width="160" height="36" rx="4"/>
<text class="s mono" x="120" y="99" text-anchor="middle">input rail</text>
<text class="s m" x="120" y="113" text-anchor="middle">injection · PII</text>
<path class="ln" d="M120,118 V128" marker-end="url(#m621e)"/>
<rect class="bxo" x="40" y="132" width="160" height="28" rx="4"/>
<text class="s mono" x="120" y="151" text-anchor="middle">LLM</text>
<path class="ln" d="M120,160 V170" marker-end="url(#m621e)"/>
<rect class="bxa" x="40" y="174" width="160" height="36" rx="4"/>
<text class="s mono" x="120" y="191" text-anchor="middle">output rail</text>
<text class="s m" x="120" y="205" text-anchor="middle">schema · safety</text>
<path class="ln" d="M120,210 V220" marker-end="url(#m621e)"/>
<rect class="bx" x="40" y="224" width="160" height="28" rx="4"/>
<text class="s mono" x="120" y="243" text-anchor="middle">response</text>
<path class="la" d="M200,146 H232" marker-end="url(#m621e)"/>
<rect class="bx" x="240" y="132" width="130" height="28" rx="4"/>
<text class="s mono" x="305" y="151" text-anchor="middle">tool args</text>
<path class="ln" d="M305,160 V172" marker-end="url(#m621e)"/>
<rect class="bxa" x="240" y="176" width="130" height="28" rx="4"/>
<text class="s mono" x="305" y="195" text-anchor="middle">tool rail</text>
<path class="ln" d="M305,204 V216" marker-end="url(#m621e)"/>
<rect class="bx" x="240" y="220" width="130" height="28" rx="4"/>
<text class="s mono" x="305" y="239" text-anchor="middle">tool result</text>
<path class="la dash" d="M240,234 H220 V146 H204" marker-end="url(#m621e)"/>
<text class="s m" x="20" y="272">inline rail adds latency; async rail only logs</text>
<text class="s wa" x="20" y="290">decide fail-open or fail-closed before launch</text>
</svg>
<figcaption>Checks sit at four points: input, output, tool arguments and tool results. Each one costs latency, so each one needs a budget, and every block is a metric.</figcaption>
</figure>

The security framing is the OWASP LLM Top 10 (https://genai.owasp.org/llm-top-10/): LLM01 prompt injection cannot be fully “solved” by a rail, so treat retrieved and tool content as untrusted data, and LLM10 unbounded consumption needs token caps, per-user rate limits, max output tokens, timeouts and circuit breakers.

## Dashboards: four panels that earn their space

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="Dashboard wireframe with four panels: p95 latency with TTFT and end to end lines, cost per day bars, judge score by prompt version showing a drop at v12, and error rate bars with a spike.">
<text class="h" x="20" y="22">A first dashboard</text>
<rect class="bx" x="20" y="36" width="230" height="120" rx="4"/>
<text class="s mono" x="32" y="54">p95 latency</text>
<path class="ln" d="M40,136 H236"/>
<path class="ln" d="M40,136 V66"/>
<path class="la" d="M40,120 L90,116 L140,110 L190,104 L230,100"/>
<path class="lw" d="M40,128 L90,118 L140,96 L190,84 L230,74"/>
<text class="s ac" x="44" y="150">TTFT</text>
<text class="s wa" x="100" y="150">E2E</text>
<rect class="bx" x="270" y="36" width="230" height="120" rx="4"/>
<text class="s mono" x="282" y="54">cost / day</text>
<path class="ln" d="M290,136 H486"/>
<rect class="bxa" x="300" y="110" width="22" height="26"/>
<rect class="bxa" x="340" y="104" width="22" height="32"/>
<rect class="bxa" x="380" y="96" width="22" height="40"/>
<rect class="bxa" x="420" y="88" width="22" height="48"/>
<rect class="bxw" x="460" y="76" width="22" height="60"/>
<text class="s wa" x="446" y="68">spike</text>
<rect class="bx" x="20" y="176" width="230" height="120" rx="4"/>
<text class="s mono" x="32" y="194">judge score by prompt version</text>
<path class="ln" d="M40,276 H236"/>
<path class="ln" d="M40,276 V206"/>
<text class="s m" x="70" y="292" text-anchor="middle">v10</text>
<text class="s m" x="130" y="292" text-anchor="middle">v11</text>
<text class="s m" x="190" y="292" text-anchor="middle">v12</text>
<path class="lo" d="M40,250 H70"/>
<path class="lo" d="M70,250 V232 H130"/>
<path class="lo" d="M130,232 V238 H190"/>
<path class="lo" d="M190,238 V262 H236"/>
<text class="s wa" x="196" y="222">drop</text>
<rect class="bx" x="270" y="176" width="230" height="120" rx="4"/>
<text class="s mono" x="282" y="194">errors by type</text>
<path class="ln" d="M290,276 H486"/>
<rect class="bx" x="306" y="252" width="24" height="24"/>
<rect class="bx" x="352" y="244" width="24" height="32"/>
<rect class="bxw" x="398" y="212" width="24" height="64"/>
<rect class="bx" x="444" y="256" width="24" height="20"/>
<text class="s m" x="318" y="292" text-anchor="middle">429</text>
<text class="s m" x="364" y="292" text-anchor="middle">5xx</text>
<text class="s m" x="410" y="292" text-anchor="middle">JSON</text>
<text class="s m" x="456" y="292" text-anchor="middle">timeout</text>
<text class="s m" x="20" y="320">each panel links to traces filtered by the failing version</text>
</svg>
<figcaption>Latency split, spend, quality by version and error types: four panels that each lead to an action, not a wall of metrics.</figcaption>
</figure>

## Alerting that survives

Alert on symptoms users feel, not on every metric:

- Error rate above a threshold for 5 minutes, or p99 latency above the SLO.
- Cost per hour above 2× the trailing week.
- Judge score for the **production** prompt version down more than a few points versus the previous version.
- Guardrail block spike, or provider 429s climbing.
- Queue depth or KV-cache saturation on a self-hosted engine.

Prefer SLO burn rate over raw thresholds: page only on symptoms, file tickets for saturation trends. Every alert should link to a dashboard already filtered to the failing version, and every alert should have an owner and a runbook.

## Maturity ladder

| Level | You have | You can answer |
|---|---|---|
| 0 | request logs | what happened to this request? |
| 1 | traces + latency/cost dashboards | where is the time and money going? |
| 2 | version tags + cost attribution | which change caused it? |
| 3 | online evals + SLO alerts | is quality dropping right now? |
| 4 | closed loop: traces → dataset → offline eval → release gate | did the fix actually help? |

## Anti-patterns

- Logging raw prompts and completions with PII to a third party, forever.
- Mean-only latency: no TTFT/TPOT split, so decode regressions hide.
- No version tags, so every metric change is unexplainable.
- Judging 100% of traffic with the biggest model: a large bill and a slow feedback loop.
- One alert per metric, then ignoring all of them.
- Blocking guardrails with no latency budget and no fail-mode decision.
- Trusting the judge without calibrating it against humans.

## Where to read more

- OpenTelemetry GenAI conventions: https://github.com/open-telemetry/semantic-conventions-genai
- Langfuse docs (data model, prompt management, evals, cost, masking, sampling): https://langfuse.com/docs
- LangSmith observability and online evals: https://docs.langchain.com/langsmith/observability-concepts, https://docs.langchain.com/langsmith/online-evaluations
- Arize Phoenix tracing: https://docs.arize.com/phoenix/tracing/concepts-tracing
- Datadog LLM observability: https://docs.datadoghq.com/llm_observability/
- vLLM production metrics: https://docs.vllm.ai/en/latest/usage/metrics.html
- Google SRE, Monitoring Distributed Systems: https://sre.google/sre-book/monitoring-distributed-systems/
- OWASP LLM Top 10: https://genai.owasp.org/llm-top-10/
- MT-Bench and LLM-as-a-judge biases: https://arxiv.org/abs/2306.05685
- Ragas faithfulness: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/
- Llama Guard: https://arxiv.org/abs/2312.06674
- NeMo Guardrails: https://docs.nvidia.com/nemo/guardrails/
- Anthropic prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- LiteLLM spend tracking: https://docs.litellm.ai/docs/proxy/cost_tracking
- OTel tail sampling: https://github.com/open-telemetry/opentelemetry-collector-contrib/blob/main/processor/tailsamplingprocessor/README.md
