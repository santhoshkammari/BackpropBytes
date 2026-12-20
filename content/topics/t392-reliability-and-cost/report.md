# 392 — Reliability & cost

**Part:** 10 Agents > Evaluation, Reliability & Safety > Reliability & cost
**Status:** done
**Started:** 2026-12-20
**Method:** Read primary sources (papers, vendor docs, SRE material) → notes → report

## The two meters

A chat model is judged on the quality of one answer. An agent is judged on three things: did it finish the task, how long did it take, and what did it cost. The same task can take 4 steps on one run and 40 on the next, and every step is a paid model call plus tool calls, so quality for an agent is a distribution, not a number.

The accuracy-only habit is a known measurement bug. *AI Agents That Matter* (https://arxiv.org/abs/2407.01502) shows that agent benchmarks focus narrowly on accuracy while ignoring cost and complexity, and argues that agents should be compared on the accuracy-cost frontier: an agent that is 20 times more expensive for one extra point is not "better". METR's work on task horizons (https://arxiv.org/abs/2503.14499) makes the same point from the capability side: the headline metric is the 50%-task-completion time horizon, the length of task a model finishes half the time. Their analysis finds progress on that metric is driven largely by greater reliability and the ability to adapt after mistakes, not only by raw reasoning.

So this topic splits into two linked questions:

- **Reliability:** what fraction of runs succeed, and how consistent is that fraction across repeats?
- **Cost and latency:** what does one success cost in tokens, dollars and seconds, including the failures and retries?

## Reliability compounds

If a task needs `n` steps and each step succeeds with probability `p`, the chance the whole task succeeds is about `p^n` when steps are independent:

- `0.99^20 ≈ 0.82`
- `0.95^20 ≈ 0.36`
- `0.90^20 ≈ 0.12`

<figure class="dg">
<svg viewBox="0 0 440 210" role="img" aria-label="Bar chart of end-to-end success after twenty steps: 82 percent at 99 percent per step, 36 percent at 95 percent, 12 percent at 90 percent.">
<text class="h" x="20" y="24">Success after 20 steps</text>
<text class="s m" x="20" y="44">per step</text>
<text class="s m" x="150" y="44">chance the whole task finishes</text>
<text class="s" x="20" y="72">99%</text>
<rect class="bxo" x="150" y="56" width="213" height="22" rx="4"/>
<text class="s mono" x="371" y="72">82%</text>
<text class="s" x="20" y="112">95%</text>
<rect class="bxw" x="150" y="96" width="93" height="22" rx="4"/>
<text class="s mono" x="251" y="112">36%</text>
<text class="s" x="20" y="152">90%</text>
<rect class="bx" x="150" y="136" width="32" height="22" rx="4"/>
<text class="s mono" x="190" y="152">12%</text>
<text class="s m" x="20" y="186">0.95^20 = 0.36</text>
<text class="s m" x="20" y="202">one slip in twenty steps loses two thirds of runs</text>
</svg>
<figcaption>End-to-end success falls fast with steps: at 95% per step, only about one run in three finishes twenty steps.</figcaption>
</figure>

The independence assumption is optimistic (errors cluster around hard steps), but the direction is real and the lesson survives: a small per-step gain is worth a lot end to end, and a single successful run proves almost nothing.

τ-bench (https://arxiv.org/abs/2406.12045) measured this on real tool-agent-user tasks. Even the best agent at the time (GPT-4o) solved under half the tasks, and when the same task was attempted eight times, the probability that all eight succeeded (pass^8) was below 25% in the retail domain. The paper's metric pair is the important idea:

- `pass@k`: at least one of `k` attempts succeeds. This rewards luck and extra samples.
- `pass^k`: all `k` attempts succeed. This rewards consistency, and it is what a user experiences.

METR's horizon result fits here too: the 50% success point for Claude 3.7 Sonnet was around 50 minutes of human task time at publication, with the horizon doubling roughly every seven months since 2019 (https://arxiv.org/abs/2503.14499). Reliability, not just capability, is what moves that number.

## Where agents fail

The MAST study (https://arxiv.org/abs/2503.13657) annotated traces of multi-agent LLM systems and found 14 failure modes in three categories:

1. **Specification and system design** — the task or the roles are underspecified, agents disobey the spec, or the workflow has a structural gap.
2. **Inter-agent misalignment** — agents duplicate work, ignore each other, or a conversation loses information that an earlier agent had.
3. **Task verification and termination** — the system stops early, never verifies the result, or loops without progress.

The authors report high agreement between annotators (Cohen's κ = 0.88), so these are recognizable failure shapes, not one team's opinion. For engineering, it helps to sort failures by the layer that owns the fix:

| Layer | Typical failure | Fix that belongs there |
|---|---|---|
| Model | Wrong tool arguments, claims success without evidence | Strict tool schemas, output validation, a verifier step |
| Tool / environment | Timeouts, 429s, 5xx, partial writes | Timeouts, bounded retries, idempotency, circuit breaker |
| Orchestration | Loops, lost state, premature stop | Step budget, checkpoints, explicit termination rules |
| Context | Long history, stale facts, context rot | Compaction, summaries, subagents, retrieval |

Retrying the model call does nothing for a wrong tool schema; adding a verifier does nothing for a flaky API. Match the fix to the layer.

## Measure a distribution, not a run

A reliability claim needs repeats and a stated spread. The minimum for an agent eval:

- Run each task `k` times (3 to 8), report mean success and `pass^k`, not one lucky run.
- Pin the model version and sampling settings; record them with the results.
- Don't assume the serving stack is reproducible. vLLM states that it does not guarantee reproducible outputs by default, for performance reasons; deterministic scheduling or batch invariance must be enabled explicitly (https://docs.vllm.ai/en/latest/usage/reproducibility.html). Small output differences can flip a judge's verdict.
- Score per step and per tool as well as per task, so a failure points at a layer.

Automated judges make large evals affordable, but they are not neutral. MT-Bench's judge study (https://arxiv.org/abs/2306.05685) found that strong LLM judges agree with human preferences more than 80% of the time, while still showing position bias, verbosity bias, and self-enhancement bias. Calibrate the judge on human-labelled examples, randomize answer order, and keep a held-out human check.

Useful metrics, and the trap each one hides:

| Metric | Question it answers | Trap |
|---|---|---|
| Task success, pass^k | Does it work every time? | One run hides variance |
| Steps and tool calls | Is it efficient? | More steps can mean retries, not work |
| Input / output / cached tokens | What does it cost? | Retries and judge calls are missed |
| TTFT, TPOT, p50 / p95 | How does it feel? | A mean hides the queueing tail |
| Cost per successful task | Can we afford it? | Cost per attempt looks better |
| Error rate per tool | Where does it break? | Aggregates hide one flaky tool |

## Retries: retry once, at one layer

Transient faults are normal in distributed systems: a timeout, a rate limit, a momentary 5xx. The standard remedy is the Retry pattern (https://learn.microsoft.com/en-us/azure/architecture/patterns/retry), but only for transient errors. A malformed request or a validation error will fail the same way forever.

Backoff must grow and must be randomized:

```python
delay = random.uniform(0, min(cap, base * 2 ** attempt))  # full jitter
```

AWS's builders' library (https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) explains why: without jitter, clients that failed together retry together and re-create the spike that caused the failure. The experiments in "Exponential Backoff and Jitter" (https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) show full jitter doing best under contention, cutting total calls by more than half with 100 contending clients compared with no jitter.

The non-obvious danger is multiplication. Retries at several layers of one stack compound:

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="Retries multiply down the stack: one user request, three worker attempts, each with three SDK attempts, each with three API attempts, giving up to 27 calls.">
<defs><marker id="t392ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Retries multiply across layers</text>
<rect class="bxa" x="120" y="40" width="200" height="34" rx="6"/>
<text class="s" x="220" y="62" text-anchor="middle">1 user request</text>
<path class="ln" d="M220,74 V96" marker-end="url(#t392ra)"/>
<rect class="bx" x="120" y="96" width="200" height="34" rx="6"/>
<text class="s" x="220" y="118" text-anchor="middle">worker retries</text>
<text class="s mono" x="336" y="118">x3</text>
<path class="ln" d="M220,130 V152" marker-end="url(#t392ra)"/>
<rect class="bx" x="120" y="152" width="200" height="34" rx="6"/>
<text class="s" x="220" y="174" text-anchor="middle">SDK retries</text>
<text class="s mono" x="336" y="174">x3</text>
<path class="ln" d="M220,186 V208" marker-end="url(#t392ra)"/>
<rect class="bxw" x="120" y="208" width="200" height="34" rx="6"/>
<text class="s" x="220" y="230" text-anchor="middle">API or tool retries</text>
<text class="s mono" x="336" y="230">x3</text>
<text class="s mono ok" x="120" y="270">3 x 3 x 3 = 27 calls for one request</text>
</svg>
<figcaption>Each layer multiplies the one below it. Three attempts at three layers is 27 calls; five layers is 243.</figcaption>
</figure>

Concrete numbers from practitioners:

- AWS: with 3 attempts at each of 5 layers, one request can become `3^5 = 243` attempts (https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/).
- Google SRE: 4 attempts across 3 layers is `4^3 = 64` attempts, a classic retry amplification story in cascading failures (https://sre.google/sre-book/addressing-cascading-failures/).
- OpenAI: the SDK retries twice by default (3 attempts total), so a worker that also retries 3 times can send 9 requests for one job (https://platform.openai.com/docs/guides/rate-limits). The docs also say to honor the `Retry-After` header.

The SRE guidance is to retry at one layer only, use randomized exponential backoff, set retry budgets (cap retries as a fraction of traffic), and propagate deadlines so a request that is already too old is not retried. During an outage, retries are a load amplifier; the point of a budget is to stop amplifying.

## Circuit breakers, idempotency, and durable state

Two more pieces complete the failure handling.

**Idempotency.** Retrying a call that has a side effect can send the email twice, open two PRs, or charge the card twice. Stripe's idempotency keys (https://docs.stripe.com/api/idempotent_requests) make retries safe: the client sends the same key, and a repeat returns the saved response instead of repeating the operation (keys are kept for 24 hours). Every side-effecting tool should take an idempotency key, or should not be retried automatically.

**Circuit breaker.** The pattern (https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker) stops calling a dependency that is clearly failing, so it can recover and the caller fails fast instead of waiting on timeouts.

<figure class="dg">
<svg viewBox="0 0 460 210" role="img" aria-label="Circuit breaker states: closed passes calls, open fails fast, half-open allows one probe; a failed probe returns to open, a successful one closes the circuit.">
<defs><marker id="t392ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Circuit breaker</text>
<rect class="bxo" x="20" y="70" width="120" height="44" rx="6"/>
<text class="s" x="80" y="88" text-anchor="middle">closed</text>
<text class="s m" x="80" y="104" text-anchor="middle">calls pass</text>
<path class="ln" d="M140,92 H170" marker-end="url(#t392ba)"/>
<text class="s m" x="155" y="84" text-anchor="middle">failures</text>
<rect class="bxw" x="170" y="70" width="120" height="44" rx="6"/>
<text class="s" x="230" y="88" text-anchor="middle">open</text>
<text class="s m" x="230" y="104" text-anchor="middle">fail fast</text>
<path class="ln" d="M290,92 H320" marker-end="url(#t392ba)"/>
<text class="s m" x="305" y="84" text-anchor="middle">cooldown</text>
<rect class="bxa" x="320" y="70" width="120" height="44" rx="6"/>
<text class="s" x="380" y="88" text-anchor="middle">half-open</text>
<text class="s m" x="380" y="104" text-anchor="middle">one probe</text>
<path class="ln dash" d="M380,114 C380,160 230,160 230,114" marker-end="url(#t392ba)"/>
<text class="s m" x="305" y="160" text-anchor="middle">probe fails</text>
<path class="ln dash" d="M380,70 C380,28 80,28 80,70" marker-end="url(#t392ba)"/>
<text class="s m" x="230" y="32" text-anchor="middle">probe ok</text>
</svg>
<figcaption>Three states: normal calls, fail fast while the dependency is sick, then a single probe decides whether to close again.</figcaption>
</figure>

**Durable state.** A long agent that loses its state halfway has to start over, which doubles cost and can repeat side effects. The unit of recovery should be the step, not the run. Temporal does this with a durable Event History and replay of workflow code (https://docs.temporal.io/evaluate/understanding-temporal); LangGraph persists graph state with checkpointers (thread-scoped) and cross-thread memory with stores (https://docs.langchain.com/oss/python/langgraph/persistence). Anthropic's multi-agent research system likewise resumes from checkpoints and uses rainbow deployments so shipping code does not kill running agents (https://www.anthropic.com/engineering/multi-agent-research-system).

For irreversible actions, add a human gate. Guardrails frameworks (for example the OpenAI Agents SDK: https://openai.github.io/openai-agents-python/) validate inputs and outputs and can pause the run for approval. Checkpoint plus idempotency turns "retry the whole run" into "resume one step safely".

## Observe every step

You cannot fix a failure you cannot see. The unit of observability for agents is the trace: a tree of spans where an agent run contains model calls, tool calls and sub-agents. Each span should carry input, output, model and version, token counts, latency, cost, error type, and retry count.

- OpenTelemetry's GenAI semantic conventions standardize the span and metric names for model and agent calls (https://github.com/open-telemetry/semantic-conventions-genai).
- Langfuse and similar tools store and display these traces, capturing the exact prompt, response, token usage, latency and tool steps (https://langfuse.com/docs/observability/overview).
- AgentOps (https://arxiv.org/abs/2411.05285) lays out the observability concerns across an agent's lifecycle, including evaluation and safety, not just logs.

Alert on the few numbers that matter: success rate, p95 latency, cost per task, retry rate, tool error rate, and prompt tokens per step (a growing context is a cost leak). Traces are also the raw material for evals: label the failures, turn them into regression cases, and re-run them after every prompt or model change.

## Cost: tokens, cached tokens, and the multiplier of agents

Token usage is the dominant cost driver of an agent, and it grows with every step because each model call resends the conversation, the tool definitions, and any retrieved documents.

<figure class="dg">
<svg viewBox="0 0 460 190" role="img" aria-label="Tokens per task for the same model: a chat turn is 1 times, an agent about 4 times, a multi-agent system about 15 times.">
<text class="h" x="20" y="24">Tokens per task, same model</text>
<text class="s" x="20" y="64">chat turn</text>
<rect class="bx" x="130" y="50" width="15" height="22" rx="4"/>
<text class="s mono" x="153" y="66">1x</text>
<text class="s" x="20" y="104">agent</text>
<rect class="bxa" x="130" y="90" width="59" height="22" rx="4"/>
<text class="s mono" x="197" y="106">about 4x</text>
<text class="s" x="20" y="144">multi-agent</text>
<rect class="bxw" x="130" y="130" width="220" height="22" rx="4"/>
<text class="s mono" x="358" y="146">about 15x</text>
<text class="s m" x="20" y="176">Anthropic Research: agents 4x chat tokens, multi-agent 15x.</text>
</svg>
<figcaption>Same model, same task family: more agents and more steps mean more tokens. Anthropic measured about 4x for agents and 15x for multi-agent systems versus chat.</figcaption>
</figure>

Anthropic's production numbers for its research system: agents use about 4 times the tokens of chat interactions, and multi-agent systems about 15 times (https://www.anthropic.com/engineering/multi-agent-research-system). The same post notes that token usage alone explains 80% of the variance in BrowseComp performance: the extra tokens buy real capability, but only when they buy real work.

Then price it:

- **Input vs output.** Output tokens cost several times more than input, and an agent's input is the big, repeated part. Claude Sonnet 5.5 is $2 per million input tokens and $10 per million output, a 5× ratio (https://platform.claude.com/docs/en/about-claude/pricing).
- **Caching.** Reusing a stable prefix is the single biggest lever on input cost. Anthropic charges 1.25× the input price to write a cache entry with a 5-minute lifetime (2× for the 1-hour option) and 0.025× to 0.1× to read it, depending on the model (0.1× for most) (https://platform.claude.com/docs/en/build-with-claude/prompt-caching). OpenAI's cached input is discounted up to 95% (https://platform.openai.com/docs/guides/prompt-caching). Self-hosted vLLM does the same with automatic prefix caching, reusing the longest cached block-aligned prefix; it cuts prefill only, not decode (https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html).
- **Batch APIs.** When the user can wait, both major APIs charge 50% for asynchronous batches: OpenAI's Batch API with a 24-hour window (https://platform.openai.com/docs/guides/batch) and Anthropic's Message Batches (https://platform.claude.com/docs/en/build-with-claude/batch-processing).
- **Hidden calls.** Judge models, embeddings, retries, and tool/API fees are part of the bill. Count them in the same ledger.

Finally, the denominator matters: **cost per successful task**, not cost per attempt. A model that is half the price but fails 40% of the time is often the more expensive choice.

## Latency: TTFT, TPOT, and the queue

Latency for an LLM request splits into two phases:

- **TTFT (time to first token):** queueing plus prefill. This is what a user waits for before anything appears.
- **TPOT (time per output token):** the average cost of each token after the first. vLLM defines `TPOT = (e2e − TTFT) / (output tokens − 1)` (https://docs.vllm.ai/en/latest/design/metrics.html); the inter-token latency (ITL) is the same idea measured per gap.

<figure class="dg">
<svg viewBox="0 0 520 200" role="img" aria-label="Timeline of one request: queue, then prefill, then the first token, then decoding N tokens. Time to first token covers queue and prefill; each later token costs one TPOT.">
<text class="h" x="20" y="24">Where one request spends its time</text>
<rect class="bxw" x="30" y="70" width="110" height="36"/>
<text class="s" x="85" y="92" text-anchor="middle">queue</text>
<rect class="bxa" x="140" y="70" width="120" height="36"/>
<text class="s" x="200" y="92" text-anchor="middle">prefill</text>
<rect class="bx" x="260" y="70" width="210" height="36"/>
<text class="s" x="365" y="92" text-anchor="middle">decode: one token at a time</text>
<path class="ln" d="M260,58 V122"/>
<text class="s ok" x="260" y="50" text-anchor="middle">first token</text>
<path class="gr" d="M30,138 H260"/>
<text class="s" x="145" y="156" text-anchor="middle">TTFT = queue + prefill</text>
<path class="gr" d="M260,138 H470"/>
<text class="s" x="365" y="156" text-anchor="middle">N - 1 gaps of TPOT</text>
<text class="s m" x="20" y="186">TPOT = (end-to-end - TTFT) / (N - 1)</text>
</svg>
<figcaption>TTFT is what the user waits for before any text appears; TPOT is the cost of each further token. Streaming makes TTFT the perceived latency.</figcaption>
</figure>

Queueing is where latency surprises come from. Little's law says `L = λW`: the average number of requests in the system equals arrival rate times time in system (https://en.wikipedia.org/wiki/Little%27s_law). At 20 requests/second and 3 seconds each, 60 requests are in flight on average. As utilization approaches 100%, wait grows much faster than load: for a single queue the average wait scales with `ρ/(1−ρ)`, so going from 50% to 90% utilization multiplies waits by about 9. That is why p95 latency collapses suddenly under traffic spikes while the mean looks fine.

Serving-side levers, with what they actually buy:

- **Continuous batching** keeps the GPU busy across requests and raises throughput by an order of magnitude (Databricks reports 10-20× over naive dynamic batching: https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices). Throughput, not the latency of one request.
- **PagedAttention** removes KV-cache fragmentation and gives 2-4× throughput at the same latency (https://arxiv.org/abs/2309.06180).
- **Speculative decoding** drafts several tokens with a small model and verifies them with the big one, giving 2-3× faster decoding on T5-XXL with unchanged outputs (https://arxiv.org/abs/2211.17192).
- **Prefix caching** removes repeated prefill for shared prefixes, so it cuts TTFT and cost, not decode speed (https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html).
- **Streaming** does not make the model faster; it makes the wait visible, so perceived latency becomes TTFT.

Agent-level latency is mostly serial steps. Thirty steps at 2 seconds each is a minute before any tool time. Anthropic reports that letting the research agent call tools in parallel cut research time by up to 90% on complex queries (https://www.anthropic.com/engineering/multi-agent-research-system). The other levers are fewer steps, a smaller model for easy steps, and routing.

## Controls that actually save money or time

- **Route or cascade.** Send easy requests to a cheap model and escalate only when a check fails. FrugalGPT reports matching the best model with up to 98% lower cost (https://arxiv.org/abs/2305.05176); RouteLLM reports over 2× cost reduction at comparable quality (https://arxiv.org/abs/2406.18665). Routers such as LiteLLM (https://docs.litellm.ai/docs/routing) and OpenRouter (https://openrouter.ai/docs/guides/routing/provider-selection) do this on price, latency and reliability, with caps like `max_price` and fallbacks.
- **Cache the stable prefix.** System prompt, tools, documents: order them so the prefix never changes (see the caching docs above).
- **Batch what can wait.** 50% off for asynchronous work.
- **Spend samples only where you can verify.** Self-consistency (majority vote over sampled reasoning paths) lifted GSM8K by 17.9 points over greedy chain-of-thought, at k× the cost (https://arxiv.org/abs/2203.11171). Repeated sampling scales coverage log-linearly: on SWE-bench Lite, 250 samples lifted the solved fraction from 15.9% to 56% (https://arxiv.org/abs/2407.21787). But without an automatic verifier, majority voting and reward models plateau: the samples get more expensive faster than selection gets better. Pay for tests or a verifier before paying for blind samples.
- **Cap everything.** Max steps, max output tokens, max dollars per task, max concurrent runs, per-tenant quotas, and a kill switch.
- **Keep context small.** Compaction, structured notes, and subagents that return a short summary (Anthropic's context-engineering guidance describes subagents returning roughly 1,000 to 2,000 tokens) reduce both cost and context rot (https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents).
- **Parallelize when latency-bound, batch when cost-bound.** They are opposite optimizations.

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="Cascade flow: a query goes to the cheap model, then a check; if it passes the answer is returned, if it fails the query goes to the strong model.">
<defs><marker id="t392fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Cascade: pay for the big model only when needed</text>
<rect class="bxa" x="140" y="36" width="160" height="32" rx="6"/>
<text class="s" x="220" y="57" text-anchor="middle">query</text>
<path class="ln" d="M220,68 V86" marker-end="url(#t392fa)"/>
<rect class="bx" x="140" y="86" width="160" height="32" rx="6"/>
<text class="s" x="220" y="107" text-anchor="middle">cheap model</text>
<path class="ln" d="M220,118 V136" marker-end="url(#t392fa)"/>
<rect class="bx" x="140" y="136" width="160" height="32" rx="6"/>
<text class="s" x="220" y="157" text-anchor="middle">check answer</text>
<path class="ln" d="M140,152 H80 V190" marker-end="url(#t392fa)"/>
<text class="s m" x="84" y="146">pass</text>
<rect class="bxo" x="20" y="190" width="140" height="32" rx="6"/>
<text class="s" x="90" y="211" text-anchor="middle">return it</text>
<path class="ln" d="M300,152 H360 V190" marker-end="url(#t392fa)"/>
<text class="s m" x="330" y="146">fail</text>
<rect class="bxw" x="280" y="190" width="140" height="32" rx="6"/>
<text class="s" x="350" y="211" text-anchor="middle">strong model</text>
<text class="s m" x="20" y="244">FrugalGPT: up to 98% lower cost at matched quality.</text>
</svg>
<figcaption>A cascade pays the cheap model on every request and the strong model only on the ones that fail the check.</figcaption>
</figure>

## Set a target: SLO and error budget

Before optimizing, write the target down: for example, "95% of tasks succeed, p95 latency under 60 seconds, cost under $0.10 per successful task". An SLO turns a vague wish into a test.

Google SRE's error-budget idea (https://sre.google/sre-book/embracing-risk/) is the right frame for agents too: 100% reliability is the wrong target, because the last nine is far more expensive than it is valuable. An error budget makes the trade explicit: at 99.9% availability you may spend 8.76 hours of downtime per year; at 99.99%, only 52.56 minutes. Spend the budget deliberately on launches and experiments, and stop shipping when it is gone.

Quality, latency and cost form a triangle. Moving one moves another: more samples raise quality and cost, caching lowers cost and TTFT but needs a stable prefix, a bigger model lowers steps but raises price per token, parallelism cuts latency but raises burst load. The engineering job is to pick the point on the surface that fits the product, then measure all three axes of that point.

## Defaults that hold up

- Timeout every model and tool call; propagate a deadline through the whole run.
- Retry transient errors only, at one layer, with capped exponential backoff and full jitter.
- Put an idempotency key on every side-effecting tool.
- Add a circuit breaker and a fallback for each external dependency.
- Checkpoint after every step and resume from the last good state.
- Trace every step with tokens, cost, latency and error, and feed failures into a regression eval.
- Report `pass^k`, p95 latency and cost per successful task, not a single run and a mean.
- Cache stable prefixes; batch what can wait; stream what cannot.
- Set step, token, and dollar budgets per task and per tenant, with a kill switch.
- Verify the final artifact before the agent claims success. A plausible answer is not evidence.
