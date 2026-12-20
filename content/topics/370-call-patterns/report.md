# 370 — Call patterns

**Part:** 10 Agents > Tool Use — Function Calling & Protocols > Call patterns
**Status:** done
**Started:** 2026-12-20
**Method:** Read the provider docs for the call shapes -> split one-turn from many-turn patterns -> check each claim against a primary source -> grow the report

## What we are looking at

Function calling has a small vocabulary: the host declares tools, the model emits a call, the host runs code, the result goes back. Topic 369 covered one exchange. This topic is about the shapes the exchange takes once there is more than one call: several calls in one turn (**parallel**), calls that depend on earlier results (**chaining**), and what the loop does when a call fails (**error handling**). These three patterns are what an "agent loop" is made of; an agent framework is mostly bookkeeping around them.

## The two axes

Every call pattern is a point on two independent axes:

- **Within one assistant turn:** how many calls does the model emit? 0 (a text answer), 1, or N. N calls in one message is *parallel function calling*.
- **Across turns:** does call k+1 depend on the result of call k? If yes you have a *chain*, and the chain lives in the message list, not in the model.

A real run mixes them: fan out three reads, chain a write on one result, retry a rate-limited call, fan in, then answer. The rest of this note takes each pattern, then combines them.

## Pattern 1: the single call

The baseline: the model emits one call, the host runs it, the result returns as a tool message, the model answers. This is the hello world of function calling (the canonical OpenAI example is `get_weather`).

```
user:      What's the weather in Paris?
assistant: tool_call get_weather({"city": "Paris"})
tool:      {"temp_c": 18, "rain": true}
assistant: It's 18 °C and raining in Paris.
```

Everything below is this exchange repeated or multiplied. The single call is also the unit of the other patterns: parallel is N of them in one turn, a chain is them in sequence.

## Pattern 2: parallel calls (fan-out / fan-in)

### What it is

The model emits several tool calls in one assistant message, usually for independent work: read three files, search two sources, check two APIs. The host may dispatch them concurrently and return all results together. This is *fan-out* (many calls) then *fan-in* (one result message).

OpenAI introduced parallel function calling at DevDay on 6 November 2023, with `gpt-4-1106-preview` and `gpt-3.5-turbo-1106` ([OpenAI, "New models and developer products announced at DevDay"](https://openai.com/index/new-models-and-developer-products-announced-at-devday)). It is now the default behavior on all three major APIs.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="One assistant turn emits three independent tool calls: read file, search and fetch url. They run at the same time, and all three results go back in a single message, each matched by its call id.">
<defs><marker id="p370f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p370f1n" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One turn, three independent calls</text>
<rect class="bxa" x="140" y="34" width="200" height="40" rx="6"/>
<text x="240" y="59" text-anchor="middle">assistant message</text>
<path class="la" d="M240,74 V86 H90 V100" marker-end="url(#p370f1a)"/>
<path class="la" d="M240,74 V100" marker-end="url(#p370f1a)"/>
<path class="la" d="M240,74 V86 H390 V100" marker-end="url(#p370f1a)"/>
<rect class="bx" x="30" y="100" width="120" height="44" rx="5"/>
<text class="s mono" x="90" y="127" text-anchor="middle">read file</text>
<rect class="bx" x="180" y="100" width="120" height="44" rx="5"/>
<text class="s mono" x="240" y="127" text-anchor="middle">search</text>
<rect class="bx" x="330" y="100" width="120" height="44" rx="5"/>
<text class="s mono" x="390" y="127" text-anchor="middle">fetch url</text>
<path class="ln" d="M90,144 V180" marker-end="url(#p370f1n)"/>
<path class="ln" d="M240,144 V180" marker-end="url(#p370f1n)"/>
<path class="ln" d="M390,144 V180" marker-end="url(#p370f1n)"/>
<rect class="bx" x="30" y="180" width="120" height="40" rx="5"/>
<text class="s mono" x="90" y="197" text-anchor="middle">result A</text>
<text class="s m" x="90" y="212" text-anchor="middle">id a1</text>
<rect class="bx" x="180" y="180" width="120" height="40" rx="5"/>
<text class="s mono" x="240" y="197" text-anchor="middle">result B</text>
<text class="s m" x="240" y="212" text-anchor="middle">id a2</text>
<rect class="bx" x="330" y="180" width="120" height="40" rx="5"/>
<text class="s mono" x="390" y="197" text-anchor="middle">result C</text>
<text class="s m" x="390" y="212" text-anchor="middle">id a3</text>
<path class="ln" d="M90,220 V250" marker-end="url(#p370f1n)"/>
<path class="ln" d="M240,220 V250" marker-end="url(#p370f1n)"/>
<path class="ln" d="M390,220 V250" marker-end="url(#p370f1n)"/>
<rect class="bxo" x="60" y="250" width="360" height="44" rx="6"/>
<text x="240" y="270" text-anchor="middle">one message: all three results</text>
<text class="s m" x="240" y="286" text-anchor="middle">each matched by its call id</text>
<text class="s m" x="20" y="320">dispatch concurrently; cap the fan-out</text>
</svg>
<figcaption>Calls made in one turn are independent by construction, so they can run at once; the results still go back as one message keyed by id.</figcaption>
</figure>

### The provider mechanics

The semantics are shared; the switches differ:

- **OpenAI** (Chat Completions and Responses): `parallel_tool_calls` defaults to `true`. Setting it to `false` "ensures the model makes zero or one tool call" per turn ([function calling guide](https://developers.openai.com/api/docs/guides/function-calling)). Each call has an `id`, and the host replies with one tool message per call carrying `tool_call_id`.
- **Anthropic Messages:** parallel tool use is on by default; the assistant message can hold several `tool_use` blocks. It is disabled per request with `disable_parallel_tool_use` inside `tool_choice` ([parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)).
- **Gemini:** the response may contain several `functionCall` parts. All matching `functionResponse` parts must go back in a **single `Content`**, in the order the calls were made ([Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling), [Vertex/Cloud docs](https://docs.cloud.google.com/gemini/platform/models/tools/function-calling)). Gemini 3 and later match responses to calls by `id`; earlier models match by name and order, which is why call order matters there.

### Pairing results with calls

The calls in one turn are *unordered*: the model may emit them in any order, and nothing guarantees the host finishes them in that order. The only stable key is the call id (`call_id`, `tool_call_id`, `tool_use_id`, or the Gemini `id`). Rules that follow:

- Return **exactly one result per call** and **every call gets a result**. APIs reject mismatched pairs.
- Never match by position, except where a provider explicitly requires order (Gemini: all responses in one `Content`, in call order).
- Anthropic requires all `tool_result` blocks in a **single user message** that immediately follows the assistant's `tool_use` message, before any text, each with its `tool_use_id` ([handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)).
- If a call fails, still return a result for it, marked as an error (see Pattern 4). Dropping it breaks the pairing.

### Dispatch and fan-in

On the host side, parallel calls are a small scheduler:

```python
async def run_all(calls, limit=8):
    sem = asyncio.Semaphore(limit)
    async def one(c):
        async with sem:
            try:
                return ToolResult(c.id, await run_tool(c))
            except ToolError as e:
                return ToolResult(c.id, str(e), is_error=True)
    return await asyncio.gather(*(one(c) for c in calls))
```

Three details matter:

1. **Cap concurrency.** A fan-out of twenty calls can trip per-minute rate limits or exhaust a connection pool; the provider answers 429 and the whole batch slows down. A semaphore of 4-8 is a sane default.
2. **Dedupe the batch.** Models sometimes emit the same `(tool, args)` twice in one turn; run it once and copy the result.
3. **Keep partial failures.** Return the successes and the errors together; the model can work with two of three results. Never throw away the good results because one call raised.

### When not to parallelize

- **Hidden dependencies.** If B needs A's output, the model cannot know it while writing both calls in one turn: it will invent B's argument. The right shape is a chain (Pattern 3). A prompt like "first find the file, then read it" should not be forced into one turn.
- **Side effects on shared state.** Two writes to the same record, or two calls that consume a nonrenewable resource, change meaning when reordered. Serialize them, or make each idempotent.
- **Interactive or costly tools.** A call that asks a human, spends money, or takes minutes is a poor candidate for blind fan-out.

### Latency

The point of parallel calls is wall-clock time: three independent calls of one second take about three seconds in sequence and about one second at once.

<figure class="dg">
<svg viewBox="0 0 480 170" role="img" aria-label="Three independent calls of one second each. Run one after another they take about three seconds; run at once they take about one second.">
<text class="h" x="20" y="22">Same three calls, two schedules</text>
<text class="s m" x="20" y="55">one by one</text>
<rect class="bx" x="110" y="38" width="100" height="30"/>
<text class="s mono" x="160" y="58" text-anchor="middle">call 1</text>
<rect class="bx" x="210" y="38" width="100" height="30"/>
<text class="s mono" x="260" y="58" text-anchor="middle">call 2</text>
<rect class="bx" x="310" y="38" width="100" height="30"/>
<text class="s mono" x="360" y="58" text-anchor="middle">call 3</text>
<text class="s wa" x="430" y="58">~3 s</text>
<text class="s m" x="20" y="112">at once</text>
<rect class="bxa" x="110" y="86" width="100" height="9"/>
<rect class="bxa" x="110" y="99" width="100" height="9"/>
<rect class="bxa" x="110" y="112" width="100" height="9"/>
<text class="s mono" x="100" y="94" text-anchor="end">c1</text>
<text class="s mono" x="100" y="107" text-anchor="end">c2</text>
<text class="s mono" x="100" y="120" text-anchor="end">c3</text>
<text class="s ok" x="230" y="112">~1 s</text>
<text class="s m" x="20" y="155">same scale: 1 s = 100 px, assuming equal and independent calls</text>
</svg>
<figcaption>Parallel calls do not make a single call faster; they overlap independent waits, so the batch costs the slowest call, not the sum.</figcaption>
</figure>

## Pattern 3: chaining (sequential, dependent calls)

### What it is

Call A -> observe result A -> call B with A's output -> observe -> ... -> final answer. Each step is a turn, because the model must *see* the observation before it can write the next call. Gemini's docs call this **compositional function calling** and use exactly this example: get the current location, then get the weather for that location. Anthropic's docs note that dependent calls necessarily happen across separate turns, unlike parallel calls in one turn.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A chain over three turns. Turn one calls get_location and gets Paris. Turn two calls get_weather with Paris and gets 18 degrees and rain. Turn three writes the final answer.">
<defs><marker id="p370f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p370f2n" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A chain: each call feeds the next</text>
<text class="s m" x="20" y="55">turn 1</text>
<rect class="bxa" x="90" y="38" width="220" height="34" rx="5"/>
<text class="s mono" x="200" y="59" text-anchor="middle">get_location()</text>
<rect class="bx" x="340" y="38" width="120" height="34" rx="5"/>
<text class="s mono" x="400" y="59" text-anchor="middle">"Paris"</text>
<path class="ln" d="M310,55 H340" marker-end="url(#p370f2n)"/>
<path class="la" d="M400,72 V96 H200 V112" marker-end="url(#p370f2a)"/>
<text class="s m" x="20" y="130">turn 2</text>
<rect class="bxa" x="90" y="112" width="220" height="34" rx="5"/>
<text class="s mono" x="200" y="133" text-anchor="middle">get_weather("Paris")</text>
<rect class="bx" x="340" y="112" width="120" height="34" rx="5"/>
<text class="s mono" x="400" y="133" text-anchor="middle">"18 °C, rain"</text>
<path class="ln" d="M310,129 H340" marker-end="url(#p370f2n)"/>
<path class="la" d="M400,146 V170 H200 V186" marker-end="url(#p370f2a)"/>
<text class="s m" x="20" y="204">turn 3</text>
<rect class="bxo" x="90" y="186" width="220" height="34" rx="5"/>
<text class="mono" x="200" y="207" text-anchor="middle">final answer</text>
<text class="s m" x="20" y="252">the model writes call 2 only after it sees result 1</text>
<text class="s m" x="20" y="272">every turn appends to the message list</text>
<text class="s m" x="20" y="292">so the chain is state in context, not in the model</text>
</svg>
<figcaption>A dependent call cannot be written in the same turn as the call it depends on: the model needs the first result in context before it can form the second argument.</figcaption>
</figure>

### ReAct: the same shape with reasoning

ReAct interleaves **Thought -> Action -> Observation** and lets the next thought condition on the observation ([Yao et al., arXiv:2210.03629](https://arxiv.org/abs/2210.03629)). A tool chain is ReAct with typed actions: the "Action" is a function call, the "Observation" is its result. The reason it works is the same reason chaining works: each step is generated with the previous step's outcome in context, so errors and new facts can change the plan.

### The loop

Every agent framework implements some version of this:

```python
messages = [system, user]
for step in range(MAX_STEPS):
    resp = llm(messages, tools)
    if not resp.tool_calls:
        return resp.text
    results = run_all(resp.tool_calls)          # parallel within the turn
    messages.append(resp.message)               # the calls themselves
    messages += [tool_msg(r.call_id, r.output) for r in results]
raise StepLimit("no final answer")
```

The loop is deliberately dumb: the intelligence is in the model's choice of call, and the loop's job is to keep the transcript consistent and bounded.

### Rules that keep a chain sane

- **Pair every call with a result.** The transcript alternates assistant tool-call messages and tool-result messages; a missing result is a protocol error.
- **Bound it.** `MAX_STEPS`, a wall-clock deadline, and a token/cost budget. The Responses API exposes `max_tool_calls` to cap tool calls in one response. An unbounded loop is an unbounded bill.
- **Detect no-progress.** If the same `(tool, args)` comes back twice with the same result, the chain is stuck: inject a message ("that call already failed; change the arguments or stop") or break.
- **Fold always-sequential tools.** If the model always calls A then B, make one tool that does A and B in code. Fewer round trips, less latency, fewer chances to drift between the calls.
- **Summarize old observations.** The chain's state is the message list, so a long chain fills the context (topic 376). Truncate or summarize old tool outputs, keeping the recent ones verbatim.
- **Stream arguments carefully.** With streaming, a call's arguments arrive as JSON fragments; accumulate until the call is complete, then execute. Never dispatch half a JSON object.

## Pattern 4: error handling

### Three sources of failure

1. **The model:** malformed JSON, unknown tool name, missing or wrong arguments, arguments that violate the schema.
2. **The tool or host:** exception, timeout, 4xx/5xx from a downstream API, rate limit, permission denied, empty result.
3. **The protocol or transport:** invalid request to the provider (unpaired tool result, bad role order), JSON-RPC error, dropped connection.

The responses differ: (1) is fixable by the model if it sees a clear message, (2) is partly fixable by the model and partly by retrying, (3) is a bug in your client and usually should not be retried blindly.

### Protocol errors vs tool execution errors

MCP makes the distinction explicit: **protocol errors** are JSON-RPC `error` responses for things like an unknown tool or invalid arguments at the protocol level, while **tool execution errors** are reported inside the result with `isError: true` and text meant for the model, e.g. a validation message it can act on ([MCP tools spec](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)). The same split applies outside MCP:

- Protocol error -> fix the client or the request; the model usually cannot.
- Tool execution error -> hand it to the model as a *marked* result; the model may retry, fix the arguments, or choose another tool.

### Return the error to the model, marked

Do not raise out of the loop and kill the run for an ordinary tool failure, and never return an error string as a normal successful result: the model will treat "Error: city not found" as data and may answer as if it worked.

- **Anthropic:** `tool_result` with `is_error: true`. The docs ask for actionable text, e.g. "Rate limit exceeded. Retry after 60 seconds." rather than a bare stack trace, and warn that Claude may retry the tool, so the loop must cap retries ([handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)).
- **OpenAI:** the tool message carries the error text; the model decides what to do next.
- **Gemini:** the error goes in the `functionResponse.response` object; keep one consistent shape (e.g. `{"error": "..."}`) so the model learns to read it.
- **MCP:** `isError: true` in the result content.

Keep the message short and instructive: what failed, why, and what to try. A 400-line traceback is context waste.

### Retry policy

Retries belong to the host, not the model, for transient failures:

- **Retry only transient errors:** 429, 500/502/503/504, timeouts, connection resets. Never 400/401/403/404/422; those will fail identically.
- **Honor `Retry-After`** when the server sends it.
- **Exponential backoff with jitter.** Full jitter is `sleep = random(0, min(cap, base * 2**attempt))`; jitter prevents a fleet of clients from retrying in lockstep after an outage ([AWS Architecture Blog](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)).
- **Cap attempts and total time** (e.g. 3 tries or 30 s), then give up and report.
- **Do not stack retries blindly.** The official OpenAI SDKs already retry twice by default (`max_retries=2`) with exponential backoff; your own retry on top multiplies the attempts.

### Idempotency

A retry repeats a request. For reads that is harmless; for writes it can duplicate the effect: two charges, two emails, two rows. The fix is an **idempotency key**: the client sends the same key on every retry and the server returns the first result instead of doing the work twice ([Stripe idempotent requests](https://docs.stripe.com/api/idempotent_requests)). If the tool cannot take a key, make it idempotent another way (upsert by id, check-before-write) or do not retry it.

### Bound the repair loop

Feeding errors back to the model creates a second loop that also needs bounds:

- Max repair attempts per call (e.g. 2) and max steps overall.
- If the model repeats the identical failing call, stop retrying and say so.
- Distinguish "the model asked wrong" (repair helps) from "the tool is down" (retrying forever does not).

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Error flow. A tool call fails. If the error is transient (429, 5xx, timeout), retry with backoff and jitter up to three times. If it is not transient, or retries run out, return is_error to the model, which can repair the arguments or stop.">
<defs><marker id="p370f4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What to do when a call fails</text>
<rect class="bxw" x="150" y="34" width="180" height="34" rx="5"/>
<text x="240" y="56" text-anchor="middle">tool call fails</text>
<path class="ln" d="M240,68 V94" marker-end="url(#p370f4a)"/>
<rect class="bxa" x="90" y="94" width="300" height="38" rx="5"/>
<text class="s mono" x="240" y="118" text-anchor="middle">transient? 429 / 5xx / timeout</text>
<path class="ln" d="M180,132 V164" marker-end="url(#p370f4a)"/>
<path class="ln" d="M300,132 V164" marker-end="url(#p370f4a)"/>
<text class="s ok" x="168" y="152" text-anchor="end">yes</text>
<text class="s wa" x="312" y="152">no</text>
<rect class="bxo" x="30" y="164" width="170" height="46" rx="5"/>
<text class="s mono" x="115" y="183" text-anchor="middle">retry + backoff</text>
<text class="s m" x="115" y="200" text-anchor="middle">attempt ≤ 3</text>
<rect class="bxw" x="280" y="164" width="170" height="46" rx="5"/>
<text class="s mono" x="365" y="183" text-anchor="middle">return is_error</text>
<text class="s m" x="365" y="200" text-anchor="middle">to the model</text>
<path class="ln" d="M115,210 V242" marker-end="url(#p370f4a)"/>
<rect class="bx" x="30" y="242" width="170" height="34" rx="5"/>
<text class="s mono" x="115" y="263" text-anchor="middle">still failing</text>
<path class="ln" d="M200,259 H280" marker-end="url(#p370f4a)"/>
<text class="s m" x="240" y="251" text-anchor="middle">give up</text>
<path class="ln" d="M365,210 V242" marker-end="url(#p370f4a)"/>
<rect class="bx" x="280" y="242" width="170" height="34" rx="5"/>
<text class="s mono" x="365" y="263" text-anchor="middle">model repairs args</text>
<path class="ln" d="M365,276 V293 H240 V310" marker-end="url(#p370f4a)"/>
<path class="ln" d="M365,276 V310" marker-end="url(#p370f4a)"/>
<rect class="bx" x="130" y="310" width="110" height="34" rx="5"/>
<text class="s mono" x="185" y="331" text-anchor="middle">call again</text>
<rect class="bxo" x="310" y="310" width="110" height="34" rx="5"/>
<text class="s mono" x="365" y="331" text-anchor="middle">stop</text>
<text class="s m" x="20" y="354">both outcomes are bounded by max steps</text>
</svg>
<figcaption>Transient failures are retried by the host with backoff; everything else becomes a marked result the model can reason about, and the repair loop is bounded too.</figcaption>
</figure>

## The combined loop

Putting the patterns together, a tool loop is: dispatch a turn's calls in parallel, pair every result, retry transient failures, hand other failures to the model, and stop on a final answer or a cap.

```python
for step in range(MAX_STEPS):
    resp = llm(messages, tools)
    messages.append(resp.message)
    if not resp.tool_calls:
        return resp.text
    for result in run_all(resp.tool_calls):          # capped fan-out
        messages.append(tool_msg(result.call_id, result.output, result.is_error))
```

`run_all` is where the retry policy and idempotency live; the loop itself stays small.

## Provider switches at a glance

| Thing | OpenAI | Anthropic | Gemini |
|---|---|---|---|
| Parallel by default | yes, `parallel_tool_calls: true` | yes | yes (multiple `functionCall` parts) |
| Turn it off | `parallel_tool_calls: false` | `tool_choice.disable_parallel_tool_use: true` | no documented switch; the model decides |
| Result pairing | `tool_call_id` per tool message | `tool_use_id` per `tool_result`, all in one user message | all `functionResponse` parts in one `Content`, in call order; `id` on Gemini 3+ |
| Error signal | error text in the tool message | `is_error: true` on `tool_result` | error payload inside `functionResponse.response` |

## Pitfalls checklist

- A tool call without a result (or a result without a call) -> provider 400.
- Results matched by position instead of id.
- Parallelizing calls that depend on each other -> invented arguments.
- Unbounded loop or unbounded repair -> runaway cost.
- Retrying 4xx errors -> slow failure.
- Retrying a write without an idempotency key -> duplicate side effects.
- Swallowing a tool error and returning it as success -> confident wrong answer.
- Dumping full tracebacks into context -> wasted tokens.
- Fan-out without a concurrency cap -> 429 storm.
- No timeout or cancellation -> a hung tool freezes the run.

## What is still missing

- The exact JSON shapes per provider are the next topic (371, Provider formats).
- The protocol lineage (ad-hoc functions -> OpenAI tools -> MCP) is topic 372.
- A runnable multi-tool demo in this repo would make the loop concrete; not built here.

## Next targets

- 371 Provider formats: the concrete request/response JSON for each API.
- 372 Protocol lineage: how the ad-hoc shapes converged on shared standards.
