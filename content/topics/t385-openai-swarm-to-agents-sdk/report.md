# OpenAI: Swarm → Agents SDK

- **Part:** 10 Agents > Agent Frameworks > OpenAI: Swarm → Agents SDK
- **Status:** done
- **Method:** primary sources (the OpenAI announcement, both GitHub repositories, the Agents SDK docs and source) → notes → report

## Idea

OpenAI shipped the same idea twice. Swarm (October 2024) was a tiny educational library that showed how far two primitives go: an `Agent` (instructions plus functions) and a handoff (a function that returns another `Agent`). The Agents SDK (11 March 2025) is the production successor: it keeps agents and handoffs and adds guardrails, tracing, sessions, typed outputs, MCP tools, human approval and a provider-agnostic model layer. Swarm is the sketch; the SDK is the runtime.

## Timeline

- **10 Oct 2024**: OpenAI cookbook "Orchestrating Agents: Routines and Handoffs" (Ilan Bigio). A routine is instructions plus tools; a handoff swaps routines mid-conversation. Source: the cookbook.
- **17 Oct 2024**: `openai-swarm` 0.1.0 and 0.1.1 published on PyPI, both the same day. These are its only two releases. Source: the PyPI JSON API.
- **11 Mar 2025**: the Agents SDK is announced, together with the Responses API and built-in web search, file search and computer use. Source: the OpenAI blog.
- **Jun 2025**: the TypeScript version is published; `@openai/agents` first appears on npm on 3 June 2025. At launch OpenAI had only promised "Node.js support coming soon". Source: the npm registry.
- **Dec 2026**: the SDK is at v0.28.0, still versioned `0.Y.Z`, which the release doc says signals that it "is still evolving rapidly". Source: `docs/release.md`.

Both libraries are MIT licensed and both require Python 3.10 or newer (GitHub repo metadata; READMEs).

## Swarm: the demo

### Routines first, then a library

The cookbook started from the observation that a good prompt plus the right tools handles most flows. When one prompt tries to cover many flows it gets unreliable. The fix is to split it: a *routine* is a system prompt plus the tools that execute it, and when the user changes topic you swap the routine. Swapping the system prompt and tools while keeping the conversation is exactly a *handoff*.

Swarm packaged those ideas into a sample repo. Its README is explicit about the status: "experimental, educational", managed by the OpenAI Solution team, not an official product, and "entirely powered by the Chat Completions API and is hence stateless between calls". The repository description says the same: "Educational framework exploring ergonomic, lightweight multi-agent orchestration."

### Two primitives

`Agent` is a Pydantic model in `swarm/types.py`:

- `name` (default `"Agent"`): label used in messages and handoffs.
- `model` (default `"gpt-4o"`): model string passed to Chat Completions.
- `instructions` (default `"You are a helpful agent."`): system prompt, or a callable that receives `context_variables`.
- `functions` (default `[]`): Python functions offered to the model as tools.
- `tool_choice` (default `None`): force or forbid tool use.
- `parallel_tool_calls` (default `True`): let the model emit several tool calls at once.

The second primitive is not a class. **A handoff is any function that returns an `Agent`.** The runtime executes a tool call, sees that the result is an `Agent`, and swaps the active agent. The README puts it plainly: "An `Agent` can hand off to another `Agent` by returning it in a `function`."

```python
from swarm import Swarm, Agent

client = Swarm()
refunds = Agent(name="Refunds", instructions="Handle refunds.")
triage = Agent(name="Triage", instructions="Route the user to the right agent.")

def transfer_to_refunds():
    """Use this when the user asks for a refund."""   # docstring becomes the tool description
    return refunds                                     # returning an Agent IS the handoff

triage.functions = [transfer_to_refunds]
response = client.run(agent=triage, messages=[{"role": "user", "content": "I need a refund"}])
print(response.agent.name, response.messages[-1]["content"])
```

### The loop

`Swarm.run()` in `swarm/core.py` is short enough to read in one sitting. It deep-copies the messages and the context variables, then repeats:

1. Build `messages = [system(active_agent.instructions)] + history` and call `chat.completions.create` with the active agent's model and functions.
2. Append the reply to the history.
3. If there are no tool calls, stop.
4. Otherwise run each function, append a `tool` message with its result, and merge any `context_variables` it changed.
5. If a function returned an `Agent`, that agent becomes active. The next iteration uses its instructions and tools.
6. Return `Response(messages=history[init_len:], agent=active_agent, context_variables=...)`; only the *new* messages are returned.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Swarm run loop: messages go into client.run, which calls Chat Completions with the active agent. If the model requests tool calls, Swarm runs the functions and appends the results. A function that returns an Agent swaps the active agent, and the loop repeats. With no tool calls it returns a Response holding the new messages, the last agent and the context variables. Nothing is stored between calls.">
<defs><marker id="p385r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p385r1o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Swarm: one run, no memory</text>
<rect class="bx" x="20" y="40" width="110" height="32" rx="5"/>
<text class="s mono" x="75" y="61" text-anchor="middle">messages in</text>
<path class="la" d="M130,56 H158" marker-end="url(#p385r1a)"/>
<rect class="bxa" x="160" y="40" width="190" height="32" rx="5"/>
<text class="s mono" x="255" y="61" text-anchor="middle">client.run(agent, messages)</text>
<path class="la" d="M255,72 V100" marker-end="url(#p385r1a)"/>
<rect class="bxa" x="110" y="100" width="250" height="34" rx="5"/>
<text class="s mono" x="235" y="122" text-anchor="middle">chat.completions.create</text>
<path class="la" d="M235,134 V170" marker-end="url(#p385r1a)"/>
<rect class="bx" x="150" y="170" width="170" height="32" rx="5"/>
<text class="mono" x="235" y="191" text-anchor="middle">tool calls?</text>
<text class="s m" x="243" y="218">no</text>
<path class="la" d="M235,202 V236" marker-end="url(#p385r1a)"/>
<rect class="bxo" x="100" y="236" width="250" height="34" rx="5"/>
<text class="s mono" x="225" y="258" text-anchor="middle">Response(new messages, agent, ctx)</text>
<text class="s m" x="320" y="186">yes</text>
<path class="la" d="M320,186 H348" marker-end="url(#p385r1a)"/>
<rect class="bx" x="350" y="170" width="110" height="32" rx="5"/>
<text class="s" x="405" y="191" text-anchor="middle">run functions</text>
<path class="la" d="M405,202 V236" marker-end="url(#p385r1a)"/>
<rect class="bx" x="330" y="236" width="150" height="32" rx="5"/>
<text class="s" x="405" y="257" text-anchor="middle">returns an Agent?</text>
<path class="la" d="M405,268 V286" marker-end="url(#p385r1a)"/>
<rect class="bxa" x="330" y="286" width="150" height="30" rx="5"/>
<text class="s" x="405" y="306" text-anchor="middle">swap active agent</text>
<path class="la" d="M330,301 H40 V117 H108" marker-end="url(#p385r1a)"/>
<text class="s m" x="48" y="160">next turn</text>
<path class="gr dash" d="M20,330 H460"/>
<text class="s m" x="20" y="350">The caller owns the transcript: run() stores nothing between calls.</text>
</svg>
<figcaption>The whole of Swarm: a Chat Completions loop, where a tool result that is an Agent replaces the active agent.</figcaption>
</figure>

### What Swarm left out

Reading the three source files (`core.py`, `types.py`, `util.py`) shows what is deliberately missing:

- no guardrail type, no trace or span, no session store, no run state to resume;
- no typed output: the final answer is whatever text the model wrote;
- no hosted tools or MCP; functions are plain Python callables;
- no approval gate for a dangerous tool;
- no provider layer: it constructs an OpenAI client and speaks Chat Completions;
- handoff targets are ordinary functions; nothing enforces a naming convention or a description;
- `max_turns` defaults to `float("inf")`, so a looping model can loop forever;
- streaming yields chunks, but there is no structured event stream.

The launch framing matched the code: a researcher quoted by VentureBeat called it "not meant for production and won't be maintained by us", and the README today says it is replaced by the Agents SDK.

## The Agents SDK: the runtime

### The announcement

On 11 March 2025 OpenAI announced the Responses API, built-in tools (web search, file search, computer use) and the Agents SDK. The blog says:

> "Our new open-source Agents SDK simplifies orchestrating multi-agent workflows and offers significant improvements over Swarm, an experimental SDK we released last year that was widely adopted by the developer community and successfully deployed by multiple customers. Improvements include: Agents ... Handoffs ... Guardrails ... Tracing & Observability."

The same post says the SDK works with the Responses API and the Chat Completions API, and with other providers' models "as long as they provide a Chat Completions style API endpoint". Python was available immediately; Node.js was "coming soon".

### Design principles

The docs state two:

1. "Enough features to be worth using, but few enough primitives to make it quick to learn."
2. "Works great out of the box, but you can customize exactly what happens."

"Python-first" is the implementation of the first principle: you compose agents with ordinary Python (`if`, loops, `asyncio.gather`) instead of a graph DSL or a config language. The SDK is not a state machine you draw; it is a loop plus a small set of objects you can nest inside your own control flow.

## Inside the runtime

### Runner and the agent loop

`Runner.run()`, `Runner.run_sync()` and `Runner.run_streamed()` take an agent and an input (a string, a list of Responses-format items, or a `RunState`) and drive the loop:

1. Call the model for the current agent with the current input.
2. Classify the output:
   - final output: text of the desired type with no tool calls → stop and return;
   - handoff: switch the active agent and input, then loop;
   - tool calls: execute them, append the results, then loop.
3. If another turn would exceed `max_turns`, raise `MaxTurnsExceeded`.

`max_turns` defaults to **10** in the SDK (`DEFAULT_MAX_TURNS` in `run_config.py`). Swarm's default was infinity. That single default change encodes the production lesson: a loop needs a budget. Passing `max_turns=None` disables the limit.

The result is a `RunResult`, not a bag of messages:

- `final_output`: the last agent's answer (text, or the `output_type` instance).
- `new_items`: rich items such as messages, tool calls and outputs, handoff calls, reasoning and approvals.
- `last_agent`: the agent that should usually handle the next user turn.
- `raw_responses`: raw model responses, for diagnostics.
- `to_input_list()`: the run as plain input items, ready for the next call.
- `last_response_id`: the Responses API id, for server-side chaining.
- `interruptions` and `to_state()`: pending approvals and a resumable snapshot.

`RunResultStreaming` adds `stream_events()` and `cancel()` for streaming UIs.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="One turn inside the Runner: load history from the session, run the input guardrail for the first agent, call the model, run tool calls, switch agents on a handoff, save the new items back to the session. Span names are noted on the right: generation span for the model call, function span for tools, handoff span for handoffs.">
<defs><marker id="p385r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One turn inside the Runner</text>
<rect class="bx" x="50" y="44" width="250" height="34" rx="5"/>
<text class="s mono" x="175" y="66" text-anchor="middle">load history from session</text>
<text class="s m" x="316" y="66">Session.get_items</text>
<path class="la" d="M175,78 V100" marker-end="url(#p385r2a)"/>
<rect class="bxw" x="50" y="100" width="250" height="34" rx="5"/>
<text class="s mono" x="175" y="122" text-anchor="middle">input guardrail (first agent)</text>
<text class="s m" x="316" y="122">InputGuardrailResult</text>
<path class="la" d="M175,134 V156" marker-end="url(#p385r2a)"/>
<rect class="bxa" x="50" y="156" width="250" height="34" rx="5"/>
<text class="s mono" x="175" y="178" text-anchor="middle">call the model</text>
<text class="s m" x="316" y="178">generation_span</text>
<path class="la" d="M175,190 V212" marker-end="url(#p385r2a)"/>
<rect class="bx" x="50" y="212" width="250" height="34" rx="5"/>
<text class="s mono" x="175" y="234" text-anchor="middle">run tool calls</text>
<text class="s m" x="316" y="234">function_span</text>
<path class="la" d="M175,246 V268" marker-end="url(#p385r2a)"/>
<rect class="bx" x="50" y="268" width="250" height="34" rx="5"/>
<text class="s mono" x="175" y="290" text-anchor="middle">handoff? switch agent</text>
<text class="s m" x="316" y="290">handoff_span</text>
<path class="la" d="M175,302 V324" marker-end="url(#p385r2a)"/>
<rect class="bxo" x="50" y="324" width="250" height="34" rx="5"/>
<text class="s mono" x="175" y="346" text-anchor="middle">save new items to session</text>
<text class="s m" x="316" y="346">Session.add_items</text>
<path class="la" d="M50,285 H24 V173 H48" marker-end="url(#p385r2a)"/>
<text class="s m" x="6" y="230">loop</text>
<text class="s m" x="50" y="382">Tracing wraps all of it; guardrails and sessions are optional.</text>
</svg>
<figcaption>Each turn touches five optional layers around one model call: session, guardrail, tools, handoff, tracing.</figcaption>
</figure>

### Agents

An `Agent` is a generic dataclass: `Agent[UserContext]` types the context object your tools receive. The commonly set fields are `name`, `instructions`, `handoffs`, `tools`, `mcp_servers`, `model`, `model_settings`, `input_guardrails`, `output_guardrails`, `output_type`, `hooks`, `tool_use_behavior` and `reset_tool_choice`.

Two details worth knowing:

- `instructions` can be a function `(RunContextWrapper, Agent) -> str`, so the system prompt can depend on per-run state.
- `output_type` turns the final answer into structured output (a Pydantic model, dataclass, TypedDict, list...), enforced with structured outputs.

`clone()` makes a shallow copy with overrides; list attributes you do not override are shared, which is a classic aliasing trap.

### Handoffs (and agents as tools)

A handoff is still "transfer control", but now it is a first-class object. `handoffs=[billing_agent]` or `handoff(billing_agent, ...)` is exposed to the model as a tool named `transfer_to_<agent_name>` (the default from `Handoff.default_tool_name()`), with a description generated from the target agent. When the model calls it, the SDK switches the active agent and continues the loop with the same conversation history.

`handoff()` can customise `tool_name_override`, `tool_description_override`, `on_handoff` (a callback, e.g. to log or fetch data), `input_type` (schema for model-provided handoff metadata such as a reason), `input_filter` (rewrite the history the next agent sees), `is_enabled` (a bool or a function) and `nest_handoff_history`.

There are two ways to delegate, and they differ in who owns the conversation:

| Pattern | Mechanism | Control |
|---|---|---|
| Handoff | `handoffs=[specialist]` → tool `transfer_to_specialist` | Moves to the specialist; it answers the user. It does not return automatically. |
| Agent as tool | `specialist.as_tool(tool_name=..., tool_description=...)` | Stays with the manager, which receives the specialist's result and writes the final answer. |

Use a handoff when routing is part of the workflow and the specialist should talk to the user. Use agents-as-tools when a subtask should be delegated but the manager must keep the last word, share one set of guardrails, or combine several specialists' outputs.

### Guardrails

A guardrail is a function that returns

```python
GuardrailFunctionOutput(output_info=..., tripwire_triggered=<bool>)
```

If `tripwire_triggered` is true, the runner raises: `InputGuardrailTripwireTriggered` or `OutputGuardrailTripwireTriggered`. The point is to fail fast, before an expensive model does expensive work, or before a bad answer reaches the user.

- **Input guardrail**: runs on the first agent's input (optionally after each handoff), before or alongside the first model call.
- **Output guardrail**: runs on the final agent's output, after the final answer is produced.
- **Tool guardrail**: runs on every guarded function-tool call, before and after that call.

Input guardrails run **in parallel with the agent by default** (`run_in_parallel=True`): best latency, but a tripwire may arrive after the model has already spent tokens or run a tool. Set `run_in_parallel=False` when the check must pass before anything starts. Output guardrails always run after the agent finishes. A guardrail is often just another cheap agent with a small model and a boolean `output_type`.

```python
from agents import GuardrailFunctionOutput, RunContextWrapper, Agent
from agents.decorators import input_guardrail

@input_guardrail
async def no_homework(ctx: RunContextWrapper[None], agent: Agent, user_input):
    looks_like_homework = "solve for x" in str(user_input).lower()
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=looks_like_homework)

agent = Agent(name="Support", instructions="Help customers.", input_guardrails=[no_homework])
```

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Three guardrail timelines. Parallel input guardrail: agent and guardrail start together; on a tripwire the agent may already have run. Blocking input guardrail: the guardrail finishes first, so a tripwire stops the model from ever starting. Output guardrail: it runs after the final output, and either passes or raises.">
<defs><marker id="p385r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p385r3w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">When guardrails run</text>
<text class="s" x="20" y="50">input</text>
<text class="s m" x="20" y="66">parallel</text>
<rect class="bxa" x="110" y="36" width="330" height="24" rx="4"/>
<text class="s" x="275" y="52" text-anchor="middle">agent runs</text>
<rect class="bxw" x="110" y="66" width="130" height="20" rx="4"/>
<text class="s" x="175" y="80" text-anchor="middle">guardrail</text>
<path class="lw" d="M240,36 V90" marker-end="url(#p385r3w)"/>
<text class="s wa" x="248" y="90">tripwire: the agent may have run already</text>
<text class="s" x="20" y="132">input</text>
<text class="s m" x="20" y="148">blocking</text>
<rect class="bxw" x="110" y="120" width="130" height="24" rx="4"/>
<text class="s" x="175" y="136" text-anchor="middle">guardrail</text>
<path class="lw" d="M240,120 V150" marker-end="url(#p385r3w)"/>
<rect class="bxa" x="250" y="120" width="190" height="24" rx="4"/>
<text class="s" x="345" y="136" text-anchor="middle">agent starts only if it passes</text>
<text class="s ok" x="250" y="162">tripwire: the model never starts</text>
<text class="s" x="20" y="212">output</text>
<rect class="bxa" x="110" y="196" width="200" height="24" rx="4"/>
<text class="s" x="210" y="212" text-anchor="middle">final output</text>
<path class="la" d="M310,208 H318" marker-end="url(#p385r3a)"/>
<rect class="bxw" x="320" y="196" width="120" height="24" rx="4"/>
<text class="s" x="380" y="212" text-anchor="middle">guardrail</text>
<text class="s ok" x="110" y="244">pass → the RunResult is returned</text>
<text class="s wa" x="110" y="264">tripwire → OutputGuardrailTripwireTriggered</text>
<text class="s m" x="110" y="290">Output guardrails run only on the agent that produced the final output.</text>
</svg>
<figcaption>Parallel is faster but can waste work; blocking is safer; output guardrails are always after the fact.</figcaption>
</figure>

### Tracing

Tracing is on by default. A **trace** is one end-to-end workflow; it contains **spans**, each with a start, an end, a parent and a payload. The SDK records, by default:

- `agent_span` for each agent run,
- `generation_span` for each model call,
- `function_span` for each function tool call,
- `guardrail_span` for each guardrail,
- `handoff_span` for each handoff,
- `task_span` and `turn_span` around the whole invocation and each loop iteration,
- audio spans for voice input/output.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Trace tree: one trace named Agent workflow contains a task span, agent spans for Triage and Billing, turn spans, and under the first turn a generation span, a function span and a handoff span.">
<text class="h" x="20" y="24">Trace: a tree of spans</text>
<rect class="bxa" x="20" y="40" width="220" height="30" rx="5"/>
<text class="s mono" x="130" y="60" text-anchor="middle">trace "Agent workflow"</text>
<path class="ln" d="M30,70 V84 H40"/>
<rect class="bx" x="40" y="84" width="200" height="28" rx="5"/>
<text class="s mono" x="140" y="103" text-anchor="middle">task_span</text>
<path class="ln" d="M50,112 V124 H60"/>
<rect class="bx" x="60" y="124" width="200" height="28" rx="5"/>
<text class="s mono" x="160" y="143" text-anchor="middle">agent_span Triage</text>
<path class="ln" d="M70,152 V164 H80"/>
<rect class="bx" x="80" y="164" width="190" height="28" rx="5"/>
<text class="s mono" x="175" y="183" text-anchor="middle">turn_span 1</text>
<path class="ln" d="M90,192 V281"/>
<path class="ln" d="M90,217 H100"/>
<path class="ln" d="M90,249 H100"/>
<path class="ln" d="M90,281 H100"/>
<rect class="bx" x="100" y="204" width="170" height="26" rx="5"/>
<text class="s mono" x="185" y="222" text-anchor="middle">generation_span</text>
<rect class="bx" x="100" y="236" width="170" height="26" rx="5"/>
<text class="s mono" x="185" y="254" text-anchor="middle">function_span</text>
<rect class="bx" x="100" y="268" width="170" height="26" rx="5"/>
<text class="s mono" x="185" y="286" text-anchor="middle">handoff_span</text>
<path class="ln" d="M50,112 V322 H60"/>
<rect class="bx" x="60" y="308" width="200" height="28" rx="5"/>
<text class="s mono" x="160" y="327" text-anchor="middle">agent_span Billing</text>
<path class="ln" d="M70,336 V348 H80"/>
<rect class="bx" x="80" y="348" width="190" height="28" rx="5"/>
<text class="s mono" x="175" y="367" text-anchor="middle">turn_span 2 ...</text>
<text class="s m" x="300" y="200">one span per</text>
<text class="s m" x="300" y="218">model call,</text>
<text class="s m" x="300" y="236">tool call,</text>
<text class="s m" x="300" y="254">handoff,</text>
<text class="s m" x="300" y="272">guardrail</text>
<text class="s m" x="20" y="392">Spans nest by parent id; a trace is one workflow.</text>
</svg>
<figcaption>Every model call, tool call, handoff and guardrail becomes a span under the running agent and turn.</figcaption>
</figure>

You can also wrap several runs in one trace with `with trace("name"):`, add your own spans (`custom_span`, `agent_span`, `function_span`, `generation_span`, ...), and register custom trace processors to send spans somewhere other than the OpenAI Traces dashboard. `RunConfig.trace_include_sensitive_data=False` keeps model and tool payloads out of spans. Organizations under Zero Data Retention cannot use tracing at all.

### Sessions

A session is conversation memory that survives across `Runner.run()` calls, so you do not have to shuttle `to_input_list()` back in by hand:

```python
from agents import Agent, Runner, SQLiteSession

agent = Agent(name="Assistant", instructions="Reply briefly.")
session = SQLiteSession("conversation_123")

first = await Runner.run(agent, "What city is the Golden Gate Bridge in?", session=session)
second = await Runner.run(agent, "What state is it in?", session=session)  # remembers the first turn
```

Before a run the runner loads the history and prepends it to the new input; after the run it saves the user input, assistant messages, tool calls and tool outputs. Built-in implementations cover SQLite, async SQLite, Redis, SQLAlchemy, MongoDB, Dapr and the OpenAI Conversations API, and `SessionSettings(limit=...)` or `RunConfig.session_input_callback` control how much history is retrieved and how it is merged.

Three concepts are easy to confuse:

- **`context`** is dependency injection: your own object (a database handle, user record) passed to tools and handoffs through `RunContextWrapper`. It is never sent to the model.
- **A session** is local conversation history the SDK loads and saves for you.
- **Server-managed conversation** (`conversation_id`, `previous_response_id`) is history stored by OpenAI. A session cannot be combined with these in the same run.

### Tools and MCP

Tool categories in the SDK:

- **Function tools**: any Python function decorated with `function_tool` (or a `FunctionTool`); the schema comes from type hints and is validated with Pydantic.
- **Hosted tools** (with the Responses API): web search, file search, computer use, code interpreter, image generation, hosted MCP.
- **MCP servers**: local stdio, SSE or streamable HTTP servers whose tools become available to the agent (`mcp_servers=[...]`).
- **Agents as tools**: `agent.as_tool()` gives a manager a callable specialist.

### Human in the loop

A tool can require approval. The run then pauses with `interruptions` instead of executing it. You inspect `result.to_state()`, call `state.approve(item)` or `state.reject(item, message)`, and resume with `Runner.run(agent, state)`. This is what makes the SDK usable for actions with real side effects (sending mail, moving money), not just chat.

## Migration map: Swarm → Agents SDK

- `Agent(name, instructions, functions=[...])` → `Agent(name, instructions, tools=[...])`: functions become `Tool` objects with generated JSON schemas.
- `def transfer_to_x(): return x` plus `functions=[...]` → `handoffs=[x]` or `handoff(x)`: the SDK generates the handoff tool and its description.
- `client.run(agent, messages)` → `Runner.run(agent, input)`, `run_sync` or `run_streamed`: input is text or items, and the result is a `RunResult`.
- `Response.messages` (only new messages) → `RunResult.new_items` or `to_input_list()`: rich items plus a replay-ready list.
- `Response.agent` → `RunResult.last_agent`: the same idea, named for the next turn.
- `context_variables` dict → `context=` plus `RunContextWrapper[T]`: typed dependency injection, hidden from the model.
- `max_turns=float("inf")` → default `max_turns=10`: a loop needs a budget.
- Chat Completions only → the Responses API by default, Chat Completions optional: built-in tools and server-side state without lock-in.
- Caller manages all history → `session=SQLiteSession(...)` or server-side ids: memory becomes a runtime concern.
- No tracing → built-in tracing, on by default: you cannot debug multi-agent flows blind.
- No guardrails → input, output and tool guardrails: validation at the runtime boundary.

## What the lineage teaches

- **Small primitives win.** Swarm's two ideas were enough to express triage, support bots and multi-agent workflows. The SDK grew the runtime, not the number of core concepts.
- **A handoff is a tool call with a special result.** That is all it was in Swarm, and that is still the mental model: the model chooses a tool, the runtime interprets the result as "switch agent".
- **Observability is not optional.** Swarm's biggest practical gap was that you could not see why a run went wrong. Tracing became a headline feature of the SDK.
- **Guardrails belong in the runtime, not the prompt.** A tripwire is a hard stop, not a suggestion the model can ignore.
- **Statelessness is a feature until it isn't.** Swarm's purity made it easy to reason about and hard to use in a chat product. The SDK keeps the pure core and adds sessions as an optional layer.
- **A default limit is a design decision.** Infinity to 10 is the difference between a demo and something you can leave running.

## Numbers worth keeping

- Swarm is about **350 lines** of Python across `core.py`, `types.py` and `util.py` (excluding blanks and comments).
- Swarm has **2 PyPI releases**, both on **17 October 2024**.
- The Agents SDK has **130 PyPI releases** from March 2025 to v0.28.0 in December 2026.
- Default `max_turns`: **infinity** in Swarm, **10** in the SDK.
- Both: **MIT**, **Python 3.10+**.
- Announcement date: **11 March 2025**.

## Recall

1. In Swarm, what exactly makes a function a handoff?
2. What are the four improvements OpenAI named when it announced the Agents SDK?
3. What happens when a guardrail's tripwire fires?
4. When would you use `Agent.as_tool()` instead of a handoff?
5. Where does a session sit relative to `context` and to `conversation_id`?

<details><summary>Answers</summary>

1. It returns an `Agent`. The runtime then swaps the active agent, so the next turn uses the new agent's instructions and tools.
2. Agents, Handoffs, Guardrails, and Tracing & Observability.
3. The runner raises (`InputGuardrailTripwireTriggered` or `OutputGuardrailTripwireTriggered`); the run stops and your code decides what to tell the user.
4. When the manager must keep control of the conversation and the final answer, for example to combine several specialists' results or enforce one set of guardrails in one place.
5. `context` is your dependency-injection object, never sent to the model. A session is local conversation history the SDK saves. `conversation_id`/`previous_response_id` are server-managed history and cannot be combined with a session in the same run.

</details>

## Sources

Primary:
- OpenAI, "New tools for building agents", 11 March 2025: https://openai.com/index/new-tools-for-building-agents/
- `openai/swarm` repository and README: https://github.com/openai/swarm
- Swarm source: https://github.com/openai/swarm/blob/main/swarm/core.py, `types.py`, `util.py`
- `openai/openai-agents-python` repository and README: https://github.com/openai/openai-agents-python
- Agents SDK docs: https://openai.github.io/openai-agents-python/ (agents, running agents, multi-agent, handoffs, guardrails, tracing, sessions, tools, MCP, human in the loop)
- OpenAI cookbook, "Orchestrating Agents: Routines and Handoffs": https://developers.openai.com/cookbook/examples/orchestrating_agents
- PyPI `openai-swarm`: https://pypi.org/project/openai-swarm/
- PyPI `openai-agents`: https://pypi.org/project/openai-agents/
- npm `@openai/agents`: https://www.npmjs.com/package/@openai/agents

Secondary (cross-checks):
- InfoQ, "OpenAI Releases Swarm, an Experimental Open-Source Framework for Multi-Agent Orchestration", Oct 2024: https://www.infoq.com/news/2024/10/openai-swarm-orchestration/
- InfoQ, "OpenAI Launches New API, SDK, and Tools to Develop Custom Agents", Mar 2025: https://www.infoq.com/news/2025/03/openai-responses-api-agents-sdk/
- VentureBeat, "OpenAI unveils experimental 'Swarm' framework", Oct 2024: https://venturebeat.com/business/openai-unveils-experimental-swarm-framework-igniting-debate-on-ai-driven-automation
- Simon Willison, "OpenAI Agents SDK", 11 Mar 2025: https://simonwillison.net/2025/Mar/11/openai-agents-sdk/
