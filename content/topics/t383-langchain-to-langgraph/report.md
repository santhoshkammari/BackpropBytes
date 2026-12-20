# 383 — LangChain → LangGraph

**Part:** 10 Agents
**Section:** Agent Frameworks
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

One company's agent stack, in four public shapes. In 2022 LangChain was a library of chains and an `AgentExecutor` loop. In August 2023 it got an expression language (LCEL) where chains became `Runnable` values composed with `|`. In January 2024 the team extracted the agent loop into LangGraph: a graph of shared state, nodes and edges, with cycles, checkpointing and human approval. In October 2025 LangChain and LangGraph both hit 1.0, and LangChain's new `create_agent` put a small, standard agent loop back on top of the LangGraph runtime, with *middleware* as the place to customize it.

The interesting question is not which API is newest. It is **where control lives** at each stage: inside an opaque executor, in a chain you compose, in a graph you draw, or in hooks around a loop you no longer rewrite. The five subtopics of this page are the trail: LangChain chains and agents, LangChain tools, the LangGraph state machine, graph persistence, and the 1.0 `create_agent`.

## Deep reads

### Source 1: LangChain blog — "LangChain Expression Language" (1 Aug 2023)
**URL:** https://www.langchain.com/blog/langchain-expression-language

- The admission that started the next phase: "But these chains weren't really composable. Sure - we had `SequentialChain`, but that wasn't amazingly usable." Prebuilt chains (`LLMChain`, `ConversationalRetrievalChain`, `SQLQueryChain`) each had custom internals, so a common interface for batch, streaming and async was hard to enforce.
- LCEL is the fix: "This is a declarative way to truly compose chains - and get streaming, batch, and async support out of the box." The `|` operator composes components, and the result is itself a `Runnable` with `invoke`, `batch`, `stream` and their async twins.
- Example from the post: `chain = prompt | model`, then `chain.invoke({"foo": "bears"})`; the same object also gives `chain.batch([...])`, `chain.stream(...)` and `await chain.ainvoke(...)`.
- Tracing became automatic: with LCEL you no longer have to pass callbacks through every custom chain to get a LangSmith trace.
- Why it stuck: composition is a data structure, not a class hierarchy. You can swap any part, and the prompt is visible in the code instead of buried in a prebuilt chain.

### Source 2: LangChain blog — "LangChain v0.1.0" (8 Jan 2024)
**URL:** https://www.langchain.com/blog/langchain-v0-1-0

- The first stable release, and the first package split: `langchain-core` (abstractions, interfaces, LCEL, observability), `langchain`, `langchain-community` for third-party integrations, and separate `langchain-{partner}` packages. The motivation was production trust: "A stable version of LangChain helps us earn developer trust and gives us the ability to evolve the library systematically and safely."
- Versioning became a contract: a breaking change to the public API bumps the minor version (the second digit), fixes and features bump the patch version.
- The same post quietly announces the next era: "We're excited to announce the release of `langgraph`, a new library to allow for creating language agents as graphs." The code sketch is already a state machine: `workflow.add_node("agent", agent)`, `workflow.add_node("tools", execute_tools)`, `workflow.add_conditional_edges("agent", should_continue, {"continue": "tools", "exit": END})`, `workflow.add_edge("tools", "agent")`.
- The reason given is telling: "Most agents are largely defined as running an LLM in some sort of a loop. So far, the only way we've had to do that is with `AgentExecutor`." LangGraph is the loop made explicit.
- It was not a new idea on the day of release: "We've been working on this for the past six months, beta-testing it with users. It currently powers OpenGPTs."

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="A timeline of LangChain's agent layer: 2022-23 chains and agents with LLMChain, SequentialChain and AgentExecutor; August 2023 LCEL with the Runnable interface and the pipe; January 2024 LangGraph with StateGraph, state, nodes, edges and cycles; 2024-25 create_react_agent in langgraph.prebuilt; October 2025 LangChain 1.0 with create_agent on the LangGraph runtime plus middleware.">
<text class="h" x="20" y="22">LangChain's agent layer, 2022 → 2025</text>
<path class="gr" d="M44,44 V326"/>
<circle class="fa" cx="44" cy="69" r="5"/>
<rect class="bxa" x="62" y="44" width="398" height="50" rx="5"/>
<text class="h" x="74" y="64">2022–23 · chains and agents</text>
<text class="s" x="74" y="82">LLMChain, SequentialChain, AgentExecutor + tools</text>
<circle class="fa" cx="44" cy="127" r="5"/>
<rect class="bxa" x="62" y="102" width="398" height="50" rx="5"/>
<text class="h" x="74" y="122">Aug 2023 · LCEL</text>
<text class="s" x="74" y="140">Runnable: invoke, batch, stream; the | pipe</text>
<circle class="fa" cx="44" cy="185" r="5"/>
<rect class="bxa" x="62" y="160" width="398" height="50" rx="5"/>
<text class="h" x="74" y="180">Jan 2024 · LangGraph</text>
<text class="s" x="74" y="198">StateGraph: state, nodes, edges and cycles</text>
<circle class="fa" cx="44" cy="243" r="5"/>
<rect class="bx" x="62" y="218" width="398" height="50" rx="5"/>
<text class="h" x="74" y="238">2024–25 · create_react_agent</text>
<text class="s" x="74" y="256">the default agent runner in langgraph.prebuilt</text>
<circle class="fa" cx="44" cy="301" r="5"/>
<rect class="bxo" x="62" y="276" width="398" height="50" rx="5"/>
<text class="h" x="74" y="296">Oct 2025 · LangChain 1.0</text>
<text class="s" x="74" y="314">create_agent on the LangGraph runtime + middleware</text>
</svg>
<figcaption>Each era kept the previous one underneath: chains became runnables, the agent loop became a graph, and the graph became the runtime for a simpler agent API.</figcaption>
</figure>

### Source 3: LangChain blog — "LangGraph" (17 Jan 2024)
**URL:** https://www.langchain.com/blog/langgraph

- The one-sentence pitch: LangGraph is "a module built on top of LangChain to better enable creation of cyclical graphs, often needed for agent runtimes."
- The diagnosis of chains: "Effectively, these chains are directed acyclic graphs (DAGs) - as are most data orchestration frameworks." Agents need cycles, because the model decides what to do next inside a loop.
- Why cycles matter, in a RAG example: if the first retrieval returns nothing useful, the model should be able to refine the query and retrieve again. "Essentially, running an LLM in a loop helps create applications that are more flexible."
- Why not just `AgentExecutor`? Because production needs *more control*: forcing a particular tool first, controlling how tools are called, or using different prompts depending on state. "When talking about these more controlled flows, we internally refer to them as 'state machines'."
- The API was tiny: `StateGraph(State)`, `add_node`, edges, and a special `END`. State attributes can be overwritten or *added to* via `Annotated[..., operator.add]` - the reducer idea from day one.
- `AgentExecutor` was immediately reimplemented as a LangGraph: "This will allow you to use existing LangChain agents, but allow you to more easily modify the internals of the AgentExecutor."

### Source 4: LangChain blog — "LangChain v0.2: A Leap Towards Stability" (10 May 2024)
**URL:** https://www.langchain.com/blog/langchain-v02-leap-to-stability

- v0.2 finished the split begun in 0.1: `langchain` no longer depends on `langchain-community` (the community package now depends on `langchain-core` and `langchain`). Fewer optional dependencies and CVEs in the core package.
- Improved "LLM interface standardization, particularly around tool calling", better streaming, and 30+ partner packages.
- The direction was now clear: `langchain` was integration and abstraction, and the agent runtime was being pulled out into `langgraph` (which the next release notes say explicitly).

### Source 5: LangChain blog — "Announcing LangChain v0.3" (16 Sep 2024)
**URL:** https://www.langchain.com/blog/announcing-langchain-v0-3

- A smaller, mostly mechanical release: every Python package moved from Pydantic 1 to Pydantic 2 (with no `pydantic.v1` bridge needed), Python 3.8 dropped, and JS got `@langchain/core` as a peer dependency.
- The interesting line for this topic is the official blessing of the graph: "As of LangChain v0.2, LangGraph has been the recommended way to build agents." It is written in the v0.3 notes, looking back.
- It also describes LangGraph as "a library for building stateful, multi-actor applications with LLMs, used to create agent and multi-agent workflows", shipping "a pre-built LangGraph object equivalent to the LangChain AgentExecutor".
- So by late 2024 the stack had three layers with different jobs: `langchain-core` (messages, tools, runnables), `langchain` (integrations and high-level helpers), `langgraph` (the stateful runtime and the agent loop).

### Source 6: LangChain blog — "Announcing LangGraph v0.1 & LangGraph Cloud" (27 Jun 2024)
**URL:** https://www.langchain.com/blog/langgraph-cloud

- LangGraph became its own stable thing: "Separate from the langchain package, LangGraph's core design philosophy is to help developers add better precision and control into agentic workflows, suitable for the complexity of real-world systems."
- The 0.1 release came with LangGraph Cloud for running agents at scale, and named production users (Klarna, Replit, Elastic, and others).
- The split matters conceptually: LangGraph is not "LangChain's agent class". It is a runtime that can be used with or without LangChain.

### Source 7: Nuno Campos — "Building LangGraph: Designing an Agent Runtime from first principles" (4 Sep 2025)
**URL:** https://www.langchain.com/blog/building-langgraph

- This is the design rationale by LangGraph's lead author, and the best single explanation of *why* the graph exists. The premise: LLMs are slow, flaky and open-ended, so agent frameworks must optimize for latency, retries, control and durability.
- The shortlist of what production agents need: "Parallelization – to save actual latency", "Streaming – to save perceived latency", "Task queue – to reduce number of retries", "Checkpointing – to reduce the cost of each retry", "Human-in-the-loop - to collaborate with the user", "Tracing - to learn how users use them".
- Design principle: "It should feel like writing code." The biggest competitor to any framework is no framework, so every abstraction must pay for itself.
- Why the graph, specifically: structured agents are split into discrete steps, and those steps are what make checkpointing and interruption possible. A single `while` loop cannot be paused and resumed on another machine. "We ended up building on top of the BSP/Pregel algorithm, because it provides deterministic concurrency, with full support for loops (cycles)."
- How a checkpointer works, in his words: it records "serialised channel values (by default serialised to MsgPack, optionally encrypted), their version strings, and a record of which channel versions each node has most recently seen." That is why a checkpoint can be resumed anywhere, days later, instead of depending on a live process.
- Honest framing: if the agent is trivial, "you might not need LangGraph, or any other framework."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="One superstep with two parallel nodes: the state log is empty, node A and node B run in parallel in the same superstep and each writes a value, then the reducer add merges both writes into log equals a comma b at the next step.">
<defs><marker id="r383a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One superstep, two writers, one reducer</text>
<rect class="bxa" x="150" y="40" width="180" height="32" rx="5"/>
<text class="mono" x="240" y="61" text-anchor="middle">log = []</text>
<path class="ln" d="M210,72 L145,98" marker-end="url(#r383a)"/>
<path class="ln" d="M270,72 L335,98" marker-end="url(#r383a)"/>
<rect class="gr dash" x="50" y="92" width="380" height="76" rx="6"/>
<text class="s m" x="240" y="164" text-anchor="middle">run in parallel</text>
<rect class="bxa" x="70" y="108" width="150" height="40" rx="5"/>
<text x="145" y="132" text-anchor="middle">node A</text>
<rect class="bxa" x="260" y="108" width="150" height="40" rx="5"/>
<text x="335" y="132" text-anchor="middle">node B</text>
<path class="ln" d="M145,148 V172" marker-end="url(#r383a)"/>
<path class="ln" d="M335,148 V172" marker-end="url(#r383a)"/>
<rect class="bx" x="70" y="174" width="150" height="30" rx="4"/>
<text class="mono s" x="145" y="193" text-anchor="middle">writes ['a']</text>
<rect class="bx" x="260" y="174" width="150" height="30" rx="4"/>
<text class="mono s" x="335" y="193" text-anchor="middle">writes ['b']</text>
<path class="ln" d="M145,204 L225,226" marker-end="url(#r383a)"/>
<path class="ln" d="M335,204 L255,226" marker-end="url(#r383a)"/>
<rect class="bxo" x="150" y="228" width="180" height="34" rx="5"/>
<text class="mono s" x="240" y="249" text-anchor="middle">add: [] + ['a'] + ['b']</text>
<path class="ln" d="M240,262 V280" marker-end="url(#r383a)"/>
<rect class="bx" x="120" y="282" width="240" height="30" rx="4"/>
<text class="mono s" x="240" y="301" text-anchor="middle">log = ['a', 'b'] at step n+1</text>
</svg>
<figcaption>Writes are invisible during a superstep; at its boundary each field's reducer merges them deterministically, so parallel branches cannot race.</figcaption>
</figure>

### Source 8: LangChain docs — "Graph API overview"
**URL:** https://docs.langchain.com/oss/python/langgraph/graph-api

- The canonical definition: "LangGraph models agent workflows as graphs built from three parts: `State`: A shared snapshot of the application. Usually a typed schema. `Nodes`: Functions that read state, do work, and return updates. `Edges`: Fixed or conditional transitions that determine the next node."
- State is not one blob; it is **channels**, each with a value and a merge rule. Most channels are last-write-wins; a channel with a reducer (for example `Annotated[list, add_messages]`) combines updates instead. Nodes return *partial* updates, which are applied through the reducers.
- Execution uses super-steps, "in the style of Google's Pregel system": nodes that run in parallel share one super-step, sequential nodes use separate ones, and the run ends when no node is active and no messages are in transit.
- Node signatures can take `state`, `config` (with `thread_id`, tags) and `runtime` (context, store, stream writer). Nodes are wrapped as `RunnableLambda` so they get batching, async and tracing.
- Edges are normal (`add_edge`) or conditional (`add_conditional_edges`). A routing function can return a node name, `END`, a list of names (fan-out), or `Send` objects for map-reduce. `Command` combines a state update and routing in one return value.
- Compilation is the validation step, and where runtime options (checkpointer, breakpoints) are attached. You must compile before invoking or streaming.
- Re-execution is the sharp edge: checkpoints happen at super-step boundaries, so after an interrupt or retry the affected node "runs again from the start of its function". Side effects before the pause run twice unless they are idempotent.

### Source 9: LangChain docs — "Persistence" and "Checkpointers"
**URL:** https://docs.langchain.com/oss/python/langgraph/persistence and https://docs.langchain.com/oss/python/langgraph/checkpointers

- Two persistence systems, often confused: a **checkpointer** saves a thread's graph state as checkpoints (short-term, thread-scoped memory); a **store** saves application-defined key-value data across threads (long-term memory such as user preferences and facts). Most apps use both.
- "A checkpointer saves a snapshot of graph state at each super-step, organized into threads." You pass `{"configurable": {"thread_id": "..."}}`; the thread id is the primary key.
- Four features depend on it: human-in-the-loop (inspect/interrupt/approve, then resume), memory between turns, time travel (replay or fork from any checkpoint), and fault tolerance (restart from the last successful step).
- Pending writes: if one node fails mid-superstep, the successful nodes' writes are already durable, so a resume does not recompute them.
- Durability is a dial: `"exit"` (save only when the run ends or interrupts), `"async"` (write while the next step runs), `"sync"` (write before the next step starts).
- The resume protocol: `graph.invoke(None, config)` continues after an error; `graph.invoke(Command(resume=answer), config)` answers an `interrupt()`; `graph.invoke(None, snapshot.config)` replays from an old checkpoint.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three powers of persistence in three panels: save, a snapshot at every superstep; pause, an interrupt waits for a human and resumes later from the same checkpoint; rewind, replay or fork from any old checkpoint.">
<defs><marker id="r383b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r383c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Persistence gives three powers</text>
<rect class="bx" x="20" y="44" width="140" height="176" rx="6"/>
<text class="h" x="90" y="66" text-anchor="middle">save</text>
<rect class="bx" x="50" y="82" width="80" height="16" rx="3"/>
<rect class="bx" x="50" y="106" width="80" height="16" rx="3"/>
<rect class="bx" x="50" y="130" width="80" height="16" rx="3"/>
<rect class="bxa" x="50" y="154" width="80" height="16" rx="3"/>
<text class="s m" x="90" y="192" text-anchor="middle">a snapshot at</text>
<text class="s m" x="90" y="206" text-anchor="middle">every superstep</text>
<rect class="bxw" x="170" y="44" width="140" height="176" rx="6"/>
<text class="h" x="240" y="66" text-anchor="middle">pause</text>
<path class="ln" d="M240,82 V102" marker-end="url(#r383b)"/>
<rect class="bxa" x="200" y="106" width="80" height="24" rx="4"/>
<text class="s" x="240" y="122" text-anchor="middle">human</text>
<path class="ln dash" d="M240,130 V156" marker-end="url(#r383b)"/>
<text class="s m" x="240" y="180" text-anchor="middle">interrupt(), then</text>
<text class="s m" x="240" y="194" text-anchor="middle">resume the same</text>
<text class="s m" x="240" y="208" text-anchor="middle">checkpoint</text>
<rect class="bxo" x="320" y="44" width="140" height="176" rx="6"/>
<text class="h" x="390" y="66" text-anchor="middle">rewind</text>
<path class="gr" d="M360,82 V160"/>
<circle class="fa" cx="360" cy="90" r="4"/>
<circle class="fa" cx="360" cy="118" r="4"/>
<circle class="fa" cx="360" cy="146" r="4"/>
<path class="la dash" d="M360,118 H410 V150" marker-end="url(#r383c)"/>
<rect class="bxa" x="386" y="152" width="48" height="20" rx="3"/>
<text class="s" x="410" y="166" text-anchor="middle">fork</text>
<text class="s m" x="390" y="192" text-anchor="middle">replay or fork</text>
<text class="s m" x="390" y="206" text-anchor="middle">any old checkpoint</text>
</svg>
<figcaption>The checkpointer is what turns a run into a resumable, inspectable object: save, pause, and rewind all read the same snapshots.</figcaption>
</figure>

### Source 10: LangChain docs — "Tools" and "Models: tool calling"
**URL:** https://docs.langchain.com/oss/python/langchain/tools and https://docs.langchain.com/oss/python/langchain/models

- The `@tool` decorator turns a typed function into a tool; the docstring becomes the description the model reads, and type hints become the input schema. `BaseTool` and `StructuredTool` are the class-level versions, with an optional Pydantic `args_schema`.
- Tools are offered to a model with `model.bind_tools([...])`. The model's reply carries `AIMessage.tool_calls` (`name`, `args`, `id`) in a provider-independent shape; the result goes back as a `ToolMessage` whose `tool_call_id` matches the call.
- Tool return values can be a string (sent as a `ToolMessage`), an object (serialized), or a `Command` (which can also update graph state).
- This is the small protocol that every framework in this part builds on: a JSON-schema description, a model-chosen call, an id-matched observation, and a loop. LangChain's contribution was standardizing it across providers before most SDKs did.

### Source 11: LangChain reference — `langchain_classic.agents.AgentExecutor`
**URL:** https://reference.langchain.com/python/langchain-classic/agents/agent/AgentExecutor

- The old loop as an object: `AgentExecutor` is a `Chain` with an `agent` (the policy: `BaseSingleActionAgent`, `BaseMultiActionAgent` or `Runnable`), `tools`, and knobs for `max_iterations` (default **15**), `max_execution_time`, `early_stopping_method` (`"force"` or `"generate"`), `handle_parsing_errors` and `return_intermediate_steps`.
- The agent's prompt had to carry an `agent_scratchpad` variable: the text of prior actions and observations, appended each turn. That scratchpad is the original agent state - a string, not a typed channel.
- `AgentExecutor` also inherited `Chain`'s memory and callback plumbing, which is why old LangChain agents and old conversational chains shared so much machinery.
- In 1.0 it moved to `langchain-classic` and is deprecated: `initialize_agent` is explicitly marked as deprecated in favour of `create_agent`, and the legacy agent base classes carry a removal target of `2.0.0`.

### Source 12: LangChain blog — "Agent Middleware" (8 Sep 2025)
**URL:** https://www.langchain.com/blog/agent-middleware

- The pre-1.0 diagnosis, from the company that shipped the first big agent abstraction: "There are now probably 100s of agent frameworks with the same core abstraction. They all suffer from the same downsides that the original LangChain agents suffered from: they do not give the developer enough control over context engineering when needed."
- The core is deliberately boring: a model, a prompt, a list of tools, and a loop that calls tools until the model stops calling them.
- What actually breaks in production is *context*: you want more than messages in state, control over exactly what goes into the model, and control over the sequence of steps.
- The 1.0 answer is `Middleware`, which can modify the loop rather than replace it. In the alpha description: `before_model` and `after_model` run around model calls and may update state or jump to other nodes; `modify_model_request` (later `wrap_model_call`) can change tools, prompt, message list, model, settings, output format and tool choice for one request.
- Ordering is explicit: middleware runs "sequentially on the way in to the model call ... and in reverse sequential order on the way back", like web-server middleware.
- It also unifies the zoo of prebuilt agent architectures (`supervisor`, `swarm`, `bigtool`, `deepagents`, `reflection`) into one composable mechanism.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Middleware drawn as an onion: the request passes through middleware 1 summarization, then middleware 2 PII redaction, then reaches the model call; the response comes back through the same layers in reverse order.">
<defs><marker id="r383d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Middleware is an onion around the model call</text>
<path class="ln" d="M30,44 H450" marker-end="url(#r383d)"/>
<text class="s m" x="30" y="38">request</text>
<text class="s m" x="240" y="38" text-anchor="middle">before_model, wrap_model_call</text>
<rect class="bxa" x="40" y="60" width="400" height="150" rx="8"/>
<text class="h" x="52" y="80">Middleware 1: summarization</text>
<rect class="bxa" x="80" y="90" width="320" height="90" rx="8"/>
<text class="h" x="92" y="110">Middleware 2: PII redaction</text>
<rect class="bxo" x="120" y="120" width="240" height="30" rx="5"/>
<text x="240" y="140" text-anchor="middle">model call</text>
<text class="s m" x="40" y="222">in: 1 → 2 → model</text>
<text class="s m" x="440" y="222" text-anchor="end">out: model → 2 → 1</text>
<path class="ln" d="M450,244 H30" marker-end="url(#r383d)"/>
<text class="s m" x="450" y="238" text-anchor="end">response</text>
<text class="s m" x="240" y="262" text-anchor="middle">after_model runs in reverse order</text>
</svg>
<figcaption>Each middleware wraps the ones inside it: requests go in 1, 2, model; responses come back model, 2, 1.</figcaption>
</figure>

### Source 13: LangChain blog — "LangChain and LangGraph Agent Frameworks Reach v1.0 Milestones" (22 Oct 2025)
**URL:** https://www.langchain.com/blog/langchain-langgraph-1dot0

- The division of labour is now explicit: "LangChain is the fastest way to build an AI agent - with a standard tool calling architecture, provider agnostic design, and middleware for customization. LangGraph is a lower level framework and runtime, useful for highly custom and controllable agents, designed to support production-grade, long running agents."
- `create_agent` is the new front door, and it is not a new engine: "The new `create_agent` function uses LangGraph under the hood to run this loop. It has a very similar feel to the `create_react_agent` function from `langgraph.prebuilts`, which has been used in production for a year."
- The loop it implements is the classic one: send messages to the model; if it returns tool calls, run the tools and append results; otherwise return the answer.
- Middleware ships with the release: human-in-the-loop (approve/edit/reject tool calls), summarization (condense old messages near the context limit) and PII redaction. Custom middleware can hook at several points.
- Structured output moved *into* the loop, removing the extra LLM call that used to generate it: `ToolStrategy` (artificial tool calling) or provider-native structured output.
- Package slimming: "Legacy functionality moves to `langchain-classic` for backwards compatibility", and `create_react_agent` is deprecated in `langgraph.prebuilt`. Python 3.10+ is required (3.9 hit EOL in October 2025).

### Source 14: LangChain docs — "What's new in LangChain v1" and "What's new in LangGraph v1"
**URL:** https://docs.langchain.com/oss/python/releases/langchain-v1 and https://docs.langchain.com/oss/python/releases/langgraph-v1

- LangChain v1 is described as three changes: `create_agent` as the standard agent API, standard content blocks (`.content_blocks` normalizes text, reasoning traces, citations and tool calls across providers), and a smaller namespace.
- Middleware is "the defining feature of `create_agent`": context engineering through dynamic prompts, summarization, selective tool access, state management and guardrails.
- The six hooks in the current docs: `before_agent` (before the agent runs: load memory, validate input), `before_model` (before each LLM call: update prompts, trim messages), `wrap_model_call` (around each LLM call), `wrap_tool_call` (around each tool call), `after_model` (after each response: validate, guardrails), `after_agent` (save results, cleanup).
- Prebuilt middleware includes `SummarizationMiddleware`, `HumanInTheLoopMiddleware`, `PIIMiddleware`, `ToolRetryMiddleware`, `ModelRetryMiddleware`, `ModelFallbackMiddleware`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `TodoListMiddleware`, `LLMToolSelectorMiddleware`, `ContextEditingMiddleware` and more.
- LangGraph v1 is "a stability-focused release": the graph primitives and execution model are unchanged; the notable change is deprecating `langgraph.prebuilt`, with its functionality moved to `langchain.agents`.

### Source 15: LangChain docs — "LangChain v1 migration guide"
**URL:** https://docs.langchain.com/oss/python/migrate/langchain-v1

- The exact hand-off: "Prior to v1.0, we recommended using `langgraph.prebuilt.create_react_agent` to build agents. Now, we recommend you use `langchain.agents.create_agent` to build agents."
- The rename table is the history in miniature: import path `langgraph.prebuilt` → `langchain.agents`; `prompt=` → `system_prompt=`; `pre_model_hook` → `before_model` middleware; `post_model_hook` → `after_model`; tool error handling → `wrap_tool_call`; structured output in a separate node → in the main loop; the streaming node name `"agent"` → `"model"`.
- Legacy imports moved: `from langchain.chains import LLMChain` becomes `from langchain_classic.chains import LLMChain`; retrievers, the indexing API and `hub` also moved to `langchain-classic`.
- Pre-bound models (a model already bound to tools) are no longer accepted by `create_agent`; pass the model and the tools separately.
- State schemas must be `TypedDict`; Pydantic models and dataclasses are no longer accepted. Runtime context moves from `config["configurable"]` to a typed `context` argument.

## The shape of the story

| Era | Public API | Where the loop lives | What you can change |
|---|---|---|---|
| 2022–23 | `Chain`, `AgentExecutor` | inside `AgentExecutor` | agent type, tools, iterations, parsing |
| 2023 | LCEL: `Runnable`, `|` | you compose it | every step, as data |
| 2024 | LangGraph `StateGraph` | in the graph you draw | nodes, edges, state, persistence |
| 2025 | `create_agent` + middleware | LangGraph runtime | hooks around the loop |

The direction of travel is constant: control moves outward. `AgentExecutor` hid the loop; LCEL exposed the pieces; LangGraph exposed the control flow; middleware exposed the points *around* a standard loop. Each step kept the previous one as an implementation detail - LangGraph runs on the Pregel-style superstep model, and `create_agent` returns a compiled LangGraph graph.

## The single fact

**LangChain's agent layer kept one loop (model → tools → model) and repeatedly changed who owns it: a fixed `AgentExecutor` in 2022-23, an editable LangGraph state machine in 2024-25, and in October 2025 a standard `create_agent` loop on top of that graph, where customization happens in middleware hooks (`before_model`, `wrap_model_call`, `wrap_tool_call`, `after_model`) instead of subclasses - while the old chains and executor live on in `langchain-classic`.**

## What is still missing

- LangSmith (tracing, evaluation, deployment) is only mentioned in passing; it deserves its own leaf.
- LangGraph Platform / LangSmith Agent Server (managed deployment, queues, cron) is not covered here.
- The JS/TypeScript packages follow the same story but with their own release notes; this report is Python-first.
- Performance numbers (latency or token overhead of the graph runtime vs a hand-written loop) are not published by LangChain in these sources, so none are quoted.
- The exact internal node layout of `create_agent` (how `model`, `tools` and middleware nodes compile into a graph) is documented piecemeal; the six hooks are the stable public picture.

## Next targets

- 381 Framework Motivation and 382 Framework Selection: the general case for a framework at all.
- 384 Microsoft: AutoGen + Semantic Kernel → Agent Framework - the same "two lineages merge" pattern.
- 385 OpenAI: Swarm → Agents SDK - a lighter lineage with handoffs.
- 386 Role-based crews (CrewAI).
- The book's existing LangGraph section in `content/book/ch12/09-agentic-ai.md` is the starting point for the state-machine half of this report.
