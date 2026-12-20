# 382 — Framework Selection

**Part:** Agents
**Status:** done
**Started:** 2026-12-20
**Method:** Primary docs first → cross-check the release facts → keep only numbers with a source

## What we are looking at

"Which agent framework?" is usually argued as a brand choice, and that is why it goes in circles. The useful reframe: an agent product is a stack of layers, and most comparisons mix them. At the bottom sits the model API (tokens and tool calls). Above it the framework (the loop, prompts, tools, memory). Above that the runtime (durable state, resume, human gates, streaming). At the top the harness (the product experience: permissions, sessions, approvals). A team can adopt one layer and build the rest, or rent all four.

Two questions decide almost every case. First, what shape is the control flow: does the model choose the path (a loop), does the developer (a graph), or is it split across roles (a crew) or handed between agents (handoffs)? Second, what must survive a restart: nothing (a script), the conversation (a session store), or a half-finished multi-step run with a human approval pending (a runtime with checkpoints)?

The measured part is smaller than the argument suggests. In one 2026 benchmark across 13 frameworks, 98–99% of each run was waiting on the model and framework code added under 2%. So the framework is not where quality or speed comes from. It is where control, operations and lock-in come from. That is what this note selects on.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Four layers of an agent product: the harness owns the product experience, the runtime owns durable state and recovery, the framework owns the agent loop and tools, and the model API supplies tokens and tool calls.">
<text class="h" x="20" y="24">One product, four layers</text>
<rect class="bx" x="20" y="40" width="460" height="40" rx="6"/>
<text class="h" x="32" y="58">Harness</text><text class="s m" x="32" y="72">product UX · permissions · sessions · approvals</text>
<rect class="bxa" x="20" y="92" width="460" height="40" rx="6"/>
<text class="h" x="32" y="110">Runtime</text><text class="s m" x="32" y="124">durable state · resume · human gates · streaming</text>
<rect class="bx" x="20" y="144" width="460" height="40" rx="6"/>
<text class="h" x="32" y="162">Framework</text><text class="s m" x="32" y="176">agent loop · prompts · tools · memory</text>
<rect class="bx" x="20" y="196" width="460" height="40" rx="6"/>
<text class="h" x="32" y="214">Model API</text><text class="s m" x="32" y="228">tokens in · tokens out · tool calls</text>
</svg>
<figcaption>The same product seen as four layers. Most framework arguments compare different layers without saying so.</figcaption>
</figure>

## The layer question: framework, runtime, harness

LangChain's own docs draw the line: "Understanding the distinctions between agent frameworks, agent runtimes, and agent harnesses helps you choose the right tool for your needs." Their concrete split is LangChain (framework), LangGraph (runtime) and Deep Agents (harness). Microsoft's Agent Framework makes the same move in one product: agents, an opinionated "Harness Agent" with planning and context compaction, and graph workflows.

What each layer actually owns:

- **Framework** — the modeling layer. Agent class, tool schemas, prompt assembly, message history, memory hooks, model adapters. You are buying ergonomics and integrations.
- **Runtime** — the execution layer. Durable state, checkpointing, resume, streaming, human-in-the-loop interrupts, concurrency. You are buying the ability to survive a crash and a person.
- **Harness** — the product layer. Sessions, permissions, approvals, subagents, file access, observability, a UI. You are buying a finished opinion.

The failure mode is buying up a layer you did not need: adopting a harness to get a `while` loop, or writing your own checkpointer because you picked a framework with no runtime. Name the layer first, then compare products inside it.

## Control flow is the real fork

Anthropic's distinction is still the cleanest cut: "Workflows are systems where LLMs and tools are orchestrated through predefined code paths", while agents are "systems where LLMs dynamically direct their own processes and tool usage". Every framework sits somewhere on that line, and where it sits changes what you can reason about at 3 a.m.

<figure class="dg">
<svg viewBox="0 0 500 272" role="img" aria-label="Four control-flow shapes: a loop where the model picks the next tool, a graph where the developer fixes the paths, a crew of role agents over a task list, and handoffs where one agent transfers to another.">
<defs>
<marker id="t382a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="t382b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="t382c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="t382d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="24">Four control-flow shapes</text>
<rect class="bx" x="20" y="36" width="220" height="100" rx="6"/>
<text class="h" x="32" y="58">Loop</text><text class="s m" x="76" y="58">model decides</text>
<rect class="bxa" x="32" y="76" width="76" height="28" rx="4"/><text class="s" x="70" y="94" text-anchor="middle">model</text>
<rect class="bx" x="152" y="76" width="56" height="28" rx="4"/><text class="s" x="180" y="94" text-anchor="middle">tools</text>
<path class="ln" d="M108,84 H150" marker-end="url(#t382a)"/>
<path class="ln" d="M150,96 H110" marker-end="url(#t382a)"/>
<rect class="bx" x="260" y="36" width="220" height="100" rx="6"/>
<text class="h" x="272" y="58">Graph</text><text class="s m" x="320" y="58">you decide</text>
<rect class="bxa" x="272" y="76" width="64" height="26" rx="4"/><text class="s" x="304" y="93" text-anchor="middle">route</text>
<rect class="bx" x="360" y="66" width="72" height="26" rx="4"/><text class="s" x="396" y="83" text-anchor="middle">retrieve</text>
<rect class="bx" x="360" y="106" width="72" height="26" rx="4"/><text class="s" x="396" y="123" text-anchor="middle">answer</text>
<path class="ln" d="M336,84 H358" marker-end="url(#t382b)"/>
<path class="ln dash" d="M304,102 C304,124 332,119 358,119" marker-end="url(#t382b)"/>
<path class="ln" d="M396,92 V104" marker-end="url(#t382b)"/>
<rect class="bx" x="20" y="156" width="220" height="100" rx="6"/>
<text class="h" x="32" y="178">Crew</text><text class="s m" x="72" y="178">roles over tasks</text>
<rect class="bx" x="32" y="196" width="56" height="26" rx="4"/><text class="s" x="60" y="213" text-anchor="middle">plan</text>
<rect class="bx" x="104" y="196" width="56" height="26" rx="4"/><text class="s" x="132" y="213" text-anchor="middle">write</text>
<rect class="bx" x="176" y="196" width="52" height="26" rx="4"/><text class="s" x="202" y="213" text-anchor="middle">review</text>
<path class="ln" d="M88,209 H102" marker-end="url(#t382c)"/>
<path class="ln" d="M160,209 H174" marker-end="url(#t382c)"/>
<rect class="bx" x="260" y="156" width="220" height="100" rx="6"/>
<text class="h" x="272" y="178">Handoff</text><text class="s m" x="330" y="178">transfer control</text>
<rect class="bxa" x="272" y="196" width="64" height="26" rx="4"/><text class="s" x="304" y="213" text-anchor="middle">triage</text>
<rect class="bx" x="364" y="182" width="60" height="24" rx="4"/><text class="s" x="394" y="198" text-anchor="middle">billing</text>
<rect class="bx" x="364" y="212" width="60" height="24" rx="4"/><text class="s" x="394" y="228" text-anchor="middle">tech</text>
<path class="ln" d="M336,204 L362,194" marker-end="url(#t382d)"/>
<path class="ln" d="M336,212 L362,224" marker-end="url(#t382d)"/>
</svg>
<figcaption>Loop: the model chooses. Graph: the developer chooses. Crew: roles split the work. Handoff: agents pass control.</figcaption>
</figure>

Concretely, in December 2026:

- **Loop-first:** OpenAI Agents SDK (agents, handoffs, guardrails, sessions, tracing), smolagents (`CodeAgent`, "the logic for agents fits in ~1,000 lines of code"), Vercel AI SDK's `ToolLoopAgent`.
- **Graph-first:** LangGraph (nodes, edges, shared state, checkpointers at every superstep), Microsoft Agent Framework workflows (graph-based, checkpoints at superstep boundaries), Google ADK 2.0 (graph workflows), LlamaIndex workflows.
- **Role-first:** CrewAI (agents with role, goal, backstory; tasks; sequential or hierarchical process) with event-driven Flows on top.
- **Handoff-first:** OpenAI Agents SDK (handoffs, agents-as-tools) and MAF's handoff orchestration.

Why graphs keep winning the production argument: the developer keeps the routing, so a stuck agent is a visible edge, not an invisible mood. As Google's ADK 2.0 post puts it: "For production-grade reliability, you need full deterministic control over your application flow."

## The landscape, dated

Frameworks converge on the same primitives and diverge on what they make easy. A dated map, accurate as of December 2026:

- **LangChain + LangGraph** (both 1.0, October 2025). LangChain 1.0's `create_agent` replaces `create_react_agent` and is built on the LangGraph runtime; middleware adds the customization. LangGraph is the low-level runtime: checkpointers for short-term memory, stores for long-term memory, `interrupt()` for human approval.
- **Microsoft Agent Framework** (1.0 GA, April 2026, .NET and Python). A merge of Semantic Kernel's enterprise foundations and AutoGen's orchestration; AutoGen has been in maintenance mode since October 2025. Built-in orchestrations: sequential, concurrent, handoff, group chat, magentic.
- **OpenAI Agents SDK** (March 2025). The production successor to the experimental Swarm: "a production-ready evolution of Swarm". Very few primitives, tracing on by default, model-agnostic through adapters beyond OpenAI's own API.
- **CrewAI.** Role-play agents plus tasks; Crews for collaboration, Flows for "structured, event-driven workflows". The easiest on-ramp for a team-shaped workflow, the least explicit control.
- **Google ADK** (2.0 in 2026; Python `v2.0.0` in May 2026). Multi-language (Python, JS, Go, Java, Kotlin), tight Google Cloud integration, graph workflows added in 2.0.
- **Pydantic AI** (1.0 September 2025, 2.0 June 2026). Typed, Pydantic-native, OpenTelemetry-native; the choice when type safety and plain Python are the priority.
- **The rest of the shelf:** LlamaIndex (agent workflows on top of its data framework), Haystack (component pipelines plus an Agent component, deepset), Mastra (TypeScript), Vercel AI SDK (TypeScript, UI-friendly), smolagents (the minimal reference implementation).

There is no "best" in that list. Each line is a different answer to "what will you make easy and what will you make me write?"

## What it actually costs

AIMultiple benchmarked 13 agent frameworks in October 2026 over 6,500 runs. Average cost per 1,000 runs ranged from about $1.41 to $1.88, a spread of about $0.47. Between 98% and 99% of wall time was waiting on the model, and framework code added 0.04–0.14 s per run, under 2% of the total.

<figure class="dg">
<svg viewBox="0 0 480 180" role="img" aria-label="A bar for one agent run: 98 to 99 percent is waiting on the model, and a thin slice of 1 to 2 percent is framework code, 0.04 to 0.14 seconds.">
<text class="h" x="20" y="24">Where one agent run spends its time</text>
<rect class="bxa" x="20" y="44" width="431" height="34" rx="3"/>
<rect class="bxw" x="451" y="44" width="9" height="34" rx="2"/>
<text class="s" x="36" y="65">waiting on the model · 98–99%</text>
<path class="ln" d="M455,78 V96 H250"/>
<text class="s m" x="250" y="112">framework code: ~1–2% · 0.04–0.14 s</text>
<text class="s m" x="20" y="144">6,500 runs, 13 frameworks: $1.41–$1.88 per 1,000 runs.</text>
<text class="s m" x="20" y="164">The gap between frameworks is smaller than one model upgrade.</text>
</svg>
<figcaption>One benchmark, one workload: the framework's own code is a rounding error next to the model call.</figcaption>
</figure>

Treat that as an order of magnitude, not a ranking: one workload, one provider, one month. Its message is robust though. If framework overhead is 1–2%, then choosing on speed is optimizing the wrong variable. Choose on control flow, state, observability, deployment and the exit.

## The rubric

The Agentic Systems Patterns book has the best compact checklist. Twelve criteria, each a question:

| Criterion | Question |
| --- | --- |
| Control flow | Does it support chains, graphs, loops, routing and human gates? |
| State | Can it persist, resume, inspect and migrate state? |
| Tooling | Can tools be typed, scoped, tested and audited? |
| Multi-agent | Can it represent roles, handoffs and ownership clearly? |
| Memory | Does it separate working, episodic, semantic and procedural memory? |
| Evaluation | Can evals run against routes, tools, traces and final outputs? |
| Observability | Does it expose model calls, tool calls, costs, latency and errors? |
| Security | Can tools and agents run with least privilege? |
| Deployment | Can it run where your system must run? |
| Escape hatch | Can you drop to code when the abstraction is wrong? |
| Portability | Can prompts, tools, evals, policies and state survive a framework change? |
| Ownership | Can your team debug production failures without waiting on framework internals? |

Three of these decide most real cases. **Control flow** must match the workflow's shape, not the demo's. **State** is the line between a toy and a product: if a run cannot resume after a crash or an approval, it is a chat, not an agent. **Portability** is the option you buy today against the exit you will need later.

The 12-Factor Agents list says the same from the other side: "Own your control flow", "Own your context window", "Small, focused agents". A framework that owns your control flow and hides your context window is working against you, however nice its API is.

## A procedure that fits on a card

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Five steps of a framework trial: write the constraint sheet, shortlist two or three, build a vertical slice of one real workflow, check the exit path, then decide and set a review date.">
<text class="h" x="20" y="24">A framework trial you can finish in a day</text>
<path class="gr" d="M34,48 V208"/>
<circle class="bxa" cx="34" cy="48" r="11"/><text class="s" x="34" y="52" text-anchor="middle">1</text>
<text class="h" x="56" y="46">Constraint sheet</text><text class="s m" x="56" y="62">deploy target · language · state · human gates · team</text>
<circle class="bxa" cx="34" cy="88" r="11"/><text class="s" x="34" y="92" text-anchor="middle">2</text>
<text class="h" x="56" y="86">Shortlist 2–3</text><text class="s m" x="56" y="102">every one passes the constraints; read their docs</text>
<circle class="bxa" cx="34" cy="128" r="11"/><text class="s" x="34" y="132" text-anchor="middle">3</text>
<text class="h" x="56" y="126">Vertical slice</text><text class="s m" x="56" y="142">one real workflow, hardest requirement included</text>
<circle class="bxa" cx="34" cy="168" r="11"/><text class="s" x="34" y="172" text-anchor="middle">4</text>
<text class="h" x="56" y="166">Exit check</text><text class="s m" x="56" y="182">export state, prompts, tools and evals</text>
<circle class="bxa" cx="34" cy="208" r="11"/><text class="s" x="34" y="212" text-anchor="middle">5</text>
<text class="h" x="56" y="206">Decide + review date</text><text class="s m" x="56" y="222">write why, and what would change your mind</text>
</svg>
<figcaption>Most framework decisions are made on step 0 (a demo) and step 5 (a feeling). The slice in the middle is what makes it a decision.</figcaption>
</figure>

The slice is the important part. One real workflow, built in each candidate, with the hardest requirement present from day one:

- kill the process mid-run, restart, and check the run resumes;
- pause for a human approval and resume;
- make a tool fail and check the error gets back to the model usefully;
- stream one step to a UI;
- read one trace end to end;
- run one eval on a real case;
- export the state and see whether it is a document or a pickle.

If a framework cannot do the slice, its README does not matter. If it can, the remaining differences are taste and operations. Timebox it: a day or two per candidate, not a sprint.

## The exit is part of the choice

The best public data point on switching comes from Vasco, which rebuilt its agent "on a different agent framework four times in sixteen months". Their numbers: 1.5 weeks to move ADK to Mastra with two developers and about 50 PRs, 37k lines of the old stack deleted across 395 files, and no disruption because agents ran behind a feature flag.

The instructive part is why they moved. It was not the code. On Google's managed Agent Engine, "we were no longer in control of the agents we deployed. We didn't have access to all the logs. Behavior in production diverged from behavior on our machines, and we had no way to see why." That is a deployment-platform lock-in, one layer above the framework, and it is the layer people forget to check.

Design-for-exit rules that follow:

- Prompts and tool schemas live in your repo, as plain text and JSON Schema, not only in the framework's config language.
- Tools are plain functions with typed inputs; the framework adapter is thin.
- State is serialized and exportable; test the export before you need it.
- Evals run outside the framework, against traces and outputs.
- One adapter boundary around the framework, so the rest of the code does not import it.

## Anti-patterns

- **Choosing by demo or star count.** The demo shows the happy path; the rubric is about the unhappy one.
- **Framework-first architecture.** Letting the framework's primitives define the product, instead of the product choosing the primitives.
- **Renting a harness for a loop.** A 60-line loop does not need a platform with a UI, a session store and a deployment opinion.
- **No state export.** If the run state only lives in the framework's database, the framework is now your database.
- **Ignoring the platform above the framework.** The Vasco lesson: logs and behavior you cannot see are worse than an ugly API.
- **Benchmarking the framework on speed.** 98–99% of the time is the model; you are measuring noise.
- **Switching frameworks for a prompt problem.** Most "the framework is bad" bugs are workflow design or context management.

## The single fact

A framework is a layer, not an architecture: pick the smallest layer that covers your hardest requirement (usually durable state or multi-agent control), keep prompts, tools, state and evals portable, and timebox the choice. The measured framework cost is 1–2% of a run, so decide on control flow, state, observability and the exit, never on speed.

## Source list

1. Anthropic, *Building effective agents* — https://www.anthropic.com/engineering/building-effective-agents
2. LangChain, *Runtimes, frameworks, and harnesses* — https://docs.langchain.com/oss/python/concepts/products
3. LangChain, *LangGraph overview* — https://docs.langchain.com/oss/python/langgraph/overview
4. LangChain, *Persistence* and *Checkpointers* — https://docs.langchain.com/oss/python/langgraph/persistence
5. Microsoft, *Agent Framework overview* — https://learn.microsoft.com/en-us/agent-framework/overview/agent-framework-overview
6. Microsoft, *Workflow orchestrations* — https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/
7. Microsoft, *Agent Framework 1.0* (blog, April 2026) — https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-version-1-0/
8. OpenAI, *Agents SDK docs* and *Multi-agent orchestration* — https://openai.github.io/openai-agents-python/
9. OpenAI, *New tools for building agents* (March 2025) — https://openai.com/index/new-tools-for-building-agents/
10. OpenAI, *Swarm README* (experimental predecessor) — https://github.com/openai/swarm
11. CrewAI, *Crews* and *Flows* — https://docs.crewai.com/en/concepts/crews
12. Google, *Agent Development Kit docs* and ADK 2.0 release notes — https://google.github.io/adk-docs/
13. Pydantic, *Pydantic AI v1* and v2 announcement — https://pydantic.dev/articles/pydantic-ai-v1
14. Hugging Face, *smolagents README* — https://github.com/huggingface/smolagents
15. Vercel, *AI SDK agents overview* — https://ai-sdk.dev/docs/agents/overview
16. Mastra, *Agents overview* — https://mastra.ai/docs/agents/overview
17. Haystack, *Agents* — https://docs.haystack.deepset.ai/docs/agents
18. LlamaIndex, *Agents* — https://docs.llamaindex.ai/en/stable/module_guides/deploying/agents/
19. Arize, *AI agent frameworks compared* (November 2026) — https://arize.com/ai-agents/agent-frameworks/
20. AIMultiple, *Agentic framework benchmark* (October 2026) — https://aimultiple.com/agentic-frameworks
21. GTuritto, *Agentic Systems Patterns: Framework Selection* — https://gturitto.github.io/Agentic-Systems-Patterns/book/agent-engineering-practice/framework-selection/
22. HumanLayer, *12-Factor Agents* — https://github.com/humanlayer/12-factor-agents
23. Vasco Engineering, *Four Agent Frameworks in Sixteen Months* (July 2026) — https://engineering.vasco.app/articles/four-agent-frameworks/
