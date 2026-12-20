# 384 — Microsoft: AutoGen + Semantic Kernel → Agent Framework

**Part:** 10 Agents
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Three Microsoft frameworks, one lineage. **AutoGen** started in Microsoft Research as a
conversational multi-agent framework (paper, August 2023) and was rewritten in January 2025
around an event-driven actor runtime, with a high-level AgentChat API on top. **Semantic
Kernel** (SK) started in March 2023 as enterprise AI middleware: a Kernel dependency-injection
container, plugins/functions, model connectors, memory, filters, telemetry, plus its own Agent
Framework and Process Framework; it reached 1.0 in C# in December 2023 and in Python/Java in
May 2024. **Microsoft Agent Framework** (MAF) is their single successor, built by the same
teams: public preview on 1 October 2025, release candidate in February 2026, and 1.0 GA on
3 April 2026 for .NET and Python (the Go SDK lives in its own repo in public preview). MAF
takes AutoGen's agent abstractions and orchestration patterns, adds Semantic Kernel's
production features (sessions, type safety, middleware, telemetry), and adds graph-based
workflows with checkpointing and human-in-the-loop. Both predecessors are now in maintenance
mode: the AutoGen repository was archived on 20 November 2026, and Semantic Kernel 1.x is
supported for at least a year after MAF's GA.

## Deep reads

### Source 1: AutoGen paper — "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation"
**URL:** https://arxiv.org/abs/2308.08155
**Authors:** Qingyun Wu, Gagan Bansal, Jieyu Zhang, Yiran Wu, Beibin Li, Erkang Zhu, Li Jiang, Xiaoyun Zhang, Shaokun Zhang, and others (Microsoft Research + collaborators)

- Submitted 16 August 2023 (v1), last revised 3 October 2023 (v2).
- The core abstraction is the **conversable agent**: an agent is configured with a mix of LLMs, human input and tools, and agents solve a task by exchanging messages.
- Multi-agent conversation is the programming model: instead of one prompt chain, you compose participants and let the conversation drive control flow.
- This is the research root of the "agents talk to each other" style that later became AgentChat teams (group chat, debate, review, code execution).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="AutoGen's conversational model: a user proxy agent and an assistant agent exchange messages, and a group chat manager decides who speaks next.">
<defs><marker id="r384a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">AutoGen: conversation as the program</text>
<rect class="bx" x="24" y="48" width="150" height="54" rx="6"/><text class="h" x="99" y="70" text-anchor="middle">UserProxyAgent</text><text class="s m" x="99" y="89" text-anchor="middle">human input + code</text>
<rect class="bxa" x="306" y="48" width="150" height="54" rx="6"/><text class="h" x="381" y="70" text-anchor="middle">AssistantAgent</text><text class="s m" x="381" y="89" text-anchor="middle">LLM + tools</text>
<path class="la" d="M174,64 H300" marker-end="url(#r384a)"/><text class="s ac" x="237" y="58" text-anchor="middle">task</text>
<path class="ln dash" d="M306,88 H180" marker-end="url(#r384a)"/><text class="s m" x="243" y="104" text-anchor="middle">reply / result</text>
<rect class="bx" x="132" y="132" width="216" height="46" rx="6"/><text x="240" y="152" text-anchor="middle">GroupChatManager</text><text class="s m" x="240" y="169" text-anchor="middle">picks the next speaker</text>
<path class="ln" d="M240,132 V106" marker-end="url(#r384a)"/>
<text class="s m" x="240" y="204" text-anchor="middle">termination condition ends the loop</text>
<text class="s m" x="240" y="224" text-anchor="middle">v0.4 added Core, AgentChat and Extensions layers</text>
</svg>
<figcaption>Agents are chat participants; a manager or a team policy decides who speaks next until the conversation terminates.</figcaption>
</figure>

### Source 2: AutoGen v0.4 blog (Microsoft Research, 14 January 2025)
**URL:** https://www.microsoft.com/en-us/research/blog/autogen-v0-4-reimagining-the-foundation-of-agentic-ai-for-scale-extensibility-and-robustness/
**Authors:** Adam Fourney, Ahmed Awadallah, Cheng Tan, Erkang (Eric) Zhu, Gagan Bansal, Jack Gerrits, and others

- Title claim: "Reimagining the foundation of agentic AI for scale, extensibility, and robustness."
- v0.4 is a full rewrite, not an API patch. The architecture becomes **event-driven and actor-model based**: agents are actors that receive and send messages through a runtime, instead of objects calling each other directly.
- It is split into layers: **Core** (the actor runtime and message-passing primitives), **AgentChat** (the high-level conversational API), and **Extensions** (model clients, code executors, memory stores, tools).
- The rewrite brought async-first APIs, cross-language support (Python and .NET), observability hooks, and the ability to distribute agents across processes with a gRPC runtime.
- Cost of the rewrite: the 0.2 `ConversableAgent` API was replaced, so 0.2 code needed migration.

### Source 3: AutoGen AgentChat and Core docs
**URL:** https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/
**URL:** https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/

- AgentChat gives the "batteries included" layer: `AssistantAgent`, `UserProxyAgent`, code executor agents, and ready-made **teams**:
  - `RoundRobinGroupChat` — fixed turn order.
  - `SelectorGroupChat` — an LLM or function selects the next speaker.
  - `Swarm` — agents hand off to each other via handoff messages.
  - `MagenticOneGroupChat` — a manager plans, delegates and tracks progress.
- Teams share the same knobs: termination conditions (max messages, text mention, token limit, external condition), streaming, save/load of state, and human-in-the-loop input.
- Core is the lower layer: runtime, message envelopes, topics and subscriptions, plus distributed runtimes. AutoGen Studio sits above AgentChat as a low-code UI.
- Extensions supply providers and tools: OpenAI/Azure/Anthropic/Ollama clients, MCP workbench, Docker/Jupyter code executors, vector memory (ChromaDB, Mem0), web surfer.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="AutoGen v0.4's three layers: AgentChat teams on top, the Core event-driven actor runtime in the middle, Extensions underneath; model clients, code executors, memory and MCP tools plug into the runtime.">
<defs><marker id="r384b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="24" y="20" width="432" height="62" rx="6"/><text class="h" x="240" y="42" text-anchor="middle">AgentChat</text><text class="s" x="240" y="62" text-anchor="middle">AssistantAgent · UserProxyAgent · GroupChat · Swarm · Magentic</text>
<rect class="bx" x="24" y="106" width="432" height="70" rx="6"/><text class="h" x="240" y="128" text-anchor="middle">Core: actor runtime</text><text class="s" x="240" y="148" text-anchor="middle">messages · topics · subscriptions · gRPC workers</text><text class="s m" x="240" y="166" text-anchor="middle">event-driven, async, cross-language</text>
<rect class="bx" x="24" y="200" width="432" height="62" rx="6"/><text class="h" x="240" y="222" text-anchor="middle">Extensions</text><text class="s" x="240" y="242" text-anchor="middle">model clients · code executors · memory · MCP tools</text>
<path class="ln" d="M240,82 V102" marker-end="url(#r384b)"/>
<path class="ln" d="M240,176 V196" marker-end="url(#r384b)"/>
<text class="s m" x="240" y="288" text-anchor="middle">v0.4 (Jan 2025) replaced the 0.2 ConversableAgent API</text>
</svg>
<figcaption>The rewrite put a message-passing runtime under the conversational API and moved providers into pluggable extensions.</figcaption>
</figure>

### Source 4: Semantic Kernel documentation
**URL:** https://learn.microsoft.com/en-us/semantic-kernel/overview/
**URL:** https://learn.microsoft.com/en-us/semantic-kernel/concepts/kernel
**URL:** https://learn.microsoft.com/en-us/semantic-kernel/concepts/plugins/

- "Semantic Kernel is a lightweight, open-source development kit that lets you easily build AI agents and integrate the latest AI models into your C#, Python, or Java codebase." It is "an efficient middleware that enables rapid delivery of enterprise-grade solutions."
- "Version 1.0+ support across C#, Python, and Java" means stable APIs with a commitment to non-breaking changes. C# 1.0 shipped in December 2023; Python and Java 1.0 followed in May 2024.
- The **Kernel** is the centre: "the kernel is a Dependency Injection container that manages all of the services and plugins necessary to run your AI application."
- **Plugins** are the action surface: "With plugins, you can encapsulate your existing APIs into a collection that can be used by an AI." A plugin is a set of functions, either native code, prompt templates, or OpenAPI imports.
- Around that core SK provides: AI service connectors (OpenAI, Azure OpenAI, Anthropic, Gemini, Hugging Face, Ollama), vector-store connectors and memory abstractions, filters/hooks, telemetry, and planners (the old Planner gave way to model function calling).
- SK also grew two higher-level pieces: the **Agent Framework** (`ChatCompletionAgent`, `AzureAIAgent`, `OpenAIAssistantAgent`, `AgentThread` for conversation state) and the **Process Framework** for business processes. The Process Framework docs call it "a robust solution for automating complex workflows", where "each step... performs tasks by invoking user-defined Kernel Functions, utilizing an event-driven model", and note the package was still experimental.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Semantic Kernel's Kernel as a dependency-injection hub: AI connectors, plugins and functions, memory and vector stores, filters and telemetry, and agents or processes all connect to the Kernel, which feeds the model.">
<defs><marker id="r384c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="160" y="112" width="160" height="64" rx="8"/><text class="h" x="240" y="138" text-anchor="middle">Kernel</text><text class="s m" x="240" y="158" text-anchor="middle">DI container</text>
<rect class="bx" x="16" y="24" width="176" height="48" rx="6"/><text class="s" x="104" y="44" text-anchor="middle">AI connectors</text><text class="s m" x="104" y="61" text-anchor="middle">OpenAI · Azure · others</text>
<rect class="bx" x="288" y="24" width="176" height="48" rx="6"/><text class="s" x="376" y="44" text-anchor="middle">Plugins / functions</text><text class="s m" x="376" y="61" text-anchor="middle">native · prompt · OpenAPI</text>
<rect class="bx" x="16" y="216" width="176" height="48" rx="6"/><text class="s" x="104" y="236" text-anchor="middle">Memory / vector stores</text><text class="s m" x="104" y="253" text-anchor="middle">RAG · long-term context</text>
<rect class="bx" x="288" y="216" width="176" height="48" rx="6"/><text class="s" x="376" y="236" text-anchor="middle">Filters · telemetry</text><text class="s m" x="376" y="253" text-anchor="middle">hooks · observability</text>
<path class="ln" d="M192,60 L196,108" marker-end="url(#r384c)"/>
<path class="ln" d="M288,60 L284,108" marker-end="url(#r384c)"/>
<path class="ln" d="M192,240 L196,180" marker-end="url(#r384c)"/>
<path class="ln" d="M288,240 L284,180" marker-end="url(#r384c)"/>
<text class="s m" x="240" y="286" text-anchor="middle">Agents and Process Framework are built on the same Kernel</text>
</svg>
<figcaption>Semantic Kernel is middleware around one Kernel: connectors, plugins, memory, filters and telemetry all register there, and agents reuse them.</figcaption>
</figure>

### Source 5: "Introducing Microsoft Agent Framework" (Microsoft Foundry Blog, 1 October 2025)
**URL:** https://devblogs.microsoft.com/foundry/introducing-microsoft-agent-framework-the-open-source-engine-for-agentic-ai-apps

- Positioned as the open-source engine for agentic AI apps, in .NET and Python.
- The comparison table puts the lineage in one view. Semantic Kernel: "Stable SDK with enterprise connectors, workflows, and observability". AutoGen: "Experimental multi-agent orchestration from research". Agent Framework: "Unified SDK combining innovation + enterprise readiness".
- Interop row: SK had "Plugins, connectors, and support for MCP, A2A, OpenAPI"; AutoGen "Tool integration supported; lacks standardized cross-runtime protocols"; MAF "Built-in connectors, MCP + A2A + OpenAPI".
- Orchestration row: SK "Deterministic + dynamic orchestration (Agent Framework, Process Framework)"; AutoGen dynamic LLM orchestration; MAF both plus graph workflows.
- The same blog says MAF is built by the same teams and is the successor to both, not a third competing product.

### Source 6: "Microsoft Agent Framework Version 1.0" (Microsoft Agent Framework blog, 3 April 2026)
**URL:** https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-version-1-0
**Author:** Shawn Henry

- "Today, we're thrilled to announce that Microsoft Agent Framework has reached version 1.0 for both .NET and Python. This is the production-ready release: stable APIs, and a commitment to long-term support."
- "When we introduced Microsoft Agent Framework last October, we set out to unify the enterprise-ready foundations of Semantic Kernel with the innovative orchestrations of AutoGen into a single, open-source SDK. When we hit Release Candidate in February, we locked the feature surface and invited the community to put it through its paces."
- Packages: Python `agent-framework`, .NET `Microsoft.Agents.AI`; MIT licensed. The Go SDK is a separate repository (`microsoft/agent-framework-go`) in public preview.
- 1.0 covers: single agents and service connectors, tools and MCP, multi-agent workflows and orchestrations, streaming, observability, human-in-the-loop, and interoperability via A2A and MCP.

### Source 7: MAF overview and concepts (Microsoft Learn)
**URL:** https://learn.microsoft.com/en-us/agent-framework/overview
**URL:** https://learn.microsoft.com/en-us/agent-framework/concepts/agents/
**URL:** https://learn.microsoft.com/en-us/agent-framework/concepts/workflows/

- Four areas: **Agents** (an LLM, tools, MCP servers, instructions, middleware, context providers and session state behind one run interface), **Harness Agent** (batteries-included long-horizon agent: planning, todos, context compaction, memory, tool approval, observability), **Workflows** (functional and graph-based explicit execution paths), **Integrations**.
- The overview describes MAF as combining AutoGen's simple agent abstractions with Semantic Kernel's enterprise features (session-based state management, type safety, middleware, telemetry) and adding graph-based workflows for explicit multi-agent orchestration. It calls MAF the direct successor created by the same teams that made AutoGen and Semantic Kernel.
- A useful piece of advice on the same page: if you can write a function to do the job, do that instead of reaching for an agent.
- Workflows: .NET uses `WorkflowBuilder` with typed executors, edges and conditions, fan-out/fan-in, events and checkpoints at superstep boundaries; compatible workflows can be exposed as an agent with `AsAIAgent()`. Python adds an experimental functional API. Capabilities include human-in-the-loop pauses, checkpoint and resume, declarative workflows, visualization and OpenTelemetry tracing.

### Source 8: Orchestrations in MAF
**URL:** https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/

- Five built-in patterns: **Sequential** (one after another), **Concurrent** (parallel), **Handoff** (agents transfer control), **Group Chat** (shared conversation), **Magentic** (a manager coordinates specialists).
- Group chat is "a star topology, with an orchestrator in the middle": the orchestrator selects the next speaker by round-robin, prompt or custom logic.
- These are the AutoGen team patterns, now expressed as workflow components rather than a separate `GroupChat` class. Orchestrations support human-in-the-loop via tool approval and request-for-information.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The merge: AutoGen contributes conversational orchestration and Semantic Kernel contributes enterprise plumbing; Microsoft Agent Framework 1.0 combines them into agents, graph workflows, built-in orchestrations and integrations.">
<defs><marker id="r384d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="16" width="208" height="72" rx="6"/><text class="h" x="120" y="38" text-anchor="middle">AutoGen</text><text class="s" x="120" y="58" text-anchor="middle">conversations · teams</text><text class="s m" x="120" y="76" text-anchor="middle">actor runtime from research</text>
<rect class="bx" x="256" y="16" width="208" height="72" rx="6"/><text class="h" x="360" y="38" text-anchor="middle">Semantic Kernel</text><text class="s" x="360" y="58" text-anchor="middle">Kernel · plugins · connectors</text><text class="s m" x="360" y="76" text-anchor="middle">filters · telemetry · memory</text>
<path class="ln" d="M120,88 L200,124" marker-end="url(#r384d)"/>
<path class="ln" d="M360,88 L280,124" marker-end="url(#r384d)"/>
<rect class="bxa" x="96" y="128" width="288" height="46" rx="7"/><text class="h" x="240" y="148" text-anchor="middle">Microsoft Agent Framework 1.0</text><text class="s m" x="240" y="165" text-anchor="middle">GA April 2026 · MIT · .NET + Python</text>
<rect class="bx" x="16" y="196" width="216" height="54" rx="6"/><text class="s" x="124" y="218" text-anchor="middle">Agents</text><text class="s m" x="124" y="237" text-anchor="middle">tools · MCP · A2A · sessions</text>
<rect class="bx" x="248" y="196" width="216" height="54" rx="6"/><text class="s" x="356" y="218" text-anchor="middle">Workflows</text><text class="s m" x="356" y="237" text-anchor="middle">graph · checkpoints · HITL</text>
<rect class="bx" x="16" y="262" width="216" height="54" rx="6"/><text class="s" x="124" y="284" text-anchor="middle">Orchestrations</text><text class="s m" x="124" y="303" text-anchor="middle">sequential · concurrent · handoff</text>
<rect class="bx" x="248" y="262" width="216" height="54" rx="6"/><text class="s" x="356" y="284" text-anchor="middle">Group chat · Magentic</text><text class="s m" x="356" y="303" text-anchor="middle">the AutoGen patterns, rebuilt</text>
</svg>
<figcaption>MAF is the merge of the two codebases' ideas: AutoGen's orchestration, Semantic Kernel's production plumbing, plus a workflow engine.</figcaption>
</figure>

### Source 9: "Semantic Kernel and Microsoft Agent Framework" (7 October 2025)
**URL:** https://devblogs.microsoft.com/agent-framework/semantic-kernel-and-microsoft-agent-framework/
**Author:** Shawn Henry

- "Microsoft Agent Framework is the successor to Semantic Kernel for building AI agents."
- The post promises Semantic Kernel 1.x support for at least one year after MAF reaches GA, i.e. through at least April 2027, while guiding new agent work to MAF. The Semantic Kernel GitHub README now says "Semantic Kernel is now Microsoft Agent Framework!".
- For AutoGen, Microsoft's October 2025 update said the project moves to maintenance: critical bug fixes and security fixes only, with new feature work going into MAF. The `microsoft/autogen` repository was archived by its owner on 20 November 2026, so it is now read-only.

### Source 10: Migration guides (AutoGen → MAF, Semantic Kernel → MAF)
**URL:** https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen
**URL:** https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-semantic-kernel

- AutoGen → MAF: model clients become MAF chat clients; `AssistantAgent` becomes an MAF `Agent`; `FunctionTool` becomes the `@tool` decorator; group chat/teams become workflow orchestration builders; an agent used as a tool stays available as the agent-as-tool pattern; MAF adds middleware, hosted tools and the Responses API.
- Conversation state: AutoGen's team state and SK's `AgentThread` both become `AgentSession` in MAF, which is the serializable state object a run takes.
- SK → MAF: `Kernel` + plugins become an `Agent` + tools; `ChatCompletionAgent`, `AzureAIAgent` and `OpenAIAssistantAgent` collapse into one `Agent` type; namespaces move from `Microsoft.SemanticKernel` to `Microsoft.Agents.AI`. Existing SK functions are not thrown away: `KernelFunction.as_agent_framework_tool()` bridges them into MAF tools.

## The single fact

One lineage, three names: AutoGen gave Microsoft conversational multi-agent orchestration, Semantic Kernel gave it enterprise plumbing, and Microsoft Agent Framework (1.0, 3 April 2026) is the merged successor. AutoGen is archived and Semantic Kernel is in maintenance, so new Microsoft agent work should start on MAF.

## Source list

1. `arxiv-2308-08155.md` — the AutoGen paper: conversable agents, multi-agent conversation as the programming model
2. `autogen-v04-blog.md` — the v0.4 rewrite: event-driven actor model, Core/AgentChat/Extensions
3. `autogen-agentchat-docs.md` / `autogen-core-docs.md` — teams (round-robin, selector, swarm, magentic), termination, HITL, runtime and topics
4. `semantic-kernel-overview.md` / `kernel.md` / `plugins.md` / `process-framework.md` — Kernel as DI container, plugins, connectors, filters, Process Framework
5. `maf-introducing-blog.md` — the October 2025 announcement and the SK/AutoGen/MAF comparison
6. `maf-1-0-blog.md` — 1.0 GA, April 2026, stable APIs and long-term support
7. `maf-overview.md` / `maf-agents.md` / `maf-workflows.md` — four areas, agent concepts, graph workflows and checkpoints
8. `maf-orchestrations.md` — sequential, concurrent, handoff, group chat, Magentic
9. `sk-and-maf-blog.md` + repo status — SK successor statement, one-year support promise, AutoGen archived
10. `maf-migration-autogen.md` / `maf-migration-sk.md` — API mapping and `AgentSession`
