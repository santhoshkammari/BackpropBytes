# 381 — Framework Motivation

**Part:** 10 Agents > Agent Frameworks
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read primary sources → notes → report

## What the question is

An "agent framework" is a library or runtime that gives you the agent loop plus a set of opinions around it. The question *why use one* is really three questions: how much does the loop cost to write, what does the framework add, and what does it take away.

Start from the plainest definition. Simon Willison (2025-09-18, https://simonwillison.net/2025/sep/18/agents/): "An LLM agent runs tools in a loop to achieve a goal." That is the whole core. Everything else is scaffolding.

## The loop is small

The pattern comes from ReAct (Yao et al., 2022, https://arxiv.org/abs/2210.03629): interleave a reasoning trace with an action, feed the observation back, repeat. In code:

```
messages = [system, user]
while not done:
    reply = model(messages, tools)
    messages.append(reply)
    for call in reply.tool_calls:
        messages.append(run(call))
```

With a step cap, error handling and a duplicate-call check, that is still under a hundred lines. The frameworks agree:

- smolagents: "The logic for agents fits in ~thousand lines of code. We kept abstractions to their minimal shape above raw code!" (https://huggingface.co/docs/smolagents/en/index).
- OpenAI Swarm: "lightweight, highly controllable, and easily testable … an educational framework … not intended for production" (https://github.com/openai/swarm).
- The OpenAI Agents SDK, which replaced Swarm, describes itself as "very lightweight" with a small number of primitives: agents, handoffs, guardrails, sessions, tracing (https://openai.github.io/openai-agents-python/).

So the loop is not the reason frameworks exist. Nobody needs a dependency to write fifteen lines.

## The three problems production adds

The LangGraph team asked what makes an agent different from ordinary software, and boiled it to three things (https://www.langchain.com/blog/building-langgraph):

1. **Latency** is measured in seconds to hours, not milliseconds, and many model calls compose.
2. **Retrying is expensive.** A long task that fails at step 40 cannot just start again; you re-pay every call.
3. **Non-determinism** means you need checkpoints, human approvals and testing that plain request/response code never needed.

That framing explains most of the feature list. A crash is not a lost HTTP request; it is a half-finished investigation with money spent and context built. A bad step is not a bug you can reproduce; it is one sample from a distribution, so you need to record the exact messages to debug it. And a dangerous action (send the email, merge the PR) needs a pause point where a human can look before it continues.

The older surveys frame agents the same way. Lilian Weng (2023) splits an agent into planning, memory and tool use (https://lilianweng.github.io/posts/2023-06-23-agent/). Chip Huyen (2025) splits it into tools, planning, and failure modes/evaluation, and notes that the model is the planner while the surrounding system supplies everything it cannot do (https://huyenchip.com/2025/01/07/agents.html). Andrew Ng's four patterns (reflection, tool use, planning, multi-agent collaboration) are the same idea at the workflow level (https://www.deeplearning.ai/the-batch/how-agents-can-improve-llm-performance).

## What a framework actually sells

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Four layers stacked: the model API, a hand-written loop, an agent framework, and a harness or runtime. Each layer adds more control and hides more.">
<defs><marker id="r381a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Four layers, one loop</text>
<rect class="bx" x="20" y="40" width="440" height="54" rx="6"/>
<text class="h" x="38" y="63">1. Model API</text>
<text class="s m" x="38" y="82">messages in, tokens out. You own everything else.</text>
<text class="s mono m" x="442" y="63" text-anchor="end">openai / anthropic</text>
<path class="ln" d="M240,94 V112" marker-end="url(#r381a1)"/>
<rect class="bxa" x="20" y="112" width="440" height="54" rx="6"/>
<text class="h" x="38" y="135">2. Hand-written loop</text>
<text class="s m" x="38" y="154">call, run tools, append results, repeat, cap steps</text>
<text class="s mono m" x="442" y="135" text-anchor="end">~50-100 lines</text>
<path class="ln" d="M240,166 V184" marker-end="url(#r381a1)"/>
<rect class="bxa" x="20" y="184" width="440" height="54" rx="6"/>
<text class="h" x="38" y="207">3. Agent framework</text>
<text class="s m" x="38" y="226">state, approvals, graph, providers, tracing, tools</text>
<text class="s mono m" x="442" y="207" text-anchor="end">LangGraph / CrewAI / ADK</text>
<path class="ln" d="M240,238 V256" marker-end="url(#r381a1)"/>
<rect class="bxo" x="20" y="256" width="440" height="54" rx="6"/>
<text class="h" x="38" y="279">4. Harness / runtime</text>
<text class="s m" x="38" y="298">sessions, sandbox, memory, compaction, permissions</text>
<text class="s mono m" x="442" y="279" text-anchor="end">Claude Agent SDK</text>
<text class="s m" x="20" y="330">Climb only as far as the job needs.</text>
</svg>
<figcaption>Each layer keeps the same loop and adds infrastructure around it, at the price of hiding more.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A loop: messages go to the model, which either returns an answer or asks for tools; tool results are appended and the model is called again, with guards for steps and budget.">
<defs><marker id="r381b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r381b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The whole loop</text>
<rect class="bx" x="120" y="40" width="200" height="40" rx="6"/>
<text class="s" x="220" y="65" text-anchor="middle">messages: system + task</text>
<path class="ln" d="M220,80 V100" marker-end="url(#r381b1)"/>
<rect class="bxa" x="110" y="100" width="220" height="46" rx="6"/>
<text class="mono s" x="220" y="120" text-anchor="middle">model(messages, tools)</text>
<text class="s m" x="220" y="138" text-anchor="middle">one turn</text>
<path class="ln" d="M220,146 V168" marker-end="url(#r381b1)"/>
<rect class="bx" x="150" y="168" width="140" height="36" rx="18"/>
<text x="220" y="191" text-anchor="middle">tool calls?</text>
<path class="lo" d="M290,186 H390 V232" marker-end="url(#r381b2)"/>
<text class="s ok" x="300" y="178">no</text>
<path class="ln" d="M220,204 V232" marker-end="url(#r381b1)"/>
<text class="s m" x="232" y="222">yes</text>
<rect class="bx" x="110" y="232" width="220" height="46" rx="6"/>
<text class="s" x="220" y="252" text-anchor="middle">run each tool</text>
<text class="s m" x="220" y="270" text-anchor="middle">append result to messages</text>
<path class="ln" d="M110,255 H40 V123 H106" marker-end="url(#r381b1)"/>
<text class="s m" x="36" y="196" text-anchor="middle">repeat</text>
<rect class="bxo" x="340" y="232" width="110" height="46" rx="6"/>
<text class="s ok" x="395" y="252" text-anchor="middle">answer</text>
<text class="s m" x="395" y="270" text-anchor="middle">return it</text>
<text class="s m" x="20" y="306">Guards: step cap, token budget, duplicate-call check.</text>
<text class="s m" x="20" y="326">Log every message; that log is your only debugger.</text>
</svg>
<figcaption>The loop is a model call, a branch on tool calls, and an append; the guards are what keep it safe.</figcaption>
</figure>

Concretely, frameworks sell these pieces:

- **Durable execution and checkpoints.** State after every node is persisted, so a crashed or paused run resumes instead of restarting. LangGraph is built around this; Microsoft Agent Framework offers checkpointing in its workflows; Pydantic AI plugs into Temporal or DBOS for durable execution (https://ai.pydantic.dev/).
- **Human-in-the-loop.** Pause before a tool, show the pending call, take an edit or approval, resume. Agent Framework, LangGraph, CrewAI Flows and the Claude Agent SDK all ship some form of this (https://learn.microsoft.com/en-us/agent-framework/overview/agent-framework-overview, https://docs.claude.com/en/api/agent-sdk/overview).
- **Graph-shaped control flow.** Branches, parallel nodes, cycles and typed shared state, instead of `if` statements in a `while`. LangGraph, Agent Framework Workflows, ADK's workflow agents and CrewAI Flows all centre on this (https://google.github.io/adk-docs/, https://docs.crewai.com/en/introduction).
- **Multi-agent plumbing.** Handoffs, supervisor/worker, teams, message buses. AutoGen started from "LLM applications via multi-agent conversation" (https://arxiv.org/abs/2308.08155); CrewAI is roles in a crew; the Agents SDK makes handoff a first-class primitive.
- **Provider normalization.** One interface over OpenAI, Anthropic, Gemini, Ollama and others, plus tool-schema translation. Agent Framework lists Microsoft Foundry, Anthropic, Azure OpenAI, OpenAI, Ollama and more; smolagents goes through LiteLLM-style adapters; LangChain's core is the provider layer.
- **Tools and protocols.** Tool registries with JSON schemas, MCP clients for external servers (https://modelcontextprotocol.io/docs/getting-started/intro), code-execution sandboxes (smolagents supports E2B, Modal, Docker and others), and A2A for agent-to-agent calls (https://a2a-protocol.org/latest/).
- **Observability and evals.** Traces of every model call, token and dollar counts, replay, and an eval harness. The Agents SDK has tracing built in; LangSmith and Logfire are the paid versions of the same idea.
- **Harness features.** Sessions, memory, context compaction, subagents, hooks, permissions. The Claude Agent SDK is explicitly "the same tools, agent loop, and context management that power Claude Code" (https://docs.claude.com/en/api/agent-sdk/overview); Agent Framework added a "Harness Agent" with planning, todo tracking, compaction and don't-ask-again approvals.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The loop sits in the middle, surrounded by six things a framework provides: durable state, approvals, graph control, multi-agent handoffs, provider adapters, and traces.">
<text class="h" x="20" y="24">What surrounds the loop</text>
<rect class="bx" x="14" y="40" width="132" height="52" rx="6"/>
<text class="s" x="80" y="61" text-anchor="middle">durable state</text>
<text class="s m" x="80" y="79" text-anchor="middle">save and resume</text>
<rect class="bx" x="334" y="40" width="132" height="52" rx="6"/>
<text class="s" x="400" y="61" text-anchor="middle">approvals</text>
<text class="s m" x="400" y="79" text-anchor="middle">pause, resume</text>
<rect class="bx" x="14" y="150" width="132" height="52" rx="6"/>
<text class="s" x="80" y="171" text-anchor="middle">graph control</text>
<text class="s m" x="80" y="189" text-anchor="middle">branch, parallel</text>
<rect class="bxa" x="166" y="140" width="148" height="70" rx="8"/>
<text class="h" x="240" y="168" text-anchor="middle">the loop</text>
<text class="s m" x="240" y="188" text-anchor="middle">~50-100 lines</text>
<rect class="bx" x="334" y="150" width="132" height="52" rx="6"/>
<text class="s" x="400" y="171" text-anchor="middle">multi-agent</text>
<text class="s m" x="400" y="189" text-anchor="middle">handoffs, teams</text>
<rect class="bx" x="14" y="260" width="132" height="52" rx="6"/>
<text class="s" x="80" y="281" text-anchor="middle">providers</text>
<text class="s m" x="80" y="299" text-anchor="middle">one interface</text>
<rect class="bx" x="334" y="260" width="132" height="52" rx="6"/>
<text class="s" x="400" y="281" text-anchor="middle">traces &amp; evals</text>
<text class="s m" x="400" y="299" text-anchor="middle">cost and replay</text>
<path class="ln dash" d="M146,66 L200,136"/>
<path class="ln dash" d="M334,66 L280,136"/>
<path class="ln dash" d="M146,176 H162"/>
<path class="ln dash" d="M334,176 H318"/>
<path class="ln dash" d="M146,286 L200,212"/>
<path class="ln dash" d="M334,286 L280,212"/>
</svg>
<figcaption>The loop is the small part in the middle; the boxes are what you would otherwise build and operate.</figcaption>
</figure>

## What it costs

The same abstractions that save a week can cost a month later.

- **Hidden prompt assembly.** A framework decides the system prompt, the message order, the tool descriptions and when to trim. Anthropic's warning (2024-12-19, https://www.anthropic.com/research/building-effective-agents): frameworks "make it easier to get started" but "create extra layers of abstraction that can obscure the underlying prompts and responses, making them harder to debug."
- **Abstraction tax.** In a 2025 survey of agent developers, about 42% said LangChain's deeply nested abstractions hurt development efficiency, with one describing "a single change required traversing seven layers of code structure" (https://arxiv.org/abs/2512.01939).
- **Someone else's retry semantics.** Does a failed tool call retry, abort the node, or feed the error back to the model? Every framework answers differently, and the answer changes your token bill and your failure modes.
- **Version churn and lock-in.** Graphs, state schemas and callbacks are written against a specific major version. LangChain 1.0 was a visible reset: the high-level library was rebuilt on the LangGraph runtime and reduced to a thin agent API with middleware (https://blog.langchain.com/langchain-langgraph-1dot0/). Your code usually survives; your mental model and half your imports do not.
- **Token and latency overhead.** A 2026 benchmark of six frameworks on one fixed model (Claude Sonnet 4.5, 54 runs) measured 118–162 lines of code, 6.1k–18.1k input tokens, 15.7–35.1 s latency and $0.030–$0.084 per run for the same scenarios. The Claude SDK scored highest (0.87) but used roughly three times the tokens and twice the latency of LangChain (0.76) (https://dl.acm.org/doi/pdf/10.1145/3786335.3813233). Framework choice moves cost and correctness, not just lines of code.

## The evidence

- **Anthropic's recommendation is to start lower.** The most successful implementations they saw "weren't using complex frameworks or specialized libraries" but simple composable patterns; they advise starting with direct LLM API calls and adding complexity only when it demonstrably improves outcomes.
- **The 12-factor agents position is "own your prompts, own your control flow."** Factor 3 (own your context window), 8 (own your control flow) and 10 (small, focused agents) are the core. The README's summary: frameworks help you move fast, but the last 10–20% of quality comes from understanding the raw messages and the loop yourself (https://github.com/humanlayer/12-factor-agents).
- **Frameworks do not prevent the known failure modes.** MAST analysed traces from seven multi-agent frameworks and found 14 failure modes in three groups: system design (specification, roles, termination), inter-agent misalignment (ignored input, reasoning-action mismatch, derailment) and task verification. The conclusion is that most failures come from design and coordination, not from the model being dumb (https://arxiv.org/abs/2503.13657).
- **The 2026 framework study found orchestration failures, not reasoning failures**: context growth, retries and quota exhaustion dominated when agents ran long (https://arxiv.org/abs/2604.16646).
- **Cognition argues against multi-agent sprawl**: share context, and remember that "actions carry implicit decisions", so parallel workers that cannot see each other's decisions produce conflicting work (https://cognition.ai/blog/dont-build-multi-agents).
- **The counter-position exists**: Konvu's "Why You Don't Need an AI Framework" argues the loop and the few utilities are small enough to own, and a framework mostly adds a dependency and a learning curve (https://konvu.com/blog/konvupero-agent-framework).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two columns: what a framework gives you, and what it costs you. The trade is only worth it for the items you would actually build.">
<text class="h" x="20" y="24">The trade</text>
<rect class="bxo" x="20" y="40" width="210" height="190" rx="8"/>
<text class="h ok" x="125" y="66" text-anchor="middle">you get</text>
<text class="s" x="40" y="96">durable resume</text>
<text class="s" x="40" y="120">approval gates</text>
<text class="s" x="40" y="144">graph branches</text>
<text class="s" x="40" y="168">agent handoffs</text>
<text class="s" x="40" y="192">provider adapters</text>
<text class="s" x="40" y="216">traces, evals</text>
<rect class="bxw" x="250" y="40" width="210" height="190" rx="8"/>
<text class="h wa" x="355" y="66" text-anchor="middle">you pay</text>
<text class="s" x="270" y="96">hidden prompts</text>
<text class="s" x="270" y="120">extra layers</text>
<text class="s" x="270" y="144">its retry rules</text>
<text class="s" x="270" y="168">version churn</text>
<text class="s" x="270" y="192">locked-in state</text>
<text class="s" x="270" y="216">more debug tokens</text>
<text class="s m" x="20" y="266">Worth it only for the left items you would actually build.</text>
<text class="s m" x="20" y="286">If you cannot list three of them, write the loop.</text>
</svg>
<figcaption>Adopt a framework for infrastructure you would otherwise build, not for the loop itself.</figcaption>
</figure>

## A decision rule

1. **Write the loop first.** Fifteen lines, a step cap, a token budget, and a log of every message. Most single-agent products never need more.
2. **Add one piece when it hurts.** A crash losing state → checkpoint. A risky tool → approval. `if` spaghetti → a graph. A second agent → a handoff. A second provider → an adapter.
3. **Adopt a framework when you need three or more of those at once**, or when the graph/state model is the product. That is the point where you are building an unmaintainable state machine, which is exactly what LangGraph's framing describes.
4. **If you adopt one, keep escape hatches.** Can you see every raw message? Can you call the model directly? Can you export state? Can you replace the runtime? A framework you can step out of is a tool; one you cannot is a landlord.
5. **For long-running or unattended work, a harness beats a library.** Sessions, sandboxes, memory, compaction and permissions are the parts that keep an agent alive overnight, and that is what the Claude Agent SDK and managed-agent products sell.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A ladder: start with the loop, add one missing piece when it hurts, and adopt a framework only when you need three or more pieces.">
<defs><marker id="r381e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">How to decide</text>
<rect class="bxo" x="40" y="40" width="400" height="52" rx="6"/>
<text class="h" x="60" y="63">1. Write the loop</text>
<text class="s m" x="60" y="82">messages, tools, step cap, one log line per call</text>
<path class="ln" d="M240,92 V120" marker-end="url(#r381e1)"/>
<text class="s m" x="252" y="110">it lost state, or needs a human gate</text>
<rect class="bxa" x="40" y="122" width="400" height="52" rx="6"/>
<text class="h" x="60" y="145">2. Add the one piece that hurts</text>
<text class="s m" x="60" y="164">checkpoint · approval · branch · handoff · provider</text>
<path class="ln" d="M240,174 V202" marker-end="url(#r381e1)"/>
<text class="s m" x="252" y="192">you are rebuilding three or more</text>
<rect class="bxw" x="40" y="204" width="400" height="52" rx="6"/>
<text class="h" x="60" y="227">3. Adopt a framework, or a harness</text>
<text class="s m" x="60" y="246">then keep a way to see raw messages and export state</text>
<text class="s m" x="20" y="284">Rule of thumb: adopt for infrastructure, never for the loop.</text>
</svg>
<figcaption>Each step is bought by a specific pain; skipping steps buys abstractions you cannot yet judge.</figcaption>
</figure>

## Reading a framework's README

The marketing lists features. These seven questions decide whether it will help you:

1. **What is the unit of state?** A message list, a typed graph state, a session? Can you inspect and export it?
2. **Can I stop and resume mid-run?** Crash, deploy, or a human approval at 6pm.
3. **Can I see every message sent to the model?** Raw, not a prettified trace.
4. **What happens when a tool fails?** Retry, abort, or feed the error back?
5. **Can I swap the model or provider without a rewrite?**
6. **Where do traces and costs go?** Local file, vendor SaaS, both?
7. **How do I get out?** Delete the framework and keep my prompts, state and tools?

## The single fact

**The loop is 50–100 lines and is not the hard part. Frameworks exist for durable state, human approvals, graph control, multi-agent plumbing, provider normalization and observability. Adopt one when you would otherwise build three of those; otherwise you are paying abstraction and lock-in for code you could read in an afternoon.**

## Source list

1. Anthropic, Building Effective Agents (2024-12-19) — simplest thing first, abstraction obscures prompts
2. LangChain, Building LangGraph (2025-09-04) — latency, expensive retries, non-determinism
3. HumanLayer, 12-factor agents — own your prompts, own your control flow
4. OpenAI Agents SDK docs + OpenAI Swarm README — lightweight primitives, handoffs, tracing
5. Microsoft Agent Framework overview, Semantic Kernel overview, AutoGen docs
6. CrewAI introduction; Google ADK docs; Pydantic AI docs; smolagents docs
7. Claude Agent SDK overview; MCP intro; A2A protocol site
8. ReAct (2210.03629); AutoGen paper (2308.08155); MAST (2503.13657); Agentic Frameworks study (2604.16646); developer practices survey (2512.01939); Arena benchmark (ACM 3786335.3813233)
9. Cognition, Don't Build Multi-Agents; Lilian Weng, LLM Powered Autonomous Agents; Chip Huyen, Agents; Simon Willison on the agent definition; Konvu, Why You Don't Need an AI Framework; Andrew Ng, agentic design patterns
