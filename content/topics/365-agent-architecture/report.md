# 365 — Agent Architecture

**Part:** 10 Agents > What an Agent Is — the LLM Core
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read primary sources → notes → report

An agent is not a model. It is a model plus a loop plus an interface to an environment. This report takes that sentence apart into the three parts the syllabus names — perception, reasoning, action — and then adds the pieces that decide whether the loop survives contact with reality: memory, control, lineage, failure modes and evaluation.

## What counts as an agent

The classical definition comes from Russell and Norvig (*AI: A Modern Approach*, ch. 2): an agent perceives its environment through sensors and acts on it through actuators. Its behavior is an **agent function** `f: P* → A` mapping a percept sequence to an action, and an **agent program** implements that function. A rational agent picks the action expected to maximize its performance measure. The design checklist is PEAS: performance, environment, actuators, sensors.

Wooldridge and Jennings ([1995](https://www.cs.ox.ac.uk/people/michael.wooldridge/pubs/ker95/ker95-html.html)) give the "weak notion" used across software engineering: **autonomy** (operates without direct intervention, controls its own state), **social ability** (talks to other agents and humans), **reactivity** (perceives and responds in time), and **pro-activeness** (takes initiative toward goals). Franklin and Graesser add the temporal angle: an autonomous agent is "a system situated within and a part of an environment that senses that environment and acts on it, over time, in pursuit of its own agenda and so as to effect what it senses in the future."

For LLM agents the working definition is narrower and more practical. Anthropic's *Building effective agents* ([2024](https://www.anthropic.com/research/building-effective-agents)) separates **workflows**, where code paths orchestrate the model, from **agents**, where the LLM dynamically directs its own process and tool use. Their later essay compresses it to "agents are LLMs autonomously using tools in a loop." CoALA ([Sumers et al. 2023](https://arxiv.org/abs/2309.02427)) makes the same move from the research side: the LLM is the core of a larger cognitive architecture with memory modules and an action space, not the architecture itself.

The distinction matters because "agent" is often used for anything with a tool call. A single call that fetches a document is a workflow step. A loop that decides *which* tool to call, reads the result, and decides again is an agent.

## The loop: perceive, reason, act

Every agent, whatever the framework, runs the same cycle:

```python
while not done:
    observation = perceive(environment)   # new information enters context
    thought     = reason(observation)     # the LLM decides what to do
    result      = act(thought)            # a tool runs, or an answer is emitted
    environment.update(result)           # the world changes
```

A plain LLM call is one pass through this loop with no tools: the model perceives the prompt, reasons, and acts by writing text. The loop is what makes the system agentic, because each action produces a new observation that changes the next decision.

ReAct ([Yao et al. 2022](https://arxiv.org/abs/2210.03629)) gives the clean formalism. The action space is `Â = A ∪ L`, where `A` is environment actions and `L` is the language space. A thought `â_t ∈ L` does not affect the environment, so it produces no observation; instead it updates the context, `c_{t+1} = (c_t, â_t)`. An environment action changes the world and returns an observation `o_{t+1}`. Interleaving the two lets the model plan and also react to real feedback. In the paper, ReAct beats imitation and reinforcement-learning baselines by 34% absolute on ALFWorld and 10% on WebShop.

<figure class="dg">
<svg viewBox="0 0 420 290" role="img" aria-label="The agent-environment loop: the environment sends observations to perception, perception feeds reasoning, reasoning chooses an action, and the action changes the environment.">
<defs><marker id="r365a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The agent–environment loop</text>
<rect class="bx" x="20" y="40" width="150" height="50" rx="6"/>
<text x="95" y="70" text-anchor="middle">Perception</text>
<rect class="bxa" x="20" y="130" width="150" height="50" rx="6"/>
<text x="95" y="160" text-anchor="middle">Reasoning</text>
<rect class="bx" x="20" y="220" width="150" height="50" rx="6"/>
<text x="95" y="250" text-anchor="middle">Action</text>
<rect class="bxo" x="250" y="120" width="150" height="70" rx="6"/>
<text x="325" y="150" text-anchor="middle">Environment</text>
<text class="s m" x="325" y="170" text-anchor="middle">world, tools, user</text>
<path class="ln" d="M95,90 V130" marker-end="url(#r365a)"/>
<path class="ln" d="M95,180 V220" marker-end="url(#r365a)"/>
<path class="ln" d="M170,245 H210 V160 H250" marker-end="url(#r365a)"/>
<path class="ln" d="M325,120 V65 H170" marker-end="url(#r365a)"/>
<text class="s m" x="180" y="58">observation</text>
<text class="s m" x="176" y="236">action</text>
<text class="s m" x="102" y="114">thought</text>
<text class="s m" x="102" y="204">tool call</text>
</svg>
<figcaption>Perception reads the environment, reasoning picks what to do, and action changes the environment; the result comes back as the next observation.</figcaption>
</figure>

## Perception: the context window is the only sensor

For a language agent, sensors are context assembly. At each turn perception gathers the user message, the previous turns, tool outputs, retrieved documents, memory, the system prompt and any environment state, and writes them into the context window. That window is the agent's entire input channel: if something is not in context, the agent cannot know it.

This makes perception an engineering problem, not a passive one. *Lost in the Middle* ([Liu et al. 2023](https://arxiv.org/abs/2307.03172)) shows that long-context models use information best when it sits at the beginning or end of the input and degrade when it is buried in the middle. So the harness has to curate: keep the system prompt and the current goal near the edges, summarize old turns, truncate giant tool outputs, and retrieve only the few documents that matter. Anthropic calls this **context engineering**; the practical rule is that every token spent on stale or irrelevant text is a token not spent on the decision.

Perception also includes errors. A failed API call, a validation rejection, a timeout and a stack trace are observations, and good agents read them as carefully as they read success. Hiding errors from the model is one of the fastest ways to make an agent loop forever.

Standards are starting to formalize this channel. The Model Context Protocol ([MCP spec 2025-06-18](https://modelcontextprotocol.io/specification/2025-06-18/architecture)) defines a host with clients connecting to servers over JSON-RPC, where servers expose **resources** (data to read), **tools** (actions to call) and **prompts** (templates). Resources are perception; tools are action; the host decides what enters the model's context.

## Reasoning: the LLM as the policy

The LLM is the part that turns an observation into a decision. Three families of technique shape how it reasons.

**Chain of thought** ([Wei et al. 2022](https://arxiv.org/abs/2201.11903)) asks the model to write intermediate steps before the answer, which improves multi-step reasoning because each step conditions the next. **Tree of Thoughts** ([Yao et al. 2023](https://arxiv.org/abs/2305.10601)) generalizes this to search: generate several candidate thoughts, evaluate them, and backtrack. On Game of 24, GPT-4 with chain of thought solves 4% of problems; with tree search it solves 74%. The cost is many more model calls.

**ReAct** puts reasoning inside the loop: the thought decides the next action, and the observation decides the next thought. A useful contrast is **plan-then-execute**. ReWOO ([Xu et al. 2023](https://arxiv.org/abs/2305.18323)) writes a plan with placeholders for tool results, executes the tools, then fills the results in. Decoupling reasoning from observation makes it about 5× more token-efficient and 4% more accurate on HotpotQA, because the planner is not re-reading every observation. The trade-off is that the plan cannot react to surprises. Most production agents sit between the extremes: plan a little, act, re-plan when an observation contradicts the plan.

**Reflection** is reasoning about past reasoning. Reflexion ([Shinn et al. 2023](https://arxiv.org/abs/2303.11366)) stores verbal feedback in episodic memory and retries; it reports 91% pass@1 on HumanEval versus 80% for GPT-4 at the time. Self-Refine ([Madaan et al. 2023](https://arxiv.org/abs/2303.17651)) has the model critique and revise its own output, with roughly 20% absolute average improvement across seven tasks. Reasoning models such as DeepSeek-R1 ([DeepSeek-AI 2025](https://arxiv.org/abs/2501.12948)) show that reinforcement learning alone can produce long chains with self-verification, so some of this behavior can be trained instead of prompted.

Two cautions. First, a thought is not an action: it changes context, not the world, so a model that only thinks has done nothing. Second, reasoning costs tokens and latency, and long chains can drift. The harness should make the model's deliverable explicit: a decision, a tool call, or a final answer.

## Action: tools, code and the interface

Actuators for an LLM are structured outputs that the harness turns into effects: tool calls, shell commands, file edits, HTTP requests, messages, handoffs to another agent.

The key fact is that **the model never executes anything**. OpenAI's function-calling docs describe the contract: the application declares tools as JSON Schema objects (`type`, `name`, `description`, `parameters`, and optionally `strict`); the model returns a `function_call` with a `call_id`, `name` and `arguments`; the application validates the arguments, runs the function, and returns a `function_call_output` tied to the same `call_id`. Toolformer ([Schick et al. 2023](https://arxiv.org/abs/2302.04761)) shows a model can even learn *when* to call which API and with what arguments from self-supervision.

<figure class="dg">
<svg viewBox="0 0 420 300" role="img" aria-label="The function-calling round trip: send messages and tool schemas, receive a tool call, validate and run it in your code, append the result, and call the model again.">
<defs><marker id="r365c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="380" height="44" rx="6"/>
<text x="210" y="57" text-anchor="middle">1. messages + tool schemas</text>
<rect class="bxa" x="20" y="90" width="380" height="44" rx="6"/>
<text x="210" y="117" text-anchor="middle">2. model returns a tool call</text>
<rect class="bx" x="20" y="150" width="380" height="44" rx="6"/>
<text x="210" y="177" text-anchor="middle">3. your code validates + runs it</text>
<rect class="bxo" x="20" y="210" width="380" height="44" rx="6"/>
<text x="210" y="237" text-anchor="middle">4. append result, call again</text>
<path class="ln" d="M210,74 V90" marker-end="url(#r365c)"/>
<path class="ln" d="M210,134 V150" marker-end="url(#r365c)"/>
<path class="ln" d="M210,194 V210" marker-end="url(#r365c)"/>
<path class="ln dash" d="M400,232 H410 V112 H400" marker-end="url(#r365c)"/>
</svg>
<figcaption>The model only proposes the call; your code executes it and feeds the observation back, which is the whole reason the loop can be trusted.</figcaption>
</figure>

Chip Huyen ([2025](https://huyenchip.com/2025/01/07/agents.html)) separates **read actions** (search, retrieve, inspect) from **write actions** (send, book, delete, deploy). Read actions are cheap to retry and safe to run in parallel. Write actions need permissions, confirmation, idempotency keys and sandboxing, because a wrong write is not an observation you can undo.

The interface design is itself a performance lever. SWE-agent ([Yang et al. 2024](https://arxiv.org/abs/2405.15793)) calls it the **agent-computer interface (ACI)** and shows that editing commands, output formatting and guardrails change how well the same model codes: 12.5% pass@1 on SWE-bench and 87.7% on HumanEvalFix. A tool that returns a 2,000-line log with no structure is a worse sensor than one that returns the five relevant lines.

## Memory: what survives the turn

The context window is small and temporary. CoALA organizes the rest into four stores:

- **Working memory** — the current context: the task, recent observations, the scratchpad.
- **Episodic memory** — specific past interactions and their outcomes, e.g. Reflexion's lessons.
- **Semantic memory** — facts and documents, often a vector store or knowledge base.
- **Procedural memory** — how to act: tool schemas, prompts, and learned skills.

<figure class="dg">
<svg viewBox="0 0 420 300" role="img" aria-label="Memory tiers from CoALA: working memory is the context window; episodic, semantic and procedural memory sit outside it and are retrieved into it.">
<defs><marker id="r365d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="240" height="44" rx="6"/>
<text x="140" y="50" text-anchor="middle">Working memory</text>
<text class="s m" x="140" y="66" text-anchor="middle">the context window</text>
<rect class="bx" x="20" y="90" width="240" height="44" rx="6"/>
<text x="140" y="110" text-anchor="middle">Episodic</text>
<text class="s m" x="140" y="126" text-anchor="middle">past interactions</text>
<rect class="bx" x="20" y="150" width="240" height="44" rx="6"/>
<text x="140" y="170" text-anchor="middle">Semantic</text>
<text class="s m" x="140" y="186" text-anchor="middle">facts, documents, vector store</text>
<rect class="bx" x="20" y="210" width="240" height="44" rx="6"/>
<text x="140" y="230" text-anchor="middle">Procedural</text>
<text class="s m" x="140" y="246" text-anchor="middle">tools, prompts, learned skills</text>
<path class="ln" d="M260,112 H290"/>
<path class="ln" d="M260,172 H290"/>
<path class="ln" d="M260,232 H290"/>
<path class="ln" d="M290,232 V52 H260" marker-end="url(#r365d)"/>
<text class="s m" x="300" y="136">retrieved</text>
<text class="s m" x="300" y="152">into context</text>
</svg>
<figcaption>Working memory is the context window; the other stores live outside it and are retrieved in when relevant.</figcaption>
</figure>

MemGPT ([Packer et al. 2023](https://arxiv.org/abs/2310.08560)) treats this like an operating system: a small main context, larger external storage, and the model itself issuing interrupts to page data in and out. Generative Agents ([Park et al. 2023](https://arxiv.org/abs/2304.03442)) keeps a memory stream, periodically reflects on it, and retrieves by recency, importance and relevance; ablations show observation, planning and reflection each matter. Voyager ([Wang et al. 2023](https://arxiv.org/abs/2305.16291)) grows procedural memory as a library of verified code skills, which is why it collects 3.3× more unique items and reaches technology milestones 15.3× faster than its baselines.

In practice, memory design is a set of policy questions: what gets written, what gets retrieved, what gets summarized, what expires, and who can read it. A vector store is not memory by itself; it is a shelf.

## Control: when the loop stops

An agent without a stop condition is a bill with a narrative. The runner loop in the OpenAI Agents SDK ([docs](https://openai.github.io/openai-agents-python/running_agents/)) is the canonical shape: call the model; if it returns a final output, stop; if it hands off to another agent, switch; if it returns tool calls, execute them, append the results, and repeat. `max_turns` bounds the loop, and when it trips the SDK raises `MaxTurnsExceeded`; `exc.run_data.new_items` shows what already happened, which matters because side effects are not undone by the exception.

Useful controls, in order of importance:

1. **Turn and budget caps** — maximum model calls, tool calls, tokens, wall-clock time and money.
2. **Stop conditions** — the model emits a final answer, a verifier accepts, progress stalls, or an error repeats.
3. **Confirmation gates** for irreversible writes.
4. **Sandboxing** for code execution and untrusted tools.
5. **Full traces** so a failure can be replayed instead of guessed at.

## Lineage: reactive, deliberative, hybrid

Classical architectures debated how much internal representation an agent needs.

**Reactive** agents map perception directly to action. Brooks' subsumption architecture ([1986](https://ieeexplore.ieee.org/document/1087032)) builds layers of competence, each a simple asynchronous module, with higher layers subsuming lower ones. No central world model, fast and robust, but limited to what reflexes can express.

**Deliberative** agents maintain a symbolic model of the world and plan before acting. Soar ([Laird, Newell and Rosenbloom 1987](https://apps.dtic.mil/sti/citations/ADA205407)) organizes behavior as goal-driven problem spaces with learning; BDI agents reason over beliefs, desires and intentions. Strong when the world is representable, slow and brittle when it is not.

**Hybrid** agents put a deliberative layer over reactive ones. That is what an LLM agent is: an LLM reasons and plans, tools act quickly, memory carries state across turns, and the loop re-plans when observations disagree. The classical terms are still useful because they predict failure modes: too reactive and the agent thrashes; too deliberative and it plans forever without touching the world.

<figure class="dg">
<svg viewBox="0 0 460 270" role="img" aria-label="Three architectures: reactive agents map sensed input straight to action, deliberative agents build a plan before acting, and hybrid agents combine a reasoning core with fast actions and memory.">
<defs><marker id="r365e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Reactive</text>
<rect class="bx" x="20" y="34" width="100" height="40" rx="6"/>
<text x="70" y="59" text-anchor="middle">Sense</text>
<rect class="bx" x="330" y="34" width="100" height="40" rx="6"/>
<text x="380" y="59" text-anchor="middle">Act</text>
<path class="ln" d="M120,54 H330" marker-end="url(#r365e)"/>
<text class="s m" x="225" y="46" text-anchor="middle">reflex, no model</text>
<text class="h" x="20" y="110">Deliberative</text>
<rect class="bx" x="20" y="124" width="100" height="40" rx="6"/>
<text x="70" y="149" text-anchor="middle">Sense</text>
<rect class="bxa" x="170" y="124" width="120" height="40" rx="6"/>
<text x="230" y="149" text-anchor="middle">Plan / model</text>
<rect class="bx" x="330" y="124" width="100" height="40" rx="6"/>
<text x="380" y="149" text-anchor="middle">Act</text>
<path class="ln" d="M120,144 H170" marker-end="url(#r365e)"/>
<path class="ln" d="M290,144 H330" marker-end="url(#r365e)"/>
<text class="h" x="20" y="200">Hybrid (LLM agent)</text>
<rect class="bx" x="20" y="214" width="100" height="40" rx="6"/>
<text x="70" y="239" text-anchor="middle">Sense</text>
<rect class="bxa" x="170" y="214" width="120" height="40" rx="6"/>
<text x="230" y="239" text-anchor="middle">LLM reason</text>
<rect class="bx" x="330" y="214" width="100" height="40" rx="6"/>
<text x="380" y="239" text-anchor="middle">Act</text>
<path class="ln" d="M120,234 H170" marker-end="url(#r365e)"/>
<path class="ln" d="M290,234 H330" marker-end="url(#r365e)"/>
<path class="ln dash" d="M380,254 V264 H70 V254" marker-end="url(#r365e)"/>
</svg>
<figcaption>Reactive agents go straight from sense to act, deliberative agents plan first, and LLM agents are hybrids: a reasoning core in a fast act-observe loop.</figcaption>
</figure>

## Failure modes: why long tasks fail

The arithmetic of reliability is the first thing to internalize. If a step succeeds with probability 0.95, ten independent steps succeed with probability `0.95^10 ≈ 0.60`, and a hundred steps with `0.95^100 ≈ 0.006`. Long tasks do not fail because one hard step fails; they fail because many easy steps each have a small chance of ending the run.

Grouping the ways that happens:

- **Planning failures** — the goal is misread, the task is decomposed badly, or the plan never updates after contradicting evidence.
- **Tool failures** — the wrong tool, invalid arguments, a valid call with wrong values, or a tool that succeeds but returns the wrong thing (Huyen's taxonomy: invalid tool, invalid parameters, wrong parameter values, goal failure).
- **Context failures** — the needed fact was retrieved but buried, the observation was truncated, or the context filled with stale turns.
- **Loop failures** — repetition, oscillation, giving up early, or burning the budget on a side quest.
- **Safety failures** — an irreversible action taken without confirmation, or an injected instruction followed. Indirect prompt injection ([Greshake et al. 2023](https://arxiv.org/abs/2302.12173)) is the structural version: retrieved documents, web pages and tool outputs are data, but the model reads them as text in the same context as instructions, so a page can say "ignore previous instructions" and be obeyed.

AgentBench ([Liu et al. 2023](https://arxiv.org/abs/2308.03688)) evaluates LLMs as agents across eight environments and names the main obstacles: long-term reasoning, decision-making and instruction following. Those three map exactly onto the report's three parts.

## Evaluation

Accuracy alone is a misleading score for agents. *AI Agents That Matter* ([Kapoor et al. 2024](https://arxiv.org/abs/2407.01502)) points out that leaderboards ignore cost, use weak holdouts, and are hard to reproduce, which rewards needlessly complex agents. A better evaluation reports:

- **Task success** on held-out tasks, with a clear pass criterion.
- **Cost** in tokens, money and wall-clock time, and cost per success.
- **Steps and tool calls**, including retries and failed calls.
- **Reliability** across repeated runs, not one lucky trace.
- **Safety**: unauthorized writes, prompt-injection success, data leakage.
- **Recovery**: does it notice an error and change course?

Benchmarks give context: AgentBench for general agency, SWE-bench ([Jimenez et al. 2023](https://arxiv.org/abs/2310.06770)) for real repository issues, ALFWorld and WebShop for ReAct-style interaction, HumanEval for code. But the most useful evaluation is your own trace review: read each step, classify the first wrong decision, and fix the source (prompt, tool, validator), never the output.

## Design checklist

1. **Is an agent needed?** A single call, a fixed workflow, or a router may be cheaper and more reliable. Use a loop only when the path is genuinely unknown.
2. **Perception contract.** What enters context, in what shape, truncated how, summarized when?
3. **Action space.** Few, typed, validated tools with least privilege. Separate reads from writes.
4. **Control.** Max turns, budget, stop conditions, confirmation gates, sandbox.
5. **Memory policy.** What is stored, retrieved, summarized and forgotten, and who can read it.
6. **Observability.** Log every thought, call, result, token count and error.
7. **Evaluation.** Success plus cost plus safety, on holdouts, over repeated runs.
8. **Failure plan.** What happens on timeout, repeated error, or a half-finished write.

## Sources

- Russell & Norvig, *Artificial Intelligence: A Modern Approach*, ch. 2 (agents, agent function, rationality, PEAS).
- Wooldridge & Jennings, [Intelligent Agents: Theory and Practice](https://www.cs.ox.ac.uk/people/michael.wooldridge/pubs/ker95/ker95-html.html), *Knowledge Engineering Review* 10(2), 1995.
- Franklin & Graesser, [Autonomous Agents](https://ccrg.cs.memphis.edu/~franklin/aagents.html).
- Brooks, [A Robust Layered Control System for a Mobile Robot](https://ieeexplore.ieee.org/document/1087032), IEEE J. Robotics & Automation, 1986.
- Laird, Newell & Rosenbloom, [Soar: An Architecture for General Intelligence](https://apps.dtic.mil/sti/citations/ADA205407), 1987.
- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), 2022.
- Wei et al., [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903), 2022.
- Yao et al., [Tree of Thoughts](https://arxiv.org/abs/2305.10601), 2023.
- Schick et al., [Toolformer](https://arxiv.org/abs/2302.04761), 2023.
- Shinn et al., [Reflexion](https://arxiv.org/abs/2303.11366), 2023.
- Madaan et al., [Self-Refine](https://arxiv.org/abs/2303.17651), 2023.
- Park et al., [Generative Agents](https://arxiv.org/abs/2304.03442), 2023.
- Wang et al., [Voyager](https://arxiv.org/abs/2305.16291), 2023.
- Xu et al., [ReWOO](https://arxiv.org/abs/2305.18323), 2023.
- Sumers et al., [Cognitive Architectures for Language Agents (CoALA)](https://arxiv.org/abs/2309.02427), 2023.
- Liu et al., [Lost in the Middle](https://arxiv.org/abs/2307.03172), 2023.
- Packer et al., [MemGPT](https://arxiv.org/abs/2310.08560), 2023.
- Greshake et al., [Indirect Prompt Injection](https://arxiv.org/abs/2302.12173), 2023.
- Liu et al., [AgentBench](https://arxiv.org/abs/2308.03688), 2023.
- Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770), 2023.
- Yang et al., [SWE-agent](https://arxiv.org/abs/2405.15793), 2024.
- Kapoor et al., [AI Agents That Matter](https://arxiv.org/abs/2407.01502), 2024.
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948), 2025.
- Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/), 2023.
- Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html), 2025.
- Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents), 2024.
- OpenAI, [Function calling](https://platform.openai.com/docs/guides/function-calling) and [Agents SDK: running agents](https://openai.github.io/openai-agents-python/running_agents/).
- Model Context Protocol, [Architecture](https://modelcontextprotocol.io/specification/2025-06-18/architecture).
