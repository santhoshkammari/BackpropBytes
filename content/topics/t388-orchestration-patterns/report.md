# 388 — Orchestration Patterns

**Part:** 10 Agents > Multi-Agent Systems > Orchestration Patterns
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Orchestration** is the control layer of a multi-agent system: the part that decides *which agent runs next, what it sees, how its output is merged, and when the whole run stops*. An **orchestration pattern** is a reusable answer to those four questions, independent of the framework that implements it.

The distinction matters because multi-agent systems are usually described by their *cast* ("a planner, a coder, a reviewer") when their behaviour is mostly determined by their *wiring*. The same three agents can run as a fixed pipeline, a supervisor's reports, a peer-to-peer swarm, or a debate, and they will succeed or fail in completely different ways. Frameworks change every few months; these patterns have stayed stable, which is why they are the thing worth learning.

A useful definition from the LLM multi-agent survey literature: collaboration mechanisms are characterised by **actors** (who is involved), **types** (cooperation, competition, coopetition), **structures** (peer-to-peer, centralised, distributed), **strategies** (role-based or model-based) and **coordination protocols** (Multi-Agent Collaboration Mechanisms: A Survey of LLMs, https://arxiv.org/html/2501.06322). Orchestration patterns are the structures and protocols part of that space.

## The core idea: orchestration is a control policy

Strip the branding and every pattern is a tuple:

- **State** — what the run remembers: the message transcript, a scratchpad, a shared file system, a task ledger.
- **Policy** — who chooses the next actor: a hard-coded script, a deterministic router, an LLM, or a market (bids).
- **Context transfer** — what the next actor receives: the full history, a summary, only artifacts, or nothing.
- **Aggregation** — how outputs combine: last writer wins, merge, majority vote, judge, or a synthesising agent.
- **Termination** — when to stop: fixed rounds, a stop token, a judge's verdict, a budget, or no progress.

Change one of those and you have a different pattern even with the same agents. Most production bugs live in the last three (context, aggregation, termination), not in the model choice.

## It is old: the classical lineage

LLM agents re-derived coordination shapes that multi-agent systems research settled decades ago:

- **Blackboard.** Specialists ("knowledge sources") read and write a shared workspace; a controller triggers whoever can contribute to the current state. The Open Agent Architecture is a blackboard in which client agents post goals and a server stores shared data and schedules the flow (An Open Agent Architecture, https://cdn.aaai.org/Symposia/Spring/1994/SS-94-03/SS94-03-001.pdf). Modern equivalent: a shared scratchpad or shared file system that every agent can read and write.
- **Contract net.** A manager announces a task, contractors bid, the manager awards it (Reid G. Smith, 1980, IEEE Transactions on Computers). Modern equivalent: an agent that asks for help and picks the cheapest capable responder.
- **Generative agents.** 25 LLM characters in a simulated town, each with a memory stream, reflection and planning, produced emergent social behaviour nobody scripted (a character invited friends to a Valentine's party and they showed up) (Park et al., 2023, https://hai.stanford.edu/news/computational-agents-exhibit-believable-humanlike-behavior). This is the reference example of *emergence*: global behaviour from local rules.

The lesson from that lineage: a shared state and a trigger policy are enough to get coordination, and they are also enough to get deadlock, starvation and noise. LLMs change the cost of writing the rules, not the failure modes.

## The catalog, by family

### A. Fixed topologies: sequential and parallel

**Sequential / pipeline / prompt chaining / assembly line.** Agent 1's output is agent 2's input, in a fixed order. Anthropic recommends prompt chaining when a task decomposes cleanly into fixed subtasks, trading latency for accuracy and putting programmatic gates between steps (Building Effective Agents, https://www.anthropic.com/engineering/building-effective-agents). Azure calls the same thing sequential orchestration, also "pipeline", "prompt chaining" or "linear delegation" (AI Agent Orchestration Patterns, https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns). CrewAI's default sequential process runs tasks one after another in a defined order (https://docs.crewai.com/v1.15.52/en/learn/sequential-process). MetaGPT is the industrial version: roles (product manager, architect, engineer, QA) follow a standard operating procedure and hand downstream typed artifacts such as a PRD or design document (https://docs.deepwisdom.ai/main/en/guide/tutorials/multi_agent_101.html).

- *Wins:* steps are known, each step is checkable, and you want reproducibility and easy tracing.
- *Loses:* errors compound silently, each step adds latency, and the chain cannot adapt when the input is off-script.

**Parallel / fan-out-fan-in / concurrent.** Split the work, run it at once, merge. Anthropic splits this into **sectioning** (independent subtasks) and **voting** (the same task several times, then aggregate) (Building Effective Agents). Azure's concurrent orchestration is the fan-out/fan-in version (https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns); Google's parallel pattern is a hard-coded dispatch without model-driven orchestration (https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system). Anthropic's research system found parallel subagents cut research time by up to 90% on complex queries (How we built our multi-agent research system, https://www.anthropic.com/engineering/multi-agent-research-system).

- *Wins:* latency and breadth; each branch gets a clean context.
- *Loses:* N times the tokens, and the merge step is where quality dies (duplicated work, inconsistent style).

### B. Centralised dynamic: supervisor, router, handoff, planner

**Supervisor / coordinator / manager-worker / orchestrator-worker.** A lead agent decomposes, dispatches to workers, reads their results and decides again. It is the most common production shape and the one most frameworks ship first: LangGraph's supervisor, Google's coordinator pattern ("uses an AI model to orchestrate and dynamically route tasks", https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system), CrewAI's hierarchical process with a manager, and Anthropic's orchestrator-workers workflow.

Anthropic's research system is the best-documented instance: a lead agent plans, spawns 3–5 subagents in parallel, each searches in its own context window, and the lead synthesises. It beat single-agent Claude Opus 4 by 90.2% on their internal research eval, at roughly 15× the tokens of a chat interaction (https://www.anthropic.com/engineering/multi-agent-research-system). Their honest caveat is as important as the number: token usage alone explained 80% of the variance in BrowseComp performance, so a large part of the win is "more compute", not "more agents".

- *Wins:* one place for control and logging; workers get isolated context; dynamic decomposition.
- *Loses:* the supervisor's context becomes the bottleneck and the summary point; coordination overhead; a bad plan poisons everything.

**Hierarchical** is a supervisor of supervisors: teams with their own leads. LangGraph documents hierarchical teams (https://docs.langchain.com/oss/python/multi-agent-custom). It buys scale at the price of two summaries between a worker and the top.

**Router / dispatcher.** Classify the input, send it to exactly one specialist, return that answer. Anthropic lists routing as a workflow for separation of concerns, with a cheap classifier up front (Building Effective Agents). Azure folds routing into handoff's aliases ("routing", "triage", "transfer", "dispatch", "delegation"). It is the right pattern when the categories are known and one branch handles each input; it is the wrong pattern when the input needs several branches.

**Handoff / swarm.** Control *moves*: the active agent transfers the conversation to a peer, which now owns the reply. OpenAI's Swarm popularised the idea as "routines plus handoffs" (https://developers.openai.com/cookbook/examples/orchestrating_agents), and the Agents SDK keeps it. The SDK's docs draw the key line: **handoffs** are for when a specialist should take over the conversation; **agents as tools** are for when a manager should stay in control and call a specialist as a bounded capability (https://developers.openai.com/api/docs/guides/agents/orchestration). LangGraph's swarm implements the peer version with `Command` handoffs.

- *Wins:* natural for support flows and evolving conversations; no central bottleneck.
- *Loses:* context is re-serialised at every hop, and loops are easy (A → B → A). Practitioner guidance is to make delegation a privileged operation with depth, fan-out and budget limits, and an acyclic parent chain (https://stanleycyang.com/writing/prevent-runaway-agent-delegation).

**Planner-executor / Magentic.** A planner writes and revises a plan; an executor acts; observations feed back. Magentic-One's orchestrator keeps two structured ledgers: a **Task Ledger** (known facts, facts to look up, facts to derive, guesses, plan) and a **Progress Ledger** (is progress being made, is the task complete, is this an unproductive loop, who speaks next). A stall counter above 2 triggers replanning. It scored 38.0% ±5.5 on GAIA (Magentic-One, https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/MagenticOne.pdf). Azure ships this as the magentic pattern (https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns).

- *Wins:* long, uncertain tasks where the plan must change; the ledger is an explicit, inspectable state.
- *Loses:* ledger bookkeeping tokens; replanning loops; the orchestrator's judgement is the ceiling.

### C. Conversational: group chat, debate, role-play

**Group chat.** All agents share one transcript; a manager picks the next speaker. AutoGen's `GroupChat` with a `GroupChatManager` is the canonical implementation, with speaker selection by round-robin, by an LLM ("auto"), or by a custom function (AutoGen, https://microsoft.com/en-us/research/publication/autogen-enabling-next-gen-llm-applications-via-multi-agent-conversation-framework). Modern AutoGen AgentChat exposes `RoundRobinGroupChat` and `SelectorGroupChat`. Azure lists group chat as its own pattern.

- *Wins:* open-ended collaboration, emergent division of labour, simple to add a participant.
- *Loses:* every agent sees everything (context bloat), turns explode, and a bad speaker choice wastes a turn. Always cap rounds and give the selector an explicit termination option.

**Debate.** N agents answer independently, then read each other and revise over rounds. Du et al. (ICML 2024) showed improvements in factuality and reasoning across arithmetic, GSM8K, chess-move prediction and biographies (https://proceedings.mlr.press/v235/du24e.html). The counter-evidence is strong: "Talk Isn't Always Cheap" finds debate can *decrease* accuracy, with models flipping from correct to incorrect under peer pressure, driven by sycophancy and social conformity; on CommonSenseQA debate always hurt (https://arxiv.org/html/2509.05396). A 2025 NeurIPS comparison found majority voting a very strong baseline and debate not consistently better (Debate or Vote). In practice much of debate's gain is the ensemble gain of sampling several answers.

- *Wins:* ambiguous questions where diverse initial answers exist and a judge can weigh arguments.
- *Loses:* homogeneous models, confident wrong majorities, and rounds that collapse to consensus.

**Role-playing pair.** CAMEL pairs an AI *user* (with a task specifier) and an AI *assistant*, each driven by an inception prompt, to run a conversation autonomously and generate data (CAMEL, https://proceedings.neurips.cc/paper_files/paper/2023/file/a3621ee907def47c1b952ade25c67698-Paper-Conference.pdf). It is the minimal multi-agent system: two roles, one transcript. CAMEL documents the predictable failures (role flipping, repeated instructions) that every role-based crew later rediscovers.

### D. Aggregation: voting, ensembles, evaluator-optimizer

**Voting / self-consistency.** Sample k answers, take the majority. Cheap, no coordination, and it works when errors are independent. It needs reliable answer extraction, and it dies when all samples share the same wrong prior.

**Mixture-of-Agents.** Layers of "proposer" models feed an "aggregator" that writes the next layer's context. Together's reference implementation reached 65.1% on AlpacaEval 2.0 against GPT-4o's 57.5% using open models (Together MoA, http://www.together.ai/blog/together-moa). Their ablation shows diversity matters: a mix of models beats repeating one model. The cost is latency and tokens, and they say so.

**Evaluator-optimizer / reflection.** One agent generates, another critiques against explicit criteria, repeat. Anthropic lists it as a workflow and warns it pays only when evaluation is easier than generation and feedback is concrete (Building Effective Agents). Bound the iterations: critics can be sycophantic, and "better" can become "longer".

**LLM-as-judge as aggregator.** Useful, but judges carry position and verbosity biases; use rubrics, pairwise comparisons and several judges if the decision matters.

### E. Shared-state: blackboard and markets

**Blackboard / shared memory.** Agents read and write a common store; a controller decides who is triggered. In LLM systems this is the shared scratchpad, the shared repo, or a message bus. It is the most extensible pattern and the least controllable: ownership is unclear, state gets polluted, and two writers can clobber each other. The practical rule is *one writer per artifact* plus an append-only log.

**Contract-net / market.** Announce, bid, award. Rare in LLM stacks but it shows up whenever agents have different costs, tools or quotas and the best responder is unknown. It is also a clean way to allocate a budget.

## Comparing the patterns

| Pattern | Who picks next | Context shared | Aggregation | Best for | Main failure |
| --- | --- | --- | --- | --- | --- |
| Sequential | fixed script | full previous output | last step | known steps, reproducibility | error compounding |
| Parallel | fixed script | none between branches | merge / vote | breadth, latency | N× cost, bad merge |
| Supervisor | LLM lead | summaries + artifacts | lead synthesises | dynamic decomposition | lead context bottleneck |
| Router | classifier | input only | none | known categories | misroute |
| Handoff / swarm | active agent | transferred state | none (ownership moves) | support flows, evolving chat | loops, context loss |
| Planner-executor (Magentic) | orchestrator + ledger | ledger + transcript | orchestrator | long uncertain tasks | replanning loops |
| Group chat | manager (fixed or LLM) | full transcript | last speaker / consensus | open-ended collaboration | turn explosion |
| Debate | fixed rounds | answers + arguments | judge / vote | ambiguous questions | sycophantic consensus |
| Voting / MoA | fixed | prompt + peers' outputs | majority / aggregator | quality over cost | correlated errors |
| Evaluator-optimizer | fixed loop | draft + critique | last accepted draft | clear criteria | unbounded polishing |
| Blackboard | controller | shared workspace | whoever writes | heterogeneous specialists | pollution, races |
| Contract-net | market | task + bids | award | unknown best responder | bidding overhead |

## Context at the seams: handoffs are lossy

The most underrated design decision is what crosses an agent boundary. Cognition's "Don't Build Multi-Agents" argued that multi-agent systems fail when subagents make conflicting implicit decisions, and framed the fix as context engineering: share full context, and remember that actions carry implicit decisions (https://cognition.ai/blog/dont-build-multi-agents). Their 2026 update keeps the original critique of parallel-writer swarms but reports that a narrower class works: multiple agents contributing intelligence while *writes stay single-threaded* (https://cognition.com/blog/multi-agents-working).

Anthropic's later guidance says the same from the other side: handoffs lose context at every hop, multi-agent implementations typically use 3–10× more tokens than single-agent ones, and decomposition by *type of work* (one writes features, one tests, one reviews) creates constant context transfer, while decomposition by *problem* works better (https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them). Their research-system post describes the same trade: subagents compress their findings for the lead, so the lead must write unusually clear task descriptions, and ambiguous ones cause duplicated work or gaps.

Practical rules that fall out:

- Pass **artifacts and decisions**, not just prose summaries.
- Keep a **ledger** (plan, facts, open questions) that every agent can read.
- Give shared files **one writer**; everyone else proposes.
- Prefer **problem decomposition** over role decomposition.
- Log the full trajectory; summaries are for agents, logs are for you.

## Cost and latency

- Anthropic's research system: ~15× chat tokens; up to 90% time reduction from parallelism; token usage explains 80% of BrowseComp variance (https://www.anthropic.com/engineering/multi-agent-research-system).
- Anthropic's 2026 guidance: 3–10× tokens for equivalent tasks (https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them).
- MoA and debate multiply tokens by the number of participants and rounds, and usually hurt time-to-first-token (Together MoA).
- The economic test is **cost per solved task**, not cost per call. A 2× cost for a 10× success rate is a bargain; a 15× cost for a 5% bump is not.

## Failure modes

The Multi-Agent System Failure Taxonomy (MAST) analysed execution traces from seven open-source MAS frameworks and found **14 failure modes in 3 categories**: system design issues (specification and role/task design), inter-agent misalignment (agents disagreeing, ignoring each other, or looping), and task verification/termination (no one checks the final result, or the run never ends) (MAST, https://sky.cs.berkeley.edu/project/mast).

The recurring ones in practice:

- **Handoff loops** — A → B → A with no progress. Fix: depth limits, visited-set, stall counter.
- **Runaway delegation** — fan-out without a budget. Fix: depth, fan-out and child-budget gates (https://stanleycyang.com/writing/prevent-runaway-agent-delegation).
- **Context loss / telephone game** — each summary drops a decision. Fix: artifacts, ledger, full-context where possible.
- **Consensus collapse** — debate converges on a confident wrong answer. Fix: keep independent samples, judge separately, don't let agents see the majority before answering.
- **Role drift** — a "reviewer" starts coding. Fix: short role prompts, tool scoping, and a check on the output type.
- **Verification gap** — agents check each other but nobody checks ground truth. Fix: a verifier with tools and an end-state assertion.
- **Coordination overhead** — more tokens spent talking than doing. Fix: fewer agents, more capable ones.

## Evaluation

- **End-state vs trajectory.** Score the final artifact against the goal (database state, tests, file contents) and, separately, the trajectory (steps, cost, tool errors). τ-bench scores the final database state and introduced **pass^k** for reliability across k trials (https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf). pass^k is the honest metric for agents: it asks whether the system works *every* time, not once.
- **Control for compute.** Because tokens explain much of the gain, compare multi-agent against a single agent with the *same* token budget (Anthropic's 80% finding).
- **Ablate the pattern.** Swap the supervisor for a pipeline, or the debate for plain voting, keeping models fixed. If the score does not move, the pattern is decoration.
- **Measure cost per solved task** and latency, not just accuracy.
- **Inspect traces.** MAST-style annotation of failures is more useful than a single score.

## Choosing a pattern

1. One agent with tools already solves it? **Stop** — multi-agent adds cost and failure modes.
2. Steps fixed and known? **Sequential pipeline**, with checks between steps.
3. Independent chunks, or breadth-first search? **Parallel fan-out**, or **supervisor** if the split must be decided at runtime.
4. One of a few known input categories? **Router**.
5. Control must move between specialists over a conversation? **Handoff/swarm**, with depth and budget guards.
6. Everyone must see everything, work is open-ended? **Group chat**, capped.
7. Quality over cost, answers can be scored? **Voting / MoA / evaluator-optimizer**.
8. Different agents own different resources? **Blackboard / contract-net**, one writer per artifact.
9. Whichever you pick: bound rounds, depth, fan-out and budget; log the trajectory; assert the end state.

## Recall

- **What four decisions define an orchestration pattern?** Who acts next, what context they get, how outputs merge, when to stop.
- **Supervisor vs handoff?** The supervisor keeps control and calls workers as tools; a handoff moves ownership of the conversation to the specialist.
- **Why is debate a weak bet?** Much of its gain is ensembling, and it can make answers worse through sycophancy and conformity.
- **What is the first thing to check before adding agents?** Whether one agent with tools already solves the task, and whether the gain survives at equal token cost.
- **What does pass^k add over pass@k?** It measures reliability across k trials instead of best-of-k luck.
- **Name the three MAST failure categories.** System design, inter-agent misalignment, task verification/termination.

## Sources

- Anthropic, *Building Effective Agents* — https://www.anthropic.com/engineering/building-effective-agents
- Anthropic, *How we built our multi-agent research system* — https://www.anthropic.com/engineering/multi-agent-research-system
- Anthropic, *When to use multi-agent systems (and when not to)* — https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them
- Microsoft, *AI Agent Orchestration Patterns* (Azure Architecture Center) — https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns
- Google Cloud, *Choose a design pattern for your agentic AI system* — https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system
- OpenAI, *Orchestration and handoffs* — https://developers.openai.com/api/docs/guides/agents/orchestration
- OpenAI, *Orchestrating Agents: Routines and Handoffs* (Swarm) — https://developers.openai.com/cookbook/examples/orchestrating_agents
- Wu et al., *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation* (COLM 2024) — https://microsoft.com/en-us/research/publication/autogen-enabling-next-gen-llm-applications-via-multi-agent-conversation-framework
- CrewAI, *Sequential Processes* — https://docs.crewai.com/v1.15.52/en/learn/sequential-process
- LangChain, *Build custom multi-agent systems* (LangGraph) — https://docs.langchain.com/oss/python/multi-agent-custom
- Fourney et al., *Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks* (2024) — https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/MagenticOne.pdf
- Yan, *Don't Build Multi-Agents* (Cognition) — https://cognition.ai/blog/dont-build-multi-agents
- Yan, *Multi-Agents: What's Actually Working* (Cognition, 2026) — https://cognition.com/blog/multi-agents-working
- Du et al., *Improving Factuality and Reasoning in Language Models through Multiagent Debate* (ICML 2024) — https://proceedings.mlr.press/v235/du24e.html
- *Talk Isn't Always Cheap: Understanding Failure Modes in Multi-Agent Debate* (2025) — https://arxiv.org/html/2509.05396
- Wang et al., *Mixture-of-Agents* / Together MoA — http://www.together.ai/blog/together-moa
- Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* / MAST — https://sky.cs.berkeley.edu/project/mast
- Yao et al., *τ-bench* (pass^k) — https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf
- *Multi-Agent Collaboration Mechanisms: A Survey of LLMs* (2025) — https://arxiv.org/html/2501.06322
- Hong et al., *MetaGPT* (SOP-driven multi-agent) — https://docs.deepwisdom.ai/main/en/guide/tutorials/multi_agent_101.html
- Li et al., *CAMEL: Communicative Agents for "Mind" Exploration* (NeurIPS 2023) — https://proceedings.neurips.cc/paper_files/paper/2023/file/a3621ee907def47c1b952ade25c67698-Paper-Conference.pdf
- Park et al., *Generative Agents* (UIST 2023) — https://hai.stanford.edu/news/computational-agents-exhibit-believable-humanlike-behavior
- Martin et al., *An Open Agent Architecture* (blackboard, 1994) — https://cdn.aaai.org/Symposia/Spring/1994/SS-94-03/SS94-03-001.pdf
- A2A Protocol specification v1.0.0 — https://a2a-protocol.org/v1.0.0/specification
- Temporal, *What is Durable Execution?* — https://docs.temporal.io/durable-execution
- Yang, *Prevent Runaway Agent Delegation* (2026) — https://stanleycyang.com/writing/prevent-runaway-agent-delegation
