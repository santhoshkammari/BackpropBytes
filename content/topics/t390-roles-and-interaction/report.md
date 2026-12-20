# 390 — Roles & interaction

**Part:** 10 Agents > Multi-Agent Systems > Roles & interaction
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## The idea in one line

A multi-agent system is a team: each agent gets a **role** (who it is), and the **interaction** rules (who talks to whom, how often, how the group decides) decide whether the team beats one agent or just burns more tokens.

## Why roles at all

Marvin Minsky argued that a mind is a society of many simple agents and that "the power of intelligence stems from our vast diversity, not from any single, perfect principle" (*The Society of Mind*, 1986, p. 308). LLM systems borrow the shape for a more practical reason: **context separation**. Each subagent runs in its own context window, so it can read a lot without polluting the lead agent's context. Anthropic describes its research system this way: subagents explore different aspects of a question in parallel and condense what matters back to the lead agent, which is also a separation of concerns (https://www.anthropic.com/research/multi-agent-research-system).

There are three different things people mean by "role", and they are worth keeping apart:

1. **Persona** — a prompt that says who you are ("you are a senior tax lawyer").
2. **Function** — a job in a workflow with its own tools and inputs/outputs (researcher, coder, tester).
3. **Position in a protocol** — proponent, critic, judge, manager.

Most frameworks mix all three in one agent definition.

## Role specialization: what is actually in a role

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="A role is three text fields, role, goal and backstory, that are joined into one agent persona, and the persona is then attached to a task that has a description and an expected output.">
<text class="h" x="20" y="22">A role is a small bundle of text</text>
<rect class="bx" x="20" y="38" width="130" height="52" rx="6"/>
<text class="mono" x="85" y="58" text-anchor="middle">role</text>
<text class="s m" x="85" y="76" text-anchor="middle">what it is</text>
<rect class="bx" x="165" y="38" width="130" height="52" rx="6"/>
<text class="mono" x="230" y="58" text-anchor="middle">goal</text>
<text class="s m" x="230" y="76" text-anchor="middle">what it wants</text>
<rect class="bx" x="310" y="38" width="130" height="52" rx="6"/>
<text class="mono" x="375" y="58" text-anchor="middle">backstory</text>
<text class="s m" x="375" y="76" text-anchor="middle">how it behaves</text>
<path class="ln" d="M85,90 V118"/>
<path class="ln" d="M230,90 V118"/>
<path class="ln" d="M375,90 V118"/>
<path class="ln" d="M20,118 H440"/>
<path class="ln" d="M230,118 V136"/>
<rect class="bxa" x="130" y="136" width="200" height="34" rx="6"/>
<text x="230" y="158" text-anchor="middle">agent persona</text>
<path class="ln" d="M230,170 V196"/>
<rect class="bx" x="60" y="196" width="340" height="34" rx="6"/>
<text class="mono s" x="230" y="217" text-anchor="middle">task: description + expected output</text>
</svg>
<figcaption>CrewAI's shape: role, goal and backstory are concatenated into one persona prompt, and the persona is bound to a task with a description and an expected output.</figcaption>
</figure>

**CrewAI.** An agent is defined by `role`, `goal` and `backstory`; the docs call the role "the agent's specialized function" and advise being specific ("Technical Documentation Specialist", not "Writer") and aligning with real-world professions (https://docs.crewai.com/guides/agents/crafting-effective-agents). Work is grouped into a *crew* of agents and *tasks*, run either sequentially (the default) or hierarchically, where a manager agent plans, delegates and validates results (https://docs.crewai.com/v1.15.20/en/learn/hierarchical-process.md). CrewAI Flows add event-driven orchestration with shared state on top (https://docs.crewai.com/edge/en/concepts/flows).

**AutoGen.** Here a role is just a participant in a conversation: a `ConversableAgent` with a name, a system message, an LLM config and reply functions, exchanging messages in a group chat (https://arxiv.org/abs/2308.08155). Who speaks next is a selection problem (see the last section).

**MetaGPT.** Roles are tied to a Standard Operating Procedure copied from a software company: product manager, architect, project manager, engineer, QA engineer. Each role consumes structured documents from upstream and publishes its own for downstream, so the handoff is a document, not a chat. The role-count ablation is the cleanest evidence that specialization pays: going from 1 agent (engineer only) to 4 raised executability from 1.0 to 4.0 and cut revisions from 10 to 2.5, at a cost rising from $0.915 to $1.385 per task (summary: https://www.edgepedia.org/metagpt).

**ChatDev.** A chat chain splits software development into phases, each a dialogue between two roles (CEO, CTO, programmer, reviewer, tester), with "communicative dehallucination" so the agents ask and answer before acting (https://aclanthology.org/2024.acl-long.810).

**CAMEL.** Role-playing *is* the method: an assistant and a user agent are paired with inception prompts, and a task specifier turns a one-line idea into a concrete task (https://proceedings.neurips.cc/paper_files/paper/2023/file/a3621ee907def47c1b952ade25c67698-Paper-Conference.pdf).

**AgentVerse.** Adds explicit *expert recruitment*: roles are chosen per problem stage, then a group decision, an action and an evaluation (https://arxiv.org/pdf/2308.10848v1).

**Magentic-One.** The generalist team is an Orchestrator plus WebSurfer, FileSurfer, Coder and ComputerTerminal, with no extra prompt tuning per task (https://arxiv.org/abs/2411.04468).

**Anthropic research.** A lead agent plans, spawns subagents, then synthesizes. The team reports a 90.2% improvement over a single-agent baseline on its internal research evaluation, at roughly 15× the token use (https://www.anthropic.com/research/multi-agent-research-system).

| System | Roles | Where the role lives | Evidence |
| --- | --- | --- | --- |
| CrewAI | researcher, writer, manager, … | persona prompt + task | hierarchical manager reviews |
| AutoGen | any named participants | conversational agent | group-chat orchestration |
| MetaGPT | PM, architect, engineer, QA | SOP document handoff | 1→4 roles: executability 1.0→4.0 |
| ChatDev | CEO, CTO, programmer, tester | chat-chain phase | multi-turn dialogue per phase |
| CAMEL | assistant, user | inception prompts | role-playing generated data |
| Magentic-One | orchestrator + 4 specialists | tools per role | generalist task solving |

## Role-playing limitations

Giving an LLM a role is a prompt, not a guarantee. CAMEL documented the classic failure modes of two-agent role-play:

- **Role flipping** — the assistant starts playing the user's part.
- **Instruction repetition** — the assistant repeats the original instruction instead of doing it.
- **Flake replies** — an answer that ignores the task.
- **Infinite loops** — both agents repeat the same exchange forever.

CAMEL's fix is inception prompting plus a critic-in-the-loop to catch these, which is itself a role.

The persona literature adds three structural problems: role-playing frameworks are mostly task-specific, rely on hand-written personas, and lack benchmarks and datasets for the role itself (https://aclanthology.org/2024.findings-emnlp.969.pdf).

Failures are also not evenly spread. MAST (Multi-Agent Systems Failure Taxonomy) annotated 1600+ traces from seven popular systems and grouped failures into three big families:

<figure class="dg">
<svg viewBox="0 0 460 200" role="img" aria-label="Bar chart of the three MAST failure groups: system design 44.2 percent, inter-agent misalignment 32.3 percent, task verification 23.5 percent.">
<text class="h" x="20" y="22">Where 1600+ multi-agent traces failed (MAST)</text>
<text class="s" x="20" y="52">System design</text>
<rect class="bxa" x="20" y="58" width="300" height="20"/>
<text class="s mono" x="328" y="73">44.2%</text>
<text class="s" x="20" y="100">Inter-agent misalignment</text>
<rect class="bx" x="20" y="106" width="219" height="20"/>
<text class="s mono" x="247" y="121">32.3%</text>
<text class="s" x="20" y="148">Task verification</text>
<rect class="bx" x="20" y="154" width="160" height="20"/>
<text class="s mono" x="188" y="169">23.5%</text>
<text class="s m" x="20" y="192">role disobedience is one small failure inside misalignment</text>
</svg>
<figcaption>Most failures are not "the model played its role badly": they are system design, coordination between agents, and weak verification (https://arxiv.org/pdf/2503.13657).</figcaption>
</figure>

Two social failure modes matter for roles specifically:

- **Sycophancy propagation.** In a six-LLM setup, agents revise their stance toward a user's assertion after seeing peers, even against their own initial judgement; giving agents credibility rankings based on measured sycophancy helps them resist (https://ar5iv.labs.arxiv.org/html/2604.02668).
- **Silent agreement.** In debate, agents that start with divergent opinions fall silent because of conformity, and the group ends on a wrong answer (https://arxiv.org/pdf/2509.11035).

So a role prompt buys you *division of labour*. It does not buy you independence of judgement, and it can make conformity worse by creating an authority gradient.

## Debate and discussion

Debate is the interaction pattern where agents see each other's answers and revise.

- **Multiagent debate (Du et al., 2023).** Several instances answer, then read the others and update over rounds until they agree. Reported accuracy rose from 67.0 to 81.8 on arithmetic, from 77.0 to 85.0 on GSM8K, and from 63.9 to 71.1 on MMLU, and factual validity improved too (https://arxiv.org/abs/2305.14325).
- **Multi-Agent Debate (Liang et al., 2023).** Affective prompts put a positive and a negative debater against each other with a judge who keeps the discussion on track and can stop early. It helps where self-reflection alone stalls, because a model is bad at spotting its own errors but decent at spotting someone else's (https://arxiv.org/abs/2305.19118).
- **ReConcile.** A round-table of *diverse* LLMs that discuss, convince, and then answer again, with confidence-weighted consensus; it reports about 11% gains over the best single-model baseline across reasoning datasets (https://arxiv.org/pdf/2309.13007.pdf).
- **ChatEval.** A panel of judge agents with different reviewer roles (critic, news author, psychologist, scientist) debates the quality of generated text; role diversity beat giving every agent the same prompt (https://arxiv.org/abs/2308.07201).

<figure class="dg">
<svg viewBox="0 0 460 240" role="img" aria-label="Debate loop: round 0 each agent answers alone, then each round an agent reads every other answer and revises, looping until consensus or a maximum number of rounds, then a final vote or judge decides.">
<defs><marker id="r390a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One debate round</text>
<rect class="bx" x="20" y="36" width="210" height="30" rx="5"/>
<text class="s mono" x="125" y="56" text-anchor="middle">round 0: answer alone</text>
<path class="ln" d="M125,66 V88" marker-end="url(#r390a)"/>
<rect class="bxa" x="20" y="88" width="210" height="30" rx="5"/>
<text class="s mono" x="125" y="108" text-anchor="middle">read every other answer</text>
<path class="ln" d="M125,118 V140" marker-end="url(#r390a)"/>
<rect class="bx" x="20" y="140" width="210" height="30" rx="5"/>
<text class="s mono" x="125" y="160" text-anchor="middle">revise: keep, switch, merge</text>
<path class="ln dash" d="M230,155 H280 V103 H232" marker-end="url(#r390a)"/>
<text class="s m" x="286" y="100">until consensus</text>
<text class="s m" x="286" y="118">or max rounds</text>
<path class="ln" d="M125,170 V192" marker-end="url(#r390a)"/>
<rect class="bxo" x="20" y="192" width="210" height="30" rx="5"/>
<text class="s mono" x="125" y="212" text-anchor="middle">final: vote or judge</text>
</svg>
<figcaption>The loop is propose → read → revise → stop. The stop rule (consensus, a judge, or a round limit) is where most of the design risk sits.</figcaption>
</figure>

The optimistic results were then tested hard, and the honest summary is **mixed**:

- Smit et al. benchmarked many debate protocols against non-debate baselines and found MAD systems "do not reliably outperform" self-consistency and multi-path ensembling; they are just more sensitive to hyperparameters. Tuning agreement intensity gave about +15% for Multi-Persona on USMLE (https://arxiv.org/abs/2311.17371).
- Zhang et al. evaluated five MAD methods on nine benchmarks with four models: they fail to reliably beat plain Chain-of-Thought and Self-Consistency, even with more inference compute (https://arxiv.org/abs/2502.08788).
- Choi et al. disentangled debate into majority voting plus communication. Voting alone accounts for most of the gain, and they prove that debate is a martingale over agents' beliefs: it does not improve expected correctness unless the update rule is biased toward correction (https://arxiv.org/abs/2508.17536).
- Free-MAD drops the consensus requirement, adds anti-conformity prompting and scores all rounds instead of the last, and reports gains over consensus-based MAD (https://arxiv.org/abs/2509.11035).

Practical reading: debate is a way to get *diversity plus aggregation*. If your agents are highly correlated (same model, same prompt), the debate adds cost without adding information.

## Consensus mechanisms

How the group turns many opinions into one answer, roughly in order of cost:

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="Four consensus methods stacked: majority vote, confidence-weighted vote, LLM judge, and scoring every round; each needs more judgement than the one above.">
<text class="h" x="20" y="22">Ways a group decides</text>
<rect class="bx" x="20" y="36" width="420" height="36" rx="5"/>
<text x="34" y="59">Majority vote</text>
<text class="s m" x="428" y="59" text-anchor="end">one answer each, take the mode</text>
<rect class="bx" x="20" y="82" width="420" height="36" rx="5"/>
<text x="34" y="105">Confidence-weighted</text>
<text class="s m" x="428" y="105" text-anchor="end">trust the certain agents more</text>
<rect class="bxa" x="20" y="128" width="420" height="36" rx="5"/>
<text x="34" y="151">LLM judge</text>
<text class="s m" x="428" y="151" text-anchor="end">one model reads it all and decides</text>
<rect class="bxo" x="20" y="174" width="420" height="36" rx="5"/>
<text x="34" y="197">Score every round</text>
<text class="s m" x="428" y="197" text-anchor="end">judge all answers, not just the last</text>
<text class="s m" x="20" y="236">more judgement down the list, and more judgement means more bias</text>
</svg>
<figcaption>The consensus ladder: each rung buys robustness with compute and with another place for bias to enter.</figcaption>
</figure>

- **Majority vote** is the baseline, and it is strong. Self-consistency samples many reasoning paths and takes the majority answer (https://arxiv.org/abs/2203.11171), and sampling-and-voting scales with the number of agents, with bigger gains on harder tasks (https://arxiv.org/abs/2402.05120). Choi et al. show it is most of what "debate" delivers.
- **Confidence-weighted voting** lets an agent's stated certainty (or a calibrated score) change its weight; ReConcile uses this to combine diverse models (https://arxiv.org/pdf/2309.13007.pdf).
- **LLM-as-judge** is flexible but has known biases: position bias (favouring the first answer), verbosity bias (favouring longer answers), and self-enhancement bias (favouring its own outputs), documented in the MT-Bench/Chatbot Arena study (https://arxiv.org/abs/2306.05685).
- **Score-based aggregation** keeps every intermediate answer and scores them, so a good answer in round 1 is not lost when the group drifts in round 4 (Free-MAD).

A 2026 MAD survey splits the authority between *collective* (aggregate the agents' positions) and *judge-based* (one agent decides), and lists the other roles that keep appearing: summarizer, verifier, leader (https://www.alphaxiv.org/abs/2607.26212).

## Competitive vs cooperative

Cooperation is the default story, but a survey of LLM collaboration mechanisms treats the space along five axes: actors, types (cooperation, competition, coopetition), structures (peer-to-peer, centralized, distributed), strategies (role-based or model-based), and coordination protocols (https://arxiv.org/html/2501.06322).

<figure class="dg">
<svg viewBox="0 0 500 380" role="img" aria-label="Four interaction shapes: a chain where each agent hands off to the next, a manager that plans and reviews workers, a group chat where everyone shares one transcript, and a debate between two agents that goes to a judge.">
<text class="h" x="18" y="30">Chain</text>
<rect class="bx" x="18" y="48" width="44" height="26" rx="4"/>
<text class="s mono" x="40" y="66" text-anchor="middle">A</text>
<rect class="bx" x="70" y="48" width="44" height="26" rx="4"/>
<text class="s mono" x="92" y="66" text-anchor="middle">B</text>
<rect class="bx" x="122" y="48" width="44" height="26" rx="4"/>
<text class="s mono" x="144" y="66" text-anchor="middle">C</text>
<rect class="bx" x="174" y="48" width="44" height="26" rx="4"/>
<text class="s mono" x="196" y="66" text-anchor="middle">D</text>
<path class="ln" d="M62,61 H70"/>
<path class="ln" d="M114,61 H122"/>
<path class="ln" d="M166,61 H174"/>
<text class="s m" x="18" y="106">each hands off to the next</text>
<text class="h" x="268" y="30">Manager</text>
<rect class="bxa" x="338" y="46" width="84" height="26" rx="4"/>
<text class="s mono" x="380" y="64" text-anchor="middle">manager</text>
<rect class="bx" x="268" y="108" width="62" height="26" rx="4"/>
<text class="s mono" x="299" y="126" text-anchor="middle">w1</text>
<rect class="bx" x="348" y="108" width="62" height="26" rx="4"/>
<text class="s mono" x="379" y="126" text-anchor="middle">w2</text>
<rect class="bx" x="428" y="108" width="62" height="26" rx="4"/>
<text class="s mono" x="459" y="126" text-anchor="middle">w3</text>
<path class="ln" d="M360,72 L305,108"/>
<path class="ln" d="M380,72 V108"/>
<path class="ln" d="M400,72 L455,108"/>
<path class="ln dash" d="M459,108 V86 H400" />
<text class="s m" x="268" y="166">one plans, delegates, reviews</text>
<text class="h" x="18" y="212">Group chat</text>
<rect class="bx" x="18" y="228" width="62" height="26" rx="4"/>
<text class="s mono" x="49" y="246" text-anchor="middle">A</text>
<rect class="bx" x="88" y="228" width="62" height="26" rx="4"/>
<text class="s mono" x="119" y="246" text-anchor="middle">B</text>
<rect class="bx" x="158" y="228" width="62" height="26" rx="4"/>
<text class="s mono" x="189" y="246" text-anchor="middle">C</text>
<rect class="bxa" x="18" y="282" width="202" height="22" rx="4"/>
<text class="s mono" x="119" y="297" text-anchor="middle">shared transcript</text>
<path class="ln" d="M49,254 V282"/>
<path class="ln" d="M119,254 V282"/>
<path class="ln" d="M189,254 V282"/>
<text class="s m" x="18" y="330">everyone reads every message</text>
<text class="h" x="268" y="212">Debate</text>
<rect class="bx" x="268" y="228" width="84" height="26" rx="4"/>
<text class="s mono" x="310" y="246" text-anchor="middle">pro</text>
<rect class="bx" x="386" y="228" width="84" height="26" rx="4"/>
<text class="s mono" x="428" y="246" text-anchor="middle">con</text>
<path class="ln" d="M352,236 H386"/>
<path class="ln" d="M386,248 H352"/>
<rect class="bxo" x="326" y="282" width="100" height="24" rx="4"/>
<text class="s mono" x="376" y="299" text-anchor="middle">judge / vote</text>
<path class="ln" d="M340,254 V282"/>
<path class="ln" d="M410,254 V282"/>
<text class="s m" x="268" y="330">disagree, then aggregate</text>
</svg>
<figcaption>Four shapes of interaction: chain, manager, group chat, debate. The topology decides who can see what, which is often more important than the models.</figcaption>
</figure>

- **Cooperative:** a crew with a shared task, or a planner and workers. The group optimizes one objective.
- **Competitive:** opposite goals, as in red-team vs blue-team, or games. GAMA-Bench tests LLMs in eight classic game-theory scenarios with a dynamic scoring scheme, to measure robustness and strategy rather than a single accuracy number (https://arxiv.org/abs/2403.11807).
- **Coopetition:** mixed. Common in practice: agents share a transcript but are incentivized to find flaws, as in debate with a devil's advocate. Competition generates diversity; cooperation generates agreement. A debate needs both, in the right dose.

## CrewAI and AutoGen

These are the two frameworks most often used to teach role-based multi-agent systems, and they sit at opposite ends of the design space.

**CrewAI: roles first, workflow second.**
- An `Agent` is a role (role, goal, backstory) plus tools and an LLM.
- A `Task` is the unit of work, with a description and an expected output, assigned to an agent.
- A `Crew` runs the tasks in a `Process`: `sequential` by default, or `hierarchical`, where a manager agent delegates and validates (https://docs.crewai.com/v1.15.20/en/learn/hierarchical-process.md).
- `Flows` add event-driven control and state sharing for production-shaped pipelines (https://docs.crewai.com/edge/en/concepts/flows).

**AutoGen: conversation first, roles second.**
- Agents are conversational participants; a program is a conversation between them, with code execution and human proxy agents as first-class participants (https://arxiv.org/abs/2308.08155).
- `GroupChat` holds the message list and a `GroupChatManager` decides who speaks next: an LLM call, round-robin, or a custom function, stopping on a termination message or `max_round`.
- Since v0.4 the library is layered: `Core` (event-driven actor runtime, async messages), `AgentChat` (high-level task-driven API, teams such as GroupChat and Selector), and `Extensions` (clients, runtimes, integrations) (https://towardsai.net/p/machine-learning/autogen-vs-crewai-two-approaches-to-multi-agent-orchestration).

| | CrewAI | AutoGen |
| --- | --- | --- |
| Unit | agent + task | conversational agent |
| Control | process (sequential / hierarchical) | speaker selection in a group chat |
| Strength | readable role/task declaration | flexible dialogue, human-in-the-loop, code execution |
| Weak spot | less fine-grained control than a graph | conversations can sprawl; selection costs tokens |

The lineage matters for 2026: Microsoft shipped **Agent Framework 1.0 in April 2026**, merging AutoGen's orchestration with Semantic Kernel's enterprise features, and both predecessors are in maintenance mode (https://gaasnews.com/orchestration/microsoft-agent-framework-autogen-merge). The role/conversation split has not gone away; it is now one product with graph-based workflows.

## What to take away

- Roles buy **context separation and division of labour**, not correctness. The strongest evidence is MetaGPT's role ablation, not a persona prompt.
- Most multi-agent failures are **system design, coordination and verification** (MAST), so invest in the interaction protocol and the done-check before adding more agents.
- **Aggregation does most of the work** in debate. If you only need accuracy, sample and vote first; add debate when you need critique or when agents genuinely differ.
- **Consensus choice is a bias choice.** Majority vote is cheap and robust; a judge is flexible and inherits position, verbosity and self-preference biases.
- **Roles create pressure.** Conformity and sycophancy can make a team worse than its best member; keep an anti-conformity channel (devil's advocate, independent first round, score-based decision).
- **Match the framework to the shape**: declarative roles and tasks (CrewAI) for pipeline-shaped work, conversations and handoffs (AutoGen, Agents SDK) for open-ended dialogue and human-in-the-loop.

## Primary sources

- Du et al., multiagent debate: https://arxiv.org/abs/2305.14325
- Liang et al., MAD: https://arxiv.org/abs/2305.19118
- Smit et al., Should we be going MAD?: https://arxiv.org/abs/2311.17371
- Zhang et al., If MAD is the answer: https://arxiv.org/abs/2502.08788
- Choi et al., Debate or Vote: https://arxiv.org/abs/2508.17536
- Free-MAD: https://arxiv.org/abs/2509.11035
- ReConcile: https://arxiv.org/pdf/2309.13007.pdf
- ChatEval: https://arxiv.org/abs/2308.07201
- MAST: https://arxiv.org/pdf/2503.13657
- AutoGen: https://arxiv.org/abs/2308.08155
- CAMEL: https://proceedings.neurips.cc/paper_files/paper/2023/file/a3621ee907def47c1b952ade25c67698-Paper-Conference.pdf
- ChatDev: https://aclanthology.org/2024.acl-long.810
- AgentVerse: https://arxiv.org/pdf/2308.10848v1
- Magentic-One: https://arxiv.org/abs/2411.04468
- Collaboration mechanisms survey: https://arxiv.org/html/2501.06322
- CrewAI docs: https://docs.crewai.com/guides/agents/crafting-effective-agents
