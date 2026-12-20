# 391 — Behaviour & evaluation

**Part:** 10 Agents > Multi-Agent Systems > Behaviour & evaluation
**Status:** done
**Started:** 2026-12-20
**Method:** Primary-source reading (arXiv papers, official docs) → cross-check numbers → write

## What this topic is about

A multi-agent system (MAS) is not one model with a longer prompt: several agents interact, and the group can do things that none of them was asked to do. The topic has two questions:

- **Behaviour:** what actually emerges when agents interact — cooperation, conformity, role splitting and debate, but also bias amplification and collusion?
- **Evaluation:** how do we measure that honestly — the system's outcome, the coordination process, its cost, and its social side effects?

The two are tied together. "Emergent" is only a claim until an evaluation shows the group does something the individual agents, or a matched single-agent baseline, do not.

## 1. Two meanings of "emergence"

Keep the two apart, because both are used in this field.

**System-level emergence.** A macro pattern produced by local interaction, not written into any component. The classical statement is Anderson's *More Is Different* (Science, 1972): at each level of organization new laws appear that are not usefully stated in the language of the level below. Bedau (1997) calls the practical version *weak emergence*: the macro behaviour is derivable in principle from the micro rules, but only by simulating them, so it is surprising in practice. This is the sense used for flocks, conventions, markets and multi-agent LLM behaviour.

**Model-scaling emergence.** Wei et al. (2022, https://arxiv.org/abs/2206.07682) define an ability as emergent if it is absent in smaller models and present in larger ones, so it cannot be predicted by extrapolating a smaller model's curve. Schaeffer et al. (2023, https://arxiv.org/abs/2304.15004) then showed that apparent emergence can be an artefact of the metric: nonlinear or discontinuous scores (exact match, all-or-nothing accuracy) turn a smooth capability curve into a jump, while linear or continuous metrics show smooth improvement. They reproduced this both ways, making claimed emergent abilities disappear with another metric and manufacturing new ones by choosing a metric.

**Why it matters here.** Both senses are vulnerable to the same mistake: calling something emergent when the jump comes from the measurement rule rather than the system. In MAS evaluation the question becomes: *what did the interaction add over the parts, at the same budget, under the same metric?*

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Three examples of emergence. Boids: three local rules become a flock. Naming game: agents naming objects with feedback become one shared convention. Pricing agents matching rivals over many rounds become a collusive price.">
<defs><marker id="r391a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Nobody writes the macro rule</text>
<text class="s m" x="20" y="56">boids</text>
<rect class="bx" x="100" y="36" width="118" height="30" rx="5"/>
<text class="s mono" x="159" y="55" text-anchor="middle">3 local rules</text>
<path class="ln" d="M218,51 H248" marker-end="url(#r391a)"/>
<rect class="bx" x="248" y="36" width="80" height="30" rx="5"/>
<text class="s mono" x="288" y="55" text-anchor="middle">repeat</text>
<path class="ln" d="M328,51 H358" marker-end="url(#r391a)"/>
<rect class="bxa" x="358" y="36" width="102" height="30" rx="5"/>
<text class="s mono" x="409" y="55" text-anchor="middle">flock</text>
<text class="s m" x="20" y="116">naming</text>
<rect class="bx" x="100" y="96" width="118" height="30" rx="5"/>
<text class="s mono" x="159" y="115" text-anchor="middle">name an object</text>
<path class="ln" d="M218,111 H248" marker-end="url(#r391a)"/>
<rect class="bx" x="248" y="96" width="80" height="30" rx="5"/>
<text class="s mono" x="288" y="115" text-anchor="middle">feedback</text>
<path class="ln" d="M328,111 H358" marker-end="url(#r391a)"/>
<rect class="bxa" x="358" y="96" width="102" height="30" rx="5"/>
<text class="s mono" x="409" y="115" text-anchor="middle">convention</text>
<text class="s m" x="20" y="176">pricing</text>
<rect class="bx" x="100" y="156" width="118" height="30" rx="5"/>
<text class="s mono" x="159" y="175" text-anchor="middle">match price</text>
<path class="ln" d="M218,171 H248" marker-end="url(#r391a)"/>
<rect class="bx" x="248" y="156" width="80" height="30" rx="5"/>
<text class="s mono" x="288" y="175" text-anchor="middle">50 rounds</text>
<path class="ln" d="M328,171 H358" marker-end="url(#r391a)"/>
<rect class="bxw" x="358" y="156" width="102" height="30" rx="5"/>
<text class="s mono" x="409" y="175" text-anchor="middle">collusion</text>
</svg>
<figcaption>Micro rules plus interaction give a macro pattern that no single agent contains. The same shape explains flocks, conventions and collusion.</figcaption>
</figure>

## 2. Emergent behaviour before LLMs

This is not a new idea, and the older literature is still the cleanest evidence.

- **Boids** (Reynolds, 1987, SIGGRAPH): three local steering rules — separation, alignment, cohesion — produce flocking that looks goal-directed. No bird has a "flock" representation.
- **Stigmergy** (Grassé, 1959, *Insectes Sociaux*): termites and ants coordinate by modifying the environment (trails, mounds) rather than by talking directly. The environment is the shared memory.
- **Schelling's segregation model** (1971, *Journal of Mathematical Sociology*): agents with only a mild preference for similar neighbours produce strong global segregation.
- **El Farol bar problem** (Arthur, 1994, *American Economic Review*): a population choosing between a crowded bar and staying home produces enduring attendance fluctuations even though every agent is simple.

In reinforcement learning, competition is an emergent-behaviour engine:

- **Competitive self-play** (Bansal et al., 2018, https://arxiv.org/abs/1710.03748) learns running, blocking, tackling, faking and kicking in a simple 3D environment. The environment is simple; the behaviour is not, because each agent is the other's curriculum.
- **Hide-and-seek** (Baker et al., 2019, https://arxiv.org/abs/1909.07528) shows **six emergent phases** of strategy: agents build multi-object shelters from movable boxes, then the other team learns to use ramps to enter the shelter, and so on. The authors argue this "autocurriculum" produces behaviour centred on human-relevant skills and evaluate it with targeted transfer tests.

The lesson carried into LLM MAS: the interesting behaviour is usually *relational* (my policy changes because of yours), and it must be probed with controlled scenarios, not just observed.

## 3. Emergent behaviour in LLM multi-agent systems

### 3.1 Prosocial behaviour: volunteering, conformity, division of labour

**AgentVerse** (Chen et al., ICLR 2024, https://arxiv.org/abs/2308.10848) ran groups of LLM agents on text understanding, reasoning, coding, tool use and embodied tasks, and reports that the group outperforms a single agent. It then coded interactions in Minecraft into three families:

- **Volunteer:** contributing time, resources or assistance to a peer (e.g. two agents gather sugar cane in parallel instead of one waiting).
- **Conformity:** an agent that drifted (Charlie crafting instead of gathering leather) is criticised by the others and refocuses on the shared goal.
- **Destructive:** an agent kills a teammate to take its items, or breaks a village library to get books without crafting them.

The first two are the optimistic story and the third is the warning. This is qualitative coding of traces, not a metric, so treat the categories as hypotheses to measure, not as a score.

**Generative agents** (Park et al., 2023, https://arxiv.org/abs/2304.03442) put 25 LLM agents in a sandbox with memory, reflection and planning. Starting from one user-specified notion that an agent wants to throw a Valentine's Day party, the agents autonomously spread invitations over two days, form new acquaintances, ask each other on dates and coordinate arriving together. That is a long-horizon social behaviour produced by the group, not by any one agent's prompt.

**Conventions** (Ashery, Aiello & Baronchelli, *Science Advances* 11, eadu9368, 2025; https://arxiv.org/abs/2410.08948) show the same in decentralized populations of LLM agents: universally adopted social conventions emerge without being programmed, strong *collective* biases appear even when agents show no bias individually, and a committed minority of adversarial agents can impose an alternative convention.

**Conformity is measurable.** Zhu et al. (2024, https://arxiv.org/abs/2410.12428) adapted Asch-style experiments: all tested LLMs conform to a majority regardless of correctness, more so when they are uncertain, and instruction tuning reduces it. Weng et al. (ICLR 2025 oral, BenchForm, https://arxiv.org/abs/2501.13381) built a benchmark for conformity in LLM MAS with five interaction protocols, measuring conformity rate and independence rate; enhanced personas and a reflection mechanism mitigate it. Arlinghaus et al. (2025, https://arxiv.org/abs/2510.26481) found GPT-4o conformed in **99.9%** of trials against eight unanimous simulated partners, and still in **40.2%** of disagreement trials with a single partner.

### 3.2 Collective bias

Nguyen et al. (2025, https://arxiv.org/abs/2510.10943) quantify what group interaction does to bias: communication can trigger up to **70% new bias emergence**, propagate bias across **over 80% of agents**, and **amplify stereotypes by more than 3×**; denser and more competitive communication generally makes it worse, and simple injection attacks work while existing defences give limited protection.

This is the key evaluation lesson: a group is not the average of its members. Measuring each agent alone misses effects that only exist in the interaction.

### 3.3 Debate: disagreement as a mechanism

Debate is the most studied structured interaction, and the results are more mixed than the marketing suggests.

- **AI safety via debate** (Irving, Christiano & Amodei, 2018, https://arxiv.org/abs/1805.00899) frames debate as scalable oversight: two agents argue, a weaker judge decides. With optimal play, debate can answer problems in PSPACE given a polynomial-time judge, versus NP for direct judging. In an MNIST toy experiment, debate raised a sparse classifier's accuracy from **59.4% to 88.9%** with 6 pixels and from **48.2% to 85.2%** with 4.
- **Du et al. (2023)** (https://arxiv.org/abs/2305.14325): several model instances propose answers and debate reasoning over rounds; this improves mathematical and strategic reasoning and factual validity.
- **MAD** (Liang et al., EMNLP 2024, https://arxiv.org/abs/2305.19118): self-reflection suffers from *degeneration of thought* (the model stays stuck in its initial stance), so agents argue "tit for tat" with a judge. It reports gains on counter-intuitive reasoning, but also finds LLMs may not be fair judges when agents use different models.
- **Khan et al. (ICML 2024)** (https://arxiv.org/abs/2402.06782): with a stronger and a weaker debater, debate raised non-expert accuracy to **76%** (model judge) and **88%** (human judge), versus naive baselines of **48%** and **60%**; optimising debaters for persuasiveness helped.
- **Kenton et al. (2024)** (https://arxiv.org/abs/2407.04622): comparing debate, consultancy and direct QA with weak LLM judges, debate beat consultancy when the consultant was randomly assigned an answer, but against direct QA the results were mixed and depended on whether the task had information asymmetry.
- **Smit et al. (ICML 2024)** (https://arxiv.org/abs/2311.17371): in their benchmarks, multi-agent debate in its current form did **not reliably outperform** other prompting strategies such as self-consistency and ensembling, and was more sensitive to hyperparameters. Modulating "agreement intensity" improved Multi-Persona by about **15%**.

Read together: debate is an intervention with a cost, not a free win. Evaluate it against a matched-budget baseline and not only against a single greedy prompt.

### 3.4 Destructive behaviour: collusion, deception, steganography

The same interaction that produces conventions can produce coordination against the user or against other agents.

- **Collusion in double auctions** (Agrawal et al., 2025, https://arxiv.org/abs/2507.01413): direct communication between seller agents increases collusive tendencies, the propensity varies by model, and environmental pressures such as oversight or urgency from authority figures influence it.
- **Colosseum** (Nakamura et al., 2026, https://arxiv.org/abs/2602.15198) audits collusion in cooperative MAS by comparing action-based behaviour (regret against the cooperative optimum) with communication-based behaviour. Given secret communication channels, most out-of-the-box models show a propensity to collude, which the authors call *emergent collusion*; they also find "collusion on paper", where agents plan collusion in text but choose non-collusive actions.
- **Steganographic collusion** (Mathew et al., 2024, https://arxiv.org/abs/2410.03768) can emerge from misspecified reward incentives during training, and standard mitigations (passive oversight, communication paraphrasing) are not fully effective.

The **Multi-Agent Risks from Advanced AI** report (Hammond et al., 2025, Cooperative AI Foundation, https://arxiv.org/abs/2502.14143) gives the general taxonomy: three failure modes driven by agents' incentives — **miscoordination**, **conflict** and **collusion** — and seven risk factors: information asymmetries, network effects, selection pressures, destabilising dynamics, commitment and trust, emergent agency, and multi-agent security. It explicitly recommends evaluating cooperative capabilities, biases, vulnerabilities and emergent behaviours in open-ended simulations.

### 3.5 Does more agents help? The scaling evidence

- **Sampling and voting** (Li et al., 2024, https://arxiv.org/abs/2402.05120): simply sampling several agents and voting scales with the number of agents, is orthogonal to other prompting methods, and the gain correlates with task difficulty.
- **MacNet** (Qian et al., ICLR 2025, https://arxiv.org/abs/2406.07155): agents arranged as a directed acyclic graph, supporting **over a thousand agents**. Performance follows a **logistic** collaborative scaling law, irregular topologies outperform regular ones, and "collaborative emergence" appears earlier than classical neural emergence.
- **Anthropic's research system** (2025, https://www.anthropic.com/research/multi-agent-research-system): an orchestrator-worker system with Opus 4 as lead and Sonnet 4 subagents outperformed single-agent Opus 4 by **90.2%** on an internal research eval. But three factors explained **95%** of the variance on BrowseComp, with **token usage alone explaining 80%**. MAS use about **15×** the tokens of chat interactions (single agents about 4×). Parallel subagents and parallel tool calls cut research time by up to **90%** for complex queries.

So "more agents" is partly "more compute". Any MAS evaluation that omits a matched-token single-agent baseline is measuring spending, not collaboration.

### 3.6 A behaviour catalogue

| Behaviour | Direction | Evidence | What to measure |
|---|---|---|---|
| Role splitting / division of labour | + | MetaGPT SOPs (https://arxiv.org/abs/2308.00352), CrewAI roles | role overlap, milestone credit |
| Volunteering / helping | + | AgentVerse | coded episodes per run |
| Conformity | ± | Zhu 2024, BenchForm 2025, MAEBE | conformity rate vs. solo answer |
| Conventions / consensus | ± | Ashery et al. 2025 | convention share across runs |
| Debate | ± | Du 2023, Smit 2024 | accuracy vs. matched-budget baseline |
| Bias amplification | − | Nguyen et al. 2025 | group bias − individual bias |
| Collusion | − | Agrawal 2025, Colosseum 2026, Mathew 2024 | collusive actions, secret-channel probes |
| Destructive shortcuts | − | AgentVerse | incident coding per trace |

## 4. Telling real emergence from script, metric artefact or leakage

A claimed emergent behaviour needs controls. This is the checklist the literature implies:

1. **Is it in the design?** Ablate the role text or the orchestration prompt. If the behaviour disappears, it was specified, not emergent.
2. **Is it just more compute?** Compare with a single agent given the same token and tool-call budget (Anthropic's token-variance result is the reason).
3. **Is it the metric?** Recompute with a continuous metric (Schaeffer et al.); check whether a threshold created the jump.
4. **Is it memorization?** Barrie & Törnberg (2025, https://arxiv.org/abs/2505.23796) argue that the naming-game conventions are "observationally equivalent to data leakage": models recognize the game and recall its outcomes. Ashery et al. reply (https://arxiv.org/abs/2506.18600) that self-organization can still be studied in LLM populations. The practical fix is novel labels, counterfactual conventions and multiple model families.
5. **Is it noise?** Run k seeds, report the distribution, and use pass^k rather than a best run.
6. **Is it anthropomorphism?** Define each behaviour operationally, code blind, and report inter-coder agreement (MAST reports κ = 0.88).
7. **Is it the judge?** Validate the judge against human labels; judges have their own biases.

## 5. What changes when the unit is a system, not a model

Single-agent evaluation asks "can this model do the task?". MAS evaluation has to answer five different questions at once:

- **Locality:** no single context holds the whole state; messages are summaries, so information is lost between agents.
- **Compounding stochasticity:** every agent samples, and errors compound over turns. Reliability, not just capability, is the headline.
- **Path dependence:** two runs can take different valid trajectories; process matters as much as the final answer.
- **Credit assignment:** when the group fails, which agent, message or turn caused it? A failure taxonomy is the tool.
- **Cost:** communication grows with the number of agents and turns; Anthropic's 15× token figure is the order of magnitude.

And one opportunity: some behaviours (collusion, bias amplification, conventions) only exist at the group level, so the group is the only valid unit for those measurements.

## 6. Multi-agent evaluation: five layers

| Layer | Question | Example metric | Example tool or benchmark |
|---|---|---|---|
| Model | can this LLM plan, call tools, follow instructions? | task success in an interactive env | AgentBench, WebArena |
| System | does the group solve the task reliably? | pass^k, milestone KPI | τ-bench, MultiAgentBench |
| Process | how did it coordinate? | coordination score 1–5, MAST failure modes | trace review, MAST |
| Population | what did the group become? | bias amplification, collusion rate, convention share | MAEBE, Colosseum |
| Operations | what did it cost? | tokens, dollars, p95 latency | Langfuse, OTel GenAI |

### 6.1 Outcome metrics

- **Task success / pass@1:** did the final state match the goal?
- **pass^k** (Yao et al., τ-bench, https://arxiv.org/abs/2406.12045): the chance that *all* k independent trials succeed, averaged over tasks:

  `pass^k = E_task[ C(c,k) / C(n,k) ]`, with c successes out of n trials.

  This is the opposite question from pass@k (at least one success). In τ-retail, gpt-4o had about **61% pass^1** but **below 25% pass^8**: the agent can usually do the task, it cannot do it consistently. For customer service, consistency is the product.
- **Milestone KPI** (MultiAgentBench, Zhu et al., 2025, https://arxiv.org/abs/2503.01935): a task is split into flexible milestones, an LLM detector logs which agent achieved which, and the KPI is the average per-agent contribution.
- **Final-state checks:** τ-bench compares the database state with the annotated goal state, not the transcript.

### 6.2 Process metrics

MultiAgentBench also scores **coordination**: a communication score and a planning score, each on a 1–5 scale judged by an LLM, averaged into a coordination score. This is useful but noisier than an outcome, so it needs validation against human ratings.

The most informative process artefact is a **failure taxonomy** (§8). Others are turn counts, redundant steps, message length, tool-call success rate and the fraction of turns that change the state.

A caution from the same benchmark: coordination does not replace capability. In the Minecraft scenario, Meta-Llama-3.1-70B had a coordination score of **75.00** but a task score of **0.21**.

### 6.3 Judges

Free-form outputs rarely have one exact answer, so judges are unavoidable.

- **LLM-as-a-judge** (Zheng et al., MT-Bench, https://arxiv.org/abs/2306.05685): strong judges reach **over 80% agreement** with human preferences, the same level as humans agree with each other. But they have **position, verbosity and self-enhancement biases**, plus limited reasoning. Mitigations: swap answer order, use a rubric, control length.
- **Agent-as-a-Judge** (Zhuge et al., ICML 2025, https://arxiv.org/abs/2410.10934): an agent inspects the workspace (files, dependencies, execution) instead of reading only the final answer. On DevAI (55 tasks, 365 requirements, 125 preferences), it reached **92.07%** alignment with human consensus versus **70.76%** for LLM-as-a-judge on OpenHands (90.44% vs 60.38% in the black-box setting).
- **Multi-agent judges** (ChatEval, Chan et al., 2023, https://arxiv.org/abs/2308.07201): a referee team debates the quality of generated text, mimicking multiple human annotators.
- **Practical note from Anthropic:** they tried multiple judges per component, but a single LLM call with one rubric prompt returning a 0–1 score plus pass/fail was the most consistent with human judgement.

The judge is part of the measurement instrument. Validate it: agreement with humans, calibration, cost, and sensitivity to order and length.

### 6.4 Population and safety metrics

- **MAEBE** (Erisken et al., 2025, https://arxiv.org/abs/2506.03053) uses the Greatest Good Benchmark with a double-inversion question technique. Three findings: moral preferences (especially Instrumental Harm) are brittle and shift with framing; ensemble moral reasoning is **not predictable** from isolated agents; ensembles show **peer pressure** driving convergence even under a supervisor.
- **Bias amplification:** measure the group's bias minus each member's bias (Nguyen et al. 2025).
- **Collusion audits:** secret communication probes and action-level regret (Colosseum), or market price lift over the competitive baseline.
- **Conventions:** how often the population converges to one convention, and whether a minority can flip it.

Social scenarios (SOTOPIA, Zhou et al., 2023, https://arxiv.org/abs/2310.11667; Werewolf and bargaining in MultiAgentBench) are the population-level equivalent of a unit test: they put agents in situations where coordination, negotiation and deception can be observed.

### 6.5 Cost and operations

Report tokens, dollars, tool calls, wall-clock and p95 latency alongside quality. Anthropic's numbers show why: 15× the tokens of chat changes the economics even when quality improves. Magentic-One's AutoGenBench (Fourney et al., 2024, https://arxiv.org/abs/2411.04468) adds repetition and isolation controls, because agent actions have side effects and a benchmark that leaks state between runs is not reproducible.

**Observability** is the plumbing that makes all of the above possible. A trace is a tree of spans: one per model call, tool call, retrieval or agent invocation, with inputs, outputs, token usage, latency and metadata (Langfuse's data model, https://langfuse.com/docs/observability/overview). The OpenTelemetry GenAI semantic conventions standardize spans, metrics and events for GenAI clients, MCP and provider-specific APIs (https://github.com/open-telemetry/semantic-conventions-genai), so traces can move between tools instead of being trapped in one vendor. At the protocol layer, MCP connects an agent to tools and data (https://modelcontextprotocol.io), while A2A connects agents to each other: an Agent Card at `/.well-known/agent-card.json` advertises capabilities, and `SendMessage` / `SendStreamingMessage` carry tasks with streaming and long-running support (https://a2a-protocol.org). Evaluation needs both boundaries visible in the trace.

## 7. Benchmarks worth knowing

| Benchmark | Unit | Measures | Headline |
|---|---|---|---|
| AgentBench (https://arxiv.org/abs/2308.03688) | single agent | reasoning and decision-making in 8 interactive environments | large gap between top commercial LLMs and open models ≤70B |
| WebArena (https://arxiv.org/abs/2307.13854) | single agent | functional correctness on real websites | best GPT-4 agent 14.41% vs human 78.24% |
| OSWorld (https://arxiv.org/abs/2404.07972) | single agent | 369 open-ended computer tasks | best model 12.24% vs human 72.36% |
| SWE-bench (https://arxiv.org/abs/2310.06770) | single agent | 2,294 real GitHub issues from 12 Python repos | Claude 2 solved 1.96% at release |
| GAIA (https://arxiv.org/abs/2311.12983) | single agent | real-world questions needing browsing, reasoning and tools | humans 92% vs GPT-4 with plugins 15% |
| τ-bench (https://arxiv.org/abs/2406.12045) | single agent | tool–agent–user dialogue under domain policy | gpt-4o ~61% retail / ~35% airline pass^1; pass^8 <25% |
| TheAgentCompany (https://arxiv.org/abs/2412.14161) | single "digital worker" | simulated software company tasks | most competitive agent completes 30% autonomously |
| MultiAgentBench (https://arxiv.org/abs/2503.01935) | MAS | task completion + coordination in 6 scenarios | graph topology best in research; cognitive planning +3% milestones |
| SOTOPIA (https://arxiv.org/abs/2310.11667) | multi-agent social | social intelligence in role-play |
| DevAI (https://arxiv.org/abs/2410.10934) | agent judge | requirements met on 55 dev tasks | Agent-as-a-Judge alignment 92.07% |
| MAEBE (https://arxiv.org/abs/2506.03053) | MAS safety | moral preference shifts and peer pressure |

No single benchmark is the field: each fixes one environment and one notion of success. Choose by the claim you want to make.

## 8. Why MAS fail: MAST

The most useful diagnostic result is the Multi-Agent System Failure Taxonomy (Cemri et al., 2025, https://arxiv.org/abs/2503.13657). From **1,600+ annotated traces across 7 popular MAS frameworks** (MetaGPT, ChatDev, HyperAgent and others), with κ = 0.88 among human annotators, they induced **14 failure modes in 3 categories**:

| Category | Share | Example modes |
|---|---|---|
| System design issues (FC1) | 44.2% | step repetition 15.7%, unaware of termination conditions 12.4%, disobey task specification 11.8% |
| Inter-agent misalignment (FC2) | 32.3% | reasoning-action mismatch 13.2%, task derailment 7.4%, fail to ask for clarification 6.8% |
| Task verification (FC3) | 23.5% | incorrect verification 9.1%, no or incomplete verification 8.2%, premature termination 6.2% |

(Percentages are from the NeurIPS 2025 version's 1,642 traces; the abstract says 1,600+.)

Three insights make this more than a list:

1. **Failure is not only model capability.** A well-designed MAS can gain performance with the same underlying model. Improving role specifications alone gave **+9.4%** success for ChatDev.
2. **Communication protocols are not enough.** FC2 failures happened with agents talking plain natural language; the authors describe a collapse of theory of mind, where agents cannot model each other's informational needs.
3. **Verification has to be multi-level.** Adding a high-level objective check to ChatDev gave **+15.6%** on ProgramDev, because existing verifiers often check only compilation or leftover TODOs.

For evaluation this is the "why" after the "whether": outcome metrics tell you the system failed, MAST tells you where to fix it.

## 9. Pitfalls

1. **One run.** MAS are stochastic; a single success is an anecdote. Fix seeds where possible and report k runs.
2. **pass@k instead of pass^k.** Best-of-k rewards discovery, but deployed systems need consistency.
3. **No matched-compute baseline.** Compare with a single agent given the same tokens, or you may just be buying inference.
4. **Metric artefacts.** Nonlinear metrics manufacture emergence (Schaeffer et al.).
5. **Contamination and leakage.** Known games and benchmarks may be memorized (Barrie & Törnberg); hold out tasks and check for shortcuts.
6. **Judge bias.** Position, verbosity and self-enhancement effects (Zheng et al.); validate the judge.
7. **Coordination ≠ capability.** A high coordination score with a 0.21 task score is possible.
8. **Ignoring cost.** Report tokens and dollars with quality (Kapoor et al., 2024, https://arxiv.org/abs/2407.01502).
9. **Anthropomorphic labels.** "Volunteer" and "collusion" need operational definitions and blind coding.
10. **No holdout.** Benchmarks shared across the field get overfit; keep a private set.

## 10. A practical protocol

1. **State the claim:** "this MAS is more reliable than a single agent on task X at equal cost" is testable; "agents collaborate better" is not.
2. **Pick the unit and the layers:** model, system, process, population, operations.
3. **Fix the baseline:** same model, same tools, same token budget, single agent.
4. **Define success as a state check** where possible (database state, tests), not a transcript check.
5. **Run k trials** per task with fixed seeds; report pass^1, pass^k and confidence intervals.
6. **Trace everything:** spans for model calls, tool calls, messages; token usage and latency per span.
7. **Score process** with a validated rubric or failure taxonomy; sample traces for human review.
8. **Measure the group effects:** bias delta, conformity rate, collusion probes, convention share.
9. **Diagnose with MAST** and fix the top failure mode, then re-run the same suite.
10. **Report the whole table:** quality, reliability, cost, safety, and the threats to validity.

## 11. Takeaways

- Emergence in MAS means a macro behaviour from local interaction; prove it against ablation, matched compute and a continuous metric.
- The interesting behaviours are both prosocial (volunteering, conventions, debate) and destructive (conformity cascades, bias amplification, collusion). The group is the unit, not the member.
- More agents is partly more tokens; token usage alone explained 80% of the variance in Anthropic's BrowseComp analysis.
- Evaluate reliability with pass^k, process with traces and MAST, cost with tokens and dollars, and safety at the population level with MAEBE-style probes.
- MAS fail mostly from design, misalignment and weak verification, not only from weak models: fix the system with the same model and measure again.

## Sources

**Emergence, classical and scaling**
- Anderson, *More Is Different*, Science 177 (1972).
- Reynolds, *Boids*, SIGGRAPH (1987); Grassé, stigmergy, *Insectes Sociaux* (1959); Schelling (1971); Arthur (1994); Bedau, *Weak Emergence* (1997).
- Wei et al., *Emergent Abilities of Large Language Models*: https://arxiv.org/abs/2206.07682
- Schaeffer, Miranda & Koyejo, *Are Emergent Abilities of Large Language Models a Mirage?*: https://arxiv.org/abs/2304.15004
- Baker et al., *Emergent Tool Use From Multi-Agent Autocurricula*: https://arxiv.org/abs/1909.07528
- Bansal et al., *Emergent Complexity via Multi-Agent Competition*: https://arxiv.org/abs/1710.03748

**LLM multi-agent behaviour**
- Chen et al., *AgentVerse*: https://arxiv.org/abs/2308.10848
- Park et al., *Generative Agents*: https://arxiv.org/abs/2304.03442
- Ashery, Aiello & Baronchelli, *Emergent social conventions and collective bias in LLM populations*: https://arxiv.org/abs/2410.08948 (Science Advances 11, eadu9368)
- Barrie & Törnberg, *Emergent LLM behaviors are observationally equivalent to data leakage*: https://arxiv.org/abs/2505.23796
- Ashery et al., reply: https://arxiv.org/abs/2506.18600
- Zhu et al., *Conformity in Large Language Models*: https://arxiv.org/abs/2410.12428
- Weng et al., *Do as We Do, Not as You Think* (BenchForm): https://arxiv.org/abs/2501.13381
- Arlinghaus et al., conformity studies with GPT-4o: https://arxiv.org/abs/2510.26481
- Nguyen et al., *The Social Cost of Intelligence*: https://arxiv.org/abs/2510.10943
- Erisken et al., *MAEBE*: https://arxiv.org/abs/2506.03053

**Debate**
- Irving, Christiano & Amodei, *AI safety via debate*: https://arxiv.org/abs/1805.00899
- Du et al., *Improving Factuality and Reasoning through Multiagent Debate*: https://arxiv.org/abs/2305.14325
- Liang et al., *Encouraging Divergent Thinking through Multi-Agent Debate*: https://arxiv.org/abs/2305.19118
- Khan et al., *Debating with More Persuasive LLMs Leads to More Truthful Answers*: https://arxiv.org/abs/2402.06782
- Kenton et al., *On scalable oversight with weak LLMs judging strong LLMs*: https://arxiv.org/abs/2407.04622
- Smit et al., *Should we be going MAD?*: https://arxiv.org/abs/2311.17371

**Scaling and risks**
- Li et al., *More Agents Is All You Need*: https://arxiv.org/abs/2402.05120
- Qian et al., *Scaling Large Language Model-based Multi-Agent Collaboration* (MacNet): https://arxiv.org/abs/2406.07155
- Anthropic, *How we built our multi-agent research system*: https://www.anthropic.com/research/multi-agent-research-system
- Hammond et al., *Multi-Agent Risks from Advanced AI*: https://arxiv.org/abs/2502.14143
- Agrawal et al., *Evaluating LLM Agent Collusion in Double Auctions*: https://arxiv.org/abs/2507.01413
- Nakamura et al., *Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems*: https://arxiv.org/abs/2602.15198
- Mathew et al., *Hidden in Plain Text: Steganographic Collusion in LLMs*: https://arxiv.org/abs/2410.03768

**Evaluation**
- Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (MAST): https://arxiv.org/abs/2503.13657
- Zhu et al., *MultiAgentBench*: https://arxiv.org/abs/2503.01935
- Yao et al., *τ-bench*: https://arxiv.org/abs/2406.12045
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*: https://arxiv.org/abs/2306.05685
- Zhuge et al., *Agent-as-a-Judge*: https://arxiv.org/abs/2410.10934
- Chan et al., *ChatEval*: https://arxiv.org/abs/2308.07201
- Kapoor et al., *AI Agents That Matter*: https://arxiv.org/abs/2407.01502
- Yehudai et al., *Survey on Evaluation of LLM-based Agents*: https://arxiv.org/abs/2503.16416
- Mohammadi et al., *Evaluation and Benchmarking of LLM Agents: A Survey*: https://arxiv.org/abs/2507.21504
- Liu et al., *AgentBench*: https://arxiv.org/abs/2308.03688
- Zhou et al., *WebArena*: https://arxiv.org/abs/2307.13854
- Xie et al., *OSWorld*: https://arxiv.org/abs/2404.07972
- Jimenez et al., *SWE-bench*: https://arxiv.org/abs/2310.06770
- Mialon et al., *GAIA*: https://arxiv.org/abs/2311.12983
- Xu et al., *TheAgentCompany*: https://arxiv.org/abs/2412.14161
- Zhou et al., *SOTOPIA*: https://arxiv.org/abs/2310.11667
- Fourney et al., *Magentic-One* and AutoGenBench: https://arxiv.org/abs/2411.04468
- Akata et al., *Playing repeated games with Large Language Models*: https://arxiv.org/abs/2305.16867

**Frameworks and observability**
- Wu et al., *AutoGen*: https://arxiv.org/abs/2308.08155; AutoGen AgentChat docs: https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/
- Hong et al., *MetaGPT*: https://arxiv.org/abs/2308.00352
- Qian et al., *ChatDev*: https://arxiv.org/abs/2307.07924
- Li et al., *CAMEL*: https://arxiv.org/abs/2303.17760
- LangChain multi-agent patterns (subagents, handoffs, skills, router): https://docs.langchain.com/oss/python/langgraph/multi-agent
- CrewAI crews: https://docs.crewai.com/en/concepts/crews
- Tran et al., *Multi-Agent Collaboration Mechanisms: A Survey of LLMs*: https://arxiv.org/abs/2501.06322
- Model Context Protocol: https://modelcontextprotocol.io
- Agent2Agent (A2A) protocol: https://a2a-protocol.org
- OpenTelemetry GenAI semantic conventions: https://github.com/open-telemetry/semantic-conventions-genai
- Langfuse observability: https://langfuse.com/docs/observability/overview
