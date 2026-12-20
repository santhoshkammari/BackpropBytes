# 387 — Bottlenecks of Single Agents

- **Part:** 10 Agents
- **Section:** Multi-Agent Systems
- **Status:** done
- **Started:** 2026-12-20
- **Method:** Read primary sources → separate the resources the loop spends → point notes → grow report

## What we are looking at

A single agent is one model in one loop: it reads a context, chooses an action, calls a tool or writes text, appends the observation, and repeats. ReAct made this loop explicit by interleaving reasoning traces with actions (Yao et al., 2022, <https://arxiv.org/abs/2210.03629>). "Single" does not mean one LLM call; it means one decision-making policy and one context window. A single agent can use many tools, keep notes, and even follow a fixed workflow.

A **bottleneck** is the resource that sets the ceiling. In operations, throughput is limited by the slowest station, so improving anything else changes nothing (Goldratt, *The Goal*, 1984). The same framing works here: a better prompt does not help an agent whose real limit is context length, and more tools do not help one that cannot verify its own work.

The rest of this note separates the resources the loop spends, gives the evidence for each bottleneck, and then asks which ones a second agent actually removes and which ones it makes worse.

## The loop, and what it spends

In one turn, the agent samples an action from its policy given the context, executes the action, observes the result, and appends both to the context:

```
a_t ~ π(· | c_t)        o_t = env(a_t)        c_{t+1} = c_t ⊕ (a_t, o_t)
```

That one line hides four kinds of pressure:

- **Tokens.** The context only grows (unless something compacts it), and every turn re-sends it. If a turn adds roughly `g` tokens, the prompt at turn `t` has about `t·g` tokens and the total prompt work over `T` turns is `O(T²)`. Long trajectories are expensive even before any model is upgraded.
- **Attention.** Every token attends to every other token, so `n` tokens create `n²` pairwise relationships (Anthropic, *Effective context engineering for AI agents*, 2025, <https://www.anthropic.com/research/effective-context-engineering-for-ai-agents>). More tokens do not just cost more; they dilute attention.
- **Turns.** One policy produces one action at a time, so wall-clock time is the sum of model latency and tool latency over the whole trajectory.
- **Trust.** The only judge available inside the loop is the same model that produced the action. Its errors are correlated with its own blind spots.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="A central single-agent box connected to five pressures: context, which grows every turn; serial time, one action per turn; sampling, one trajectory; self-check, the same weights with the same blind spots; and memory, where only text survives.">
<defs><marker id="r387a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="16" width="140" height="64" rx="6"/>
<text x="80" y="38" text-anchor="middle">Context</text>
<text class="s m" x="80" y="56" text-anchor="middle">grows every turn</text>
<text class="s m" x="80" y="72" text-anchor="middle">middle gets lost</text>
<rect class="bx" x="330" y="16" width="140" height="64" rx="6"/>
<text x="400" y="38" text-anchor="middle">Serial time</text>
<text class="s m" x="400" y="56" text-anchor="middle">one action per turn</text>
<text class="s m" x="400" y="72" text-anchor="middle">wall clock adds up</text>
<rect class="bxa" x="160" y="88" width="160" height="48" rx="6"/>
<text x="240" y="108" text-anchor="middle">Sampling</text>
<text class="s m" x="240" y="126" text-anchor="middle">one trajectory</text>
<rect class="bxa" x="160" y="160" width="160" height="52" rx="6"/>
<text x="240" y="182" text-anchor="middle">Single agent</text>
<text class="s m" x="240" y="200" text-anchor="middle">one policy, one context</text>
<rect class="bxw" x="10" y="292" width="140" height="64" rx="6"/>
<text x="80" y="314" text-anchor="middle">Self-check</text>
<text class="s m" x="80" y="332" text-anchor="middle">same weights,</text>
<text class="s m" x="80" y="348" text-anchor="middle">same blind spots</text>
<rect class="bx" x="330" y="292" width="140" height="64" rx="6"/>
<text x="400" y="314" text-anchor="middle">Memory</text>
<text class="s m" x="400" y="332" text-anchor="middle">only text survives;</text>
<text class="s m" x="400" y="348" text-anchor="middle">reasons get lost</text>
<path class="ln" d="M80,80 L200,160" marker-end="url(#r387a)"/>
<path class="ln" d="M400,80 L280,160" marker-end="url(#r387a)"/>
<path class="ln" d="M240,136 V160" marker-end="url(#r387a)"/>
<path class="ln" d="M80,292 L200,212" marker-end="url(#r387a)"/>
<path class="ln" d="M400,292 L280,212" marker-end="url(#r387a)"/>
</svg>
<figcaption>Five pressures on one loop. Only two of them (context and serial time) are clearly relieved by adding agents; the other three can get worse.</figcaption>
</figure>

## Bottleneck 1: context and attention

**Mechanism.** The context window is finite, and the agent has no memory outside it except text it wrote down. Every thought, tool call, tool result, and error message competes for the same budget. When the budget is full, the agent must truncate, summarize, or retrieve, and each of those is lossy.

**Evidence that length itself hurts.**

- *Lost in the Middle* (Liu et al., 2023, <https://arxiv.org/abs/2307.03172>) placed the one relevant document at different positions among distractor documents. Accuracy followed a U-shaped curve: best at the start and end, worst in the middle. GPT-3.5-Turbo's worst-case multi-document accuracy was below its closed-book score of 56.1%, and extended-context variants were no better than their short-context counterparts when the input fit both.
- *Context Rot* (Hong & Troynikov, Chroma, 2025, <https://www.trychroma.com/research/context-rot>) held task difficulty fixed and varied only input length across 18 models. Performance degraded with length on needle-in-a-haystack, on LongMemEval conversational QA, and even on a repeated-words copy task. On LongMemEval, full prompts averaged about 113k tokens while focused prompts averaged about 300 tokens, and every model did better on the focused version.
- Anthropic's context-engineering note draws the architectural conclusion: attention is a budget, `n` tokens give `n²` pairwise relationships, and context must be treated as a finite resource with diminishing returns.

**Symptom in a real run.** After enough turns the agent repeats work, forgets a constraint stated early, or contradicts a decision it made twenty steps ago. AgentBench (Liu et al., 2023, <https://arxiv.org/abs/2308.03688>) recorded *Context Limit Exceeded* as a failure type on the models with 2,048-token windows, and its dominant failure was *Task Limit Exceeded*, where the agent simply never converged.

**Why it is a bottleneck and not a nuisance.** Adding more window does not remove the slope. It moves the cliff further out while the attention dilution and the `O(T²)` cost remain.

## Bottleneck 2: serial time

**Mechanism.** Decoding is autoregressive and the loop is a dependency chain: the next action needs the previous observation. One agent therefore has one action in flight at a time. Wall-clock time is roughly `Σ (model latency + tool latency)` over turns, and a research task that needs twenty searches pays for twenty round trips.

Amdahl's law gives the classic bound: if a fraction `s` of the work is inherently serial, speedup from parallelism is at most `1 / (s + (1-s)/N)`. An agent trajectory is mostly serial by construction, because each step conditions on the last.

**Evidence.** Anthropic's multi-agent research post (Hadfield et al., 2025, <https://www.anthropic.com/research/multi-agent-research-system>) describes early agents doing sequential searches, "painfully slow", and reports that parallel subagents plus parallel tool calls cut research time by up to 90% on complex queries. The same post notes the limit: most coding tasks have fewer truly parallelizable pieces than research.

**Symptom.** A task that should take minutes takes an hour; the agent explores one hypothesis at a time and cannot compare alternatives that were cheap to compute in parallel.

## Bottleneck 3: error compounding and self-verification

**Mechanism.** Suppose each step succeeds with probability `1-p`. A run of `T` independent steps succeeds with probability `(1-p)^T`, which falls exponentially in `T`. Real errors are worse than independent: a wrong plan poisons every later step, and a hallucinated fact gets quoted as evidence.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Success probability over twenty steps for three per-step reliabilities. At 99 percent per step about 82 percent of runs survive; at 95 percent about 36 percent; at 90 percent about 12 percent.">
<defs><marker id="r387b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Per-step errors compound</text>
<path class="ln" d="M60,240 H430" marker-end="url(#r387b)"/>
<path class="ln" d="M60,240 V50" marker-end="url(#r387b)"/>
<text class="s m" x="245" y="264" text-anchor="middle">steps in one run</text>
<text class="s m" x="20" y="100">success</text>
<text class="s m" x="52" y="244" text-anchor="end">0%</text>
<text class="s m" x="52" y="145" text-anchor="end">50%</text>
<text class="s m" x="52" y="54" text-anchor="end">100%</text>
<polyline class="lo" points="60,240 150,59 240,68 330,77 420,85"/>
<polyline class="la" points="60,240 150,93 240,126 330,152 420,172"/>
<polyline class="lw" points="60,240 150,128 240,174 330,197 420,217"/>
<text class="s ok" x="426" y="82" text-anchor="end">82%</text>
<text class="s ac" x="426" y="168" text-anchor="end">36%</text>
<text class="s wa" x="426" y="213" text-anchor="end">12%</text>
<text class="s ok" x="250" y="291">99%</text>
<text class="s ac" x="290" y="291">95%</text>
<text class="s wa" x="330" y="291">90%</text>
<text class="s m" x="370" y="291">per step</text>
</svg>
<figcaption>After 20 steps, a 95%-reliable step leaves about 36% of runs correct; at 90% it is 12%. Reliability has to be nearly perfect before long runs survive.</figcaption>
</figure>

**Self-check is not an independent check.** The model that wrote the answer also judges it, with the same weights and the same context. Huang et al. (*Large Language Models Cannot Self-Correct Reasoning Yet*, 2023, <https://arxiv.org/abs/2310.01798>) measured this directly: without external feedback, two rounds of self-correction lowered GPT-3.5 from 75.9 to 74.7 on GSM8K and from 75.8 to 41.8 on CommonSenseQA; GPT-4 fell from 95.5 to 89.0 on GSM8K. With oracle labels the same loop improved, which shows the gain comes from the feedback, not from introspection. Tyen et al. (ACL 2024, <https://aclanthology.org/2024.findings-acl.826/>) add the mechanism: models can often *fix* an error once its location is given, but they cannot reliably *find* it.

Reflexion (Shinn et al., 2023, <https://arxiv.org/abs/2303.11366>) works precisely because its evaluator is grounded: environment rewards, exact match, or unit tests. It reports +22% on AlfWorld, +20% on HotpotQA, and 91% pass@1 on HumanEval, where the feedback is executable tests.

**Reliability, not average, is the number that matters.** τ-bench (Yao et al., 2024, <https://arxiv.org/abs/2406.12045>) introduced `pass^k`, the chance that *all* `k` trials succeed. gpt-4o scored 61.2% `pass^1` on τ-retail and 35.2% on τ-airline, but `pass^8` on retail dropped below 25%. The agent can do the task; it cannot do it consistently.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Three bars for gpt-4o on tau-retail: pass^1 is 61 percent, pass@8 is about 85 percent, and pass^8 is under 25 percent. The average hides how rarely the agent is reliable.">
<text class="h" x="20" y="22">τ-retail, gpt-4o: one success is not reliability</text>
<path class="ln" d="M80,220 H440"/>
<path class="ln" d="M80,220 V50"/>
<text class="s m" x="72" y="224" text-anchor="end">0</text>
<text class="s m" x="72" y="144" text-anchor="end">50</text>
<text class="s m" x="72" y="64" text-anchor="end">100</text>
<text class="s m" x="20" y="118">% tasks</text>
<rect class="bxa" x="110" y="122" width="70" height="98"/>
<text class="s" x="145" y="112" text-anchor="middle">61%</text>
<rect class="bxo" x="220" y="84" width="70" height="136"/>
<text class="s" x="255" y="74" text-anchor="middle">~85%</text>
<rect class="bxw" x="330" y="180" width="70" height="40"/>
<text class="s" x="365" y="170" text-anchor="middle">&lt;25%</text>
<text class="s m" x="145" y="242" text-anchor="middle">pass^1</text>
<text class="s m" x="255" y="242" text-anchor="middle">pass@8</text>
<text class="s m" x="365" y="242" text-anchor="middle">pass^8</text>
<text class="s m" x="260" y="264" text-anchor="middle">pass@k: at least one works · pass^k: all k work</text>
</svg>
<figcaption>The same agent on the same tasks: likely to solve them at least once, unlikely to solve them every time. Averages hide that tail.</figcaption>
</figure>

**Long-horizon evidence.** METR measured a 50% task-completion time horizon of about 110 minutes for o3, with the horizon doubling roughly every seven months since 2019 (Kwa et al., 2025, <https://arxiv.org/abs/2503.14499>). The 80% horizon is 4-6x shorter than the 50% horizon. TheAgentCompany (Xu et al., 2024, <https://arxiv.org/abs/2412.14161>) puts the best agent at 30% of realistic workplace tasks, at about 27 steps and more than $4 per task. The ceiling is not one bad prompt; it is the length of the task.

## Bottleneck 4: one policy, many roles

A single prompt has to hold the planner, the executor, the critic, the memory manager, the formatter, and the safety policy at once. These jobs want different instructions, and instructions compete for attention. Anthropic's context-engineering guidance names the two failure modes: brittle if-else logic in the prompt on one side, and vague guidance that assumes shared context on the other. Bloated tool sets and exhaustive edge-case lists make it worse.

The empirical signature is instruction drift. AgentBench found *Invalid Format* and *Invalid Action* failures across its eight environments: the agent understood the task but not the exact contract of the environment it was in.

Role-splitting is the standard answer. MetaGPT (Hong et al., 2023, <https://arxiv.org/abs/2308.00352>) assigns Product Manager, Architect, Project Manager, Engineer, and QA Engineer, and communicates through structured documents rather than free chat, explicitly to avoid the "telephone game". AutoGen (Wu et al., 2023, <https://arxiv.org/abs/2308.08155>) makes the same move at the framework level: conversation programming over conversable agents. But splitting roles is not free: every handoff is a lossy channel, and the receiving agent starts with less context than the sender had.

The counterweight is Agentless (Xia et al., 2024, <https://arxiv.org/abs/2407.01489>): a fixed three-phase pipeline (localize, repair, validate) without an autonomous loop reached 32.00% on SWE-bench Lite for $0.70 average cost, competitive with much more complex agents at the time. That result says the bottleneck may be the harness, not the number of roles. Add structure only where the loop is actually failing.

## Bottleneck 5: memory and state

The agent's working memory *is* the context. Anything that leaves the context must be written to a file, a database, or a summary, and read back later. Three consequences:

- **Compaction is lossy.** Summarizing a long trajectory keeps what the summarizer thinks matters. Cognition's context-engineering post argues that actions carry implicit decisions, so a summary that keeps the actions but drops the reasons can cause inconsistent later work (Yan, 2025, <https://cognition.com/blog/dont-build-multi-agents>).
- **Context collapse is real.** *Agentic Context Engineering* (Zhang et al., 2025, <https://arxiv.org/abs/2510.04618>) documents a run where the managed context shrank from 18,282 tokens to 122 at the next step and accuracy fell from 66.7 to 57.1, below the 63.7 baseline without adaptation.
- **Note-taking works, but only if it is disciplined.** Anthropic's guidance recommends structured notes as persistent memory (a to-do list, a NOTES.md), because they survive compaction and can be re-read on demand.

Subagents are the other way out: each runs in its own context window and returns only a summary, so the parent's context stays clean (Claude Code subagent docs, <https://code.claude.com/docs/en/sub-agents>). The cost is stated plainly in those docs: the main conversation does not see how the subagent reached its conclusions.

## Bottleneck 6: tools and environment

The tool layer is where the agent meets reality, and it is often the weakest link. Long tool outputs (logs, search results, file contents) are the largest single source of context growth. Malformed schemas produce invalid actions. Flaky APIs produce observations that are wrong, and the agent has no way to know that a timeout is not a "no". AgentBench's failure breakdown is mostly this: invalid format, invalid action, and running out of rounds.

This is why "give the subagent the verbose job" is such a common pattern: the subagent absorbs the tool noise and returns a short answer. It is also why tool design deserves as much care as prompt design. Anthropic's *Building effective agents* (2024, <https://www.anthropic.com/research/building-effective-agents>) calls the agent-computer interface a first-class design surface, and recommends clear, well-documented, non-overlapping tools.

## Bottleneck 7: cost and long-horizon capability

The `O(T²)` prompt growth is a bill, not a metaphor. Anthropic reports that agents use about 4x the tokens of a chat interaction and multi-agent systems about 15x. In its BrowseComp analysis, token usage alone explained 80% of performance variance, with tool calls and model choice making up the rest of 95%. More capability often just means more tokens spent, and the value of the task has to pay for it.

This is the honest framing of the long-horizon bottleneck: the task may be solvable in principle but not within a budget of turns, tokens, or dollars. METR's horizon curve and TheAgentCompany's 30% completion rate are two views of the same ceiling. Better models move the curve; they do not repeal it.

## Which bottlenecks does a second agent actually remove?

| Bottleneck | Multi-agent remedy | New cost |
| --- | --- | --- |
| Context length | Separate context windows; subagents compress | Context transfer loss; parent cannot see the reasoning |
| Serial time | Parallel workers for independent reads | Coordination, merge, and waiting for the slowest worker |
| Verification | Independent critic with a clean context | Correlated errors if the same model; review loops |
| Role overload | Specialists with narrow prompts | Handoffs and the telephone game |
| Sampling variance | Debate, voting, ensembles | 4-220x more tokens |
| Memory | Shared store or shared trace | Consistency and write conflicts |

The evidence for each remedy is real but conditional:

- Anthropic's multi-agent research system beat single-agent Claude Opus 4 by 90.2% on an internal research eval, and the win was on breadth-first queries. It also cost about 15x the tokens.
- *More Agents Is All You Need* (Li et al., 2024, <https://arxiv.org/abs/2402.05120>) shows plain sampling plus majority voting scaling with the number of samples: GSM8K gains of 12-24 points, and Llama2-13B at 40 samples reached 59% versus Llama2-70B's 54%.
- Mixture-of-Agents (Wang et al., 2024, <https://arxiv.org/abs/2406.04692>) stacks proposer and aggregator layers: 65.1% LC win rate on AlpacaEval 2.0 versus 57.5% for GPT-4o, using only open models.
- AutoGen's ablation found multi-agent design improved F1 on identifying unsafe code by 8% with GPT-4 and 35% with GPT-3.5, versus a single agent doing both writing and safeguarding.
- MetaGPT with GPT-4 reached 85.9% on HumanEval and 87.7% on MBPP.

And the counter-evidence:

- *Why Do Multi-Agent LLM Systems Fail?* (Cemri et al., 2025, <https://arxiv.org/abs/2503.13657>) built MAST, 14 failure modes in 3 categories. Verification failures were 8.2% (no or incomplete), 9.1% (incorrect), and 6.2% (premature termination); step repetition was 15.7% and reasoning-action mismatch 13.2%. Adding agents did not remove the single-agent failure modes; it added coordination ones.
- *Towards a Science of Scaling Agent Systems* (2025, <https://arxiv.org/abs/2512.08296>) ran 260 configurations across six benchmarks and five architectures. Mean multi-agent improvement was -3.5%, with a range from -70.0% on sequential planning to +80.8% on decomposable financial reasoning. Coordination overhead ranged from 58% (independent) to 515% (hybrid) over the single-agent baseline.
- *Single-agent or Multi-agent Systems? Why Not Both?* (2025, <https://arxiv.org/abs/2505.18286>) found the multi-agent advantage shrinking from about 10% to about 3% as base models improved, and measured 4-220x more prefill tokens and 2-12x more decode tokens for multi-agent systems.
- A 2025 study of coordination strategies on factual QA found all 28 multi-agent configurations degraded relative to a single-agent RAG baseline (<https://www.mdpi.com/2079-9292/14/24/4883>).
- Cognition's 2025 post concluded that parallel writer agents are fragile because their implicit decisions conflict; its 2026 follow-up still keeps writes single-threaded but reports that read-only subagents and a clean-context generator-verifier loop do work (<https://cognition.com/blog/multi-agents-working>).

The pattern in that mixed evidence is consistent with the bottleneck framing: multi-agent helps when the binding constraint is one that separation actually relieves (context, serial time, independent verification) and hurts when the task is sequential or tightly coupled, because then coordination becomes the new bottleneck.

## A practical checklist

1. **Instrument before splitting.** Track context size per turn, tokens per turn, turns per task, `pass^k`, and cost per success. A bottleneck you cannot see is a bottleneck you will not fix.
2. **Name the binding constraint.** Is the agent losing information (context), waiting (time), believing itself (verification), forgetting (memory), or varying between runs (sampling)?
3. **Try the single-agent fix first.** Retrieval and just-in-time context, compaction and notes, a smaller tool set, an external test or checker, and a couple of samples with a vote are often enough.
4. **Split only independent work.** Parallel reads, searches, and analyses are good candidates. Writes should usually stay single-threaded, because they carry implicit decisions.
5. **Give workers clean, self-contained briefs.** Include the goal, the constraints, the output format, and the file paths. Ask for evidence, not just conclusions.
6. **Keep verification independent.** A critic with a fresh context and a different prompt will catch things the author cannot; a critic with the author's context will agree with it.
7. **Measure the whole system, not the components.** A better worker that makes the merge worse is not an improvement.

## Source list

1. Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, 2022. <https://arxiv.org/abs/2210.03629>
2. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024. <https://arxiv.org/abs/2307.03172>
3. Hong & Troynikov, *Context Rot: How Increasing Input Tokens Impacts LLM Performance*, Chroma, 2025. <https://www.trychroma.com/research/context-rot>
4. Anthropic, *Effective context engineering for AI agents*, 2025. <https://www.anthropic.com/research/effective-context-engineering-for-ai-agents>
5. Anthropic, *Building effective agents*, 2024. <https://www.anthropic.com/research/building-effective-agents>
6. Hadfield et al., *How we built our multi-agent research system*, Anthropic, 2025. <https://www.anthropic.com/research/multi-agent-research-system>
7. Yan, *Don't Build Multi-Agents*, Cognition, 2025. <https://cognition.com/blog/dont-build-multi-agents>
8. Yan, *Multi-Agents: What's Actually Working*, Cognition, 2026. <https://cognition.com/blog/multi-agents-working>
9. Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, 2023. <https://arxiv.org/abs/2310.01798>
10. Tyen et al., *LLMs cannot find reasoning errors, but can correct them given the error location*, ACL Findings 2024. <https://aclanthology.org/2024.findings-acl.826/>
11. Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, NeurIPS 2023. <https://arxiv.org/abs/2303.11366>
12. Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*, ICLR 2025. <https://arxiv.org/abs/2406.12045>
13. Liu et al., *AgentBench: Evaluating LLMs as Agents*, ICLR 2024. <https://arxiv.org/abs/2308.03688>
14. Kwa et al., *Measuring AI Ability to Complete Long Tasks*, METR, 2025. <https://arxiv.org/abs/2503.14499>
15. Xu et al., *TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks*, 2024. <https://arxiv.org/abs/2412.14161>
16. Hong et al., *MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework*, ICLR 2024. <https://arxiv.org/abs/2308.00352>
17. Wu et al., *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation*, 2023. <https://arxiv.org/abs/2308.08155>
18. Xia et al., *Agentless: Demystifying LLM-based Software Engineering Agents*, 2024. <https://arxiv.org/abs/2407.01489>
19. Zhang et al., *Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models*, 2025. <https://arxiv.org/abs/2510.04618>
20. Li et al., *More Agents Is All You Need*, TMLR 2024. <https://arxiv.org/abs/2402.05120>
21. Wang et al., *Mixture-of-Agents Enhances Large Language Model Capabilities*, ICLR 2025. <https://arxiv.org/abs/2406.04692>
22. Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*, NeurIPS 2025 Datasets & Benchmarks. <https://arxiv.org/abs/2503.13657>
23. *Towards a Science of Scaling Agent Systems*, 2025. <https://arxiv.org/abs/2512.08296>
24. *Single-agent or Multi-agent Systems? Why Not Both?*, 2025. <https://arxiv.org/abs/2505.18286>
25. Claude Code documentation, *Create custom subagents*. <https://code.claude.com/docs/en/sub-agents>
26. *Multi-Agent Coordination Strategies vs. Retrieval-Augmented Generation in LLMs: A Comparative Evaluation*, Electronics 2025. <https://www.mdpi.com/2079-9292/14/24/4883>
