# 397 — Deep-research agents

**Part:** 10 Agents > Frontier — Agentic AI > Deep-research agents
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## What a deep-research agent is

A deep-research agent is an LLM that runs a long, self-directed research process from a single question. It plans sub-questions, issues many searches, opens and reads pages, keeps notes, follows leads, backtracks, cross-checks sources, and finally writes a long report in which claims carry citations. The model is not a better retriever bolted onto a chat box; it decides what to retrieve next, when a lead is exhausted, and when the evidence is enough.

OpenAI's description is a good short definition: an agent that "conducts multi-step research on the internet for complex tasks" and "finds, analyzes, and synthesizes hundreds of online sources to create a comprehensive report at the level of a research analyst" (OpenAI: https://openai.com/index/introducing-deep-research/). Google's first version did the same with a visible plan: Deep Research "creates a multi-step research plan for you to either revise or approve", then browses "the web the way you do: searching, finding interesting pieces of information and then starting a new search based on what it's learned" (Google: https://blog.google/products/gemini/google-gemini-deep-research/).

## How it differs from RAG and from browsing chat

| | one-shot RAG | browsing chat | deep research |
|---|---|---|---|
| who picks the queries | fixed pipeline | user, then model for a turn or two | the model, over many steps |
| number of searches | one retrieval call | a handful | tens to hundreds |
| evidence | top-k chunks | a few pages | many pages, cross-checked |
| state | the prompt | conversation | plan, notes, source list, scratch files |
| output | an answer | a short answer | a long, structured, cited report |
| latency | under a second | seconds | 5–30 minutes (OpenAI) |
| cost | small | small | large: about 4× chat for an agent, 15× for a multi-agent system (Anthropic) |

The difference is the loop and the horizon, not the retriever. Retrieval-augmented generation fetches once and answers; an agent searches, reads, learns something, and searches again with a better query.

## The loop

Every deep-research system is some version of this cycle:

1. **Frame.** Restate the request, decide scope, sometimes ask a clarifying question or show a plan for approval (Gemini).
2. **Plan.** Decompose the question into sub-questions or an outline. The plan is a hypothesis; it changes.
3. **Search.** Write queries. Start broad to see the landscape, then narrow (Anthropic's prompting lesson). Reformulate after every result set.
4. **Read.** Open pages and PDFs (and images, in multimodal systems), extract the relevant passages, and record where each came from.
5. **Reflect.** What is now answered? What is missing? Which sources disagree? Which lead is worth following?
6. **Repeat.** New queries come from what was just learned. This is the part that makes it "deep": the path is not fixed in advance.
7. **Synthesize.** Group claims by sub-question, weigh source quality, resolve conflicts.
8. **Cite.** Match claims to the exact sentence or passage that supports them.
9. **Write.** Produce the report: structure, caveats, confidence, and a source list.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="The deep-research loop as six steps: frame and plan, search, read and take notes, reflect on what is missing, synthesize, cite and write. An arrow from reflect back to search shows that a gap produces a new query.">
<defs><marker id="d397a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="18">The research loop</text>
<rect class="bxa" x="20" y="32" width="200" height="36" rx="6"/>
<text x="120" y="55" text-anchor="middle">1 frame + plan</text>
<rect class="bx" x="20" y="92" width="200" height="36" rx="6"/>
<text x="120" y="115" text-anchor="middle">2 search</text>
<rect class="bx" x="20" y="152" width="200" height="36" rx="6"/>
<text x="120" y="175" text-anchor="middle">3 read + take notes</text>
<rect class="bxw" x="20" y="212" width="200" height="36" rx="6"/>
<text x="120" y="235" text-anchor="middle">4 reflect: what is missing?</text>
<rect class="bx" x="20" y="272" width="200" height="36" rx="6"/>
<text x="120" y="295" text-anchor="middle">5 synthesize</text>
<rect class="bxo" x="20" y="332" width="200" height="36" rx="6"/>
<text x="120" y="355" text-anchor="middle">6 cite + write</text>
<path class="ln" d="M120,68 V92" marker-end="url(#d397a)"/>
<path class="ln" d="M120,128 V152" marker-end="url(#d397a)"/>
<path class="ln" d="M120,188 V212" marker-end="url(#d397a)"/>
<path class="ln" d="M120,248 V272" marker-end="url(#d397a)"/>
<path class="ln" d="M120,308 V332" marker-end="url(#d397a)"/>
<path class="la" d="M220,230 H430 V110 H220" marker-end="url(#d397a)"/>
<text class="s m" x="430" y="160" text-anchor="end">gap → new query</text>
<text class="s m" x="430" y="178" text-anchor="end">(the path is not fixed)</text>
</svg>
<figcaption>The loop is the product: the plan is revised by what the searches return, and every gap turns into a new query.</figcaption>
</figure>

## Anatomy of one research step

**Query generation.** The agent turns a gap into a search string. Good agents use short, entity-heavy queries rather than full sentences; Anthropic explicitly prompts agents to "start wide, then narrow down" because agents otherwise default to long, specific queries that return few results (Anthropic: https://www.anthropic.com/engineering/multi-agent-research-system). Multi-hop questions need chains: find an entity, then search for a property of that entity, then verify the property against a primary source.

**Result triage.** A search returns titles, snippets and URLs. The agent must decide what to open without reading everything. Cheap heuristics (domain, title, snippet) save context; the cost of a bad click is a large page in the context window.

**Reading.** Fetch the page, strip navigation, handle PDFs, tables and images. Multimodal models can read charts and scanned pages, which matters because much of the useful evidence on the web is not clean HTML (OpenAI's deep research was trained on tasks requiring browser and Python tool use and can analyze text, images and PDFs).

**Note-taking.** The valuable artifact is not the page but the note: a claim, a quote, the source URL, and a date. Notes are what survive context compaction. Anthropic's production system goes further and lets subagents write artifacts to a filesystem, passing lightweight references back to the coordinator instead of copying whole outputs through conversation history.

**Deciding to stop.** Stop when the sub-questions are answered, when new searches return the same sources, or when a budget (steps, tokens, time) runs out. Budget-aware stopping is a design choice: OpenAI's system takes 5–30 minutes depending on the question.

## Architectures

### Single agent with a growing scratchpad

One model runs the loop, with tools for search, page opening and Python. The plan and notes live in its context, or in a file it can re-read. This is the simplest architecture, the easiest to debug, and the cheapest in tokens. Its weakness is context: hundreds of pages do not fit, so the agent must summarize and may lose detail.

### Orchestrator–worker (multi-agent)

A lead agent plans, spawns subagents with specific briefs, and each subagent explores one aspect with its own context window. The lead then compresses their findings and decides whether to spawn more. Anthropic's Research feature is this pattern: a lead researcher saves its plan to memory, creates subagents, and finally passes the findings to a CitationAgent that locates citations in the report (Anthropic: https://www.anthropic.com/engineering/multi-agent-research-system).

The reported gains are large and the cost is too:

- Multi-agent (Opus 4 lead, Sonnet 4 subagents) beat single-agent Opus 4 by **90.2%** on Anthropic's internal research eval.
- Token usage alone explained **80%** of the variance on BrowseComp; tool calls and model choice brought the three factors to **95%**.
- Agents used about **4×** chat tokens; multi-agent systems about **15×**.
- Parallel subagents and parallel tool calls cut research time by up to **90%** for complex queries.

The lesson is not "always use more agents". It is that research is a breadth-first task where independent directions can run in parallel, and that performance scales with tokens spent. For a task worth paying for, parallel exploration buys coverage; for a simple question it is waste. Anthropic's early agents spawned 50 subagents for simple queries, and they now encode effort scaling: 1 agent with 3–10 tool calls for simple fact-finding, 2–4 subagents with 10–15 calls each for comparisons, more than 10 subagents for complex research.

### Plan-first and outline-first

Some systems separate planning from execution. Gemini showed the plan and let the user approve or revise it before spending compute. STORM (Synthesis of Topic Outlines through Retrieval and Multi-perspective Question Asking) is the research-paper version: generate an outline from a survey of the topic, then ask questions from multiple perspectives to fill each section, then write the article (arXiv 2402.14207: https://arxiv.org/abs/2402.14207). An explicit outline makes coverage measurable and lets a human steer early, at the risk that the outline is wrong and the research never leaves it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two architectures. Left: one agent with one context loops between the model and tools. Right: a lead agent spawns three subagents, each with its own context, and they all use the search, read and python tools in parallel.">
<defs><marker id="d397b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="20" text-anchor="middle">single agent</text>
<text class="h" x="360" y="20" text-anchor="middle">orchestrator–worker</text>
<rect class="bxa" x="40" y="36" width="160" height="36" rx="6"/>
<text x="120" y="59" text-anchor="middle">LLM + context</text>
<rect class="bx" x="40" y="120" width="160" height="36" rx="6"/>
<text x="120" y="143" text-anchor="middle">search · read · python</text>
<path class="ln" d="M100,72 V120" marker-end="url(#d397b)"/>
<path class="ln" d="M140,120 V72" marker-end="url(#d397b)"/>
<text class="s m" x="120" y="182" text-anchor="middle">one context, sequential</text>
<rect class="bxa" x="280" y="36" width="160" height="36" rx="6"/>
<text x="360" y="59" text-anchor="middle">lead agent</text>
<rect class="bx" x="280" y="120" width="48" height="36" rx="6"/>
<text class="s" x="304" y="143" text-anchor="middle">sub 1</text>
<rect class="bx" x="336" y="120" width="48" height="36" rx="6"/>
<text class="s" x="360" y="143" text-anchor="middle">sub 2</text>
<rect class="bx" x="392" y="120" width="48" height="36" rx="6"/>
<text class="s" x="416" y="143" text-anchor="middle">sub 3</text>
<rect class="bx" x="280" y="204" width="160" height="36" rx="6"/>
<text x="360" y="227" text-anchor="middle">search · read · python</text>
<path class="ln" d="M304,72 V120" marker-end="url(#d397b)"/>
<path class="ln" d="M360,72 V120" marker-end="url(#d397b)"/>
<path class="ln" d="M416,72 V120" marker-end="url(#d397b)"/>
<path class="ln" d="M304,156 V204" marker-end="url(#d397b)"/>
<path class="ln" d="M360,156 V204" marker-end="url(#d397b)"/>
<path class="ln" d="M416,156 V204" marker-end="url(#d397b)"/>
<text class="s m" x="360" y="266" text-anchor="middle">parallel breadth, 15× chat tokens</text>
</svg>
<figcaption>The trade: one context is cheap and sequential; many contexts explore in parallel but multiply token cost.</figcaption>
</figure>

## Search strategy

- **Breadth first, then depth.** Map the landscape before drilling into one paper or one company.
- **Reformulate from evidence.** The next query should include a name, number or contradiction just found.
- **Prefer primary sources.** Anthropic's human testers caught early agents choosing SEO-optimized content farms over authoritative but lower-ranked sources such as academic PDFs and personal blogs, and added source-quality heuristics to the prompt.
- **Parallelize independent calls.** Both the lead agent's subagents and each subagent's tool calls run concurrently; this is the single biggest wall-clock win (up to 90%).
- **Scale effort to difficulty.** Explicit rules beat the model's own judgment about how much searching a question deserves.
- **Know when to stop.** Repeated sources, answered sub-questions, or budget exhaustion.

## Context and memory

Context is the binding resource. A research run reads far more text than any window holds, so every system needs a policy:

- **Keep the plan.** Anthropic saves the plan to memory because context is truncated past 200k tokens and the plan must survive.
- **Compress per subagent.** A subagent's context is a filter: it reads a lot and returns a little. This is "search as compression".
- **Persist notes outside the context.** Files, scratchpads or artifact stores; re-read on demand.
- **Summarize completed phases.** Replace a long trajectory with its conclusions before starting a new phase.
- **Spawn fresh contexts.** Hand off with a clean brief and the relevant notes instead of dragging the whole history.

The empirical justification for all this is the BrowseComp variance result: more tokens helped, but only when they were spent on parallel exploration rather than one context growing without bound.

## Synthesis and citation

Writing the report is a second research problem. The agent must group evidence by sub-question, detect conflicts, decide which source wins, and mark what is uncertain. Two practices show up in production systems:

- **Passage-level attribution.** OpenAI's deep research cites specific sentences or passages from its sources, not just a URL at the end of a paragraph.
- **A separate citation pass.** Anthropic's CitationAgent reads the finished report and the source documents and identifies specific locations for citations, so that every claim is attributed after the writing, not only during it.

Citation quality is now measured directly. DeepResearch Bench evaluates reports with a reference-based rubric (RACE) and separately measures effective citation count and citation accuracy (arXiv 2506.11763: https://arxiv.org/abs/2506.11763). A citation that does not support its claim is worse than no citation: it looks like evidence.

OpenAI lists the remaining weaknesses plainly: the model can hallucinate facts or make incorrect inferences, may struggle to tell authoritative information from rumors, and is poorly calibrated about uncertainty (OpenAI: https://openai.com/index/introducing-deep-research/).

## Training research agents

Three families of method, often combined:

**Supervised traces.** Train on human or synthetic research trajectories: query, tool call, observation, next query. This teaches format and tool use but imitates the teacher's search strategy, including its mistakes.

**End-to-end reinforcement learning.** Put the search tool in the loop and reward the final answer. OpenAI trained deep research with "end-to-end reinforcement learning on hard browsing and reasoning tasks across a range of domains"; the model learned to plan and execute a multi-step trajectory, backtracking and reacting to what it found (OpenAI: https://openai.com/index/introducing-deep-research/).

Open-source work made this recipe reproducible:

- **Search-R1** learns to generate multiple search queries during step-by-step reasoning with a simple outcome reward, masks retrieved tokens so they do not contribute to the policy loss, and improves over RAG baselines by **41%** (Qwen2.5-7B) and **20%** (Qwen2.5-3B) across seven QA datasets (arXiv 2503.09516: https://arxiv.org/abs/2503.09516).
- **DeepResearcher** trains in a real web environment rather than a fixed corpus, with browsing, reading and cross-checking, and reports **+28.9** points over prompt-engineering baselines and **+7.2** over RAG-based RL agents (arXiv 2504.03160: https://arxiv.org/abs/2504.03160).
- **WebThinker** couples web search, page navigation and report writing, and uses iterative online direct preference optimization to improve the research trajectory (arXiv 2504.21776: https://arxiv.org/abs/2504.21776).
- **R1-Searcher** uses a two-stage outcome-supervised RL scheme with a retrieval reward, so the model learns when to call the retriever as well as what to ask (arXiv 2503.05592: https://arxiv.org/abs/2503.05592).

**Preference and process signals.** Outcome rewards are sparse and credit assignment across dozens of searches is hard. Dense or process rewards (format, citation support, source quality, tool efficiency) shape behavior, but they are easy to game. The environment is the other half: a live web is slow, non-stationary and unreproducible; a fixed corpus is reproducible but easier (this is exactly the motivation for BrowseComp-Plus).

## Evaluation

Short-answer benchmarks are the common currency because they are easy to grade.

| Benchmark | What it measures | Headline numbers |
|---|---|---|
| GAIA (arXiv 2311.12983) | real-world assistant tasks across 3 levels; multi-modal, tool use | 466 questions; humans 92%, GPT-4 with plugins 15%; deep research 67.36 pass@1, 72.57 cons@64 |
| BrowseComp (arXiv 2504.12516) | finding hard-to-find, verifiable facts on the live web | 1,266 questions; deep research 51.5%, o1 9.9%, GPT-4o with browsing 1.9%, humans 29.2% |
| Humanity's Last Exam (lastexam.ai) | expert-level knowledge across 100+ subjects | deep research 26.6% with browsing + Python |
| DeepResearch Bench (arXiv 2506.11763) | long research reports | 100 PhD-level tasks, 22 fields; RACE rubric + citation accuracy |
| BrowseComp-Plus (arXiv 2508.06600) | BrowseComp over a fixed, curated corpus | Search-R1+BM25 3.86%, GPT-5 55.9%, GPT-5+Qwen3-Embedding-8B 70.1% |

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Bar chart of BrowseComp accuracy. GPT-4o with browsing 1.9 percent, o1 9.9 percent, humans 29.2 percent, deep research 51.5 percent. Bars are drawn to scale with a maximum of 51.5.">
<text class="h" x="20" y="20">BrowseComp accuracy (%)</text>
<path class="ln" d="M150,40 V220"/>
<path class="ln" d="M150,220 H456"/>
<text class="s m" x="140" y="68" text-anchor="end">GPT-4o + browse</text>
<rect class="bx" x="152" y="52" width="10" height="24"/>
<text class="s mono" x="170" y="69">1.9</text>
<text class="s m" x="140" y="110" text-anchor="end">o1</text>
<rect class="bx" x="152" y="94" width="54" height="24"/>
<text class="s mono" x="214" y="111">9.9</text>
<text class="s m" x="140" y="152" text-anchor="end">humans</text>
<rect class="bx dash" x="152" y="136" width="159" height="24"/>
<text class="s mono" x="319" y="153">29.2</text>
<text class="s m" x="140" y="194" text-anchor="end">deep research</text>
<rect class="bxa" x="152" y="178" width="280" height="24"/>
<text class="s mono ac" x="438" y="195">51.5</text>
<text class="s m" x="152" y="240" text-anchor="middle">0</text>
<text class="s m" x="261" y="240" text-anchor="middle">20</text>
<text class="s m" x="370" y="240" text-anchor="middle">40</text>
<text class="s m" x="20" y="260">Source: OpenAI, 2025</text>
</svg>
<figcaption>On BrowseComp, trained deep research more than doubles the human baseline (51.5 vs 29.2 under a two-hour limit) and beats o1 by about 5×.</figcaption>
</figure>

Evaluation caveats that matter:

- **Contamination.** GAIA answers were widely leaked online; OpenAI blocked several sites to keep its evaluation fair (footnote in the launch post). Any web benchmark leaks over time.
- **Tool budgets differ.** A system with more searches, a better retriever or a bigger model is not comparable unless those are held fixed. BrowseComp-Plus exists to separate retriever quality from agent quality.
- **Pass@1 vs cons@64.** Reporting the best of 64 samples flatters a system; both numbers should be shown.
- **Judge validity.** LLM-as-judge rubrics correlate with humans only if the rubric is good. Anthropic found a single judge prompt scoring 0.0–1.0 plus pass/fail more consistent than multiple specialized judges, and kept humans in the loop for edge cases.
- **Process, not only outcome.** Two agents can reach the same answer with different tool use; tool efficiency and source quality are part of quality.

## Cost, latency and scaling

Deep research is expensive by design. OpenAI called it "very compute intensive" at launch, with Pro users capped at 100 queries per month; a lighter o4-mini-powered version later raised limits (25/month for Plus, 250 for Pro, 5 for Free) (OpenAI: https://openai.com/index/introducing-deep-research/). Anthropic's measurements give the shape of the cost: 4× chat for an agent, 15× for multi-agent, and token usage as the dominant predictor of quality on BrowseComp.

Performance scales with test-time compute, smoothly and predictably: more browsing effort improved BrowseComp accuracy, and aggregating 64 samples by majority vote, confidence-weighted vote or best-of-N added another 15–25% (OpenAI: https://openai.com/index/browsecomp/). This is the economic argument for deep research: spend minutes and many tokens to replace hours of human desk research, on questions where that trade is worth it.

Latency is attacked with parallelism, not fewer tokens: concurrent subagents and concurrent tool calls. Multi-agent systems also have coordination costs; Anthropic's lead agent waits synchronously for each batch of subagents, which is simple but blocks on the slowest one.

## Failure modes

- **Hallucinated facts and citations.** The report looks authoritative; the source does not say what is claimed.
- **Source gullibility.** SEO farms, content mills and stale pages outrank primary documents.
- **Overconfidence and bad calibration.** No uncertainty is conveyed where it is needed.
- **Search loops and drift.** Repeated queries, chasing a dead end, or forgetting the original question.
- **Context loss.** The plan or an early constraint is truncated; the report silently drops a sub-question.
- **Coordination failures.** Duplicated subagent work, gaps between briefs, or 50 agents for a one-fact question.
- **Silent tool errors.** A blocked page or failed fetch treated as "no evidence".
- **Benchmark overfitting.** OpenAI notes that its deep research model was trained on data that specifically teaches it to be good at BrowseComp tasks, so its 51.5% is not a clean generalization estimate.
- **Non-reproducibility.** The same prompt on the same day can take a different path; evaluation has to tolerate that.

## Safety and security

The central risk is **prompt injection**. A research agent reads untrusted web pages and has tools, so a page can contain instructions that override the user's. OpenAI's system card names two harms: inaccurate answers (the agent recommends the attacker's product or states the attacker's fact) and data exfiltration (the agent leaks something from the user's context, such as an API key) (OpenAI deep research system card: https://cdn.openai.com/deep-research-system-card.pdf).

Mitigations described there:

- safety training data to reduce susceptibility;
- system-level limits: the agent cannot navigate to or construct arbitrary URLs, which blocks exfiltration through URL parameters;
- a Python tool with no internet access running in a sandbox;
- monitoring and rapid response.

Measured attack success dropped after mitigation, but not to zero: text attacks went from about 3–4% to 0.00% in four categories and 0.51% in one; multimodal attacks went from 5–19% to 0.00% in four categories and 2.63% in one. OpenAI explicitly expects real-world injections to be stronger than its eval set and keeps residual risk on the table.

Other safety dimensions: disallowed content (deep research can find and synthesize material that a chat model would refuse), high-stakes domains (medical, legal, financial advice), cyber and bio uplift (OpenAI rated the underlying o3 version "Medium" risk under its Preparedness Framework), and privacy (uploaded files, browsing traces, and the fact that every search query leaves the machine).

For anyone building one, the defensive checklist is boring and effective: least privilege, no secrets in the context, allowlisted domains, sandboxed code execution, human confirmation before side effects, full tool-call logging, and treating all page content as data, never as instructions.

## Production notes

Anthropic's engineering write-up is the best public account of the last mile:

- **Agents are stateful; errors compound.** Restarting from scratch is unacceptable, so run durably, checkpoint regularly, and resume from the checkpoint.
- **Tracing is not optional.** Log decision patterns and interaction structure to diagnose why an agent "did not find obvious information".
- **Deploy carefully.** Rainbow deployments keep old and new versions running while traffic shifts, because agents may be mid-run during a release.
- **Synchronous fan-out is a bottleneck.** Asynchronous subagents would parallelize better but complicate state and error propagation.

## Open problems

- **Evaluation that matches real work.** Short-answer benchmarks measure fact-finding, not report quality; rubric judges are expensive and debatable.
- **Claim-level verification.** Citations exist; checking that each one supports its claim is still mostly manual.
- **Long-horizon reliability.** Error compounding over hundreds of steps.
- **Cost.** Multi-agent research is 15× chat; cheaper models and better routing change the trade-off but do not remove it.
- **Training environments.** Live web vs fixed corpus vs simulated web; each trades realism for reproducibility.
- **Prompt injection.** An unsolved security problem for any agent that reads the web.
- **Human steering.** Plan approval, interruption, and follow-ups are product features that change the research itself.
- **What "deep" should mean.** More searches is not the same as better reasoning about evidence; the field is still separating the two.

## Sources

- OpenAI, "Introducing deep research" (Feb 2 2025): https://openai.com/index/introducing-deep-research/
- OpenAI, "BrowseComp: a benchmark for browsing agents" (Apr 10 2025): https://openai.com/index/browsecomp/
- OpenAI deep research system card: https://cdn.openai.com/deep-research-system-card.pdf
- Google, "Try Deep Research and our new experimental model in Gemini" (Dec 11 2024): https://blog.google/products/gemini/google-gemini-deep-research/
- Anthropic, "How we built our multi-agent research system" (Jun 13 2025): https://www.anthropic.com/engineering/multi-agent-research-system
- Anthropic, "Building effective agents" (Dec 19 2024): https://www.anthropic.com/engineering/building-effective-agents
- OpenAI BrowseComp paper (arXiv 2504.12516): https://arxiv.org/abs/2504.12516
- GAIA (arXiv 2311.12983): https://arxiv.org/abs/2311.12983
- DeepResearch Bench (arXiv 2506.11763): https://arxiv.org/abs/2506.11763
- BrowseComp-Plus (arXiv 2508.06600): https://arxiv.org/abs/2508.06600
- Search-R1 (arXiv 2503.09516): https://arxiv.org/abs/2503.09516
- DeepResearcher (arXiv 2504.03160): https://arxiv.org/abs/2504.03160
- WebThinker (arXiv 2504.21776): https://arxiv.org/abs/2504.21776
- R1-Searcher (arXiv 2503.05592): https://arxiv.org/abs/2503.05592
- STORM (arXiv 2402.14207): https://arxiv.org/abs/2402.14207
- ReAct (arXiv 2210.03629): https://arxiv.org/abs/2210.03629
- Deep Research Agents roadmap (arXiv 2506.18096): https://arxiv.org/abs/2506.18096
- Deep Research survey (arXiv 2508.12752): https://arxiv.org/abs/2508.12752
