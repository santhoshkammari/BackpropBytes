# 386 — Role-based crews

**Part:** 10 Agents → Agent Frameworks
**Status:** done
**Started:** 2026-12-20
**Method:** Primary docs and source repo first, then independent evaluations and applied papers; every load-bearing fact cross-checked in 2+ sources.

## What we are looking at

CrewAI is a Python framework for multi-agent systems. Its central metaphor is a team: an **Agent** is a team member with a role, a goal and a backstory; a **Task** is a piece of work with an expected output; a **Crew** is the team plus its tasks plus a **Process** that decides how the work is coordinated. Later versions added **Flows**, an event-driven layer for when autonomy is too loose.

The interesting question is not "what is the API". It is: what does the role metaphor actually buy you, and where does it leak? A role is just text in a prompt. That is the whole trick, and it is also the main limitation.

## Deep reads

### Source 1: CrewAI docs — Agents
**URL:** https://docs.crewai.com/en/concepts/agents
- An `Agent` is an autonomous unit that performs tasks, makes decisions from its role and goal, uses tools, collaborates with other agents and keeps memory. (checked)
- `role`, `goal` and `backstory` are the required fields and shape the agent's behavior. `role` defines function and expertise, `goal` is the objective, `backstory` adds context and personality. (checked)
- Optional controls include `llm`, `tools`, `max_iter` (default 20), `max_rpm`, `max_execution_time`, `allow_delegation` (default False), `cache` (default True), `max_retry_limit` (default 2), `respect_context_window` (default True) and `memory`. (checked)
- When the conversation exceeds the model context window, `respect_context_window=True` makes CrewAI summarize older history; `False` stops the run instead. (checked)
- Custom `system_template`, `prompt_template` and `response_template` can use `{role}`, `{goal}` and `{backstory}` placeholders. That shows the role fields are prompt variables, not a separate model of the agent. (checked)
- An agent can be used without a crew through `kickoff()`; it runs on the same `AgentExecutor` as agents inside a crew. (checked)

### Source 2: CrewAI docs — Tasks and Processes
**URLs:** https://docs.crewai.com/en/concepts/tasks · https://docs.crewai.com/en/concepts/processes
- A `Task` needs `description` and `expected_output`; optional fields include `agent`, `tools`, `context` (earlier tasks whose output is injected), `async_execution`, `human_input`, `output_file`, `output_json`, `output_pydantic`, `guardrail`/`guardrails` and `guardrail_max_retries` (default 3). (checked)
- `context=[research_task]` makes a task wait for, and read, an earlier task's output. (checked)
- Guardrails validate or transform an output before the next task sees it. Function guardrails are deterministic Python; LLM guardrails are natural-language criteria checked by the agent's model. (checked)
- Process is the coordination policy. **Sequential** runs tasks in list order, each task seeing the prior output. **Hierarchical** adds a manager that plans, delegates and validates; it needs `manager_llm` or `manager_agent`. (checked)
- The `process` attribute defaults to sequential. (checked)

### Source 3: CrewAI docs — Crews and Collaboration
**URLs:** https://docs.crewai.com/en/concepts/crews · https://docs.crewai.com/en/concepts/collaboration
- `Crew(agents, tasks, process)` also takes `memory`, `cache`, `embedder`, `manager_llm`, `manager_agent`, `planning`, `knowledge_sources`, callbacks, checkpointing and tracing. (checked)
- Output is a `CrewOutput` with `raw`, `pydantic`, `json_dict`, `tasks_output` and `token_usage`. (checked)
- `allow_delegation=True` gives an agent two built-in tools: **Delegate work to coworker** and **Ask question to coworker**. (checked)
- Delegation is not free autonomy: the docs warn about excessive back-and-forth and infinite delegation loops. Their fix is a clear hierarchy: a manager may delegate, specialists should not re-delegate. (checked)
- Crews can be declared in JSONC project files, in the classic YAML + Python decorator style, or directly in Python. (checked)

### Source 4: CrewAI docs — Flows, Memory and Planning
**URLs:** https://docs.crewai.com/en/concepts/flows · https://docs.crewai.com/en/concepts/memory · https://docs.crewai.com/en/concepts/planning
- A Flow is an event-driven workflow built from `@start`, `@listen` and `@router` methods, with structured (Pydantic) or unstructured state, `or_`/`and_` conditions, persistence, and human-feedback hooks. (checked)
- Flows and Crews are complementary: the Flow owns state and order; a Crew is a step that does a complex piece of work. The introduction explicitly recommends starting production applications with a Flow. (checked)
- `planning=True` on a Crew sends the crew's information to a `CrewPlanner` before tasks run and appends each task's plan to its description. Agents can also plan their own work with `PlanningConfig`. (checked)
- Memory is now one `Memory` class with hierarchical scopes such as `/project/alpha` or `/agent/researcher`, LLM-inferred scope and importance on save, and recall ranked by a composite of semantic similarity, recency and importance. Defaults are 0.5 semantic, 0.3 recency, 0.2 importance, with a 30-day recency half-life. (checked)
- Default memory storage is LanceDB; default embedding is OpenAI `text-embedding-3-large` unless configured otherwise. (checked)
- Earlier docs and papers describe four separate memory kinds: short-term, long-term, entity and contextual. The current docs describe the unified class as their replacement. Both are true at different versions; the concept (persist facts across tasks, retrieve by similarity) is stable. (checked)

### Source 5: CrewAI GitHub README
**URL:** https://github.com/crewAIInc/crewAI
- CrewAI is an open-source Python framework with high-level abstractions and low-level APIs for multi-agent workflows: **Crews** for autonomous, role-based collaboration and **Flows** for event-driven control. (checked)
- It is released under the **MIT license**. (checked)
- Current docs require Python >=3.10 and <3.14 and use `uv` for installation. The repo had about 62k stars and 9.6k forks when read; treat those as a snapshot, not a fact about the design. (checked)
- The project is a standalone framework with its own primitives. The FAQ answers "Is CrewAI a standalone framework?" with yes. Some secondary sources still call it "built on LangChain"; that description does not match the current primary docs and should not be repeated as current architecture. (checked)
- Native SDK integrations exist for OpenAI, Anthropic, Google, Azure, Bedrock and Snowflake Cortex; other providers go through LiteLLM. (checked)

### Source 6: History and company
**URLs:** https://www.insightpartners.com/ideas/crewai-scaleup-ai-story/ · https://www.insightpartners.com/ideas/behind-the-investment-crewai/ · https://techcrunch.com/2024/10/22/crewai-uses-third-party-models-to-automate-business-tasks/ · https://www.linkedin.com/posts/joaomdmoura_fully-autonomous-departments-backed-by-ai-activity-7130285095780777985--4DP
- João Moura built CrewAI in October 2023 and released it open source in November 2023; the launch post is dated 14 November 2023. (checked in Insight and the launch post)
- The company launched in January 2024. Moura is CEO; Rob Bailey is COO. It raised $18M by October 2024, including a Series A led by Insight Partners. (checked in Insight and TechCrunch)
- The origin was practical: Moura was building agents at Clearbit and wanted to stop re-writing the same orchestration code. He has described CrewAI as "convention over configuration" in the spirit of Rails. (checked in the Opaque podcast transcript and Insight)

### Source 7: Independent evaluations
**URLs:** https://arxiv.org/abs/2602.21806 · https://arxiv.org/abs/2602.03128 · https://doi.org/10.1109/access.2026.3683900 · https://jatir.org/article.php?paperid=140332
- A cross-framework study ran the same Agent Spec designs on LangGraph, CrewAI, AutoGen and WayFlow across SimpleQA Verified, τ²-Bench and BIRD-SQL. On SimpleQA, CrewAI had the highest F1 (81.1 with GPT-4.1 mini; 82.3 with Llama 3.3 70B) but was 55% to 140% slower than competitors. On BIRD-SQL it was also slower. On τ²-Bench it had the lowest Pass^1 (62.5 with GPT-4.1; 51.5 with GPT-4.1 mini). (checked in one paper; treat the exact numbers as benchmark-specific)
- An architectural study measured a trivial query at p50 741 ms on CrewAI versus 495 ms for a direct LLM call and 548 ms for LangGraph (AutoGen 964 ms). It concludes that role-based orchestration adds a thin but measurable layer; the paper's broader finding is that architecture, not only the model, governs multi-agent performance. (checked)
- An IEEE Access evaluation on a wildfire-response benchmark reports CrewAI achieving 34% higher task designation scores through hierarchical coordination but lacking adaptability; a hybrid LangGraph-CrewAI design did better on success rate and token cost. (checked)
- A separate 80-task benchmark across LangGraph, CrewAI and AutoGen reports CrewAI as strongest on developer ergonomics and role-based collaboration, with LangGraph stronger on stateful control and fault resilience. (checked)
- Common thread across the evaluations: roles help decomposition and readability; the cost is extra LLM calls and latency; deterministic control belongs elsewhere. (synthesis)

### Source 8: Applied crew designs
**URLs:** https://arxiv.org/abs/2502.05439 · https://arxiv.org/abs/2411.18241 · https://arxiv.org/pdf/2408.07720v1.pdf
- A financial-services paper builds modeling and model-risk-management crews: specialized agents for EDA, feature engineering, model selection, tuning, training, evaluation and documentation, coordinated by a judge/manager agent. This is the role-based crew pattern used for real work, not a toy. (checked)
- A LangGraph + CrewAI paper describes CrewAI's blocks as Agent, Task, Tool and Crew, with role-customized agents and automatic task delegation. (checked)
- A process-mining paper describes a CrewAI agent as an LLM plus a system prompt tailored to a role, a task as a textual instruction tied to an agent, and tools as Python units selected from their docstrings. (checked)

### Source 9: Internal long read
**URL:** `content/book/ch12/09-agentic-ai.md`
- The same team metaphor shows up in three multi-agent shapes: **supervisor** (one boss delegates), **debate** (agents argue, a judge decides), and **assembly line** (sequential handoff).
- The kitchen brigade analogy: an executive chef coordinates specialists (saucier, pâtissier); a crew does the same with LLM agents.
- The practical warning in that chapter: assembly lines lose information at each handoff, so pass the original request along, not just the last agent's output.

## The mental model

### 1. A role is a prompt, not a module

`role`, `goal` and `backstory` do not create a new model or a new tool. They are strings interpolated into a prompt. The effect is real because LLMs condition strongly on persona and audience, but it is a soft constraint. Two agents with the same tools and overlapping roles will behave similarly, and a vague role ("General Assistant") adds nothing.

What makes a role useful is **narrowing**: a specific job, a specific output, a specific tool set, and a specific standard of evidence. The docs' own best-practice advice is complementary, specific roles rather than vague ones.

### 2. A task is a contract

`description` says what to do; `expected_output` says what "done" looks like. `context` wires in earlier outputs. `guardrail` checks the result before it moves on. Structured output (`output_pydantic`, `output_json`) turns the contract into a schema.

This is where reliability actually lives. A role is a suggestion; a task contract is enforceable. If you only write one carefully, write the task.

### 3. A process is the coordination policy

- **Sequential** is a pipeline. Cheap, predictable, easy to debug. Each task sees the previous output, and information can be lost at each hop.
- **Hierarchical** is a manager loop. The manager plans, assigns and reviews. More adaptive, more LLM calls, and more places to loop. It requires `manager_llm` or `manager_agent`.
- **Delegation** is peer-to-peer. Only available when `allow_delegation=True`, and the docs explicitly warn about loops.

### 4. Crews vs Flows

| | Crew | Flow |
|---|---|---|
| Unit | team of agents | event-driven workflow |
| Control | autonomous collaboration | explicit `start`/`listen`/`router` |
| State | task context and memory | typed state, persisted |
| Best for | open-ended research, drafting, analysis | order, branching, retries, approvals |
| Risk | wandering, cost, loops | rigidity, more code |

The mature pattern is not "crew or flow". It is a Flow for the skeleton and Crews for the steps that need judgment.

### 5. Memory

Memory is the difference between a crew that improves across tasks and one that re-discovers the same facts every time. Current CrewAI memory is scoped like a filesystem and ranked by a composite score:

`score = 0.5 * similarity + 0.3 * recency + 0.2 * importance`

with recency decaying as `0.5^(age_days / 30)`. The exact weights are defaults, not laws; the design idea is that pure vector similarity is a poor ranking function for long-lived agents.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="One memory store with a scope tree on the left and a composite ranking formula on the right. Records live under project and agent scopes; recall ranks them by semantic similarity, recency and importance.">
<text class="h" x="20" y="22">One memory, many scopes</text>
<rect class="bxa" x="20" y="40" width="190" height="150" rx="6"/>
<text class="mono" x="36" y="64">/</text>
<text class="mono" x="52" y="90">/project</text>
<text class="mono" x="68" y="114">/project/alpha</text>
<text class="mono" x="52" y="140">/agent</text>
<text class="mono" x="68" y="164">/agent/researcher</text>
<text class="s m" x="36" y="184">remember() lets the LLM place it</text>
<rect class="bx" x="250" y="40" width="210" height="150" rx="6"/>
<text class="h" x="355" y="64" text-anchor="middle">recall() ranks</text>
<text class="s mono" x="355" y="90" text-anchor="middle">0.5 * similarity</text>
<text class="s mono" x="355" y="110" text-anchor="middle">+ 0.3 * recency</text>
<text class="s mono" x="355" y="130" text-anchor="middle">+ 0.2 * importance</text>
<text class="s m" x="355" y="156" text-anchor="middle">recency = 0.5^(age / 30d)</text>
<text class="s m" x="355" y="176" text-anchor="middle">weights are defaults, not laws</text>
<path class="la" d="M212,115 H248" marker-end="url(#p386r1)"/>
<defs><marker id="p386r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="20" y="216" width="440" height="48" rx="6"/>
<text class="s" x="240" y="236" text-anchor="middle">save: the LLM infers scope, categories and importance</text>
<text class="s" x="240" y="254" text-anchor="middle">load: vector search, then re-rank before the task prompt</text>
</svg>
<figcaption>Memory is a scoped store plus a ranking function, not a chat transcript.</figcaption>
</figure>

### 6. Where the metaphor leaks

- **Roles do not create expertise.** They create a prompt. A "Senior Data Scientist" agent with no data tools is a persona, not a capability.
- **Agents do not really talk unless delegation is on.** In a sequential crew they mostly read each other's outputs through `context`; that is a pipeline, not a conversation.
- **The manager is another LLM.** Hierarchical coordination adds a model call that can be wrong, and its mistakes are harder to see than a task's output.
- **Cost scales with the number of agents and turns.** Independent benchmarks measure the latency penalty; the token bill is visible in `CrewOutput.token_usage`.
- **Autonomy is a dial, not a binary.** `allow_delegation`, `max_iter`, guardrails, `max_retry_limit`, human input and the process type are all brakes.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Delegation in CrewAI. A manager with allow_delegation on gets two tools, delegate work and ask question, which call specialists with allow_delegation off. Specialists report results back and the manager validates them. If everyone can re-delegate, the loop never ends.">
<text class="h" x="20" y="22">Delegation is a bounded loop</text>
<rect class="bxa" x="150" y="40" width="180" height="40" rx="6"/>
<text x="240" y="65" text-anchor="middle">Manager</text>
<text class="s m" x="240" y="80" text-anchor="middle" dy="0">allow_delegation = True</text>
<rect class="bx" x="20" y="120" width="130" height="44" rx="6"/>
<text class="s" x="85" y="139" text-anchor="middle">Delegate work</text>
<text class="s m" x="85" y="155" text-anchor="middle">tool</text>
<rect class="bx" x="175" y="120" width="130" height="44" rx="6"/>
<text class="s" x="240" y="139" text-anchor="middle">Ask question</text>
<text class="s m" x="240" y="155" text-anchor="middle">tool</text>
<rect class="bx" x="330" y="120" width="130" height="44" rx="6"/>
<text class="s" x="395" y="139" text-anchor="middle">Crew memory</text>
<text class="s m" x="395" y="155" text-anchor="middle">shared context</text>
<path class="ln" d="M210,82 L95,118" marker-end="url(#p386d1)" marker-start="url(#p386d1)"/>
<path class="ln" d="M240,82 V118" marker-end="url(#p386d1)" marker-start="url(#p386d1)"/>
<path class="ln" d="M270,82 L385,118" marker-end="url(#p386d1)" marker-start="url(#p386d1)"/>
<defs><marker id="p386d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="196" width="440" height="46" rx="6"/>
<text class="s wa" x="240" y="215" text-anchor="middle">Warning from the docs: delegation loops</text>
<text class="s" x="240" y="232" text-anchor="middle">manager delegates, specialists do not re-delegate</text>
</svg>
<figcaption>Delegation gives agents two extra tools. Without a clear hierarchy the tools call each other forever.</figcaption>
</figure>

## Numbers that matter

| Fact | Value | Source |
|---|---|---|
| Released open source | November 2023 | Insight, launch post |
| Company founded | January 2024 | Insight, TechCrunch |
| License | MIT | GitHub |
| Language | Python (3.10+ in current docs) | GitHub |
| Processes | sequential (default), hierarchical | docs |
| `max_iter` default | 20 | docs |
| `allow_delegation` default | False | docs |
| `max_retry_limit` default | 2 | docs |
| Guardrail retries default | 3 | docs |
| Older memory types | short-term, long-term, entity, contextual | older docs and papers |
| Current memory | unified, scoped, composite-ranked | current docs |

## What we checked and what we could not

- Checked in two places: release date, MIT license, role/goal/backstory fields, task fields, process types, delegation tools and defaults, Flow decorators, unified memory design.
- Version-dependent and therefore stated with a version caveat: exact defaults, Python cap, memory backend, model names. These change between releases.
- Not independently verified: marketing claims about enterprise adoption ("1.4B automations", "100,000 certified developers"). They come from CrewAI or its investors and should be read as claims, not measurements.
- Conflicting secondary description: "built on LangChain". The current primary docs say standalone. Recorded as a discrepancy rather than a fact.

## Sources

Primary:
- CrewAI docs: https://docs.crewai.com/en/concepts/agents, /tasks, /crews, /processes, /collaboration, /flows, /memory, /planning, /llms, /introduction
- CrewAI repo: https://github.com/crewAIInc/crewAI
- Launch post: https://www.linkedin.com/posts/joaomdmoura_fully-autonomous-departments-backed-by-ai-activity-7130285095780777985--4DP

Secondary:
- Insight Partners: https://www.insightpartners.com/ideas/crewai-scaleup-ai-story/ and https://www.insightpartners.com/ideas/behind-the-investment-crewai/
- TechCrunch: https://techcrunch.com/2024/10/22/crewai-uses-third-party-models-to-automate-business-tasks/
- Cross-framework evaluation: https://arxiv.org/abs/2602.21806
- Architecture study: https://arxiv.org/abs/2602.03128
- IEEE Access wildfire benchmark: https://doi.org/10.1109/access.2026.3683900
- JATIR benchmark: https://jatir.org/article.php?paperid=140332
- Financial-services crews: https://arxiv.org/abs/2502.05439
- LangGraph + CrewAI: https://arxiv.org/abs/2411.18241
- Process mining with CrewAI: https://arxiv.org/pdf/2408.07720v1.pdf
- Agentic AI framework review: https://arxiv.org/abs/2508.10146

Internal:
- `content/book/ch12/09-agentic-ai.md`
