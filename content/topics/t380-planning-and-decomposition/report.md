# 380 — Planning and Decomposition

**Part:** 10 Agents > Planning & Decomposition
**Status:** done
**Method:** Search → deep-read sources → source notes → report

## Two words, two different splits

**Planning** is choosing a sequence of actions that should reach a goal, before or while acting. An agent plans because one model call cannot reliably decide *and* do a long job at once. A plan answers: what next, in what order, and why.

**Decomposition** is splitting a goal into parts that are easier to solve or execute. It is what makes planning tractable: instead of searching one huge action space, solve a small subproblem, then the next.

The two are a loop, not a one-time step: decompose → plan → execute → observe → re-decompose.

There are two splits that people often blur:

- **Problem decomposition** splits the *problem*: what must be true, and which sub-answers combine into the answer. Its structure is logical: **AND** (all parts needed), **OR** (one alternative is enough). A goal tree or proof tree.
- **Task decomposition** splits the *work*: which actions or subtasks to run, in what order, by which tool or agent, with which inputs and outputs. Its structure is operational: a task network or dependency graph.

Take "prepare the Q3 board deck". As a problem, the deck needs numbers, narrative and design; the numbers could come from finance **or** be recomputed. As a set of tasks, fetching data comes before computing metrics, and making charts can run **in parallel** with writing text once the metrics are fixed. Same goal, two different trees.

## The classical lineage

The ideas are older than LLMs.

- **Means–ends analysis** (Newell and Simon, General Problem Solver, 1957–61): compare the current state with the goal, find the difference, choose an operator that reduces it. If the operator does not apply, make its *preconditions* subgoals and recurse (https://en.wikipedia.org/wiki/Means%E2%80%93ends_analysis). That is task decomposition driven by the goal.
- **STRIPS** (Fikes and Nilsson, 1971): actions described by preconditions, an add list and a delete list (https://en.wikipedia.org/wiki/Stanford_Research_Institute_Problem_Solver). This gave planners a clean state-transition model.
- **HTN planning** (hierarchical task networks): compound tasks are decomposed through *methods* into a task network, i.e. subtasks plus ordering constraints, until only primitive tasks remain (https://en.wikipedia.org/wiki/Hierarchical_task_network). HTN planning is strictly more expressive than STRIPS and undecidable in the general case; decidable restrictions range from NP-complete to 2-EXPSPACE-complete.
- **PDDL + a classical planner**: describe the domain once, the problem per instance, and let a search-based planner find a plan. **LLM+P** (Liu et al. 2023, https://arxiv.org/abs/2304.11477) puts the LLM back in as the translator: natural language → PDDL problem → Fast Downward → plan in natural language.

The lesson from this lineage: decomposition is a *structure*, not just a prompt. Whether it is an AND/OR goal tree, an HTN method, or a PDDL operator, the parts and their ordering constraints have to be represented explicitly if something is going to reason over them.

## Why decomposition helps

1. **Search shrinks.** A branching factor of `b` over depth `d` is `b^d`; splitting the same job into independent chunks turns a product into a sum.
2. **Capability fits.** Each piece can fit in one context window and be handled by one model or tool.
3. **Verification localizes.** A small piece has a check; an error is caught near its source instead of at the end.
4. **Parallelism appears.** Independent branches can run at once.
5. **Reuse compounds.** Solved subtasks can be cached, delegated, or stored as skills (Voyager's skill library, Wang et al. 2023, https://arxiv.org/abs/2305.16291).
6. **Cost is routed.** Only the hard pieces need the big model.

It has costs too: more calls, more interfaces, more places for information to be lost, and error propagation from one part into the rest. Granularity is the central design decision, and the next sections show what the evidence says about it.

## Decomposition-first versus interleaved

The survey *Understanding the planning of LLM agents* (Zhang et al. 2024, https://arxiv.org/abs/2402.02716) splits LLM planning into five families: task decomposition, multi-plan selection, external module-aided planning, reflection and refinement, and memory-augmented planning. Within task decomposition it distinguishes:

- **Decomposition-first:** make the whole plan, then execute the parts (HuggingGPT, Plan-and-Solve, ProgPrompt). Strong global coherence, but one failed step can sink the plan.
- **Interleaved:** decompose only the next step while acting (chain-of-thought, ReAct, PAL, program-of-thought). Adapts to feedback, but long trajectories drift and hallucinate.

Modern agents usually mix the two: a coarse plan up front, an executor per step, and a replanner when a check fails (Plan-and-Act, ADaPT).

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A compound task Ship feature decomposes into Design, Implement and Test, with ordering arrows Design to Implement to Test. Implement decomposes again into Write code and Review. Primitive tasks can be executed directly; compound tasks need another method.">
<defs><marker id="r380a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">HTN: compound task → task network → primitives</text>
<rect class="bxw" x="165" y="40" width="150" height="34" rx="6"/>
<text x="240" y="62" text-anchor="middle">Ship feature</text>
<text class="s wa" x="325" y="61">compound</text>
<path class="ln" d="M200,74 V92 H80 V110" marker-end="url(#r380a)"/>
<path class="ln" d="M240,74 V110" marker-end="url(#r380a)"/>
<path class="ln" d="M280,74 V92 H400 V110" marker-end="url(#r380a)"/>
<rect class="bxa" x="25" y="110" width="110" height="34" rx="6"/>
<text x="80" y="132" text-anchor="middle">Design</text>
<rect class="bxa" x="180" y="110" width="120" height="34" rx="6"/>
<text x="240" y="132" text-anchor="middle">Implement</text>
<rect class="bxa" x="345" y="110" width="110" height="34" rx="6"/>
<text x="400" y="132" text-anchor="middle">Test</text>
<path class="la" d="M135,127 H180" marker-end="url(#r380a)"/>
<path class="la" d="M300,127 H345" marker-end="url(#r380a)"/>
<text class="s ac" x="157" y="104" text-anchor="middle">before</text>
<text class="s ac" x="322" y="104" text-anchor="middle">before</text>
<path class="ln" d="M220,144 V172 H170 V190" marker-end="url(#r380a)"/>
<path class="ln" d="M260,144 V172 H310 V190" marker-end="url(#r380a)"/>
<rect class="bxo" x="120" y="190" width="100" height="34" rx="6"/>
<text x="170" y="212" text-anchor="middle">Write code</text>
<rect class="bxo" x="260" y="190" width="100" height="34" rx="6"/>
<text x="310" y="212" text-anchor="middle">Review</text>
<path class="la" d="M220,207 H260" marker-end="url(#r380a)"/>
<text class="s m" x="20" y="260">compound: needs a method to break it down</text>
<text class="s m" x="20" y="282">primitive: executable directly, given its preconditions</text>
<text class="s m" x="20" y="304">a method is an AND/OR choice: all subtasks, or one alternative</text>
</svg>
<figcaption>The same goal is refined level by level until every leaf is a primitive action, while ordering constraints say what must happen before what.</figcaption>
</figure>

## The LLM-era patterns, with numbers

### 1. Chain-of-thought: implicit decomposition

Wei et al. 2022 (https://arxiv.org/abs/2201.11903) show that asking for intermediate reasoning steps improves multi-step accuracy. Each step is a decomposition of the reasoning, but not an executable plan: nothing tracks state or checks a step.

### 2. ReAct: interleaved thought and action

Yao et al. 2022 (https://arxiv.org/abs/2210.03629) interleave *thoughts* with actions and observations. Thoughts explicitly "decompose task goals and create action plans", track progress and handle exceptions. Results: on ALFWorld the best ReAct trial averages 71% success versus 45% for Act; on WebShop it beats the best prior method by 10 points absolute; on FEVER it scores 60.9 accuracy versus 56.3 for chain-of-thought. But on HotpotQA it scores 27.4 EM versus 29.4 for CoT, and its biggest failure category is *reasoning error* (47% of failures versus 16% for CoT), with non-informative search at 23%. Lesson: interleaving grounds reasoning, but an implicit plan can still lose the thread.

### 3. Least-to-most: decompose easy-to-hard

Zhou et al. 2022 (https://arxiv.org/abs/2205.10625): stage 1 decomposes the problem into simpler subproblems, stage 2 solves them in order, feeding each answer into the next prompt. On SCAN's length split, 99.7% with code-davinci-002 versus 16.2% for chain-of-thought. On GSM8K it is 62.39% versus 60.87% overall, but 45.23% versus 39.07% on problems needing five or more steps. Lesson: decomposition pays most exactly where the problem is longer than the examples.

### 4. Plan-and-Solve: say the plan before solving

Wang et al. 2023 (https://arxiv.org/abs/2305.04091) replace "let's think step by step" with "devise a plan, then carry it out"; PS+ adds instructions to extract variables, watch calculations and compute intermediate results. Average over six math sets: 76.7% for PS+ versus 70.4% for zero-shot CoT, close to few-shot manual CoT at 77.6%. Lesson: even a one-line plan request helps; the plan is still unchecked.

### 5. Tree of Thoughts: search over decompositions

Yao et al. 2023 (https://arxiv.org/abs/2305.10601) treat each intermediate thought as a node, generate candidates, evaluate states, and search with BFS or DFS, backtracking when a branch looks bad. On Game of 24 with GPT-4: chain-of-thought 4%, ToT with breadth 1 45%, breadth 5 74%. Lesson: when the decomposition has real alternatives, search beats one greedy chain. The price is many model calls.

### 6. Reflexion and LATS: revise the plan

Reflexion (Shinn et al. 2023, https://arxiv.org/abs/2303.11366) stores verbal self-reflections in episodic memory and retries: 91% pass@1 on HumanEval versus 80% for GPT-4. LATS (Zhou et al. 2023, https://arxiv.org/abs/2310.04406) combines Monte Carlo tree search with LM value estimates and reflections: 92.7% pass@1 on HumanEval with GPT-4. Lesson: decomposition without feedback plateaus; reflection is how the next plan differs from the last.

### 7. LLM+P: hand the search to a planner

Liu et al. 2023 (https://arxiv.org/abs/2304.11477): the LLM writes the PDDL problem file, Fast Downward plans, the LLM translates back. Blocksworld: 90% optimal with LLM+P versus 15% (30% feasible) for plain LLM planning; Grippers: 95% (100%) versus 35% (50%). The plain LLM's plans mostly fail because it does not reason about preconditions; it loses track of `on` and `clear` in Blocksworld. Lesson: classical search beats an LLM at long-horizon feasibility, but only if the formalization is right. Most LLM+P failures came from mis-specified problem files.

### 8. HuggingGPT: the plan is a routing graph

Shen et al. 2023 (https://arxiv.org/abs/2303.17580): ChatGPT plans the task, selects Hugging Face models from their descriptions, executes subtasks respecting their dependencies, and summarizes. Lesson: decomposition is also *assignment*; the plan is a graph of subtasks with dependencies, not a flat list.

### 9. ReWOO: plan once, observe later

Xu et al. 2023 (https://arxiv.org/abs/2305.18323) decouple reasoning from observations. The planner writes a chain of tool calls with symbolic placeholders, workers fill them in, and a solver combines the results. On HotpotQA: 5x token efficiency and 4% accuracy improvement, and it degrades gracefully when a tool fails. Lesson: a full plan up front avoids re-sending the whole history at every step.

### 10. LLMCompiler: a DAG for parallelism

Kim et al. 2023 (https://arxiv.org/abs/2312.04511): a planner emits function calls with dependencies, a task fetching unit dispatches them, and an executor runs independent calls in parallel. Up to 3.7x lower latency, 6.7x cost savings and about 9% higher accuracy than ReAct. Lesson: explicit dependencies turn a list into a schedule.

### 11. ADaPT: decompose only as needed

Prasad et al. 2023 (https://arxiv.org/abs/2311.05772): try to execute the task; only if the executor says it failed, decompose into AND/OR subtasks and recurse, bounded by a depth limit. It beats strong baselines by up to 28.3% on ALFWorld, 27% on WebShop and 33% on TextCraft. Its planner deliberately writes short 3–5 step plans because a blind 10-step plan in an unknown environment invites cascading errors. Lesson: the right granularity depends on the executor's ability, so let the executor's failure decide when to split.

### 12. Plan-and-Act: separate the two levels

Erdogan et al. 2025 (https://arxiv.org/abs/2503.09572) train a Planner that emits structured high-level steps and an Executor that grounds them, with dynamic replanning after each executed step. Results: 57.58% on WebArena-Lite and 81.36% on WebVoyager. Lesson: high-level planning and low-level grounding need different contexts; one model doing both is overloaded.

### 13. Multi-agent decomposition

MetaGPT (Hong et al. 2023, https://arxiv.org/abs/2308.00352) encodes standard operating procedures as role-specific prompts on an assembly line; AutoGen (Wu et al. 2023, https://arxiv.org/abs/2308.08155) makes agents conversable and lets a developer program their interaction. The failure study *Why Do Multi-Agent LLM Systems Fail?* (Cemri et al. 2025, https://arxiv.org/abs/2503.13657) annotates 1600+ traces across seven frameworks and derives MAST, a taxonomy of 14 failure modes in three groups: system design issues, inter-agent misalignment, and task verification. Lesson: every handoff between agents is an interface, and interfaces lose information.

## The craft: how to decompose well

A **leaf test** is the practical core. A task is a leaf when:

- one worker can do it in one focused pass (one tool call, one file, one search, one subagent),
- its inputs are already available,
- it has a check that returns true or false without asking the same model that did the work.

From that follow a handful of rules:

1. **Decompose until the leaf test passes**, not until the tree looks elegant.
2. **Plan coarse first, refine as needed.** A 3–5 step plan is enough to start; split a step only when the executor fails (ADaPT).
3. **Make dependencies explicit.** `depends_on`, not list order. This is what lets you parallelize and what lets you resume.
4. **Preserve interfaces.** Each subtask declares inputs and outputs; the parent checks that a child's output fits what the next child needs.
5. **Restate global constraints at every node.** Goal, style, budget, forbidden actions. Long trajectories forget.
6. **Bound depth and fan-out.** Each level costs tokens and latency; a max depth turns an infinite refinement into a reportable failure.
7. **Verify at every level.** Recomposition is a step that can fail on its own.
8. **Replan on evidence**, keeping the old plan so you can tell whether the new one is better.
9. **Parallelize only independent branches**, and never two tasks that write the same state.
10. **Cache and reuse solved subtasks** as skills or templates.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The agent loop: Observe, Plan, Act, Verify. Verify on failure goes to Replan, which returns to Plan. Verify on success goes to Done. A dashed feedback path carries new observations from Act back to Observe.">
<defs><marker id="r380b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The planning loop is a cycle, not a pipeline</text>
<rect class="bx" x="20" y="52" width="100" height="34" rx="6"/>
<text x="70" y="74" text-anchor="middle">Observe</text>
<rect class="bxa" x="150" y="52" width="90" height="34" rx="6"/>
<text x="195" y="74" text-anchor="middle">Plan</text>
<rect class="bx" x="270" y="52" width="80" height="34" rx="6"/>
<text x="310" y="74" text-anchor="middle">Act</text>
<rect class="bxw" x="270" y="146" width="90" height="34" rx="6"/>
<text x="315" y="168" text-anchor="middle">Verify</text>
<rect class="bxa" x="135" y="146" width="100" height="34" rx="6"/>
<text x="185" y="168" text-anchor="middle">Replan</text>
<rect class="bxo" x="390" y="146" width="75" height="34" rx="6"/>
<text x="427" y="168" text-anchor="middle">Done</text>
<path class="ln" d="M120,69 H150" marker-end="url(#r380b)"/>
<path class="ln" d="M240,69 H270" marker-end="url(#r380b)"/>
<path class="ln" d="M310,86 V146" marker-end="url(#r380b)"/>
<path class="lw" d="M270,163 H235" marker-end="url(#r380b)"/>
<text class="s wa" x="252" y="190" text-anchor="middle">fail</text>
<path class="lo" d="M360,163 H390" marker-end="url(#r380b)"/>
<text class="s ok" x="375" y="190" text-anchor="middle">ok</text>
<path class="la" d="M135,163 H100 V69 H150" marker-end="url(#r380b)"/>
<path class="ln dash" d="M310,52 V30 H70 V52" marker-end="url(#r380b)"/>
<text class="s m" x="20" y="232">A plan is a hypothesis. Every act returns evidence.</text>
<text class="s m" x="20" y="256">Replan when a check fails, not when the model feels stuck.</text>
<text class="s m" x="20" y="280">Cheap checks belong inside the loop; expensive ones at the end.</text>
</svg>
<figcaption>Planning is only one box in the loop: the observation from acting is what decides whether the current decomposition survives.</figcaption>
</figure>

## Where it breaks

- **Under-decomposition.** The leaf is too big; the executor thrashes, runs out of context, or silently stops halfway.
- **Over-decomposition.** Many tiny calls, each with its own context, cost and chance of an interface mistake. The whole can be worse than the sum.
- **Error propagation.** An early wrong subtask becomes an assumption for every later one. Without per-edge checks, the final failure is far from the cause.
- **Infeasible plans.** The model ignores preconditions, as LLM+P found in Blocksworld and Barman.
- **Hallucinated subtasks or tools.** Plausible names that do not exist; MAST counts this under inter-agent misalignment and system design.
- **Plan drift.** Over a long trajectory the agent forgets the original goal or a global constraint. The LLM planning survey notes that long trajectories can exceed the context and lose the planning history.
- **Recomposition errors.** Every part says "done", but the combination is wrong: mismatched interfaces, duplicated work, missing glue.
- **The verification gap.** The agent's own "done" is not evidence. MAST's third category is exactly task verification.
- **Parallel hazards.** Two branches that look independent both write the same file or state.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three granularity levels. Too coarse: one huge task, the executor fails. Just right: one checkable unit, done and verified. Too fine: many tiny tasks, works but costs calls and interfaces. A bottom axis shows the right leaf size moves with executor strength.">
<defs><marker id="r380c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Granularity is the knob that matters</text>
<text class="s m" x="20" y="66">too coarse</text>
<rect class="bxw" x="120" y="46" width="160" height="34" rx="6"/>
<text x="200" y="68" text-anchor="middle">one huge task</text>
<path class="lw" d="M280,63 H305" marker-end="url(#r380c)"/>
<text class="s wa" x="315" y="68">executor fails</text>
<text class="s m" x="120" y="98">no check, context overflows</text>
<text class="s m" x="20" y="146">just right</text>
<rect class="bxo" x="120" y="126" width="160" height="34" rx="6"/>
<text x="200" y="148" text-anchor="middle">one checkable unit</text>
<path class="lo" d="M280,143 H305" marker-end="url(#r380c)"/>
<text class="s ok" x="315" y="148">done + verified</text>
<text class="s m" x="120" y="178">one tool call, one file, one test</text>
<text class="s m" x="20" y="226">too fine</text>
<rect class="bx" x="120" y="206" width="160" height="34" rx="6"/>
<text x="200" y="228" text-anchor="middle">many tiny tasks</text>
<path class="ln" d="M280,223 H305" marker-end="url(#r380c)"/>
<text class="s m" x="315" y="228">works, but costly</text>
<text class="s m" x="120" y="258">more calls, more interfaces</text>
<text class="s m" x="275" y="284" text-anchor="middle">the right leaf size moves with the executor</text>
<path class="ln" d="M120,300 H430" marker-end="url(#r380c)"/>
<text class="s m" x="120" y="322">weaker executor</text>
<text class="s m" x="430" y="322" text-anchor="end">stronger executor</text>
</svg>
<figcaption>The same task can be too big or too small depending on who executes it: ADaPT splits only after the executor fails, which is this picture in motion.</figcaption>
</figure>

## How long can a decomposition get?

Subgoal decomposition quality falls with horizon length. LLM-BabyBench (2025, https://arxiv.org/abs/2505.12135) isolates planning from perception by testing subgoal generation in a textual gridworld. Comprehension stays high (76–89% pass@1), but *precision* — the decomposition executed exactly as written, with no help from an oracle solver — drops sharply as the number of required subgoals grows. For example, claude-sonnet-4-6 goes from 92.1% at 1–2 subgoals to 57.8% at 3–4, 21.1% at 5–6, 5.4% at 7–9, and 0% at 10+ (pass@1). The models understand the mission; they omit the execution machinery (open this door, clear that path) once the chain gets long.

That is the empirical case for short plan steps and recursive refinement: a decomposition should keep each node's horizon inside the region where the executor is still precise, then recurse.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two chains of four subtasks. Top: S1 is wrong, and S2, S3, S4 are dashed because they inherit the bad assumption; the failure surfaces only at the end. Bottom: a verify gate after S1 catches the error and sends it to repair before S2 runs.">
<defs><marker id="r380d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One bad subtask poisons the rest</text>
<text class="s m" x="20" y="44">no per-step checks</text>
<rect class="bxw" x="20" y="54" width="90" height="34" rx="6"/>
<text x="65" y="76" text-anchor="middle">S1: wrong</text>
<rect class="bxw dash" x="140" y="54" width="90" height="34" rx="6"/>
<text x="185" y="76" text-anchor="middle">S2</text>
<rect class="bxw dash" x="260" y="54" width="90" height="34" rx="6"/>
<text x="305" y="76" text-anchor="middle">S3</text>
<rect class="bxw dash" x="380" y="54" width="80" height="34" rx="6"/>
<text x="420" y="76" text-anchor="middle">S4</text>
<path class="lw" d="M110,71 H140" marker-end="url(#r380d)"/>
<path class="lw" d="M230,71 H260" marker-end="url(#r380d)"/>
<path class="lw" d="M350,71 H380" marker-end="url(#r380d)"/>
<text class="s wa" x="125" y="104" text-anchor="middle">assumes</text>
<text class="s wa" x="245" y="104" text-anchor="middle">assumes</text>
<text class="s wa" x="365" y="104" text-anchor="middle">assumes</text>
<text class="s m" x="20" y="132">the failure shows up at the end, far from the cause</text>
<text class="s m" x="20" y="160">with a check at each edge</text>
<rect class="bxw" x="20" y="172" width="90" height="34" rx="6"/>
<text x="65" y="194" text-anchor="middle">S1: wrong</text>
<rect class="bxa" x="140" y="172" width="80" height="34" rx="6"/>
<text x="180" y="194" text-anchor="middle">verify</text>
<rect class="bxo" x="260" y="172" width="90" height="34" rx="6"/>
<text x="305" y="194" text-anchor="middle">S2</text>
<rect class="bxo" x="380" y="172" width="80" height="34" rx="6"/>
<text x="420" y="194" text-anchor="middle">S3</text>
<path class="lw" d="M110,189 H140" marker-end="url(#r380d)"/>
<path class="la" d="M220,189 H260" marker-end="url(#r380d)"/>
<path class="lo" d="M350,189 H380" marker-end="url(#r380d)"/>
<path class="lw" d="M180,206 V226" marker-end="url(#r380d)"/>
<text class="s wa" x="180" y="244" text-anchor="middle">repair S1, then continue</text>
</svg>
<figcaption>A check at the end tests the whole; a check at each edge localizes the fault to the subtask that produced it.</figcaption>
</figure>

## A loop you can implement

```python
def run(goal, state, depth=0):
    if depth >= MAX_DEPTH or leaf(goal, state):
        result = execute(goal, state)            # one tool call or one worker
        return result, verify(goal, result)      # never trust "done"
    plan = decompose(goal, state)                # AND/OR subtasks + deps
    results = {}
    for task in topo(plan):                      # only ready tasks
        results[task.id] = run(task, state)
        if not results[task.id].ok:
            plan = replan(goal, plan, results, state)
    return combine(goal, results), check_all(goal, results)
```

Three details make it work in practice: `leaf()` is the leaf test above, `MAX_DEPTH` forces a reportable failure instead of infinite refinement, and `replan()` keeps the old plan so the next attempt can be compared with it.

## The short version

- Planning is *what to do next*; decomposition is *how to make it small enough to do*.
- Problem decomposition is logical (AND/OR); task decomposition is operational (order, dependencies, owners).
- Classical planning already formalized both: means–ends analysis, STRIPS, HTN.
- LLMs add flexibility, not reliability: decomposition-first is coherent but brittle, interleaved is adaptive but drifts.
- Granularity should adapt to the executor (ADaPT), and plans should be revised on evidence (Reflexion, LATS, Plan-and-Act).
- Explicit dependencies buy parallelism (LLMCompiler) and explicit plans buy token efficiency (ReWOO).
- Verify every leaf, every edge, and the recomposition.

## Sources

- Zhang et al., *Understanding the planning of LLM agents: A survey*, 2024: https://arxiv.org/abs/2402.02716
- Valmeekam et al., *PlanBench*, 2022/2023: https://arxiv.org/abs/2206.10498
- Yao et al., *ReAct*, 2022: https://arxiv.org/abs/2210.03629
- Zhou et al., *Least-to-Most Prompting*, 2022: https://arxiv.org/abs/2205.10625
- Wang et al., *Plan-and-Solve Prompting*, 2023: https://arxiv.org/abs/2305.04091
- Yao et al., *Tree of Thoughts*, 2023: https://arxiv.org/abs/2305.10601
- Shinn et al., *Reflexion*, 2023: https://arxiv.org/abs/2303.11366
- Zhou et al., *Language Agent Tree Search*, 2023: https://arxiv.org/abs/2310.04406
- Liu et al., *LLM+P*, 2023: https://arxiv.org/abs/2304.11477
- Shen et al., *HuggingGPT*, 2023: https://arxiv.org/abs/2303.17580
- Xu et al., *ReWOO*, 2023: https://arxiv.org/abs/2305.18323
- Kim et al., *An LLM Compiler for Parallel Function Calling*, 2023: https://arxiv.org/abs/2312.04511
- Prasad et al., *ADaPT*, 2023: https://arxiv.org/abs/2311.05772
- Erdogan et al., *Plan-and-Act*, 2025: https://arxiv.org/abs/2503.09572
- Hong et al., *MetaGPT*, 2023: https://arxiv.org/abs/2308.00352
- Wu et al., *AutoGen*, 2023: https://arxiv.org/abs/2308.08155
- Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*, 2025: https://arxiv.org/abs/2503.13657
- Wang et al., *Voyager*, 2023: https://arxiv.org/abs/2305.16291
- *LLM-BabyBench*, 2025: https://arxiv.org/abs/2505.12135
- Wei et al., *Chain-of-Thought Prompting*, 2022: https://arxiv.org/abs/2201.11903
- HTN background: https://en.wikipedia.org/wiki/Hierarchical_task_network
- Means–ends analysis background: https://en.wikipedia.org/wiki/Means%E2%80%93ends_analysis
- STRIPS background: https://en.wikipedia.org/wiki/Stanford_Research_Institute_Problem_Solver
