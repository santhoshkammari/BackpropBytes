# 367 — LLMs as the reasoning core

**Part:** 10 Agents
**Section:** What an Agent Is — the LLM Core
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An LLM agent is not a new kind of model. It is a program that uses a language model as its decision-making core: the model reads a goal plus the record of what has happened so far, and chooses the next step — call a tool, say something, or stop. The surrounding code executes that step, appends the result, and calls the model again. The model is the reasoning; the program is the body.

The two big surveys say the same thing in different words. Xi et al. (2023) describe LLM-based agents with three parts: **brain, perception, action**. Wang et al. (2023) use **profile, memory, planning, action**. Both put the model at the centre and treat tools, memory and planning as modules around it. That is the useful mental model for this topic: the LLM is not the agent, it is the agent's reasoning core.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The LLM core in the middle. On the left, context inputs: goal, observations, memory and tool schemas. On the right, model outputs: a thought, a tool call in JSON, or a final answer. A harness band at the bottom runs tools, stores results and enforces budgets and permissions.">
<text class="h" x="20" y="22">Anatomy of an LLM agent</text>
<text class="s m" x="15" y="52" text-anchor="start">context in</text>
<rect class="bx" x="15" y="40" width="125" height="34" rx="6"/>
<text class="s" x="77.5" y="61.2" text-anchor="middle">goal</text>
<rect class="bx" x="15" y="100" width="125" height="34" rx="6"/>
<text class="s" x="77.5" y="121.2" text-anchor="middle">observations</text>
<rect class="bx" x="15" y="160" width="125" height="34" rx="6"/>
<text class="s" x="77.5" y="181.2" text-anchor="middle">memory</text>
<rect class="bx" x="15" y="220" width="125" height="34" rx="6"/>
<text class="s" x="77.5" y="241.2" text-anchor="middle">tool schemas</text>
<path class="ln" d="M140,57 L168,120" marker-end="url(#r367a)"/>
<path class="ln" d="M140,117 H168" marker-end="url(#r367a)"/>
<path class="ln" d="M140,177 H168" marker-end="url(#r367a)"/>
<path class="ln" d="M140,237 L168,175" marker-end="url(#r367a)"/>
<rect class="bxa" x="170" y="105" width="140" height="80" rx="6"/>
<text class="h" x="240" y="136" text-anchor="middle">LLM core</text>
<text class="s" x="240" y="156" text-anchor="middle">reads context,</text>
<text class="s" x="240" y="172" text-anchor="middle">writes next step</text>
<path class="ln" d="M310,128 L343,105" marker-end="url(#r367a)"/>
<path class="ln" d="M310,145 H343" marker-end="url(#r367a)"/>
<path class="ln" d="M310,162 L343,205" marker-end="url(#r367a)"/>
<rect class="bx" x="345" y="88" width="120" height="34" rx="6"/>
<text class="s" x="405" y="109.2" text-anchor="middle">thought</text>
<rect class="bx" x="345" y="140" width="120" height="34" rx="6"/>
<text class="s mono" x="405" y="161.2" text-anchor="middle">tool call JSON</text>
<rect class="bxo" x="345" y="192" width="120" height="34" rx="6"/>
<text class="s" x="405" y="213.2" text-anchor="middle">final answer</text>
<rect class="bx" x="15" y="280" width="450" height="36" rx="6"/>
<text class="s" x="240" y="302.2" text-anchor="middle">harness: runs tools, stores results, enforces step budget and permissions</text>
<defs><marker id="r367a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The model only writes tokens. The harness turns a tool call into a real action and the result into the next observation.</figcaption>
</figure>

The split of duties is the whole design:

- **Model:** read the goal, interpret messy observations, decide the next step, write tool arguments, judge when the evidence is enough, explain the answer.
- **Harness:** hold the tools, execute them, keep the transcript, manage memory, cap the loop, enforce permissions, validate outputs, show a human what happened.

This is why "reasoning core" is a better name than "the agent". The core is powerful but stateless between calls: it has no memory of the last turn except what the harness pastes back into the context. Context is the state.

## Where the reasoning core came from

The core is a plain next-token predictor, and its agentic abilities are mostly *uses* of that predictor:

- **Chain-of-thought (Wei et al., 2022).** Writing intermediate steps as tokens improves arithmetic, commonsense and symbolic reasoning in large models. The model reasons better when it reasons out loud.
- **ReAct (Yao et al., 2022).** Interleave reasoning traces with actions and observations. Thoughts help the model track a plan; actions bring back real information. The paper's own summary is "reason to act" and "act to reason".
- **Toolformer (Schick et al., 2023).** A model can learn, self-supervised, *when* to call an API, *which* one, with *what* arguments, and how to use the result.
- **SayCan (Ahn et al., 2022).** A language model proposes useful skills, but a value function grounds them in what the robot can actually do. Proposal without affordance is just a wish.
- **Reflexion (Shinn et al., 2023) and Self-Refine (Madaan et al., 2023).** The model critiques its own output in words and tries again. Reflexion stores the lesson in episodic memory; Self-Refine keeps the feedback in the working context.
- **Tree of Thoughts (Yao et al., 2023).** Treat a thought as a search node: propose, evaluate, look ahead, backtrack. On Game of 24, GPT-4 with chain-of-thought solved 4% of tasks; ToT solved 74%.
- **Generative Agents (Park et al., 2023).** A memory stream of observations, reflections and plans, retrieved by relevance, makes a small model behave coherently over days.

Later **reasoning models** push the same idea into training: DeepSeek-R1 (2025) shows that reinforcement learning on verifiable tasks can produce long chains of thought with self-verification and strategy changes, with no human-written reasoning traces.

## LLM-Based Agents

### The loop

The minimal agent is a loop:

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The agent loop. A goal goes to the LLM, which writes a tool call. The harness runs the tool and appends the observation to the context, which goes back to the LLM. If the LLM writes no tool call, it exits with a final answer. The loop is capped by a step budget.">
<text class="h" x="20" y="20">One step of the agent loop</text>
<rect class="bxa" x="20" y="32" width="440" height="34" rx="6"/>
<text class="s" x="240" y="53.2" text-anchor="middle">goal + tool schemas + memory + every observation so far</text>
<path class="ln" d="M240,66 V78" marker-end="url(#r367b)"/>
<rect class="bx" x="140" y="80" width="200" height="44" rx="6"/>
<text class="s" x="240" y="98.8" text-anchor="middle">LLM reasons over the context</text>
<text class="s m" x="240" y="114.3" text-anchor="middle">writes a thought and a tool call</text>
<path class="ln" d="M240,124 V148" marker-end="url(#r367b)"/>
<rect class="bx" x="140" y="150" width="200" height="34" rx="6"/>
<text class="s mono" x="240" y="171.2" text-anchor="middle">tool(name, args)</text>
<path class="ln" d="M240,184 V208" marker-end="url(#r367b)"/>
<rect class="bxo" x="140" y="210" width="200" height="34" rx="6"/>
<text class="s" x="240" y="231.2" text-anchor="middle">harness runs the tool</text>
<path class="ln" d="M240,244 V268" marker-end="url(#r367b)"/>
<rect class="bx" x="140" y="270" width="200" height="34" rx="6"/>
<text class="s" x="240" y="291.2" text-anchor="middle">observation appended to context</text>
<path class="ln dash" d="M140,287 H40 V102 H138" marker-end="url(#r367b)"/>
<text class="s m" x="46" y="196">repeat</text>
<text class="s m" x="46" y="212">step 2..N</text>
<rect class="bxo" x="360" y="80" width="100" height="44" rx="6"/>
<text class="s" x="410" y="98.8" text-anchor="middle">final answer</text>
<text class="s m" x="410" y="114.3" text-anchor="middle">no tool call</text>
<path class="ln" d="M340,102 H358" marker-end="url(#r367b)"/>
<text class="s m" x="20" y="330">max_steps caps the loop; every turn re-sends the whole context.</text>
<defs><marker id="r367b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The model proposes, the harness executes, the observation returns. No tool call means the model is done.</figcaption>
</figure>

A concrete ReAct-style trace:

```text
Thought: I need the flight price before I can budget the hotel.
Action: search_flights(origin="NYC", destination="Lisbon", date="2025-06-15")
Observation: cheapest round trip is $487.
Thought: $487 leaves $1,513 for hotel, food and activities. Check weather next.
Action: get_weather(city="Lisbon", start="2025-06-15", end="2025-06-22")
Observation: sunny, highs 27-30 C, 5% rain.
Thought: good beach weather and the budget still works. I can answer now.
Final answer: ...
```

The loop is also the failure surface. Without `max_steps`, a confused agent can search forever. Every iteration re-sends the system prompt, tool schemas and the growing transcript, so cost grows faster than the number of steps.

### Tools are the interface to the world

A model does not run code. It emits structured text that says which function to call and with what arguments; the harness parses it, checks it, runs the real function and returns the result as an observation. Function calling is therefore a *contract* between model and program, not a new kind of reasoning.

Two details matter in practice:

- **Schemas are prompts.** Tool names, descriptions, parameter types and examples are part of the model's context, and they are often more important than the system prompt. Anthropic reports spending more time optimizing tools than the overall prompt for its SWE-bench agent; requiring absolute file paths removed a whole class of errors.
- **Errors are observations.** A failed call should return a useful error message to the model, not crash the loop. The agent can only correct what it can see.

### Memory is context management

The core has no memory between calls. Everything it "remembers" is text in the context window. Agent memory is therefore a set of policies for what to put there:

- **Working memory:** the current transcript, recent tool results, the scratchpad.
- **Episodic memory:** lessons from past attempts, as in Reflexion.
- **Long-term memory:** an external store (often a vector database) that is searched and the top matches injected.
- **Forgetting:** summarize or drop stale tool output so the important facts survive.

Generative Agents is the clean demonstration: a stream of observations, periodic reflections that summarize them, and retrieval by recency, importance and relevance. The model did not get a bigger brain; it got a better filing system.

### Planning and reflection

ReAct is myopic: it chooses one step at a time with no global plan. Three common upgrades:

1. **Plan-and-execute:** write the whole plan first, then execute step by step, re-planning when reality disagrees.
2. **Reflection:** after an attempt, evaluate it and write down what went wrong before retrying (Reflexion) or refine in place (Self-Refine).
3. **Search:** expand several candidate thoughts, score them, backtrack (Tree of Thoughts, LATS).

All three trade tokens for better decisions. Reflection is cheap and often helps; search is expensive and only pays when the task has a clear score.

### Multi-agent is composition, not a bigger brain

Three shapes dominate: **supervisor** (one manager delegates to specialists), **debate** (agents argue, a judge decides) and **assembly line** (each agent's output is the next one's input). They map onto real team structures, but they also multiply calls and handoffs.

The MAST study (Cemri et al., 2025) annotated 1,600+ traces across 7 frameworks and found 14 failure modes in 3 categories: system design, inter-agent misalignment and task verification. The practical lesson from Cognition's "Don't Build Multi-Agents" is similar: subagents that do not share the full context make conflicting implicit decisions, and the final agent inherits the mess. Share complete traces, or keep one thread.

### What the evidence says

Benchmarks agree on the shape of the result: agents work on short, well-scoped tasks and fall apart as the horizon grows.

- **AgentBench** (8 environments): top commercial models are clearly stronger than open models up to 70B; the main failure causes are weak long-term reasoning, decision-making and instruction following.
- **WebArena:** the best GPT-4 agent finished 14.41% of tasks; humans finished 78.24%.
- **GAIA:** GPT-4 with plugins answered 15% of questions; human respondents, 92%.
- **OSWorld** (real computer tasks): best model 12.24%, humans 72.36%.
- **τ-bench** (tool-agent-user, with policy rules): GPT-4o function calling succeeded on under 50% of tasks, and `pass^8` in retail was under 25%. A single run flatters the agent; repeated runs expose inconsistency.
- **SWE-bench:** 2,294 real GitHub issues from 12 Python repos; the best model at release (Claude 2) solved 1.96%. Coding is the best agent domain because tests give ground truth.
- **METR:** the 50%-success time horizon of frontier models was about 50 minutes for Claude 3.7 Sonnet, doubling roughly every seven months since 2019.

## When Not to Use Agents

The default should be the least autonomy that solves the problem. Anthropic's guidance is blunt: find the simplest solution, which "might mean not building agentic systems at all"; for many applications, a single optimized LLM call with retrieval and examples is enough. Agents trade latency and cost for performance, and that trade is only worth it when the task needs it.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A three-rung ladder: single LLM call, then workflow where code owns the steps, then agent where the model owns the steps. A checklist on the right asks whether value justifies cost, the outcome is verifiable, there is a sandbox with permissions, there is no private data plus untrusted content plus egress, failures are recoverable, and the system can be evaluated.">
<text class="h" x="20" y="22">Climb only as far as the task needs</text>
<rect class="bxa" x="20" y="100" width="200" height="44" rx="6"/>
<text class="s" x="120" y="118.8" text-anchor="middle">3. agent</text>
<text class="s m" x="120" y="134.3" text-anchor="middle">model owns the steps</text>
<rect class="bx" x="20" y="165" width="200" height="44" rx="6"/>
<text class="s" x="120" y="183.8" text-anchor="middle">2. workflow</text>
<text class="s m" x="120" y="199.3" text-anchor="middle">code owns the steps</text>
<rect class="bx" x="20" y="230" width="200" height="44" rx="6"/>
<text class="s" x="120" y="248.8" text-anchor="middle">1. single LLM call</text>
<text class="s m" x="120" y="264.3" text-anchor="middle">one prompt, one output</text>
<path class="ln" d="M120,230 V211" marker-end="url(#r367c)"/>
<path class="ln" d="M120,165 V146" marker-end="url(#r367c)"/>
<text class="s m" x="20" y="298">start at the bottom; climb when it measurably fails</text>
<text class="h" x="255" y="60">Before you climb</text>
<text class="s" x="255" y="88">• value justifies the token cost</text>
<text class="s" x="255" y="118">• the outcome can be verified</text>
<text class="s" x="255" y="148">• sandbox, least privilege, approval</text>
<text class="s" x="255" y="178">• no private data + untrusted</text>
<text class="s m" x="255" y="194">   content + external egress together</text>
<text class="s" x="255" y="224">• a wrong step is recoverable</text>
<text class="s" x="255" y="254">• you can evaluate it offline</text>
<text class="s" x="255" y="284">• a human can take over</text>
<defs><marker id="r367c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Three rungs, one rule: use the lowest rung that works. The checklist on the right is what must hold before the top rung is safe.</figcaption>
</figure>

Concretely, do not reach for an agent when:

1. **One call is enough.** Classification, extraction, summarization, translation, rewriting, a bounded question over supplied context. If the full input fits and the output shape is known, autonomy adds nothing.
2. **You can write the steps down.** If the process is a flowchart, encode the flowchart. A workflow is cheaper, faster, testable step by step and easier to audit. Agent frameworks often re-discover a path you already knew.
3. **The step count is predictable.** "Open-ended" is the actual entry condition for an agent: the number and order of steps cannot be known until runtime.
4. **Latency and cost are tight.** Every step is another full model call with the whole context. Anthropic's Barry Zhang gives a customer-support example: a $0.10-per-task budget buys roughly 30,000-50,000 tokens, which favors a workflow covering the common cases.
5. **The action is high-stakes and irreversible.** Payments, deletes, sends, production changes. OWASP's "Excessive Agency" names the three causes: excessive functionality, excessive permissions, excessive autonomy. High-impact actions need human approval and authorization in the downstream system, not in the model's judgment.
6. **The agent would hold the lethal trifecta.** Simon Willison's framing: access to private data + exposure to untrusted content + the ability to communicate externally. Any one or two are normal; all three let an attacker who can write text the agent reads exfiltrate the private data. Guardrails reduce probability; removing a leg removes the path. Prompt injection is OWASP LLM01, and current models cannot reliably tell operator instructions from content.
7. **You cannot tell success from failure.** If there is no test, no checker, no human review and no clean rollback, you cannot evaluate the agent or know when it is done. Coding agents work partly because the test suite is a judge.
8. **The task is longer than the model's reliable horizon.** METR's time-horizon curve and the pass^k decay are the same warning from different angles: a task at the edge of the horizon succeeds sometimes, and in production "sometimes" is not enough.
9. **You need the same answer twice.** Audit, compliance, reproducibility, regulated decisions. Sampling, conversation path and tool results all vary; a deterministic pipeline around a bounded model call is easier to defend.
10. **The coordination is the hard part.** Multi-agent adds handoffs and misalignment failures on top of the model's own errors. If one agent with good tools and memory can do it, that is usually the better system.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Illustration of compounding errors. With 95 percent accuracy per step, success after 10 steps is about 60 percent and after 20 steps about 36 percent. With 99 percent per step, 20 steps still reaches about 82 percent.">
<text class="h" x="20" y="22">Illustration: errors compound</text>
<path class="ln" d="M60,200 H440"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="438" y="218" text-anchor="end">steps</text>
<text class="s m" x="52" y="46" text-anchor="end">100%</text>
<text class="s m" x="52" y="122" text-anchor="end">50%</text>
<text class="s m" x="52" y="202" text-anchor="end">0%</text>
<path class="ln" d="M60,200 L60,40 L440,40 L440,200" fill="none"/>
<text class="s m" x="60" y="218" text-anchor="middle">0</text>
<text class="s m" x="155" y="218" text-anchor="middle">5</text>
<text class="s m" x="250" y="218" text-anchor="middle">10</text>
<text class="s m" x="345" y="218" text-anchor="middle">15</text>
<text class="s m" x="440" y="218" text-anchor="middle">20</text>
<path class="la" d="M60,40 L155,76.2 L250,104.2 L345,125.9 L440,142.6"/>
<text class="s ac" x="300" y="140">95% per step</text>
<path class="ln dash" d="M60,40 L155,47.8 L250,55.4 L345,62.4 L440,69.1"/>
<text class="s" x="300" y="66">99% per step</text>
<text class="s m" x="20" y="238">p^k if each step is independent: 0.95^10 = 0.60, 0.95^20 = 0.36</text>
</svg>
<figcaption>An illustration, not a benchmark: if each step is right with probability p and errors never self-correct, success decays as p^k.</figcaption>
</figure>

The flip side: agents *are* the right tool when the path is genuinely unknown, the next step depends on what the last one returned, the result is worth paying for, and the outcome is verifiable or the environment is sandboxed. Coding, debugging, research over many sources, triage of open-ended support tickets and computer-use tasks are the canonical fits. Anthropic's two production examples are exactly these: customer support and coding.

## A short decision procedure

1. Write the success check first: a test, a schema, a rule, a rubric or a human reviewer.
2. Try one optimized LLM call with retrieval and examples.
3. If it fails, try a fixed workflow (chain, route, parallelize, evaluator-optimizer).
4. Only if the path truly cannot be written down, try a bounded agent loop.
5. Bound it: max steps, max tokens, a time limit, a done condition.
6. Sandbox it and give least-privilege tools; keep private data, untrusted content and egress from meeting in one session.
7. Log every step and require approval for irreversible actions.
8. Measure with repeated runs (`pass^k`), not one lucky demo.

## Deep reads

### Source 1: ReAct — Synergizing Reasoning and Acting in Language Models
**URL:** https://arxiv.org/abs/2210.03629 (Yao, Zhao, Yu et al., ICLR 2023)
- The core claim: generate reasoning traces and task-specific actions interleaved, so "reasoning traces help the model induce, track, and update action plans as well as handle exceptions, while actions allow it to interface with external sources".
- On ALFWorld and WebShop, one- or two-shot ReAct beats imitation and RL baselines by 34% and 10% absolute success.
- On HotpotQA and FEVER it beats action-only prompting and is competitive with chain-of-thought; the best setup combines ReAct and CoT.
- ReAct is a prompting pattern, not weight training: the model stays frozen.

### Source 2: Building effective agents
**URL:** https://www.anthropic.com/engineering/building-effective-agents (Schluntz and Zhang, Anthropic, 19 Dec 2024)
- Distinguishes **workflows** ("LLMs and tools orchestrated through predefined code paths") from **agents** ("LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks").
- "Find the simplest solution possible, and only increase complexity when needed. This might mean not building agentic systems at all."
- "For many applications, optimizing single LLM calls with retrieval and in-context examples is usually enough."
- Agents fit "open-ended problems where it's difficult or impossible to predict the required number of steps"; they bring "higher costs, and the potential for compounding errors", so test in sandboxes with guardrails.
- Three principles: simplicity, transparency (show planning steps), and a carefully designed agent-computer interface.

### Source 3: The Rise and Potential of Large Language Model Based Agents
**URL:** https://arxiv.org/abs/2309.07864 (Xi et al., 2023)
- A general framework of **brain, perception, action**; the LLM is the brain.
- Surveys single-agent, multi-agent and human-agent cooperation, plus agent societies.
- Argues LLMs are suitable foundations for general agents because they bring versatile language and reasoning abilities.

### Source 4: A Survey on Large Language Model based Autonomous Agents
**URL:** https://arxiv.org/abs/2308.11432 (Wang et al., 2023)
- A unified framework with **profile, memory, planning, action**.
- Memory is short-term (context) and long-term (external store); planning is task decomposition plus feedback-driven iteration.
- Surveys evaluation strategies and challenges.

### Source 5: Reflexion — Language Agents with Verbal Reinforcement Learning
**URL:** https://arxiv.org/abs/2303.11366 (Shinn et al., 2023)
- Reinforces an agent "not by updating weights, but through linguistic feedback": reflect on the result, store the reflection in episodic memory, act better next trial.
- 91% pass@1 on HumanEval, versus 80% for GPT-4 at the time.
- Accepts scalar or free-form feedback from external or internal sources.

### Source 6: Self-Refine
**URL:** https://arxiv.org/abs/2303.17651 (Madaan et al., 2023)
- One model generates, critiques and refines its own output, with no extra training.
- Across 7 tasks, outputs improved by about 20% absolute on average over one-step generation.
- Shows test-time refinement can help even strong models.

### Source 7: Toolformer
**URL:** https://arxiv.org/abs/2302.04761 (Schick et al., 2023)
- The model learns to decide which API to call, when, with what arguments, and how to use the result.
- Self-supervised: a handful of demonstrations per API.
- Tools included a calculator, a QA system, search engines, a translation system and a calendar.

### Source 8: Do As I Can, Not As I Say (SayCan)
**URL:** https://arxiv.org/abs/2204.01691 (Ahn et al., 2022)
- The LLM supplies high-level semantic knowledge; pretrained skills and their value functions ground it in the robot's actual affordances.
- The robot is the model's "hands and eyes".
- Without grounding, a plausible plan may be impossible for the embodiment.

### Source 9: Chain-of-Thought Prompting
**URL:** https://arxiv.org/abs/2201.11903 (Wei et al., 2022)
- A few exemplars with intermediate reasoning steps substantially improve arithmetic, commonsense and symbolic reasoning.
- The gains emerge with model scale; eight CoT exemplars reached state of the art on GSM8K at the time.
- This is the "think in tokens" trick that every later reasoning pattern builds on.

### Source 10: Tree of Thoughts
**URL:** https://arxiv.org/abs/2305.10601 (Yao et al., 2023)
- Generalizes CoT to a search over coherent "thoughts", with self-evaluation and backtracking.
- Game of 24: GPT-4 with CoT 4%, ToT 74%.
- Deliberate search helps when early decisions matter.

### Source 11: Generative Agents
**URL:** https://arxiv.org/abs/2304.03442 (Park et al., 2023)
- Architecture: a memory stream of experience, reflections synthesized over time, retrieval to plan behavior.
- 25 agents in a sandbox show believable individual and emergent social behavior (a Valentine's party spreads).
- Ablations show observation, planning and reflection each matter.

### Source 12: AgentBench
**URL:** https://arxiv.org/abs/2308.03688 (Liu et al., ICLR 2024)
- 8 distinct interactive environments to evaluate LLMs as agents.
- Large gap between top commercial LLMs and open models no larger than 70B.
- Failure causes: poor long-term reasoning, decision-making and instruction following; code training has mixed effects across tasks.

### Source 13: WebArena
**URL:** https://arxiv.org/abs/2307.13854 (Zhou et al., 2024)
- Realistic, reproducible web environment with four functional self-hosted domains.
- Best GPT-4 agent: 14.41% end-to-end success; humans: 78.24%.
- Tasks are diverse, long-horizon and real.

### Source 14: GAIA
**URL:** https://arxiv.org/abs/2311.12983 (Mialon et al., 2023)
- Real-world questions needing reasoning, multimodality, browsing and tool use.
- 466 questions; humans 92%, GPT-4 with plugins 15%.
- Argues the hard part is robustness on conceptually simple tasks, not professional-skill benchmarks.

### Source 15: OSWorld
**URL:** https://arxiv.org/abs/2404.07972 (Xie et al., 2024)
- Real computer environment across Ubuntu, Windows and macOS; 369 tasks with execution-based checks.
- Best model 12.24%; humans 72.36%.
- Main struggles: GUI grounding and operational knowledge.

### Source 16: τ-bench
**URL:** https://arxiv.org/abs/2406.12045 (Yao et al., 2024)
- Simulated user + agent with domain APIs and policy guidelines; database state compared to annotated goal state.
- Introduces `pass^k`: the chance that all k independent trials succeed.
- GPT-4o function calling: under 50% of tasks; pass^8 under 25% in retail.
- Shows the gap between capability and consistency.

### Source 17: SWE-bench
**URL:** https://arxiv.org/abs/2310.06770 (Jimenez et al., ICLR 2024)
- 2,294 real GitHub issues + PRs from 12 popular Python repositories.
- Requires multi-file edits, long context and environment interaction.
- Best model at release, Claude 2, solved 1.96%.

### Source 18: Measuring AI Ability to Complete Long Software Tasks
**URL:** https://arxiv.org/abs/2503.14499 (Kwa et al., METR, NeurIPS 2025)
- Defines the 50%-task-completion time horizon: how long humans take on tasks the model completes half the time.
- Claude 3.7 Sonnet: about 50 minutes; frontier horizon doubling roughly every seven months since 2019.
- Driven mostly by reliability, error adaptation, logical reasoning and tool use; external validity is a stated limitation.

### Source 19: Why Do Multi-Agent LLM Systems Fail?
**URL:** https://arxiv.org/abs/2503.13657 (Cemri et al., 2025)
- MAST: 1,600+ annotated traces, 7 frameworks, 14 failure modes, 3 categories (system design, inter-agent misalignment, task verification), inter-annotator kappa 0.88.
- Gains of multi-agent systems on popular benchmarks are often minimal.
- Many failures need better design, not a bigger model.

### Source 20: The Illusion of Thinking
**URL:** https://arxiv.org/abs/2506.06941 (Shojaee et al., Apple, 2025)
- Controlled puzzle environments let complexity be varied while the logic stays fixed.
- Large reasoning models show complete accuracy collapse past a complexity point, and reasoning effort rises then falls even with token budget left.
- Three regimes: standard models win on low complexity, reasoning models on medium, both collapse on high.
- A caution against treating "it reasoned longer" as "it can reason about this".

### Source 21: DeepSeek-R1
**URL:** https://arxiv.org/abs/2501.12948 (DeepSeek-AI, 2025)
- Pure RL on verifiable rewards produces emergent long CoT, self-reflection, verification and strategy adaptation, without human-labeled reasoning trajectories.
- Reasoning patterns from a big model can be distilled into smaller ones.
- This is the "reasoning core" getting trained, not just prompted.

### Source 22: The lethal trifecta for AI agents
**URL:** https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/ (Willison, 16 Jun 2025)
- The dangerous combination: private data access + untrusted content + external communication.
- LLMs follow instructions in content and cannot reliably distinguish operator instructions from injected ones.
- Guardrails are probabilistic; removing one leg is the structural fix.
- Real exploits hit production systems (Microsoft 365 Copilot, GitHub MCP, GitLab Duo and others).

### Source 23: OWASP Top 10 for LLM Applications
**URL:** https://genai.owasp.org/llmrisk/llm01-prompt-injection/ and https://genai.owasp.org/llmrisk/llm062025-excessive-agency/
- LLM01 Prompt Injection: direct and indirect injection; no fool-proof prevention is known, so constrain behavior, validate outputs, apply least privilege, segregate untrusted content, require human approval for high-risk actions.
- LLM06 Excessive Agency: root causes are excessive functionality, excessive permissions and excessive autonomy; mitigate by minimizing extensions and permissions, avoiding open-ended tools, executing in the user's context and requiring approval.

### Source 24: Design Patterns for Securing LLM Agents against Prompt Injections
**URL:** https://arxiv.org/abs/2506.08837 (Beurer-Kellner et al., 2025)
- Proposes design patterns with provable resistance to prompt injection, and analyzes their utility/security trade-offs.
- The key idea: once an agent ingests untrusted input, constrain it so that input cannot trigger consequential actions.
- Complements the trifecta: architecture, not prompt wording, is the control.

### Source 25: Don't Build Multi-Agents
**URL:** https://cognition.ai/blog/dont-build-multi-agents (Yan, Cognition, Jun 2025)
- Two principles: share context (full agent traces, not just messages), and remember that actions carry implicit decisions.
- Subagents that cannot see each other's decisions produce inconsistent work; the final agent inherits the conflicts.
- Prefers a single-threaded agent, or a dedicated context-compression model for long tasks.

## Open questions

- How much of "agentic reasoning" is the model and how much is the harness? Better tool interfaces and verification loops move benchmark numbers without changing the model.
- Does the time-horizon trend continue, or does reliability plateau? METR's own caveats and the Illusion of Thinking results point in different directions.
- Can prompt injection be solved at the model level, or is capability restriction the permanent answer? Current evidence favors the latter.
- When does a multi-agent system beat one agent with better memory? MAST suggests not yet, for most production tasks.
