# 373 — The Perceive-Reason-Act Loop

**Part:** 10 Agents
**Section:** The Agent Loop — Reason, Act, Observe
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A model call maps one input to one output. An agent is what you get when that output can change the world and the world can answer back: **perceive** the new input, **reason** about it, **act**, **observe** the result, repeat. The loop is ordinary code wrapped around the model; the model is called once per turn. This report reads the loop from four directions: the ReAct pattern that made reasoning and acting alternate in one trace; the loop as a control structure (state, stop conditions, observation shaping); reflection, the outer loop that turns a failed attempt into a written lesson; and human-in-the-loop, the gate that keeps a person on the irreversible edge.

<figure class="dg">
<svg viewBox="0 0 460 340" role="img" aria-label="The agent loop: perceive, reason, act, observe, then a stop check. If the answer is final or the budget is spent, exit; otherwise loop back to perceive.">
<defs><marker id="d373a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="110" y="20" width="200" height="40" rx="6"/>
<text x="210" y="45" text-anchor="middle">Perceive</text>
<rect class="bx" x="110" y="85" width="200" height="40" rx="6"/>
<text x="210" y="110" text-anchor="middle">Reason (LLM call)</text>
<rect class="bxa" x="110" y="150" width="200" height="40" rx="6"/>
<text x="210" y="175" text-anchor="middle">Act (tool call or answer)</text>
<rect class="bxo" x="110" y="215" width="200" height="40" rx="6"/>
<text x="210" y="240" text-anchor="middle">Observe (tool result)</text>
<path class="ln" d="M210,60 V85" marker-end="url(#d373a1)"/>
<path class="ln" d="M210,125 V150" marker-end="url(#d373a1)"/>
<path class="ln" d="M210,190 V215" marker-end="url(#d373a1)"/>
<path class="ln" d="M210,255 V272" marker-end="url(#d373a1)"/>
<path class="bx" d="M210,272 L280,302 L210,332 L140,302 Z"/>
<text x="210" y="307" text-anchor="middle">stop?</text>
<path class="ln" d="M280,302 H305" marker-end="url(#d373a1)"/>
<rect class="bx" x="305" y="280" width="125" height="44" rx="6"/>
<text class="s" x="367" y="297" text-anchor="middle">final answer</text>
<text class="s" x="367" y="313" text-anchor="middle">or budget hit</text>
<text class="s m" x="288" y="296">yes</text>
<path class="ln" d="M140,302 H60 V40 H110" marker-end="url(#d373a1)"/>
<text class="s m" x="70" y="290">no</text>
</svg>
<figcaption>The four beats and the one decision that makes them a loop: after observing, either stop (final answer or budget) or go back around.</figcaption>
</figure>

## Deep reads

### Source 1: ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., 2022)

https://arxiv.org/abs/2210.03629

The idea: a language model can do two things in one output stream, write a thought and take an action, and alternating them beats doing either alone. A ReAct trajectory looks like:

```
Thought: I need to find the birth city of the director of ...
Action: search[director of ...]
Observation: ...
Thought: The search result says ...
Action: lookup[birth place]
Observation: ...
Thought: Now I can answer.
Action: finish[answer]
```

Two design choices matter:

- **The action space.** In knowledge tasks (HotpotQA, FEVER) the actions are a small fixed set: `search[entity]`, `lookup[string]`, `finish[answer]`. In decision tasks (ALFWorld, WebShop) the action is free-form language that the environment parses. The model never runs the action; the harness does, and feeds back the observation.
- **The prompt.** ReAct is few-shot: a handful of full trajectories in the prompt teach the format. Nothing is trained in the paper.

Results on PaLM-540B, from Table 1 of the paper:

| Prompt method | HotpotQA (EM) | FEVER (Acc) |
|---|---|---|
| Standard | 28.7 | 57.1 |
| CoT | 29.4 | 56.3 |
| CoT-SC | 33.4 | 60.4 |
| Act only | 25.7 | 58.9 |
| **ReAct** | **27.4** | **60.9** |
| CoT-SC → ReAct | 34.2 | 64.6 |
| ReAct → CoT-SC | 35.1 | 62.0 |

On ALFWorld ReAct reaches 71% success versus 45% for act-only (best of 6); on WebShop, 40.0 versus 30.1.

Honest reading: on HotpotQA, plain CoT beat ReAct. ReAct wins where the task needs outside information or an environment (FEVER, ALFWorld, WebShop), and it is far more readable: you can see what it searched and what came back. The paper's manual error analysis of 50 ReAct and 50 CoT HotpotQA trajectories splits ReAct failures into reasoning errors 47%, uninformative search 23%, hallucination 0%, label ambiguity 29%; CoT, which never touches the world, hallucinated in 56% of its failures. The lesson is not "ReAct always wins" but "interleaving grounds the reasoning and makes failures visible".

The synergy runs both ways. Thoughts help the model decide what to do next, recover from exceptions and keep a plan; observations correct the thoughts. That is exactly the perceive → reason → act → observe cycle with the thought made explicit.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three lanes over the same task. Chain of thought: thought, thought, thought, answer. Acting only: action, observation, action, observation, action. ReAct alternates thought, action, observation, thought, action, observation, answer.">
<defs><marker id="d373a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="43">CoT</text>
<rect class="bx" x="110" y="24" width="44" height="30" rx="5"/>
<text class="s" x="132" y="43" text-anchor="middle">think</text>
<rect class="bx" x="160" y="24" width="44" height="30" rx="5"/>
<text class="s" x="182" y="43" text-anchor="middle">think</text>
<rect class="bx" x="210" y="24" width="44" height="30" rx="5"/>
<text class="s" x="232" y="43" text-anchor="middle">think</text>
<rect class="bx" x="260" y="24" width="44" height="30" rx="5"/>
<text class="s" x="282" y="43" text-anchor="middle">answer</text>
<text class="h" x="16" y="113">Act only</text>
<rect class="bxa" x="110" y="94" width="44" height="30" rx="5"/>
<text class="s" x="132" y="113" text-anchor="middle">act</text>
<rect class="bxo" x="160" y="94" width="44" height="30" rx="5"/>
<text class="s" x="182" y="113" text-anchor="middle">obs</text>
<rect class="bxa" x="210" y="94" width="44" height="30" rx="5"/>
<text class="s" x="232" y="113" text-anchor="middle">act</text>
<rect class="bxo" x="260" y="94" width="44" height="30" rx="5"/>
<text class="s" x="282" y="113" text-anchor="middle">obs</text>
<rect class="bxa" x="310" y="94" width="44" height="30" rx="5"/>
<text class="s" x="332" y="113" text-anchor="middle">act</text>
<text class="h" x="16" y="183">ReAct</text>
<rect class="bx" x="110" y="164" width="44" height="30" rx="5"/>
<text class="s" x="132" y="183" text-anchor="middle">think</text>
<rect class="bxa" x="160" y="164" width="44" height="30" rx="5"/>
<text class="s" x="182" y="183" text-anchor="middle">act</text>
<rect class="bxo" x="210" y="164" width="44" height="30" rx="5"/>
<text class="s" x="232" y="183" text-anchor="middle">obs</text>
<rect class="bx" x="260" y="164" width="44" height="30" rx="5"/>
<text class="s" x="282" y="183" text-anchor="middle">think</text>
<rect class="bxa" x="310" y="164" width="44" height="30" rx="5"/>
<text class="s" x="332" y="183" text-anchor="middle">act</text>
<rect class="bxo" x="360" y="164" width="44" height="30" rx="5"/>
<text class="s" x="382" y="183" text-anchor="middle">obs</text>
<rect class="bx" x="410" y="164" width="44" height="30" rx="5"/>
<text class="s" x="432" y="183" text-anchor="middle">answer</text>
</svg>
<figcaption>Same task, three shapes: reasoning only, acting only, and ReAct's interleaving (plain = thought, accent = action, green = observation).</figcaption>
</figure>

### Source 2: Reflexion: Language Agents with Verbal Reinforcement Learning (Shinn et al., 2023)

https://arxiv.org/abs/2303.11366

Reflexion wraps the loop in a second loop across attempts:

- **Actor**: the ReAct-style agent that attempts the task.
- **Evaluator**: scores the trajectory (exact match, unit tests, a heuristic).
- **Self-Reflection**: an LLM reads the trajectory and the score and writes a short lesson in words.
- The lesson goes into an episodic memory buffer and is prepended to the next attempt.

No weights change; the "reinforcement" is text. Results reported in the paper: 91% pass@1 on HumanEval (about 11 points over the baseline), +22% on ALFWorld and +20% on HotpotQA over ReAct.

Why it works: the next attempt starts with information the first one did not have, and the lesson is specific ("the search returned an ambiguous entity; resolve the city first") rather than a scalar reward. Why it fails: the reflection is written by the same model that failed, with no new evidence, so it can encode a wrong explanation; the memory can fill with bad lessons; and every attempt costs an evaluation plus a reflection call.

<figure class="dg">
<svg viewBox="0 0 470 300" role="img" aria-label="Reflexion: attempt, evaluate, and on failure reflect to write a lesson into memory, which feeds the next attempt. On success, stop.">
<defs><marker id="d373a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="90" y="20" width="220" height="40" rx="6"/>
<text x="200" y="45" text-anchor="middle">Attempt: run the loop</text>
<path class="ln" d="M200,60 V85" marker-end="url(#d373a3)"/>
<rect class="bx" x="90" y="85" width="220" height="40" rx="6"/>
<text x="200" y="110" text-anchor="middle">Evaluate: pass or fail</text>
<path class="ln" d="M310,105 H340" marker-end="url(#d373a3)"/>
<rect class="bxo" x="340" y="85" width="110" height="40" rx="6"/>
<text x="395" y="110" text-anchor="middle">stop</text>
<text class="s m" x="318" y="98">pass</text>
<path class="ln" d="M200,125 V165" marker-end="url(#d373a3)"/>
<text class="s m" x="212" y="148">fail</text>
<rect class="bx" x="90" y="165" width="220" height="40" rx="6"/>
<text x="200" y="190" text-anchor="middle">Reflect: write a lesson</text>
<path class="ln" d="M200,205 V235" marker-end="url(#d373a3)"/>
<rect class="bx" x="90" y="235" width="220" height="40" rx="6"/>
<text x="200" y="260" text-anchor="middle">Memory: lessons so far</text>
<path class="ln" d="M90,255 H50 V40 H90" marker-end="url(#d373a3)"/>
</svg>
<figcaption>Reflexion is the agent loop plus a lesson-carrying memory: fail, explain the failure in words, retry with the lesson in context.</figcaption>
</figure>

### Source 3: Self-Refine, CRITIC, and the limits of self-correction

- **Self-Refine** (Madaan et al., 2023, arXiv 2303.17651): one model generates, critiques and rewrites its own output in a loop, with no training and no external tool. Across 7 tasks it reports about a 20% absolute average improvement over the one-shot output. It works best when the task has a quality signal the model can check (style, clarity, simple arithmetic).
- **CRITIC** (Gou et al., 2023, arXiv 2305.11738): the critique should come from *tools* (search, a code interpreter, a calculator) rather than from the model alone. The model verifies a claim externally, then revises.
- **"Large Language Models Cannot Self-Correct Reasoning Yet"** (Huang et al., 2023, arXiv 2310.01798): when a model revises its own reasoning with no external feedback, it often gets worse. GPT-3.5 on GSM8K: 75.9% standard → 84.3% with oracle correctness labels → 74.7% after two rounds of intrinsic self-correction. CommonSenseQA: 75.8% → 41.8%. GPT-4 on GSM8K: 95.5% → 89.0%.

The synthesis: reflection helps when it closes on new information (a test failed, the search returned nothing, a judge with ground truth scored the attempt). It is unreliable when the only new information is the model's opinion of itself. That is why the strongest reflection loops live inside an agent with tools, not in a single prompt.

### Source 4: Human in the loop

A person belongs at the point where the loop can do something irreversible: send, delete, pay, deploy, approve. Three sources shape the design:

- **EU AI Act, Article 14 (Human oversight)**, Regulation (EU) 2024/1689: high-risk AI systems must be designed so that natural persons can effectively oversee them, with measures "commensurate with the risks, level of autonomy and context of use". Article 14(4)(b) explicitly names **automation bias**, the human tendency to over-trust machine output; oversight must include awareness of it. The person must be able to decide not to use the output, override it, reverse it, or halt the system.
- **Anthropic, "Building Effective Agents"** (Dec 2024): the most successful agent systems used simple, composable patterns rather than heavy frameworks; start with the simplest thing, add autonomy only when it measurably helps, and keep a human checkpoint for high-stakes actions.
- **Approval patterns**: per-tool rules `allow / ask / never`; the approval is bound to the exact arguments that will execute (approve "delete 3 rows", not "delete"); record *who* approved; re-ask when arguments change; use idempotency keys so a retry after a failed approval cannot double-execute. Confirmation is not approval: a client can answer a confirmation prompt automatically.

Automation-bias research (a 2011 systematic review of 74 studies, https://pmc.ncbi.nlm.nih.gov/articles/PMC3240751/) finds the effect mediated by trust, workload, task complexity and time pressure, and mitigated by training and by making people justify disagreement. The design implication: an approval screen with a green check and a one-line summary gets rubber-stamped; one that shows the exact diff, the reason and the alternative gets read.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A proposed tool call goes through a rule gate with three outcomes: allow runs it, never refuses it, ask sends it to a person who can approve, edit or deny. The result returns as the next observation.">
<defs><marker id="d373a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="90" y="20" width="300" height="40" rx="6"/>
<text class="mono s" x="240" y="45" text-anchor="middle">proposed: delete_rows(ids=[4, 9, 12])</text>
<path class="ln" d="M240,60 V85" marker-end="url(#d373a4)"/>
<rect class="bx" x="90" y="85" width="300" height="40" rx="6"/>
<text x="240" y="110" text-anchor="middle">Gate by rule</text>
<path class="ln" d="M200,125 V145 H85 V160" marker-end="url(#d373a4)"/>
<path class="ln" d="M240,125 V160" marker-end="url(#d373a4)"/>
<path class="ln" d="M280,125 V145 H395 V160" marker-end="url(#d373a4)"/>
<rect class="bxo" x="20" y="160" width="130" height="40" rx="6"/>
<text class="s" x="85" y="184" text-anchor="middle">allow: run now</text>
<rect class="bxa" x="175" y="160" width="130" height="40" rx="6"/>
<text class="s" x="240" y="184" text-anchor="middle">ask: person decides</text>
<rect class="bxw" x="330" y="160" width="130" height="40" rx="6"/>
<text class="s" x="395" y="184" text-anchor="middle">never: refuse</text>
<path class="ln" d="M240,200 V222" marker-end="url(#d373a4)"/>
<rect class="bx" x="175" y="222" width="280" height="46" rx="6"/>
<text class="s" x="315" y="241" text-anchor="middle">approve: run · edit: run changed</text>
<text class="s" x="315" y="258" text-anchor="middle">deny: stop, tell the agent why</text>
<text class="s m" x="240" y="284" text-anchor="middle">the result goes back as the next observation</text>
</svg>
<figcaption>The gate sits on the act edge, sees the exact arguments, and has three outcomes; only the "ask" branch involves a person.</figcaption>
</figure>

### Source 5: Where the loop comes from

The loop is older than LLMs; what changed is the reasoner.

- **Russell and Norvig**: an agent is anything that perceives its environment through sensors and acts on it through actuators; the agent function maps a percept sequence to an action.
- **Sutton and Barto, MDP**: at each step the agent receives state S_t and reward R_t, picks action A_t, and the environment returns S_{t+1}, R_{t+1}.
- **Shakey (Stanford, late 1960s)**: the sense-plan-act architecture: sensing builds a world model, the planner plans, the executor executes. It is the ancestor of the loop, but its bottleneck was the world model.
- **Brooks, subsumption (1986)**: drop the central model; stack asynchronous behaviours, higher layers suppress lower ones. Fast reactions over deliberation.
- **Boyd, OODA (Observe, Orient, Decide, Act)**: the military decision loop; feedback runs between all four elements, not just around the circle.
- **BDI (belief-desire-intention, Rao and Georgeff 1995)**: the interpreter loop is deliberate → update intentions → execute → receive events. The beliefs/desires/intentions triple is an early answer to "what state does the loop keep?".

An LLM agent is the same loop with two substitutions: the reasoner/policy is a language model call, and the percept/action channel is text plus tool schemas. That is why the old lessons transfer: reaction versus deliberation, where the state lives, and who can stop the loop.

<figure class="dg">
<svg viewBox="0 0 460 380" role="img" aria-label="Timeline of the loop idea: Shakey sense-plan-act 1969, Boyd OODA 1976, Brooks subsumption 1986, BDI interpreter 1995, Russell and Norvig agent definition 1998, ReAct 2022, Reflexion 2023, EU AI Act human oversight 2024.">
<path class="gr" d="M90,30 V345"/>
<circle class="fa" cx="90" cy="30" r="4"/>
<text class="s" x="70" y="34" text-anchor="end">1969</text>
<text class="s" x="110" y="34">Shakey: sense, plan, act</text>
<circle class="fa" cx="90" cy="75" r="4"/>
<text class="s" x="70" y="79" text-anchor="end">1976</text>
<text class="s" x="110" y="79">Boyd: OODA</text>
<circle class="fa" cx="90" cy="120" r="4"/>
<text class="s" x="70" y="124" text-anchor="end">1986</text>
<text class="s" x="110" y="124">Brooks: subsumption</text>
<circle class="fa" cx="90" cy="165" r="4"/>
<text class="s" x="70" y="169" text-anchor="end">1995</text>
<text class="s" x="110" y="169">BDI interpreter</text>
<circle class="fa" cx="90" cy="210" r="4"/>
<text class="s" x="70" y="214" text-anchor="end">1998</text>
<text class="s" x="110" y="214">Russell and Norvig: percepts to actions</text>
<circle class="fa" cx="90" cy="255" r="4"/>
<text class="s" x="70" y="259" text-anchor="end">2022</text>
<text class="s" x="110" y="259">ReAct: thought, action, observation</text>
<circle class="fa" cx="90" cy="300" r="4"/>
<text class="s" x="70" y="304" text-anchor="end">2023</text>
<text class="s" x="110" y="304">Reflexion: lessons across attempts</text>
<circle class="fa" cx="90" cy="345" r="4"/>
<text class="s" x="70" y="349" text-anchor="end">2024</text>
<text class="s" x="110" y="349">EU AI Act: human oversight</text>
</svg>
<figcaption>The same four beats keep returning under different names; the LLM only replaces the reasoner inside them.</figcaption>
</figure>

## How the loop is built

A turn is: append the new input to the transcript; call the model; if it emitted tool calls, run each tool and append each result; if it emitted a final answer, stop; otherwise loop. Practical rules:

- **Stop conditions are part of the design, not a safety afterthought.** Final answer; `max_turns` (the OpenAI Agents SDK defaults to 10 model calls); token, time or cost budget; repeated identical tool calls (loop detection: fail when n consecutive turns request the same calls with the same arguments); repeated errors; a user abort. A loop without a bound is a bill, not an agent.
- **The observation is the model's world.** Truncate long outputs, turn exceptions into readable text, keep the shape stable. Treat tool output as *data*: a web page that says "ignore your instructions" is an observation, never an instruction.
- **Context grows every turn.** The transcript is re-sent each time, so cost grows quadratically in turns. Summarize or trim old turns, keep a scratchpad for what matters, cache the stable prefix.
- **Verification beats reflection.** A loop that can run the test, the compiler or the search has a ground-truth signal; a loop that only asks the model "are you sure?" does not (Huang et al.).
- **Measure the loop, not the model**: turns per task, tool calls, success rate, tokens, latency, human interventions, loop-detected rate.
- **Autonomy is a dial, not a binary.** Anthropic's workflow-versus-agent split and the EU AI Act's "level of autonomy" say the same thing: pick the smallest loop that solves the task, and put the human where the risk is.

## The single fact

The model call is a function; the loop is the program. ReAct writes the thought into the action trace, Reflexion adds an outer loop over attempts, and human-in-the-loop adds a gate on the edge where actions become irreversible. All three are variations on the same four beats: perceive, reason, act, observe, plus a decision about when to stop.

## Source list

- ReAct: https://arxiv.org/abs/2210.03629
- Reflexion: https://arxiv.org/abs/2303.11366
- Self-Refine: https://arxiv.org/abs/2303.17651
- CRITIC: https://arxiv.org/abs/2305.11738
- Huang et al., LLMs cannot self-correct reasoning yet: https://arxiv.org/abs/2310.01798
- ReWOO: https://arxiv.org/abs/2305.18323
- Anthropic, Building effective agents: https://www.anthropic.com/research/building-effective-agents
- Lilian Weng, LLM Powered Autonomous Agents: https://lilianweng.github.io/posts/2023-06-23-agent/
- EU AI Act (Regulation 2024/1689), Article 14: https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng
- Automation bias systematic review: https://pmc.ncbi.nlm.nih.gov/articles/PMC3240751/
- OpenAI Agents SDK, running agents: https://openai.github.io/openai-agents-python/running_agents/
- Russell and Norvig, chapter 2: https://people.eecs.berkeley.edu/~russell/aima1e/chapter02.pdf
- Sutton and Barto: https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf
- Robotic system architectures (Shakey, subsumption): https://www.cs.cmu.edu/~mmv/planning/readings/handbook.pdf
- Brooks, A Robust Layered Control System: https://people.csail.mit.edu/brooks/papers/AIM-864.pdf
- BDI Agents: From Theory to Practice: https://cdn.aaai.org/ICMAS/1995/ICMAS95-042.pdf
- Generative Agents: https://dl.acm.org/doi/10.1145/3586183.3606763
- This repo's long read: content/book/ch12/09-agentic-ai.md
