# Interview Question Bank for Part 10: Agents

**Part:** 10 Agents

Part 10 is the anatomy of an agent: an LLM core, hands (tool calls and protocols), a reason-act-observe loop, memory, planning, frameworks, multi-agent composition, evaluation and safety, and the frontier. This bank has 57 original questions grouped the same way. Each one has a short model answer and a link to the topic that explains it.

How to use it: answer out loud first, then read the model answer. The tag says what the interviewer is testing: `concept` (explain it), `math` (estimate or compute), `coding` (write or debug it), `system design` (make it work at scale).

The part's topic pages are still being written, so each link goes to that topic's entry on the [part page](../parts/10-agents.html) (its `tNNN` anchor), where the page will appear. The full outline is in the [part 10 syllabus](../syllabus/10-agents.html).

## 1. What an Agent Is

**Q1 · concept. What makes a system an agent rather than a chatbot?**  
A chatbot maps a prompt to a reply. An agent runs the same model in a loop that can call tools, keep state and decide when the goal is met: perceive, reason, act, observe, repeat. The loop, not the model, is what makes it agentic.

→ [Agent Architecture](../parts/10-agents.html#t365)

**Q2 · concept. When should you not use an agent?**  
When the task is fixed and predictable: a single prompt, a classifier or a hand-written workflow is cheaper, faster and easier to test. Agents pay off only when the path is open-ended and the environment gives feedback. If you can draw the flowchart, build the flowchart.

→ [LLMs as the reasoning core](../parts/10-agents.html#t367)

**Q3 · concept. Reactive, deliberative and hybrid agents: what is the difference?**  
Reactive agents map observation straight to action (a thermostat, a classic RL policy). Deliberative agents keep a model of the world and plan before acting. Hybrid agents layer a fast reactive component under a slower planner, which is what most LLM agents are: a planner that can also react to every tool result.

→ [Classical agent taxonomy](../parts/10-agents.html#t366)

**Q4 · concept. Name the three parts every agent design shares.**  
Perception (turning the user message, tool result or error into context), reasoning (the LLM deciding what to do next) and action (a tool call, a message, a file write). Memory, planning and frameworks all support one of those three.

→ [Agent Architecture](../parts/10-agents.html#t365)

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The agent loop: a user goal enters the LLM core, which emits a tool call, the tool executor runs it against the world, and the observation returns to the LLM; memory sits beside the loop.">
<defs><marker id="ib10a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="10" width="200" height="34" rx="6"/>
<text x="240" y="31.9" text-anchor="middle">User goal</text>
<rect class="bxa" x="140" y="64" width="200" height="40" rx="6"/>
<text x="240" y="88.9" text-anchor="middle">LLM core (reason)</text>
<rect class="bx" x="140" y="140" width="200" height="40" rx="6"/>
<text x="240" y="164.9" text-anchor="middle">Tool executor (act)</text>
<rect class="bx" x="140" y="216" width="200" height="40" rx="6"/>
<text class="s" x="240" y="240.9" text-anchor="middle">World: APIs, files, browser</text>
<path class="ln" d="M240,44 V62" marker-end="url(#ib10a)"/>
<path class="ln" d="M240,104 V138" marker-end="url(#ib10a)"/>
<text class="s m" x="248" y="124">tool call (JSON)</text>
<path class="ln" d="M240,180 V214" marker-end="url(#ib10a)"/>
<text class="s m" x="248" y="200">your code runs it</text>
<path class="ln" d="M140,236 H70 V84 H138" marker-end="url(#ib10a)"/>
<text class="s" x="0" y="0" transform="translate(58,160) rotate(-90)" text-anchor="middle">observation</text>
<rect class="bx" x="360" y="64" width="105" height="116" rx="6"/>
<text x="412" y="86" text-anchor="middle">Memory</text>
<text class="s" x="412" y="106" text-anchor="middle">context</text>
<text class="s" x="412" y="124" text-anchor="middle">scratchpad</text>
<text class="s" x="412" y="142" text-anchor="middle">vector DB</text>
<text class="s" x="412" y="160" text-anchor="middle">episodic</text>
<path class="ln" d="M340,84 H358" marker-end="url(#ib10a)" marker-start="url(#ib10a)"/>
<text class="s m" x="240" y="284" text-anchor="middle">The loop makes the agent; the model only proposes actions.</text>
</svg>
<figcaption>The LLM proposes, your code acts, the world answers, and memory carries what matters between steps.</figcaption>
</figure>

**Q5 · system design. You have a support-ticket classifier at 92% accuracy. Should you wrap it in an agent?**  
No, keep it a classifier. An agent adds latency, cost and failure modes without improving a task that already has a fixed input-output contract. Wrap it only if the product need changes: the classifier becomes one tool inside an agent that must also look up the customer, draft a reply and escalate.

→ [LLMs as the reasoning core](../parts/10-agents.html#t367)

## 2. Tool Use

**Q6 · concept. When the model "calls a function", who actually runs it?**  
Your code. The model emits structured text, usually JSON with a function name and arguments, and the host parses it, validates it, runs the real function and appends the result as a tool message. The model never touches the database or the network.

→ [Function Calling Basics](../parts/10-agents.html#t369)

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Tool-call sequence: your code sends the prompt and tool schemas to the LLM; the LLM returns tool_call JSON; your code runs the tool; the result goes back as a tool message; the LLM writes the final answer.">
<defs><marker id="ib10b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="ib10ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="10" width="120" height="36" rx="6"/>
<text x="80" y="33.9" text-anchor="middle">LLM</text>
<rect class="bx" x="180" y="10" width="120" height="36" rx="6"/>
<text x="240" y="33.9" text-anchor="middle">Your code</text>
<rect class="bx" x="340" y="10" width="120" height="36" rx="6"/>
<text x="400" y="33.9" text-anchor="middle">Tool / API</text>
<path class="gr dash" d="M80,46 V246"/>
<path class="gr dash" d="M240,46 V246"/>
<path class="gr dash" d="M400,46 V246"/>
<path class="ln" d="M240,72 H82" marker-end="url(#ib10b)"/>
<text class="s" x="160" y="66" text-anchor="middle">1 prompt + tool schemas</text>
<path class="la" d="M80,100 H238" marker-end="url(#ib10ba)"/>
<text class="s ac" x="160" y="94" text-anchor="middle">2 tool_call JSON</text>
<path class="ln" d="M240,128 H398" marker-end="url(#ib10b)"/>
<text class="s" x="320" y="122" text-anchor="middle">3 run the tool</text>
<path class="ln" d="M400,156 H242" marker-end="url(#ib10b)"/>
<text class="s" x="320" y="150" text-anchor="middle">4 result</text>
<path class="ln" d="M240,184 H82" marker-end="url(#ib10b)"/>
<text class="s" x="160" y="178" text-anchor="middle">5 role: tool message</text>
<path class="la" d="M80,212 H238" marker-end="url(#ib10ba)"/>
<text class="s ac" x="160" y="206" text-anchor="middle">6 final answer</text>
<text class="s m" x="240" y="262" text-anchor="middle">The model never runs code - it only writes JSON.</text>
</svg>
<figcaption>Six messages, one round trip: the model asks, your code acts, the result returns as a tool message.</figcaption>
</figure>

**Q7 · coding. Write a JSON schema for `search_orders(customer_id, status, limit)`.**  
```json
{"type":"function","function":{"name":"search_orders",
 "description":"Find orders for one customer, newest first",
 "parameters":{"type":"object","properties":{
   "customer_id":{"type":"string","description":"e.g. C-1042"},
   "status":{"type":"string","enum":["open","shipped","cancelled"]},
   "limit":{"type":"integer","minimum":1,"maximum":50,"default":10}},
  "required":["customer_id"]}}}
```
The enum and the bounds do most of the work: they turn a vague request into a call the host can validate before running anything.

→ [Function Calling Basics](../parts/10-agents.html#t369)

**Q8 · concept. What is the difference between a single round trip and a chained call?**  
A single round trip is one tool call and one final answer. A chained call feeds the first result back into the model, which decides on a second call because the second call's arguments depend on the first result. If the calls are independent you want parallel calls; if they depend, you must chain.

→ [Call patterns](../parts/10-agents.html#t370)

**Q9 · concept. Why does parallel function calling exist, and when is it unsafe?**  
The model can emit several independent calls in one turn (weather in three cities), so the host runs them concurrently and pays only the slowest latency instead of the sum. It is unsafe when calls depend on each other or have side effects: booking a flight and a hotel in parallel can leave you with a hotel and no flight. Parallelize reads; serialize writes.

→ [Call patterns](../parts/10-agents.html#t370)

**Q10 · coding. What should you send back when a tool fails?**  
A tool message with structured, model-readable failure data (error type, message, what was attempted), not an empty string and not a raw stack trace. The loop can then retry with different arguments, try another tool, or tell the user. Keep a retry count so the same failing call cannot repeat forever.

→ [Call patterns](../parts/10-agents.html#t370)

**Q11 · concept. OpenAI's tool format and Anthropic's: what really differs?**  
The schema shape differs (tools nested under `function` vs a flat `name` and `input_schema`; results as `tool` messages vs `tool_result` content blocks), but the contract is the same: name, description and JSON schema in; a structured call out; a correlated result back. Write a thin tool layer of your own and keep provider quirks at the edge.

→ [Provider formats](../parts/10-agents.html#t371)

**Q12 · concept. What problem does MCP solve that ad-hoc function calling does not?**  
Function calling defines how one model talks to one app's tools. MCP defines how a host, its clients and many servers discover and exchange tools, resources and prompts: a client-server protocol, so one integration (a database, a repo, an IDE) works across models and apps instead of being rewritten for each. It standardizes the wiring, not the model's decision.

→ [Protocol lineage: ad-hoc functions → shared standards](../parts/10-agents.html#t372)

**Q13 · math. A tool layer emits malformed calls 2% of the time. What is the chance that 10 calls are all valid?**  
0.98^10 ≈ 0.817, so about one run in five has at least one bad call. Validation cannot be a final check: validate every call at the boundary, return the error as an observation, retry with a cap. At 2% per call, a 20-call run is valid only 0.98^20 ≈ 67% of the time.

→ [Function Calling Basics](../parts/10-agents.html#t369)

## 3. The Agent Loop

**Q14 · coding. Write the minimal tool loop.**  
```python
def run(goal, tools, max_steps=8):
    msgs = [{"role": "user", "content": goal}]
    for _ in range(max_steps):
        r = llm(msgs, tools=tools)
        msgs.append(r)
        if not r.tool_calls:
            return r.content
        for c in r.tool_calls:
            try:
                out = dispatch(c.function.name, json.loads(c.function.arguments))
            except Exception as e:
                out = {"error": type(e).__name__, "message": str(e)}
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(out)})
    return "Stopped: step limit reached"
```
Three things make it production-shaped rather than a demo: a step cap, errors as observations, and a clear return when the model stops calling tools.

→ [Building from Scratch](../parts/10-agents.html#t374)

**Q15 · concept. ReAct interleaves thoughts and actions. Why not just call tools?**  
The written thought is both reasoning and state: it conditions the next tokens, and it leaves a trace you can debug. A tool-only loop has no record of why a call was made, so when the tenth call is wrong you cannot tell whether the plan or the execution failed. Thought tokens are the cheapest observability you will get.

→ [The Perceive-Reason-Act Loop](../parts/10-agents.html#t373)

**Q16 · concept. Reflection and Reflexion: what is the difference?**  
Reflection is one in-loop critique: the model reviews its last output and revises it. Reflexion is the outer loop: after a failed attempt, the agent writes a lesson, stores it in episodic memory, and retries the whole task with that lesson in context, which is verbal reinforcement instead of weight updates. Reflection fixes a step; Reflexion changes the next attempt.

→ [The Perceive-Reason-Act Loop](../parts/10-agents.html#t373)

**Q17 · concept. Where does a human belong in the loop?**  
At the decisions you cannot undo: spending money, sending messages, writing to production, deleting data. The practical pattern is that the agent proposes and a human approves above a risk or cost threshold, while low-risk actions run freely. Put the gate on the action, not on the whole session, so the agent stays useful.

→ [The Perceive-Reason-Act Loop](../parts/10-agents.html#t373)

**Q18 · math. Each step succeeds 95% of the time. What is the overall success for 5, 10 and 20 steps?**  
0.95^5 ≈ 0.774, 0.95^10 ≈ 0.599, 0.95^20 ≈ 0.359. Success multiplies, so a long task is fragile even when every step looks reliable. If a verifier catches 80% of failures, the effective per-step rate becomes 1 - 0.05×0.2 = 0.99, and 10 steps rise from 60% to 0.99^10 ≈ 90%, which is why tests and checks are worth their cost.

→ [The Perceive-Reason-Act Loop](../parts/10-agents.html#t373)

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Bar chart of overall success for a 95 percent reliable step: 1 step 95 percent, 5 steps 77 percent, 10 steps 60 percent, 20 steps 36 percent.">
<line class="ln" x1="70" y1="200" x2="460" y2="200"/>
<line class="ln" x1="70" y1="40" x2="70" y2="200"/>
<line class="gr dash" x1="70" y1="120" x2="460" y2="120"/>
<text class="s m" x="64" y="204" text-anchor="end">0%</text>
<text class="s m" x="64" y="124" text-anchor="end">50%</text>
<text class="s m" x="64" y="44" text-anchor="end">100%</text>
<text class="s ac" x="70" y="24">overall success = 0.95ⁿ</text>
<rect class="bxa" x="100" y="48" width="52" height="152"/>
<text class="s" x="126" y="42" text-anchor="middle">95%</text>
<text class="s" x="126" y="220" text-anchor="middle">1</text>
<rect class="bxa" x="190" y="76.2" width="52" height="123.8"/>
<text class="s" x="216" y="70.2" text-anchor="middle">77%</text>
<text class="s" x="216" y="220" text-anchor="middle">5</text>
<rect class="bxw" x="280" y="104.2" width="52" height="95.8"/>
<text class="s" x="306" y="98.2" text-anchor="middle">60%</text>
<text class="s" x="306" y="220" text-anchor="middle">10</text>
<rect class="bxw" x="370" y="142.6" width="52" height="57.4"/>
<text class="s" x="396" y="136.6" text-anchor="middle">36%</text>
<text class="s" x="396" y="220" text-anchor="middle">20</text>
<text class="s m" x="265" y="242" text-anchor="middle">number of steps</text>
</svg>
<figcaption>At 95% per step, success falls fast: 10 steps is about 60%, 20 steps about 36%.</figcaption>
</figure>

**Q19 · coding. How do you stop a loop safely, beyond `max_steps`?**  
Layer the guards: a step cap, a token or dollar budget, a wall-clock timeout, and a no-progress check (the same tool with the same arguments twice, or an unchanged plan for k steps). Return a partial result with the trace instead of throwing it away. The goal is a bounded failure you can inspect, not a perfect loop.

→ [Building from Scratch](../parts/10-agents.html#t374)

## 4. Memory & Context

**Q20 · concept. State vs memory.**  
State is what the agent needs to continue right now (messages, pending tool calls, the plan) and can live in a checkpoint. Memory is what outlives the run: facts, preferences and lessons retrieved later. State is the save file; memory is the library.

→ [State vs. Memory](../parts/10-agents.html#t375)

**Q21 · concept. Short-term, working, long-term and episodic memory: what goes where?**  
Short-term is the raw context window (recent turns and tool results). Working is the distilled scratchpad injected into every prompt (facts, budget, decisions). Long-term is a persistent store, usually a vector database, for facts and documents. Episodic holds specific past experiences and lessons written after success or failure. Raw data starts short-term, gets summarized into working, and only durable facts or lessons are promoted.

→ [Short-term (in-context)](../parts/10-agents.html#t376)

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Memory tiers: the context window summarizes into the scratchpad, the scratchpad is injected into every prompt, the context retrieves from and writes to the long-term store, episodic lessons feed the scratchpad, and stale tool output is dropped.">
<defs><marker id="ib10c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="ib10ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="ib10cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="40" width="140" height="140" rx="6"/>
<text x="85" y="62" text-anchor="middle">Context window</text>
<text class="s" x="85" y="84" text-anchor="middle">system + tools</text>
<text class="s" x="85" y="104" text-anchor="middle">recent turns</text>
<text class="s" x="85" y="124" text-anchor="middle">tool results</text>
<text class="s m" x="85" y="152" text-anchor="middle">128k tokens,</text>
<text class="s m" x="85" y="168" text-anchor="middle">not free</text>
<rect class="bxo" x="195" y="80" width="120" height="72" rx="6"/>
<text x="255" y="102" text-anchor="middle">Scratchpad</text>
<text class="s" x="255" y="122" text-anchor="middle">facts, budget,</text>
<text class="s" x="255" y="138" text-anchor="middle">decisions</text>
<rect class="bx" x="355" y="30" width="110" height="160" rx="6"/>
<text x="410" y="52" text-anchor="middle">Long-term</text>
<text class="s" x="410" y="76" text-anchor="middle">vector DB</text>
<text class="s" x="410" y="96" text-anchor="middle">episodic</text>
<text class="s" x="410" y="116" text-anchor="middle">profile</text>
<text class="s" x="410" y="136" text-anchor="middle">documents</text>
<text class="s m" x="410" y="164" text-anchor="middle">survives</text>
<text class="s m" x="410" y="180" text-anchor="middle">the session</text>
<path class="ln" d="M155,100 H193" marker-end="url(#ib10c)"/>
<text class="s m" x="174" y="92" text-anchor="middle">summarize</text>
<path class="ln" d="M195,140 H157" marker-end="url(#ib10c)"/>
<text class="s m" x="176" y="156" text-anchor="middle">inject</text>
<path class="ln" d="M155,52 H353" marker-end="url(#ib10c)" marker-start="url(#ib10c)"/>
<text class="s m" x="254" y="44" text-anchor="middle">retrieve / write</text>
<path class="la" d="M355,106 H317" marker-end="url(#ib10ca)"/>
<text class="s ac" x="336" y="98" text-anchor="middle">lessons</text>
<rect class="bxw" x="185" y="212" width="170" height="34" rx="6"/>
<text class="s" x="270" y="233.9" text-anchor="middle">drop stale tool output</text>
<path class="ln dash" d="M85,180 V229 H183" marker-end="url(#ib10cw)"/>
</svg>
<figcaption>Raw results live in the context, facts move to the scratchpad, durable knowledge goes to the long-term store, and stale noise is dropped.</figcaption>
</figure>

**Q22 · coding. Implement context trimming that keeps the agent coherent.**  
```python
def trim(msgs, scratch, keep_last=4, budget=60_000):
    head = [msgs[0], {"role": "system", "content": "Progress:\n" + scratch}]
    tail = msgs[-keep_last:]
    used = sum(len(m["content"]) // 4 for m in head + tail)
    for m in reversed(msgs[1:-keep_last]):
        n = len(m["content"]) // 4
        if used + n > budget:
            break
        tail.insert(0, m); used += n
    return head + tail
```
Keep the system prompt, the scratchpad and the most recent turns; drop old raw tool output first, because the scratchpad already holds what mattered from it.

→ [Short-term (in-context)](../parts/10-agents.html#t376)

**Q23 · concept. How does a MemGPT-style agent get "infinite" context?**  
It treats the context window like main memory and an external store like disk: the model gets tools to page information in and out, and a policy decides what to keep, summarize or evict. Letta productized this as a stateful agent with self-editing memory. The trick is not a bigger window; it is managing a small one the way an operating system manages RAM.

→ [Long-term (persistent)](../parts/10-agents.html#t377)

**Q24 · concept. What is a memory write policy, and why does it matter?**  
The rule for what gets stored, where, and when, for example "write a fact only if it is stable, user-confirmed and not already present; never write secrets; expire preferences after 90 days". Without it, memory fills with one-off details and stale guesses, and retrieval starts returning noise. Writing is a decision, not a side effect.

→ [Memory operations & failures](../parts/10-agents.html#t378)

**Q25 · concept. Name three memory failure modes.**  
Staleness (an old preference outvotes the current request), pollution (wrong or unverified facts were written and keep coming back), and retrieval miss (the right memory exists but the query does not find it). Add context flooding: too many retrieved chunks crowd out the actual task. Each has a different fix: expiry, write validation, hybrid search, and a retrieval budget.

→ [Memory operations & failures](../parts/10-agents.html#t378)

**Q26 · math. Replaying 40k tokens of history vs retrieving the top 5 chunks of 500 tokens: what is the saving?**  
40,000 vs 2,500 tokens, a 16× reduction in input tokens per step. At $3 per million input tokens that is $0.12 vs $0.0075 per step, and the saving compounds over every step of the run. The catch: retrieval can miss, so keep the last few turns verbatim and the scratchpad always present.

→ [Long-term (persistent)](../parts/10-agents.html#t377)

**Q27 · system design. Design memory for a personal assistant that survives across sessions.**  
Split by lifetime and privacy: a small profile (name, timezone, durable preferences) always injected; a vector store of past episodes with metadata (date, source, sensitivity) retrieved per query; a scratchpad per conversation; and a write log. Writes go through validation and user-visible controls (show, edit, delete), retrieval filters by user and sensitivity, and everything expires unless reinforced. Never store credentials; encrypt at rest.

→ [Putting it together](../parts/10-agents.html#t379)

## 5. Planning & Decomposition

**Q28 · concept. Plan-and-execute vs ReAct.**  
ReAct decides one step at a time: adaptive, but myopic. Plan-and-execute writes the whole plan first, then runs it: coherent and inspectable, but rigid. Production systems usually mix: plan once, execute, and replan when an observation invalidates the plan. Use the plan for the shape and ReAct for the surprises.

→ [Planning and Decomposition](../parts/10-agents.html#t380)

**Q29 · concept. Problem decomposition vs task decomposition.**  
Problem decomposition splits the goal into sub-problems (what must be true). Task decomposition splits it into executable steps (what to do, in what order, with which tool). A plan needs both: the sub-problems define the checkable units, the tasks define the actions. Confusing them gives plans that are either vague goals or busywork.

→ [Planning and Decomposition](../parts/10-agents.html#t380)

**Q30 · coding. Sketch a planner that replans when a step fails.**  
```python
def solve(goal, tools):
    plan = llm_plan(goal)               # list of steps
    done, scratch = [], ""
    while plan:
        step, rest = plan[0], plan[1:]
        try:
            out = run_step(step, tools); done.append(step); scratch += f"\n{step}: {out}"
            plan = rest
        except Exception as e:
            plan = llm_replan(goal, done, step, e, scratch)   # retry, skip or split
        if len(done) > MAX_STEPS: break
    return llm_answer(goal, scratch)
```
The important part is the failure branch: `llm_replan` sees the failed step, the error and what already worked, so it can retry with new arguments, split the step, or abandon it instead of marching on.

→ [Planning and Decomposition](../parts/10-agents.html#t380)

**Q31 · math. A 7-step plan succeeds 90% per step. What is the chance it completes without a replan?**  
0.9^7 ≈ 0.478, slightly worse than a coin flip. That is the argument for verifying and replanning at each step: without them, half of long plans fail. With a check that catches a bad step and a replan that recovers it, the effective rate depends on the catch rate and the replan's success, not on the raw per-step rate.

→ [Planning and Decomposition](../parts/10-agents.html#t380)

**Q32 · system design. How do you stop a long-horizon agent from drifting?**  
Keep an explicit plan as state (visible and editable), tie every step to a success check, and force a replan at checkpoints: after k steps or on any failed verification. Add a definition of done the agent must test, and a budget. Drift is usually a stale plan being executed confidently; the fix is making the plan a first-class object, not a hidden thought.

→ [Planning and Decomposition](../parts/10-agents.html#t380)

## 6. Agent Frameworks

**Q33 · concept. What does an agent framework give you over a while loop?**  
State and persistence (checkpoints, resume, time travel), orchestration (branching, loops, parallel branches, handoffs), human-in-the-loop interrupts, streaming, and observability hooks. None of it is magic and you can build all of it, but the framework gives you a tested version and a shared vocabulary. Choose it for the operational parts, not for the loop.

→ [Framework Motivation](../parts/10-agents.html#t381)

**Q34 · concept. How do you choose an agent framework?**  
Start from the shape of the work and the team: a state machine with checkpoints (LangGraph), role-based crews (CrewAI), conversational multi-agent (AutoGen lineage), or a minimal SDK with handoffs (OpenAI Agents SDK). Then check maintenance and lineage rather than stars: which runtime is the vendor actually investing in, and can you leave? A thin abstraction you can own beats a heavy one you cannot.

→ [Framework Selection](../parts/10-agents.html#t382)

**Q35 · concept. Why model a workflow as a graph or state machine (LangGraph) instead of a chain?**  
Chains are linear; agents loop, branch and pause. A graph makes those explicit: nodes are steps, edges are control flow, and a checkpointer persists state at every node so you can resume, inspect or rewind a run. The graph is also the architecture diagram, which is why a conditional edge like "budget check failed → back to plan" is easier to reason about than a chain that hides it.

→ [LangChain → LangGraph](../parts/10-agents.html#t383)

**Q36 · concept. AutoGen and Semantic Kernel were two different bets. What did Microsoft Agent Framework merge?**  
AutoGen bet on agents as conversing participants (GroupChat, flexible interaction); Semantic Kernel bet on enterprise plumbing (connectors, plugins, planners, .NET and Python). The Agent Framework brings the orchestration model together with the enterprise features, and the predecessors move to maintenance mode. The lesson is the shape of the market: orchestration is converging, and durable value is in the runtime and integrations.

→ [Microsoft: AutoGen + Semantic Kernel → Agent Framework](../parts/10-agents.html#t384)

**Q37 · concept. What did Swarm teach, and what did the Agents SDK add?**  
Swarm showed the minimal useful idea: agents are instructions plus tools, and handoffs are tools that return another agent, with no orchestration engine required. The Agents SDK turned that into a production successor with guardrails, tracing, sessions and a proper run loop. Prototype minimal, then add the operational layer.

→ [OpenAI: Swarm → Agents SDK](../parts/10-agents.html#t385)

**Q38 · concept. When do role-based crews help, and when are they theater?**  
They help when the roles differ in context, tools and success criteria: a researcher, a coder and a reviewer genuinely do different work with different tools. They are theater when the roles share everything and only the name changes: three prompts saying "you are a planner" over one model with one tool is one agent wearing hats, at three times the cost. Split by real capability and information boundaries.

→ [Role-based crews](../parts/10-agents.html#t386)

## 7. Multi-Agent Systems

**Q39 · concept. When does multi-agent beat a single agent?**  
When the work genuinely splits: independent subtasks that can run in parallel, specialists that need different tools or context windows, or a critic that must not share the worker's bias. Also past the point where one agent juggles too many tools or a context too full of noise. If none of that is true, a single agent with good tools and memory is simpler and cheaper.

→ [Bottlenecks of Single Agents](../parts/10-agents.html#t387)

**Q40 · concept. Supervisor, debate and assembly line: when do you use each?**  
Supervisor for decomposable work with clear owners, the most common in production and the easiest to debug. Debate for a judgment with no single right answer where independent perspectives improve quality, but every turn is a model call. Assembly line for a pipeline where each stage transforms the artifact, cleanest but fragile at handoffs, so pass the original request along. Match the topology to the work, not to the diagram you like.

→ [Orchestration Patterns](../parts/10-agents.html#t388)

**Q41 · concept. MCP and A2A: what does each connect?**  
MCP connects an agent to its capabilities: tools, resources and prompts from servers. A2A connects agents to each other: discovery through Agent Cards, task delegation, streaming and long-running tasks across vendors. One is vertical (agent to tool), the other horizontal (agent to agent). A system can use both.

→ [Communication](../parts/10-agents.html#t389)

**Q42 · concept. Shared memory vs message passing for agent communication.**  
Message passing is explicit, ordered and auditable, since each agent's input and output is a record, but the transcript grows and context must be re-summarized. Shared memory (a common scratchpad or store) is cheap and consistent, but brings races, stale reads and the question of who owns a write. Use messages for control and shared state for facts, with a single writer per key.

→ [Communication](../parts/10-agents.html#t389)

**Q43 · concept. Why does role specialization work, and where is its limit?**  
A specialist gets a narrower prompt, fewer tools and a cleaner context, which improves each decision, the same reason a team beats one generalist on a big job. The limit is the handoff: the specialist only knows what it is told, and the coordinator must integrate outputs that may disagree. Roles are not personalities; they are information boundaries.

→ [Roles & interaction](../parts/10-agents.html#t390)

**Q44 · math. Four agents debate for three rounds, then a judge decides. How many model calls is that, and how does it compare to a supervisor?**  
4 agents × 3 rounds = 12 calls, plus 1 judge = 13. A supervisor with 4 workers is roughly 1 planning + 4 worker + 1 synthesis = 6. Debate costs about twice as much, justified only if the decision-quality gain is real, so measure it rather than assuming it.

→ [Behaviour & evaluation](../parts/10-agents.html#t391)

**Q45 · concept. The final answer is good but the trace is wasteful. Is the multi-agent system good?**  
Not yet: you are scoring the answer and ignoring the process. Evaluate the trajectory too: tool calls, handoffs, duplicated work, tokens and latency. A system that gets the right answer in 13 calls where 5 would do is a cost problem and a reliability problem waiting to happen; keep per-task cost and step distributions next to the accuracy number.

→ [Behaviour & evaluation](../parts/10-agents.html#t391)

## 8. Evaluation, Reliability & Safety

**Q46 · math. pass@k vs pass^k: why does the difference matter for agents?**  
pass@k (at least one of k attempts succeeds) measures capability and rises with k. pass^k (all k attempts succeed) measures reliability and falls: at 80% per-trial success, pass^3 = 0.8^3 = 0.512. A demo should quote pass@k; a product should quote pass^k, because users get one attempt and it has to work.

→ [Evaluation & observability](../parts/10-agents.html#t393)

**Q47 · concept. What do you record in an agent trace?**  
Every model call (prompt version, model, tokens, latency), every tool call (name, arguments, result, error, duration), state transitions and handoffs, retrieval results, guardrail decisions, and the final outcome plus cost. Correlate them with one trace ID and store inputs and outputs with redaction. The trace is the only way to answer "why did it do that?" after the fact.

→ [Evaluation & observability](../parts/10-agents.html#t393)

**Q48 · system design. Design an evaluation harness for an agent.**  
Three layers: unit evals for each tool and prompt; trajectory evals on a fixed task set (success, steps, cost, safety violations, rubric-graded quality); and online monitoring of real traffic (failure clusters, escalation rate, cost per resolved task). Use deterministic checks where possible (tests pass, database state matches), LLM judges with rubrics where not, and keep a held-out set that is never tuned on. Report pass^k and cost, not a single accuracy number.

→ [Evaluation & observability](../parts/10-agents.html#t393)

**Q49 · math. Estimate the cost of an 8-step agent at $3 per million input and $15 per million output tokens, with 6k input and 500 output per call.**  
Per call: 6,000×3/1e6 + 500×15/1e6 = $0.018 + $0.0075 = $0.0255. Eight calls: about $0.20. A 20-call run is about $0.51, and a looping agent at 100 calls is $2.55 for one task. That is why step caps and budgets are product features, not nice-to-haves.

→ [Reliability & cost](../parts/10-agents.html#t392)

**Q50 · concept. Why is prompt injection worse for agents than for chatbots?**  
A chatbot can be tricked into saying something; an agent can be tricked into doing something, reading a poisoned web page or email and then calling `send_email` or `delete_file`. The injected text arrives inside tool output, which the model should treat as data but reads as instructions. Defenses are layered: treat tool output as untrusted, keep secrets out of context, allowlist tools, require approval for side effects, and sandbox execution. No prompt alone fixes it.

→ [Safety & sandboxing](../parts/10-agents.html#t394)

**Q51 · system design. Design the sandbox and permissions for a coding agent.**  
Least privilege per action: a container or VM with only the repo mounted, no host credentials, network to package mirrors only if needed, and a timeout per command. Tools are allowlisted; writes and shell commands are logged; destructive or out-of-repo actions need human approval. Tests run in the same sandbox, and the final patch is reviewed as a diff, not trusted because tests passed. Assume the model will be fooled by a malicious issue or README.

→ [Safety & sandboxing](../parts/10-agents.html#t394)

**Q52 · concept. When do you require human approval?**  
Above a risk line you define in advance: irreversible actions, money, external communication, production writes, or anything touching personal data. Approval should show the exact action and arguments, not a vague summary, and be easy to reject. Below the line, let it run and log it. The gate is a product decision about blast radius, not a measure of how much you trust the model.

→ [Safety & sandboxing](../parts/10-agents.html#t394)

## 9. Frontier

**Q53 · concept. Why are coding agents the fastest-improving agent category?**  
Code is verifiable: it compiles or not, tests pass or not, and the diff is inspectable. That tight write-run-inspect-fix loop is ReAct plus Reflexion with a free reward signal, so progress compounds: SWE-agent's agent-computer interface, then terminal agents (Claude Code, Codex CLI, Gemini CLI) co-designed with their models, with subagents, hooks and MCP. The bottleneck moves from "can it code" to "can it be trusted with the repo".

→ [Code generation agents](../parts/10-agents.html#t395)

**Q54 · concept. What makes computer-use agents hard?**  
The action space is a screen: pixels, coordinates, typing, timing, popups, with no clean API and no JSON schema. Errors are irreversible, the environment is slow and flaky, and the agent must ground language in what is actually visible. That is why they need strong vision, a sandbox and step-by-step verification (OSWorld-style tasks), not a single screenshot and a click.

→ [Computer-use agents](../parts/10-agents.html#t396)

**Q55 · concept. What defines a deep-research agent?**  
A long-horizon browsing agent: it decomposes a question, searches, reads many sources, follows leads, cross-checks claims, and returns a synthesized answer with citations, spending minutes and many steps where a chat model spends one. The hard parts are source quality, keeping a ledger of claims to sources, and knowing when to stop. Evaluation is as much about citation faithfulness as about the answer.

→ [Deep-research agents](../parts/10-agents.html#t397)

**Q56 · concept. How do you train an agent with RL, and what goes wrong?**  
Treat the trajectory as the action: sample tool calls from the policy, execute them, score the outcome with a verifiable reward (tests pass, answer matches, task completes), then update with a policy-gradient method. Credit assignment is the hard part, since one good final answer over 30 steps does not say which calls were good, so use step-level rewards or process checks. Watch for reward hacking (the agent optimizes the checker), tool overuse, and distribution drift as the policy finds new paths.

→ [Training agents with RL](../parts/10-agents.html#t398)

**Q57 · concept. What is a discovery agent?**  
An agent that searches a space of candidate artifacts (programs, algorithms, configurations) and scores them with an evaluator, keeping and mutating the best. AlphaEvolve is the canonical example: Gemini proposes code changes, automated evaluators score them, and an evolutionary loop keeps improving the pool. The agent's job is proposal plus learning from scores; the evaluator's quality bounds what can be discovered.

→ [Discovery agents](../parts/10-agents.html#t399)

## Scoring yourself

Count the answers you gave without reading: 45+ of 57 is strong, 35-44 is solid, under 35 means revisit the sections you missed and read the linked topics in part 10.

## Grounding

These questions are original, built from part 10's syllabus and the site's [Agentic AI long read](../notes/agentic-ai.html). The facts in the model answers follow the primary sources below.

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (Yao et al., 2022; ICLR 2023)
- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) (Shinn et al., 2023)
- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) (Packer et al., 2023)
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793) (Yang et al., 2024)
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) (Jimenez et al., 2023)
- [GAIA: a benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983) (Mialon et al., 2023)
- [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) (Yao et al., 2024) - the source of pass^k
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (Liu et al., 2023)
- [Not what you've signed up for: Indirect Prompt Injection](https://arxiv.org/abs/2302.12173) (Greshake et al., 2023)
- [Improving Factuality and Reasoning through Multiagent Debate](https://arxiv.org/abs/2305.14325) (Du et al., 2023)
- [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155) (Wu et al., 2023)
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) (Xie et al., 2024)
- [Model Context Protocol announcement](https://www.anthropic.com/news/model-context-protocol) (Anthropic, Nov 25 2024) and [architecture](https://modelcontextprotocol.io/specification/2025-06-18/architecture)
- [Agent2Agent (A2A) protocol announcement](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) (Google, Apr 9 2025) and [specification](https://a2a-protocol.org/latest/specification/)
- [Function calling and other API updates](https://openai.com/index/function-calling-and-other-api-updates/) (OpenAI, Jun 13 2023) and [Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/) (OpenAI, Aug 6 2024)
- [New tools for building agents: Responses API and Agents SDK](https://openai.com/index/new-tools-for-building-agents/) (OpenAI, Mar 11 2025)
- [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic, Dec 19 2024)
- [Computer use with Claude 3.5 Sonnet](https://www.anthropic.com/news/3-5-models-and-computer-use) (Anthropic, Oct 22 2024)
- [Introducing deep research](https://openai.com/index/introducing-deep-research/) (OpenAI, Feb 2 2025)
- [AlphaEvolve: A Gemini-powered coding agent for designing advanced algorithms](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) (Google DeepMind, 2025)
