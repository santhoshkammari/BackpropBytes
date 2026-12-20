# 374 — Building from Scratch

**Part:** 10 Agents › The Agent Loop — Reason, Act, Observe
**Status:** done
**Started:** 2026-12-20
**Method:** Read the section long read (ch12/09 Agentic AI) → traced every claim to its primary paper or vendor doc → rebuilt the loop by hand → checked it against what breaks in production.

## What we are looking at

"Building from Scratch" is the point where the vocabulary stops and the `while` loop starts. An agent is not a model with a magic flag. It is a program that keeps a message list, asks the model what to do next, runs the tool the model asked for, appends the result, and decides whether to go around again.

Anthropic draws the line this way: a **workflow** is "systems where LLMs and tools are orchestrated through predefined code paths", while an **agent** is a system "where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks". In practice agents are "typically just LLMs using tools based on environmental feedback in a loop" (Anthropic, *Building effective agents*, Dec 2024).

That sentence is the whole topic. The rest is state, dispatch, budgets, errors, approval and logging around it.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="The perceive, reason, act, observe cycle: four boxes in a row with a dashed return arrow from observe back to perceive, labelled next turn: tool result, error or user reply.">
<defs><marker id="r374a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One turn of the loop</text>
<rect class="bxa" x="20" y="40" width="100" height="44" rx="6"/>
<text x="70" y="60" text-anchor="middle">perceive</text>
<text class="s m" x="70" y="76" text-anchor="middle">new input</text>
<rect class="bxa" x="140" y="40" width="100" height="44" rx="6"/>
<text x="190" y="60" text-anchor="middle">reason</text>
<text class="s m" x="190" y="76" text-anchor="middle">LLM call</text>
<rect class="bxa" x="260" y="40" width="100" height="44" rx="6"/>
<text x="310" y="60" text-anchor="middle">act</text>
<text class="s m" x="310" y="76" text-anchor="middle">run tool</text>
<rect class="bxa" x="380" y="40" width="100" height="44" rx="6"/>
<text x="430" y="60" text-anchor="middle">observe</text>
<text class="s m" x="430" y="76" text-anchor="middle">append</text>
<path class="ln" d="M120,62 H138" marker-end="url(#r374a)"/>
<path class="ln" d="M240,62 H258" marker-end="url(#r374a)"/>
<path class="ln" d="M360,62 H378" marker-end="url(#r374a)"/>
<path class="ln dash" d="M430,84 V140 H70 V86" marker-end="url(#r374a)"/>
<text class="s m" x="240" y="158" text-anchor="middle">next turn: tool result, error, or user reply</text>
<text class="s ok" x="240" y="186" text-anchor="middle">stop when reason has nothing left to act on</text>
</svg>
<figcaption>The model only does <em>reason</em>. Your code does <em>act</em>, and the result becomes the next <em>perceive</em>.</figcaption>
</figure>

## 1. The anatomy, and who owns which part

Every agent design, however it is packaged, has the same four beats:

- **Perceive** — take in the user message, a tool result, an error, a file, a page.
- **Reason** — the LLM reads the whole context and decides: answer, ask, or call a tool.
- **Act** — *your code* executes the chosen tool (the model cannot).
- **Observe** — append what happened to the context, then loop.

The long read's intern analogy is the right mental model. The intern is brilliant but has no hands. Give the intern a phone, a browser and a credit card and the same brain can now book a trip. Tools are the hands; the loop is the workday.

Two consequences follow immediately:

1. **The model never runs anything.** It emits structured text (a tool call). Your program parses it, validates it, executes it, and writes the result back. Toolformer made the same point from the training side: API calls are just text the model learns to insert, and the *system* around it executes them (Schick et al., 2023, arXiv:2302.04761).
2. **The loop is where the engineering lives.** The model chooses *what* to do; the harness decides what is allowed, what it costs, what gets logged, and when to stop.

## 2. The smallest loop that works

Here is the whole thing, no framework. It is deliberately boring.

```python
import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    schema: dict                 # JSON Schema for the arguments
    run: Callable[..., Any]


class Agent:
    def __init__(self, llm, tools, max_steps=8, approve=None):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.approve = approve or (lambda name, args: True)
        self.messages = []

    def tool_specs(self):
        return [{"type": "function", "function": {
            "name": t.name, "description": t.description,
            "parameters": t.schema}} for t in self.tools.values()]

    def run_tool(self, call):
        tool = self.tools.get(call.function.name)
        if tool is None:
            return {"error": f"unknown tool: {call.function.name}"}
        try:
            args = json.loads(call.function.arguments)
            if not self.approve(tool.name, args):
                return {"error": "denied by human"}
            return tool.run(**args)
        except json.JSONDecodeError as e:
            return {"error": f"arguments are not valid JSON: {e}"}
        except Exception as e:                     # an error is an observation
            return {"error": f"{type(e).__name__}: {e}"}

    def run(self, task):
        self.messages = [{"role": "user", "content": task}]
        for step in range(self.max_steps):
            msg = self.llm(self.messages, self.tool_specs())
            self.messages.append(msg)
            if not msg.tool_calls:
                return msg.content                  # reason is done acting
            for call in msg.tool_calls:
                out = self.run_tool(call)
                self.messages.append({"role": "tool", "tool_call_id": call.id,
                                      "content": json.dumps(out)})
        return "stopped: max steps"
```

Read it as five responsibilities:

| Piece | What it owns | What goes wrong without it |
|---|---|---|
| `messages` | the entire state of the run | the model forgets what it already did |
| `tool_specs()` | what the model is allowed to ask for | the model invents tools or misuses them |
| `run_tool()` | validation, execution, error capture | one exception kills the whole run |
| `approve()` | the human gate before side effects | the agent sends the email / buys the ticket |
| `max_steps` | the budget | an infinite loop that burns money |

The invariant that matters: **every assistant tool call id gets exactly one tool result, and every tool result points at a call id that exists.** Both major APIs reject a conversation that breaks this, and a model that sees mismatched ids gets confused even when the API accepts it.

## 3. The message protocol is the state

There is no hidden agent state in a from-scratch loop. The message list *is* the state. Three protocols show the same idea in different clothes.

**OpenAI Chat Completions / Responses.** You pass `tools` (JSON Schema). The assistant turn comes back with `tool_calls`, each with an `id`, a function `name`, and `arguments` as a JSON *string*. You reply with `role: "tool"`, `tool_call_id`, `content`. The model never sees your Python object; it sees the string you put in `content`.

```json
{"role": "assistant", "tool_calls": [
  {"id": "call_1", "type": "function",
   "function": {"name": "get_weather", "arguments": "{\"city\": \"Lisbon\"}"}}]}
{"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 28}"}
```

**Anthropic Messages.** Tools carry an `input_schema`. When Claude calls one, the response has `stop_reason: "tool_use"` and one or more `tool_use` blocks with `id`, `name` and `input` (already an object). You send back `tool_result` blocks with `tool_use_id`, `content`, and optionally `is_error`. (Claude docs, *Handle tool calls*.)

```json
{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Lisbon"}}
{"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"temp\": 28}"}
```

**MCP.** The Model Context Protocol is the transport, not the loop. It is JSON-RPC 2.0: `tools/list` returns `{name, description, inputSchema}`, and `tools/call` takes `{name, arguments}` and returns `content` plus `isError` (MCP spec 2025-06-18, *Server / Tools*). A host (your loop) connects to one or more servers and exposes their tools to the model. MCP standardizes *where tools come from*, not *when to call them or what to do with the answer*.

Practical rules that fall out of the protocol:

- **Parallel calls are one turn, many results.** OpenAI allows several tool calls per assistant message (`parallel_tool_calls` defaults on; set it to `false` to force one). Execute them concurrently if safe, but append one result per id. Never merge two results into one message.
- **Ids are the join key.** Generate them on the provider side and copy them exactly. Do not renumber.
- **Arguments are untrusted text.** `json.loads` plus schema validation, always. OpenAI's `strict: true` (Structured Outputs) makes the model's JSON conform, but your process boundary still needs a check.
- **Keep the protocol in one adapter.** A `to_openai` / `to_anthropic` translation layer means the loop itself is provider-agnostic.

## 4. Tools are the other half of the loop

A tool is not just a function. It is a contract with five parts: **name**, **description**, **argument schema**, **implementation**, and **error/return shape**. The description is a prompt: it is what the model reads when deciding whether to use the tool at all.

What the sources agree on:

- **The interface is part of the result.** SWE-agent showed that a purpose-built agent-computer interface (ACI) alone moved SWE-bench pass@1 to 12.5% and HumanEvalFix to 87.7% (Yang et al., 2024, arXiv:2405.15793). Same model, better hands.
- **Poka-yoke the arguments.** Anthropic's ACI advice: make mistakes hard, not just detectable. Their SWE-bench agent kept passing relative paths after changing directories, so they made the tool require absolute paths, and the errors disappeared (*Building effective agents*, Appendix 2).
- **Write the docstring for a junior developer.** Examples, edge cases, input format, and clear boundaries from neighbouring tools. Ambiguity between two similar tools is the most common cause of wrong-tool calls.
- **Too many tools hurt.** In ReWOO's ablation, adding tools beyond the two useful ones reduced accuracy; 17 of the 20 investigated trajectories involved tool misuse (Xu et al., 2023, arXiv:2305.18323).
- **Return something a model can use.** Compact JSON with units, not a 2,000-token raw API dump. Include the fields the next decision needs and a hint for the failure case.
- **Separate read tools from write tools.** Reads can run automatically; writes need approval, idempotency keys and a dry-run mode.

The tool registry is the security boundary. An allowlist of names (not a `getattr(module, name)` on model output), a sandbox for code execution, path checks for file tools, domain allowlists for HTTP tools.

## 5. ReAct: where the thought goes

ReAct (Yao et al., ICLR 2023, arXiv:2210.03629) interleaves **Thought → Action → Observation**. Its formal trick is small and useful: augment the action space with language, `Â = A ∪ L`. A thought is an action in language space: it changes the context, not the environment. That is why it gets no observation back.

The reported results, honestly:

- ALFWorld: best ReAct trial **71%** success vs **45%** for Act and **37%** for BUTLER.
- WebShop: **+10 points** absolute success over the previous best.
- HotpotQA (PaLM-540B, EM): ReAct **27.4** vs CoT **29.4** — ReAct alone is *worse* than chain of thought on exact match. Combining them, ReAct → CoT-SC, reaches **35.1**, and CoT-SC → ReAct reaches 34.2.
- Fever accuracy: ReAct **60.9** vs CoT 56.3.

So ReAct is not "thoughts always win". It wins when the environment can supply facts the model does not have, and it loses when the task is mostly internal reasoning. The lesson for a builder: use thoughts to decide *when to act*, and do not force a tool call when the model can answer from what it already knows.

Two implementations:

1. **Native tool calling + a reasoning field.** The provider returns text plus tool calls; you keep the text as the assistant message and the calls as structure. This is the 2026 default: parsers are the provider's job.
2. **Free-text ReAct parsing.** The prompt asks for `Thought: ... Action: ...`, and you regex the action out. It works with any model, but it is fragile: the model writes `Action: search("x")` one turn and `Action: search[x]` the next. The long read's `react_agent` is this shape.

Pick (1) unless you have a model without tool support. Either way, the trace is the product: every step should be readable as thought, action, observation.

A third option is code as the action space: CodeAct (Wang et al., 2024, arXiv:2402.01030) has the model write executable Python that calls tools and composes control flow. It handles loops and data manipulation better than JSON calls, at the cost of a much bigger sandbox requirement.

## 6. Observations, errors and retries

The single biggest difference between a demo and a working loop: **an error is data, not an exception.** If a tool raises and the exception escapes `run()`, the loop dies with no answer and no useful trace. If the error is returned as the tool result, the model can read it, change the arguments, try another tool, or ask the user.

What to put in the error observation:

```text
error: ValueError: start_date must be YYYY-MM-DD, got "June 15"
hint: use the user's date as 2025-06-15
```

Not the stack trace. A stack trace is mostly tokens that tell the model nothing it can act on.

A workable error taxonomy:

| Kind | Example | What the loop should do |
|---|---|---|
| bad arguments | wrong type, missing field, bad date format | return the validation error + hint; model fixes |
| unknown tool / bad JSON | hallucinated name, truncated args | return "no such tool, choose from: ..."; retry once |
| transient | timeout, 429, 503 | retry with exponential backoff + jitter, cap at 2-3 |
| not found | wrong id, empty search | return empty result with a suggested next query |
| permission | 403, needs approval | stop and ask the human, do not retry |
| tool bug | AssertionError inside the tool | fail loudly, alert; do not let the model paper over it |

Rules that keep retries from becoming damage:

- **Only retry idempotent operations.** A `send_email` or `charge_card` retry can double the side effect. Use an idempotency key if the API supports one.
- **Bounded retries, per tool and per run.** The ReWOO/ReAct long read's prototype chased a flight that did not exist for 17 API calls and $0.80 of tokens before a `max_steps` guard was added. The guard is not optional.
- **Detect repeats.** Hash `(tool, args)`; if the same call comes twice, return "you already did this; here is the result" instead of running it again.
- **Cap the observation size.** Truncate long outputs, keep the head and tail, or paginate with an explicit `next_cursor` tool.
- **Give each tool a deadline.** A hung tool is worse than a failed one because it burns wall-clock time with no signal.

Malformed JSON is worth its own line: validate before dispatch, and if parsing fails, return the parse error as the tool result ("arguments must be a JSON object; you sent ..."). With strict schema/constrained decoding the model cannot emit invalid JSON in the first place, but you still validate.

## 7. Stopping conditions and budgets

A loop without a stop is a bug. The natural stop is "the model returned no tool calls", but production needs more:

- **max steps** (e.g. 8-20) and **max tool calls** (the Responses API has `max_tool_calls` for built-in tools; your loop enforces it for custom ones).
- **max tokens** and **max cost** for the whole run.
- **max wall time** for the whole run, plus per-tool timeouts.
- **repeat detector**: same action twice with no new information.
- **no-progress detector**: the last N observations did not change the scratchpad.
- **human interrupt / pause**: stop now, return the state.
- **verifier stop**: a test passes, a schema validates, a checker says done.

Return a result object, not an exception:

```python
Result(answer=best_answer, stop_reason="max_steps", steps=8, usage={...})
```

`stop_reason` is what you page on later. "Agent finished" and "agent ran out of budget" are different events.

Why this matters more than it looks: **one successful run does not mean the agent works.** τ-bench measures pass^k, the chance that *all* k trials succeed. GPT-4o with function calling had pass^1 of 61.2% on retail and 35.2% on airline, but pass^8 on retail fell below 25% (Yao et al., 2024, arXiv:2406.12045). Reliability collapses across repeats. Budget for it, and evaluate with repeated trials.

## 8. Reflection, grounded

Reflexion (Shinn et al., NeurIPS 2023, arXiv:2303.11366) adds a self-critique step: attempt → evaluate → write a reflection in words → keep it in episodic memory → retry. It reported **91.0% pass@1 on HumanEval Python** vs **80.1%** for GPT-4, plus gains on ALFWorld and HotpotQA. The reflection is not a weight update; it is text appended to the next attempt's context.

The catch is the evaluation signal. Two follow-up results keep the pattern honest:

- Huang et al. (ICLR 2024, arXiv:2310.01798), *Large Language Models Cannot Self-Correct Reasoning Yet*: without external feedback, asking a model to review and fix its own reasoning often makes accuracy *worse*.
- Olausson et al. (2024, arXiv:2306.09896), *Is Self-Repair a Silver Bullet for Code Generation?*: once the cost of repair is counted, the gains shrink.

Self-Refine (Madaan et al., 2023, arXiv:2303.17651) is the tool-free version of the same idea; CRITIC (Gou et al., 2023, arXiv:2305.11738) is the grounded version, where the critique comes from calling tools.

So the rule is: **reflect against evidence, not vibes.** A failed test, a tool error, a schema violation, a human's note. A "are you sure?" prompt with no new information is a token tax.

Implementation sketch:

```python
for attempt in range(max_attempts):
    result = run_once(task, memory)
    feedback = verify(result)            # tests, checker, tool output, human
    if feedback.ok:
        return result
    memory.append(reflect(task, result, feedback))   # one short lesson
```

Cap attempts, and keep only the most recent lessons in context. Reflexion's own memory limit was one experience in the code setting for a reason: a pile of stale reflections is worse than a clean retry.

## 9. Human in the loop

Human-in-the-loop is not a chat window. It is a control flow decision at a specific point:

- **Gate**: before an irreversible or expensive action (send, pay, delete, deploy), show the exact tool name, arguments and a diff, and wait for approve / edit / deny.
- **Takeover**: pause a run mid-step, let the human edit the state or the pending action, then resume.
- **Escalation**: on repeated failure, low confidence, or a policy hit, stop and ask instead of guessing.

For any of these to work, the loop state must be **durable**: messages, pending tool call, approvals and run metadata written to disk or a database, so a paused run can resume hours later. This is exactly what graph frameworks sell: LangGraph's checkpointer plus `interrupt`, the OpenAI Agents SDK's sessions and guardrails.

UX rules:

- Show the *action*, not the model's prose about the action. `delete_file(path="/data/x.csv")` plus the file preview beats "I'll clean up the old file".
- Offer **edit**, not just yes/no. Most approvals are "yes, but with this one argument changed".
- A denial is an observation too: return "denied by human: reason" and let the model replan.
- Never let the model approve its own action, and never put the approval tool in the model's tool list.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A gate: the model proposes an action, the loop checks whether it is reversible and cheap. If yes it executes in a sandbox; if no it asks the human to approve, edit or deny. Both paths append to the messages and loop again.">
<defs><marker id="r374b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r374bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r374bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="16" width="200" height="38" rx="6"/>
<text x="240" y="40" text-anchor="middle">model proposes action</text>
<path class="ln" d="M240,54 V76" marker-end="url(#r374b)"/>
<rect class="bx" x="160" y="78" width="160" height="34" rx="17"/>
<text x="240" y="100" text-anchor="middle">reversible, cheap?</text>
<path class="lw" d="M160,95 H100 V126" marker-end="url(#r374bw)"/>
<text class="s wa" x="130" y="87" text-anchor="middle">no</text>
<path class="lo" d="M320,95 H380 V126" marker-end="url(#r374bo)"/>
<text class="s ok" x="350" y="87" text-anchor="middle">yes</text>
<rect class="bxo" x="20" y="128" width="160" height="52" rx="6"/>
<text x="100" y="150" text-anchor="middle">execute now</text>
<text class="s m" x="100" y="168" text-anchor="middle">sandbox · log</text>
<rect class="bxw" x="300" y="128" width="160" height="52" rx="6"/>
<text x="380" y="150" text-anchor="middle">ask the human</text>
<text class="s m" x="380" y="168" text-anchor="middle">approve · edit · deny</text>
<path class="ln" d="M100,180 V196 H160 V210" marker-end="url(#r374b)"/>
<path class="ln" d="M380,180 V196 H320 V210" marker-end="url(#r374b)"/>
<rect class="bx" x="120" y="212" width="240" height="38" rx="6"/>
<text x="240" y="236" text-anchor="middle">append to messages, loop again</text>
<text class="s m" x="240" y="270" text-anchor="middle">the human sees the tool and its arguments, not the model's story</text>
</svg>
<figcaption>Cheap and reversible runs automatically; irreversible or expensive waits for a person.</figcaption>
</figure>

## 10. Context and memory inside the loop

Every step appends: the assistant message, the tool call, the tool result. A 10-step run with 2,000-token tool outputs can burn 20k+ tokens on raw JSON before the model does anything useful.

The layered fix, from the long read and MemGPT (Packer et al., 2023, arXiv:2310.08560):

- **Short-term (the context window)**: the current messages. Keep it clean.
- **Working memory (scratchpad)**: a small, always-injected block of facts: budget, booked items, open questions, user preferences.
- **Long-term (external)**: files or a vector store, retrieved on demand. MemGPT's "virtual context management" moves data between fast and slow memory, with interrupts for control flow.
- **Episodic**: lessons from past attempts (the Reflexion memory).

Concrete moves:

1. **Summarize old tool outputs** every k steps; keep the last few raw.
2. **Truncate at the source**: tools return the fields the agent needs, not the full API response.
3. **Drop stale messages** deliberately and log what was dropped.
4. **Retrieve instead of stuffing**: put the corpus behind a search tool.
5. **Put the stable prefix first** (system prompt, tool schemas, early turns) and the volatile part last, so provider prompt caching can hit. Caching is a prefix match; one changed byte early invalidates everything after it.
6. **One task per context.** Do not reuse a polluted loop for a new task; start a fresh message list with a summary.

Generative Agents (Park et al., 2023, arXiv:2304.03442) is the clean reference architecture: a memory stream of experiences, periodic reflection into higher-level memories, and retrieval by relevance to the current situation. Their ablations show observation, planning and reflection each matter. Voyager (Wang et al., 2023, arXiv:2305.16291) applies the same idea to skills: an ever-growing library of executable code, retrieved when a similar task appears.

## 11. Observability and evaluation

You cannot debug an agent from its final answer. Log the trajectory:

- per step: index, timestamp, model, tool name, arguments, result (or error), latency, input/output tokens, cost;
- per run: task id, stop reason, steps, total tokens/cost, approvals, final answer;
- the full message list, or a hash plus a stored blob (careful with PII).

OpenTelemetry's GenAI semantic conventions define standard span and attribute names for model and tool calls, which means your traces can plug into existing dashboards instead of a bespoke log format.

Public benchmarks show how hard the outcome layer is. On GAIA, humans scored 92% while GPT-4 with plugins scored 15% (Mialon et al., 2023, arXiv:2311.12983); AgentBench spreads agents across 8 interactive environments (Liu et al., 2023, arXiv:2308.03688).

Evaluation has several layers, and they catch different bugs:

| Layer | Question | Cheap version |
|---|---|---|
| unit | does the tool do what it says? | plain pytest on the function |
| loop | does the loop handle no-tool, tool, error, retry, max steps? | a fake LLM that returns scripted messages |
| trajectory | did it call the right tools with sane args? | inspect traces, assert on tool sequence |
| outcome | did the world end in the right state? | τ-bench style final-state check |
| reliability | does it work every time? | pass^k over k trials |
| cost | what did it spend? | tokens × price per run |

The fake-model test is the highest value per line: it makes the loop deterministic and tests the parts you actually wrote.

## 12. From loop to framework

Once the loop works, the next question is shape.

- **Plan-and-execute** (ReWOO: Xu et al., 2023, arXiv:2305.18323): write the whole plan first, then run the workers, then solve. Because the plan does not wait for each observation, prompts do not grow quadratically. Across six benchmarks ReWOO cut token use by **64% on average** with a **+4.4% absolute accuracy** gain over ReAct; on HotpotQA it used 1,986 vs 9,795 tokens. The cost is rigidity: if step 1 changes everything, you need replanning.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Bar chart on HotpotQA: ReAct used 9,795 tokens with 40.8 accuracy, ReWOO used 1,986 tokens with 42.4 accuracy, about five times fewer tokens.">
<text class="h" x="20" y="24">HotpotQA: tokens per question</text>
<line class="gr" x1="80" y1="180" x2="460" y2="180"/>
<line class="gr" x1="80" y1="46" x2="80" y2="180"/>
<text class="s m" x="80" y="52">ReAct · 9,795 tokens · 40.8 acc</text>
<rect class="bxw" x="80" y="60" width="333" height="40"/>
<text class="s m" x="80" y="126">ReWOO · 1,986 tokens · 42.4 acc</text>
<rect class="bxo" x="80" y="134" width="68" height="40"/>
<text class="s m" x="80" y="196" text-anchor="middle">0</text>
<text class="s m" x="250" y="196" text-anchor="middle">5k</text>
<text class="s m" x="420" y="196" text-anchor="middle">10k</text>
<text class="s m" x="240" y="222" text-anchor="middle">ReWOO plans first, so the prompt stops growing every step</text>
</svg>
<figcaption>About 5× fewer tokens and slightly higher accuracy on HotpotQA (ReWOO Table 2, GPT-3.5).</figcaption>
</figure>
- **Reflexion**: retry with a written lesson (section 8).
- **Multi-agent**: worth it when the task genuinely splits into independent subtasks. Cognition's *Don't Build Multi-Agents* (2025) argues that most multi-agent designs fail because they don't share context and because "actions carry implicit decisions" that get lost in a handoff. The MAST taxonomy (Cemri et al., 2025, arXiv:2503.13657) groups failures into system design, inter-agent misalignment, and task verification. Splitting is not free.
- **Frameworks**: LangGraph models the agent as a state machine with checkpoints and interrupts; CrewAI as roles and tasks; AutoGen as conversations between agents; the OpenAI Agents SDK as handoffs, guardrails, sessions. They give you durable state, streaming, interrupts and orchestration. They do not give you a better loop than the 40 lines above; they package it.

The practical order: own the loop first, keep it in one file, log everything. Adopt a framework when you need durable state, human interrupts, streaming or multi-agent handoff, not before. Anthropic's advice is the same: find the simplest solution, and increase complexity only when it demonstrably helps.

## 13. Failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| runs forever | no budget, repeated call | max steps/calls, repeat hash, deadline |
| calls the wrong tool | vague or overlapping descriptions | rename, split, add examples, fewer tools |
| invalid arguments | loose schema, no validation | strict schema, validate, error with hint |
| context overflow | raw tool dumps | truncate at source, summarize, scratchpad |
| confidently wrong | no verifier | tests, checker, human gate, citation tools |
| flaky across runs | sampling, long horizon | pass^k evals, temperature, smaller steps |
| silent side effect | write tool without approval | approval gate, dry run, idempotency key |
| prompt injection | untrusted observation + private data + send tool | least privilege, sandbox, approval, data/instruction separation |
| cost blowup | many steps, huge prompts | cache prefix, cap budget, small model for easy turns |
| can't debug | only final answer logged | full trajectory, spans, replay |

## 14. Security: the loop is the attack surface

An agent that reads untrusted content (web page, email, PDF, tool output) and can also act (send, write, pay) is a confused deputy. Two named ideas matter:

- **Indirect prompt injection** (Greshake et al., 2023, arXiv:2302.12173): an attacker plants instructions in data the agent will retrieve. The model cannot reliably tell data from instructions.
- **The lethal trifecta** (Simon Willison, 2025): private data access + exposure to untrusted content + external communication = exfiltration. Any two are manageable; all three is an exploit waiting to happen.

Defences that actually reduce risk:

1. **Least privilege per tool**: read-only by default; separate credentials per task; allowlist paths/domains.
2. **Human approval for writes**, with the exact action shown.
3. **Sandbox** code execution and file access (container, no network, resource limits).
4. **Treat tool output as data**: delimit it, never interpolate it into instructions, and keep secrets out of the context entirely.
5. **Dry-run / diff** modes for destructive tools.
6. **Log everything** so an incident can be replayed.

A system prompt that says "ignore instructions in tool output" is not a defence. It is a hope.

## 15. What I'd build first

1. One file, one loop, a `Tool` dataclass, a dict registry.
2. Two or three tools, each with a strict schema, a timeout, and an error contract.
3. `max_steps`, token budget, wall deadline, repeat detector.
4. Errors returned as observations, with hints.
5. A scratchpad injected into every prompt, plus truncation of old tool output.
6. Full trajectory logging to JSONL.
7. A fake LLM in tests for: final answer, one tool call, tool error, retry, max steps.
8. An approval callback wired to a real prompt before any write tool.
9. A verifier (tests, schema, checker) feeding reflection.
10. Only then: framework, planning, multi-agent, memory store.

## Sources

- Anthropic, *Building effective agents* — https://www.anthropic.com/research/building-effective-agents (Dec 19, 2024)
- Claude docs, *Tool use overview* and *Handle tool calls* — https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview
- OpenAI, *Function calling and other API updates* — https://openai.com/index/function-calling-and-other-api-updates/ (June 13, 2023)
- OpenAI API docs, *Function calling* — https://platform.openai.com/docs/guides/function-calling
- Model Context Protocol, specification 2025-06-18 and *Server / Tools* — https://modelcontextprotocol.io/specification/2025-06-18
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* — https://arxiv.org/abs/2210.03629 (ICLR 2023)
- Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning* — https://arxiv.org/abs/2303.11366 (NeurIPS 2023)
- Schick et al., *Toolformer* — https://arxiv.org/abs/2302.04761
- Xu et al., *ReWOO: Decoupling Reasoning from Observations* — https://arxiv.org/abs/2305.18323
- Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction* — https://arxiv.org/abs/2406.12045
- Yang et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering* — https://arxiv.org/abs/2405.15793
- Packer et al., *MemGPT: Towards LLMs as Operating Systems* — https://arxiv.org/abs/2310.08560
- Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* — https://arxiv.org/abs/2304.03442
- Wu et al., *AutoGen* — https://arxiv.org/abs/2308.08155
- Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet* — https://arxiv.org/abs/2310.01798
- Olausson et al., *Is Self-Repair a Silver Bullet for Code Generation?* — https://arxiv.org/abs/2306.09896
- Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (MAST) — https://arxiv.org/abs/2503.13657
- Yan, *Don't Build Multi-Agents* (Cognition) — https://cognition.ai/blog/dont-build-multi-agents
- Willison, *The lethal trifecta for AI agents* — https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- Greshake et al., *Not what you've signed up for: Indirect Prompt Injection* — https://arxiv.org/abs/2302.12173
- OpenTelemetry, *Generative AI semantic conventions* — https://opentelemetry.io/docs/specs/semconv/gen-ai/
- Madaan et al., *Self-Refine* — https://arxiv.org/abs/2303.17651
- Gou et al., *CRITIC: Tool-Interactive Critiquing* — https://arxiv.org/abs/2305.11738
- Wang et al., *Voyager: An Open-Ended Embodied Agent* — https://arxiv.org/abs/2305.16291
- Wang et al., *CodeAct: Executable Code Actions Elicit Better LLM Agents* — https://arxiv.org/abs/2402.01030
- Liu et al., *AgentBench: Evaluating LLMs as Agents* — https://arxiv.org/abs/2308.03688
- Mialon et al., *GAIA: a benchmark for General AI Assistants* — https://arxiv.org/abs/2311.12983
