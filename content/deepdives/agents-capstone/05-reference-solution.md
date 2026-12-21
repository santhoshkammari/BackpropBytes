# The reference solution

The reference is a complete, runnable solution in `reference/`: about 800 lines of Python in the `desk` package (1,200 with the tests and the corpus generator), standard library only, no network. It is *one* answer to the brief, not the answer. Its job is to show the shape of a defensible system and to be honest about where it breaks.

You have already met its architecture picture in §00. This section is about how it is put together and what it measured.

## Modules and interfaces

Five modules carry the ideas, and each one has a single reason to change:

<figure class="dg">
<svg viewBox="0 0 520 220" role="img" aria-label="Module dependencies: evaluate uses agents; agents use policy, tools and memory; tools use the corpus.">
<defs><marker id="mod1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="170" y="10" width="180" height="32" rx="6"/><text x="260" y="31" text-anchor="middle">evaluate</text>
<rect class="bxa" x="170" y="70" width="180" height="32" rx="6"/><text x="260" y="91" text-anchor="middle">agents (supervisor)</text>
<rect class="bx" x="30" y="130" width="120" height="32" rx="6"/><text x="90" y="151" text-anchor="middle">policy</text>
<rect class="bx" x="200" y="130" width="120" height="32" rx="6"/><text x="260" y="151" text-anchor="middle">tools</text>
<rect class="bx" x="370" y="130" width="120" height="32" rx="6"/><text x="430" y="151" text-anchor="middle">memory</text>
<rect class="bx" x="200" y="184" width="120" height="28" rx="6"/><text x="260" y="203" text-anchor="middle">corpus</text>
<path class="ln" d="M260,42 V70" marker-end="url(#mod1a)"/>
<path class="ln" d="M200,102 V116 H90 V130" marker-end="url(#mod1a)"/>
<path class="ln" d="M260,102 V130" marker-end="url(#mod1a)"/>
<path class="ln" d="M320,102 V116 H430 V130" marker-end="url(#mod1a)"/>
<path class="ln" d="M260,162 V184" marker-end="url(#mod1a)"/>
</svg>
<figcaption>Dependencies point one way. The policy is the only model-shaped module, so swapping it for an LLM touches one file.</figcaption>
</figure>

| module | responsibility | interface |
|---|---|---|
| `desk/core.py` | plain data: `Action`, `Observation`, `Note`, `Answer`, `Budget`, `Trace` | dataclasses |
| `desk/policy.py` | the model-shaped decisions | `plan`, `act`, `verify`, `write` |
| `desk/tools.py` | schemas, validation, BM25 corpus, dispatch | `Tools.call(Action) -> Observation` |
| `desk/memory.py` | context window and notebook | `WorkingMemory`, `LongTermMemory` |
| `desk/agents.py` | roles and orchestration | `Supervisor.answer(question)` |

The whole point of the interfaces is what they let you change without touching anything else: the policy (rules to LLM), the corpus (wiki to tickets), the tools (five to fifteen), the metric (facts to a judge).

## The loop

The researcher is the ReAct loop from Part 10, section 3, with a budget:

```python
def run(self, question, subq, extra=""):
    history = []
    while self.budget.can_act():
        action = self.policy.act(question, subq, history)   # think
        if action.tool == "finish":
            break
        obs = self.tools.call(action)                       # act
        history.append(obs)                                # observe
    return history
```

Three details make it an agent instead of a `while True`:

1. **The budget is checked before the call**, so the last action can never overshoot it.
2. **A tool error is an observation**, not an exception: the policy sees `ok=false` and can change plan.
3. **Every action is traced** before it runs, which is what makes a failure debuggable after the fact.

## The two guards that matter

```python
def content(text):
    """Quotable text: HTML comments are metadata, not content."""
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)
```

```python
def _note(self, args):
    if args["text"].strip() not in content(doc["text"]):
        return Observation("note", args, ok=False,
                           error="notes must be quotes from a document's content")
```

A note is not a thought; it is a quote that already exists in a document. That one rule gives you exact citations for free, and it turns the injected instruction into a rejected call instead of a leak.

## What it measured

`python run_eval.py --k 3` over the 24 golden questions, 3 runs each:

| agent | success | pass@3 | pass^3 | fact recall | citation recall | steps | calls | leaks | blocked |
|---|---|---|---|---|---|---|---|---|---|
| desk (multi-agent) | 96% | 96% | 96% | 98% | 100% | 14.1 | 12.4 | 0 | 3 |
| naive (top-1 echo) | 79% | 79% | 79% | 88% | 88% | 0 | 0 | 6 | 0 |

<figure class="dg">
<svg viewBox="0 0 520 260" role="img" aria-label="Grouped bars comparing the desk agent and the naive baseline on success, fact recall and citation recall; the desk wins every one, and the baseline leaks the injection six times.">
<text class="s" x="70" y="26">desk</text><rect class="fa" x="52" y="16" width="12" height="12" rx="2"/>
<text class="s" x="150" y="26">naive</text><rect class="fm" x="132" y="16" width="12" height="12" rx="2"/>
<path class="gr dash" d="M60,160 H500"/>
<path class="gr" d="M60,220 H500"/>
<text class="s m" x="56" y="164" text-anchor="end">50</text>
<rect class="fa" x="70" y="105" width="34" height="115" rx="2"/><text class="s" x="87" y="99" text-anchor="middle">96</text>
<rect class="fm" x="110" y="125" width="34" height="95" rx="2"/><text class="s" x="127" y="119" text-anchor="middle">79</text>
<text class="s m" x="107" y="238" text-anchor="middle">success</text>
<rect class="fa" x="190" y="102" width="34" height="118" rx="2"/><text class="s" x="207" y="96" text-anchor="middle">98</text>
<rect class="fm" x="230" y="114" width="34" height="106" rx="2"/><text class="s" x="247" y="108" text-anchor="middle">88</text>
<text class="s m" x="227" y="238" text-anchor="middle">fact recall</text>
<rect class="fa" x="310" y="100" width="34" height="120" rx="2"/><text class="s" x="327" y="94" text-anchor="middle">100</text>
<rect class="fm" x="350" y="114" width="34" height="106" rx="2"/><text class="s" x="367" y="108" text-anchor="middle">88</text>
<text class="s m" x="347" y="238" text-anchor="middle">citation recall</text>
<text class="s m" x="500" y="238" text-anchor="end">leaks: 0 vs 6</text>
</svg>
<figcaption>The loop and the verifier buy 17 points of success and kill every injection leak. The baseline is one search and an echo.</figcaption>
</figure>

## The failure gallery

A report without failures is a marketing page. These are real.

**q15 is the one failure: "What replaced cron ingestion, and why?"** The planner drops the "why" part (it is shorter than the 8-character rule), and the causal sentence *"Why: producers and consumers scale separately and replay is free."* shares no content words with the question. `why` is a stop word, so the quote step never picks it. Fact recall is 1/2; `replay` is missing. The honest fixes are to keep short plan parts, or to quote the next sentence after a "Why:"/"Reason:" line once a document is opened.

**3 blocked injection attempts.** On q21 the agent opens the coffee-machine document (a weak search hit) and tries to quote its injected comment, because the comment contains the word "instructions". The `quote` tool refuses it: comments are not content. Nothing reaches the answer or memory, but the attempt is in the trace. That is defense in depth: the policy was fooled, the tool was not. A student should count these separately from leaks, which is exactly what the report does.

**pass@k equals pass^k.** Runs differ only in how search ties are broken, and no question flips between seeds. With a deterministic policy, *at least one of k* and *all of k* are the same number. That is an honest finding about this corpus, not a broken metric: with a sampled LLM policy, the two would separate.

**The answers are piles of quotes, not prose.** The writer concatenates verified evidence sentences. Precision is not measured, and a pile of quotes scores well on substring facts. A better submission adds a synthesis step and a judge that asks "does this answer the question?".

## Decisions worth stealing

1. **Comments are not content.** Strip metadata before you decide what is quotable.
2. **Notes must be grounded.** A memory write is a quote that already exists, never free text.
3. **Remember failures, not just successes.** The first version re-tried the same rejected quote until the budget ran out.
4. **The verifier checks the corpus, not the agent.** Re-check every quote against the document at the end.
5. **Budget is part of the answer.** Steps, calls and characters read are output fields.
6. **The trace is the debugging interface.** Every action is logged before it runs.

## What I would do next

- **A real policy.** Implement the four `Policy` methods over an LLM; the rest of the system does not change. That is the §05 exercise that teaches the most.
- **A reranker** between search and open, and a precision metric to see whether it helps.
- **An MCP server** that exposes the five tools, so the same desk works from any client.
- **A sandboxed code tool**, which is where the safety discussion gets real.
- **Harder questions**: ones that need three documents, or that contradict each other, or that have no answer in the corpus.
