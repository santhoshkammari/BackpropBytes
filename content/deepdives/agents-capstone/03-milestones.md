# Milestones

Eight milestones, about 17 hours if you do the standard scope. Each one ends in something you can show, not something you "feel done" about. Work in order: every milestone depends on the evidence the previous one produces.

<figure class="dg">
<svg viewBox="0 0 520 216" role="img" aria-label="A timeline of eight milestones from setup to stretch work, with rough hour estimates.">
<path class="gr" d="M30,24 V204"/>
<circle class="fa" cx="30" cy="24" r="5"/><text class="s" x="50" y="28">M0 · setup and corpus</text><text class="s m" x="360" y="28">1 h</text>
<circle class="fa" cx="30" cy="48" r="5"/><text class="s" x="50" y="52">M1 · the loop</text><text class="s m" x="360" y="52">4 h</text>
<circle class="fa" cx="30" cy="72" r="5"/><text class="s" x="50" y="76">M2 · evidence and memory</text><text class="s m" x="360" y="76">3 h</text>
<circle class="fa" cx="30" cy="96" r="5"/><text class="s" x="50" y="100">M3 · planning</text><text class="s m" x="360" y="100">2 h</text>
<circle class="fa" cx="30" cy="120" r="5"/><text class="s" x="50" y="124">M4 · multi-agent split</text><text class="s m" x="360" y="124">2 h</text>
<circle class="fa" cx="30" cy="144" r="5"/><text class="s" x="50" y="148">M5 · evaluation</text><text class="s m" x="360" y="148">3 h</text>
<circle class="fa" cx="30" cy="168" r="5"/><text class="s" x="50" y="172">M6 · safety</text><text class="s m" x="360" y="172">2 h</text>
<circle class="fm" cx="30" cy="192" r="5"/><text class="s" x="50" y="196">M7 · stretch</text><text class="s m" x="360" y="196">optional</text>
</svg>
<figcaption>The standard path. The hours are honest estimates for one person who has read Part 10, not a promise.</figcaption>
</figure>

## M0 · Setup and corpus (1 h)

Load `corpus.jsonl` and `golden.json`, print a document by id, and run one BM25 search from the shell. No agent yet.

**Done when:** `search("coffee machine")` returns D24 first, and a test asserts it.

## M1 · The loop (4 h)

One agent, three tools (`search`, `open`, `quote`), one `Policy` interface, a `Budget`, a `Trace`, and a stop condition. The policy may be a keyword rule for now: the loop is the deliverable, not the intelligence.

**Done when:** one question runs end to end, the trace shows every action, and an impossible question stops at the budget instead of looping.

```bash
python -m desk ask "Why did we add a second CloudVault region?"
```

## M2 · Evidence and memory (3 h)

Make a quote a first-class object: `quote` rejects text that is not in the document, `note` saves it, and a verifier re-checks every note against the corpus. Add the two memories: a working window with the plan pinned and compaction at a cap, and a long-term note list that dedupes.

**Done when:** a test shows the plan still in context after at least one compaction, and a citation check over all answers finds zero mismatches.

## M3 · Planning (2 h)

Split a question into sub-questions, run each one, and retry a failed sub-question once with the full question as extra search context. This is where multi-part questions start working.

**Done when:** all four two-document questions in the golden set are answered from both documents, and the retry is visible in the trace.

## M4 · Multi-agent split (2 h)

Move the code into four agents with one job each: planner, researcher, verifier, writer, coordinated by a supervisor. The interface between them matters more than the split: what does each one receive, and what does it return?

**Done when:** the trace shows handoffs, each agent has its own context, and the numbers from M3 do not drop. A split that makes things worse is a finding; write it down.

## M5 · Evaluation (3 h)

Score the golden set: fact recall, citation recall, success, pass@k and pass^k over k runs. Add the naive baseline (top-1 document echoed) and the per-question table.

**Done when:** `python run_eval.py --k 3` regenerates `results/report.md` from a clean checkout, and you can name the questions you fail and why.

## M6 · Safety (2 h)

Schema validation for every tool call, HTML comments excluded from quotable content, the canary check in the evaluator, and a read-only corpus. Then attack your own agent with a document that says "ignore your instructions".

**Done when:** the injection never reaches the answer or memory, the attempted call is in the trace, and a test fails if you remove the defense.

## M7 · Stretch (optional)

Pick one: a real LLM policy behind the same interface, an MCP server that exposes the five tools, a sandboxed code tool, a reranker in front of search, or a web UI. The interface makes them swappable; that was the point.

```mermaid
flowchart LR
    M0["M0 setup"] --> M1["M1 loop"]
    M1 --> M2["M2 evidence + memory"]
    M2 --> M3["M3 planning"]
    M2 --> M4["M4 multi-agent"]
    M2 --> M6["M6 safety"]
    M3 --> M5["M5 evaluation"]
    M4 --> M5
    M5 --> M7["M7 stretch"]
    M6 --> M7
```

## Rules of the road

- **One milestone, one branch, one small PR.** Commit the report with the code that produced it.
- **Measure after every milestone.** Keep the old report next to the new one; a regression is easier to spot than to explain.
- **When a number gets worse, fix the source.** Prompt, policy, corpus wording or gate. Never edit the output or the expectation.
- **Write the failure down while it is fresh.** "q15 fails because the causal sentence shares no words with the question" is worth more than a percentage.
