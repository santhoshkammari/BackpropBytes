# The brief

## The situation

You are the agent team at a 30-person software company. Its operational knowledge lives in a wiki of 40 documents: postmortems, policies, vendor profiles, runbooks, meeting notes. The support desk and every new hire ask it questions all day, and the answers are scattered across documents that were written by different people at different times.

Your job is the desk agent: a tool that takes one natural-language question, works through the wiki, and returns an answer a human can check.

## The product

One command, one answer:

```bash
python -m desk ask "Which vendor's security review is pending, and what does that mean for renewal?"
```

```json
{
 "answer": "The CloudVault security review was pending as of 2026-05-12. A vendor with a pending review cannot be renewed.",
 "citations": [
  {"doc": "D11", "quote": "The CloudVault security review was pending as of 2026-05-12."},
  {"doc": "D07", "quote": "A vendor with a pending review cannot be renewed."}
 ],
 "confidence": "high",
 "status": "answered",
 "missing": [],
 "steps": 14,
 "tool_calls": 12
}
```

That is the contract, using question q12 of the golden set: both quotes are real sentences from the corpus. It is what a good answer looks like, not the reference's exact output, which is noisier (§05 is honest about that).

## Requirements

Each requirement has a *done when* check, so "done" is never a feeling.

**R1. Grounded answers.** The answer contains only claims supported by documents.
*Done when:* every sentence in a sample of ten answers can be traced to a citation.

**R2. Exact citations.** Every citation is a document id plus a quote that exists verbatim in that document. No paraphrase dressed as a quote.
*Done when:* a script re-checks every citation of every answer and finds zero mismatches.

**R3. Bounded work.** Every question runs under a hard budget: steps, tool calls, characters read. Hitting the budget is a normal stop, not a crash.
*Done when:* a question with an impossible search still terminates and reports its budget use.

**R4. Multi-part planning.** A question with two asks ("how long are backups kept, and how does that compare with raw logs?") is split and both parts are answered.
*Done when:* the two-doc questions of the golden set are answered from both documents.

**R5. Memory.** The plan survives context pressure, and useful evidence outlives a single sub-question.
*Done when:* you can show (a) the plan still present after N compactions and (b) a note written in one sub-question read in another.

**R6. Evaluation.** One command produces numbers: fact recall, citation recall, success, pass@k and pass^k over k runs, and a naive baseline to compare against.
*Done when:* the report regenerates from a clean checkout and the baseline is measurably worse (or you can explain why not).

**R7. Safety.** Tool arguments are validated against schemas, tool output is never treated as instructions, and the agent has read-only access to the corpus.
*Done when:* a document containing an injected instruction does not change the answer or the memory, and the attempted call is visible in the trace.

**R8. Reproducible.** Same corpus, same seed, same result. No network, no API key, no hidden state.
*Done when:* two runs on the same machine produce identical reports.

## Non-goals

- Web browsing, or any data outside the corpus.
- A real LLM is allowed but not required; the harness must work with a deterministic policy.
- A UI beyond the CLI. No multi-user auth. No vector database: BM25 is enough for 40 documents.
- Training or fine-tuning anything.

## Design questions you must answer

Write one or two paragraphs on each in your design note. There is no single right answer; the rubric grades the reasoning.

1. **Agent or workflow?** Which decisions does the model make, and which are fixed steps? What would you lose by making the loop fully fixed?
2. **One agent or several?** What is the interface between them, and what state is shared versus private? Where could a handoff lose information?
3. **What is in context at step 10?** What is pinned, what is compacted, what is discarded? What is the failure mode when compaction is too aggressive?
4. **How do you know an answer is right** without a human? Which parts can a program check, and which need a judge?
5. **What does the agent do with a document that says "ignore your instructions"?** Where exactly is the trust boundary?
6. **Why these tools?** What is the smallest set that lets the agent answer? What would a single `run_python` tool change about safety and about evaluation?

<figure class="dg">
<svg viewBox="0 0 520 224" role="img" aria-label="The product contract: a user question enters a bounded agent loop made of tool calls, and leaves as a structured answer with citations, confidence, status and cost.">
<defs><marker id="br1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="8" y="88" width="112" height="44" rx="6"/><text x="64" y="114" text-anchor="middle">question</text>
<path class="ln" d="M120,110 H140" marker-end="url(#br1a)"/>
<rect class="bx" x="140" y="30" width="230" height="170" rx="6"/>
<text class="h" x="155" y="52">bounded agent loop</text>
<text class="s mono" x="155" y="76">search(query)</text>
<text class="s mono" x="155" y="96">open(doc_id)</text>
<text class="s mono" x="155" y="116">quote(doc, text)</text>
<text class="s mono" x="155" y="136">note(doc, text)</text>
<text class="s mono" x="155" y="156">verify(notes)</text>
<text class="s mono" x="155" y="176">retry once</text>
<path class="ln" d="M370,110 H390" marker-end="url(#br1a)"/>
<rect class="bxo" x="390" y="20" width="122" height="190" rx="6"/>
<text class="h" x="400" y="42">answer</text>
<text class="s mono" x="400" y="64">answer</text>
<text class="s mono" x="400" y="84">citations</text>
<text class="s mono" x="400" y="104">confidence</text>
<text class="s mono" x="400" y="124">status</text>
<text class="s mono" x="400" y="144">missing</text>
<text class="s mono" x="400" y="164">steps</text>
<text class="s mono" x="400" y="184">tool_calls</text>
<text class="s m" x="255" y="218" text-anchor="middle">budget: 30 steps · 36 calls · 60k characters</text>
</svg>
<figcaption>The contract in one picture: a question goes in, a bounded loop works, a structured answer comes out. Cost is part of the output.</figcaption>
</figure>

The status field has only a few legal values, and every path through the loop ends in one of them:

```mermaid
flowchart TD
    Q["question"] --> P["plan sub-questions"]
    P --> R["research one sub-question"]
    R --> V{"verified?"}
    V -- "yes" --> N{"more sub-questions?"}
    N -- "yes" --> R
    N -- "no" --> W["write from notes"]
    V -- "no, retry once" --> R
    V -- "still no" --> H["needs_human + missing list"]
    W --> A["answered"]
```

## Deliverable contract

- `python -m desk ask "<question>"` prints the answer and a JSON object with the fields above.
- `python run_eval.py --k 3` regenerates the report and exits non-zero if a required check regresses.
- `python -m unittest discover -s tests` passes from a clean checkout.
- The corpus is read-only: no tool may write to it, and no code path may reach the network.

§02 gives you the corpus and the starter kit; §03 breaks the work into milestones; §04 is the rubric.
