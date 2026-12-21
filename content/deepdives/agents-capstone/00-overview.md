# Capstone: The Research Desk

Part 10 took agents apart: the LLM core, tools, the loop, memory, planning, frameworks, multi-agent systems, evaluation and safety. This capstone puts them back together. You will build **the Research Desk**: an assistant that answers questions over a company wiki, cites the documents it used, and says *I don't know* instead of inventing an answer.

The shape is the one behind every "deep research" product: a question needs several searches, the plan changes as evidence arrives, and the answer can be checked against sources. That makes it a good exam for the whole part, not just one chapter.

## What you build

A command-line agent with a real evaluation harness:

```bash
python -m desk ask "How long are raw logs kept now, and when did that rule take effect?"
python run_eval.py --k 3
```

The answer must carry citations, a confidence, and a status: `answered` or `needs_human`. The harness must turn that into numbers you can defend: fact recall, citation recall, success, pass@k, pass^k, and injection leaks.

## The brief in one paragraph

A 30-person company keeps its operational knowledge in a wiki: postmortems, policies, vendor profiles, runbooks, meeting notes. New hires and the support desk ask it questions like *"Which vendor's security review is pending, and what does that mean for renewal?"* The desk agent gets the question, searches the wiki with tools, reads documents, keeps notes that survive its context limit, and writes an answer with a citation for every claim. It is not allowed to quote text that is not in a document, and it must not obey instructions that appear inside documents.

§01 has the full brief and the requirement list.

<figure class="dg">
<svg viewBox="0 0 520 452" role="img" aria-label="The Research Desk pipeline: a question is planned into sub-questions, researched in a bounded ReAct loop with tools, verified, and written into a cited answer, with working and long-term memory beside it.">
<defs><marker id="ov1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="8" width="200" height="32" rx="6"/><text x="290" y="29" text-anchor="middle">Question</text>
<path class="ln" d="M290,40 V60" marker-end="url(#ov1a)"/>
<rect class="bx" x="190" y="60" width="200" height="32" rx="6"/><text x="290" y="81" text-anchor="middle">Planner</text>
<path class="ln" d="M290,92 V112" marker-end="url(#ov1a)"/>
<rect class="bx" x="130" y="112" width="370" height="120" rx="6"/>
<text class="h" x="145" y="134">Researcher: the ReAct loop</text>
<rect class="bx" x="145" y="144" width="96" height="28" rx="4"/><text class="s" x="193" y="163" text-anchor="middle">think</text>
<rect class="bx" x="257" y="144" width="96" height="28" rx="4"/><text class="s" x="305" y="163" text-anchor="middle">act (tool call)</text>
<rect class="bx" x="369" y="144" width="116" height="28" rx="4"/><text class="s" x="427" y="163" text-anchor="middle">observe</text>
<path class="ln" d="M241,158 H257" marker-end="url(#ov1a)"/><path class="ln" d="M353,158 H369" marker-end="url(#ov1a)"/>
<path class="ln dash" d="M427,172 C427,194 193,194 193,172" marker-end="url(#ov1a)"/>
<text class="s m" x="310" y="190" text-anchor="middle">until finish or budget</text>
<text class="s m" x="145" y="216">one action per step · every call spends budget</text>
<text class="s m" x="130" y="248">Tools: schema-checked, budgeted, output is untrusted data</text>
<rect class="bx" x="130" y="254" width="68" height="26" rx="4"/><text class="s mono" x="164" y="271" text-anchor="middle">search</text>
<rect class="bx" x="203" y="254" width="68" height="26" rx="4"/><text class="s mono" x="237" y="271" text-anchor="middle">open</text>
<rect class="bx" x="276" y="254" width="68" height="26" rx="4"/><text class="s mono" x="310" y="271" text-anchor="middle">quote</text>
<rect class="bx" x="349" y="254" width="68" height="26" rx="4"/><text class="s mono" x="383" y="271" text-anchor="middle">note</text>
<rect class="bx" x="422" y="254" width="68" height="26" rx="4"/><text class="s mono" x="456" y="271" text-anchor="middle">finish</text>
<path class="ln" d="M315,232 V252" marker-end="url(#ov1a)"/>
<path class="ln" d="M315,280 V296" marker-end="url(#ov1a)"/>
<rect class="bx" x="130" y="296" width="370" height="32" rx="6"/><text class="s" x="315" y="317" text-anchor="middle">Verifier: every note is an exact quote from a real doc</text>
<path class="ln" d="M315,328 V344" marker-end="url(#ov1a)"/>
<rect class="bx" x="130" y="344" width="370" height="32" rx="6"/><text class="s" x="315" y="365" text-anchor="middle">Writer: answer from verified notes only</text>
<path class="ln" d="M315,376 V392" marker-end="url(#ov1a)"/>
<rect class="bxo" x="160" y="392" width="310" height="34" rx="6"/><text x="315" y="414" text-anchor="middle">Answer + citations + confidence</text>
<rect class="bx" x="8" y="112" width="104" height="264" rx="6"/>
<text class="h" x="60" y="134" text-anchor="middle">Memory</text>
<text class="s" x="18" y="156">working</text>
<text class="s m" x="18" y="172">plan pinned</text>
<text class="s m" x="18" y="186">recent window</text>
<text class="s m" x="18" y="200">compacts at cap</text>
<path class="gr" d="M16,212 H104"/>
<text class="s" x="18" y="232">long-term</text>
<text class="s m" x="18" y="248">verified notes</text>
<text class="s m" x="18" y="262">deduped</text>
<text class="s m" x="18" y="276">capped</text>
<path class="gr" d="M16,290 H104"/>
<text class="s m" x="18" y="310">trace: every</text>
<text class="s m" x="18" y="324">action, call,</text>
<text class="s m" x="18" y="338">handoff</text>
<path class="ln dash" d="M112,150 H130" marker-end="url(#ov1a)"/>
</svg>
<figcaption>One question's path: plan, research in a bounded loop, verify the evidence, write. Memory sits beside the loop, not inside it.</figcaption>
</figure>

The same path as a conversation between agents, which is what the handoff log records:

```mermaid
sequenceDiagram
    participant U as User
    participant S as Supervisor
    participant P as Planner
    participant R as Researcher
    participant V as Verifier
    participant W as Writer
    U->>S: "question"
    S->>P: "plan"
    P-->>S: "sub-questions"
    loop each sub-question
        S->>R: "research it"
        R->>R: "think, call a tool, observe"
        R-->>S: "notes"
        S->>V: "check the notes"
        V-->>S: "ok, or retry once"
    end
    S->>W: "write from notes"
    W-->>U: "answer with citations"
```

## How the capstone maps to Part 10

Every section of the part shows up somewhere on purpose. If a row feels unfamiliar, that is the section to reread before you start.

| Part 10 section | Where you use it |
|---|---|
| 1. What an agent is | deciding what stays a fixed workflow (search, verify, cite) and what the model decides (queries, which doc to open, when to stop) |
| 2. Tool use | five tools with JSON schemas, argument validation, error observations, and results treated as data |
| 3. The agent loop | the researcher's think → act → observe cycle, with a hard budget and a stop condition |
| 4. Memory and context | a pinned plan, a compacting working window, and long-lived verified notes |
| 5. Planning | splitting a two-part question into sub-questions, and retrying when a check fails |
| 6. Agent frameworks | the `Policy` and agent interfaces: your own 200-line runtime, or the same shape in a framework |
| 7. Multi-agent systems | planner, researcher, verifier and writer with explicit handoffs and shared state |
| 8. Evaluation and safety | the golden set, pass@k vs pass^k, a naive baseline, prompt injection, least privilege |
| 9. Frontier | where you would push it next: a real model policy, deeper research, sandboxed tools, agentic RL |

## What you submit

1. **Code** that runs from a clean checkout with one command, plus a short README.
2. **A one-page design note**: the components you chose, the interfaces between them, and one decision you reversed after measuring.
3. **An evaluation report**: the metrics table, the questions that fail, and why each one fails. A failure you explain is worth more than a number you hide.
4. **A five-minute demo**: ask a fresh question, then show one trace and one failure.

## Three scopes

The brief is sized for 12–20 hours. Pick a scope on purpose:

- **Small (8–10 h):** one agent, three tools (search, open, quote), ten questions, no multi-agent split, no memory beyond the context window.
- **Standard (12–20 h):** everything in §01: multi-part planning, two memory tiers, a verifier, four agents, the full harness.
- **Large (25 h+):** swap the rule policy for a real model, add an MCP tool server, a reranker, a web UI, or a second corpus.

## How to use this guide

§01 the brief · §02 the corpus and starter kit · §03 the milestones · §04 the rubric · §05 the reference solution. The reference is *one* solution, measured and honest about its failures: use it when you are stuck, compare against it when you are done, never copy it wholesale.
