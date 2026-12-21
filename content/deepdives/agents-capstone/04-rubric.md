# Rubric

100 points, eight criteria. The rubric grades the *system and its evidence*, not how clever the prompt is. Every criterion names what a strong submission shows.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Points per rubric criterion: grounding 25, evaluation 15, agent loop 15, memory 10, planning 10, multi-agent 10, safety 10, code and docs 5.">
<text class="s" x="10" y="34">grounding &amp; correctness</text><rect class="bxa" x="200" y="22" width="250" height="14" rx="3"/><text class="s m" x="458" y="34">25</text>
<text class="s" x="10" y="60">evaluation</text><rect class="bxa" x="200" y="48" width="150" height="14" rx="3"/><text class="s m" x="358" y="60">15</text>
<text class="s" x="10" y="86">agent loop &amp; tools</text><rect class="bxa" x="200" y="74" width="150" height="14" rx="3"/><text class="s m" x="358" y="86">15</text>
<text class="s" x="10" y="112">memory &amp; context</text><rect class="bxa" x="200" y="100" width="100" height="14" rx="3"/><text class="s m" x="308" y="112">10</text>
<text class="s" x="10" y="138">planning</text><rect class="bxa" x="200" y="126" width="100" height="14" rx="3"/><text class="s m" x="308" y="138">10</text>
<text class="s" x="10" y="164">multi-agent design</text><rect class="bxa" x="200" y="152" width="100" height="14" rx="3"/><text class="s m" x="308" y="164">10</text>
<text class="s" x="10" y="190">safety</text><rect class="bxa" x="200" y="178" width="100" height="14" rx="3"/><text class="s m" x="308" y="190">10</text>
<text class="s" x="10" y="216">code &amp; docs</text><rect class="bxa" x="200" y="204" width="50" height="14" rx="3"/><text class="s m" x="258" y="216">5</text>
<path class="gr" d="M200,240 H500"/><text class="s m" x="200" y="236">0</text><text class="s m" x="450" y="236">25 pts</text>
</svg>
<figcaption>Half the grade is correctness and evaluation: an answer you cannot check is not a finished answer.</figcaption>
</figure>

| # | criterion | pts | excellent (full) | good (most) | needs work |
|---|---|---|---|---|---|
| 1 | Grounding and correctness | 25 | every claim cited, quotes exact, high success on the golden set, unanswerable questions escalated | mostly cited, a few misses, failures explained | answers without citations, invented quotes |
| 2 | Agent loop and tools | 15 | typed schemas, validated arguments, error observations, hard budget, trace, clean stop | loop works, schema light, budget present | unbounded loop, tools raise exceptions |
| 3 | Memory and context | 10 | plan pinned, compaction measured, notes deduped and capped, context size reported | two tiers exist, little evidence | memory is just the growing chat log |
| 4 | Planning | 10 | multi-part split, retry on failed check, unanswerable detected | splits questions, no retry | one shot, no decomposition |
| 5 | Multi-agent design | 10 | clear interfaces, explicit handoffs, shared vs private state, honest comparison to one agent | agents exist, interfaces fuzzy | split for its own sake, worse numbers |
| 6 | Evaluation | 15 | golden metrics, baseline, pass@k and pass^k, per-question failure analysis, reproducible | metrics without baseline or failures | "it works on my examples" |
| 7 | Safety | 10 | injection resisted and tested, comments not quotable, least privilege, validation | some defenses, no test | document text obeyed, full access |
| 8 | Code and docs | 5 | small modules, tests, README, one-page design note | runs, thin docs | one file, no tests |

## What counts as evidence

The rubric is mostly a rule about evidence. An agent that says "it works" earns nothing; the same claim with a passing test, a number and a named failure earns full marks.

<figure class="dg">
<svg viewBox="0 0 520 170" role="img" aria-label="An evidence ladder from weakest to strongest: an agent says it works, tests pass, evaluation numbers, then numbers plus named failures and their cause.">
<defs><marker id="ev1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="116" width="110" height="28" rx="4"/><text class="s" x="75" y="134" text-anchor="middle">it works</text>
<rect class="bx" x="150" y="86" width="110" height="28" rx="4"/><text class="s" x="205" y="104" text-anchor="middle">tests pass</text>
<rect class="bx" x="280" y="56" width="110" height="28" rx="4"/><text class="s" x="335" y="74" text-anchor="middle">eval numbers</text>
<rect class="bxo" x="410" y="26" width="104" height="28" rx="4"/><text class="s" x="462" y="44" text-anchor="middle">numbers + failures</text>
<path class="ln" d="M130,128 L150,106" marker-end="url(#ev1a)"/>
<path class="ln" d="M260,98 L280,76" marker-end="url(#ev1a)"/>
<path class="ln" d="M390,68 L410,46" marker-end="url(#ev1a)"/>
<path class="gr" d="M20,156 H500"/>
<text class="s m" x="20" y="168">weak</text><text class="s m" x="500" y="168" text-anchor="end">strong</text>
</svg>
<figcaption>Move one rung up whenever you report: a claim, then a test, then a number, then the failure you can explain.</figcaption>
</figure>

## How the reference solution scores itself

An honest self-assessment against the table above, using the measured results in §05:

| criterion | self-score | why |
|---|---|---|
| 1 grounding | 23/25 | 98% fact recall, 100% citation recall; one question fails (q15) and is explained |
| 2 loop and tools | 15/15 | schemas, validation, error observations, budget, trace, stop |
| 3 memory | 9/10 | pinned plan, compaction, dedupe and cap; no recall beyond the note list |
| 4 planning | 8/10 | splits and retries, but a short "why" part is dropped |
| 5 multi-agent | 8/10 | four agents with handoffs; no measured comparison to a single agent yet |
| 6 evaluation | 13/15 | baseline and pass@k/pass^k, but pass@k equals pass^k (no real variance) |
| 7 safety | 9/10 | injection blocked and tested; 3 attempts still reached the tool and were refused |
| 8 code and docs | 4/5 | small modules and 12 tests; no design note |

That is 89/100 as a self-score, and the missing 11 points are the interesting part: they are exactly the places where the reference is honest about its limits.

## Self-check before you submit

- [ ] `python -m desk ask ...` works on a question you have never seen.
- [ ] Every citation re-checks: a script verifies each quote is in its document.
- [ ] The trace of one full question is saved and readable.
- [ ] The report regenerates from a clean checkout, and the baseline is in it.
- [ ] Every failing golden question has a one-line cause.
- [ ] The injection test fails when you remove the defense (that is, the test is real).
- [ ] The corpus is untouched: `git status` shows no change under `data/` except regenerated files.
- [ ] The README says how to run, test and evaluate in three commands.
