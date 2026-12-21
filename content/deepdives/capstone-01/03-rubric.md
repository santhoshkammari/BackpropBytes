# 03. Rubric

100 points. Grade the artifact, not the effort: a script that runs but produces a wrong per-user table should lose most of its points.

| Band | What it means |
| - | - |
| 90 to 100 | Ship-ready. A reviewer could hand the memo to a VP without edits. |
| 75 to 89 | Solid. One weak area, everything else defensible. |
| 60 to 74 | It runs, but a reviewer would ask for a rerun before trusting it. |
| below 60 | Not done. The numbers or the reasoning cannot be trusted. |

## Where the points go

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Bar chart of the rubric groups: data handling 30 points, statistics 25, segments and SQL 20, report and memo 20, code and tests 5.">
<text class="h" x="20" y="24">100 points, by group</text>
<text class="s" x="20" y="60">data handling</text>
<rect class="bxa" x="170" y="46" width="260" height="18"/>
<text class="s" x="438" y="60">30</text>
<text class="s" x="20" y="96">statistics</text>
<rect class="bxa" x="170" y="82" width="217" height="18"/>
<text class="s" x="395" y="96">25</text>
<text class="s" x="20" y="132">segments + SQL</text>
<rect class="bxo" x="170" y="118" width="173" height="18"/>
<text class="s" x="351" y="132">20</text>
<text class="s" x="20" y="168">report + memo</text>
<rect class="bxo" x="170" y="154" width="173" height="18"/>
<text class="s" x="351" y="168">20</text>
<text class="s" x="20" y="204">code + tests</text>
<rect class="bx" x="170" y="190" width="43" height="18"/>
<text class="s" x="221" y="204">5</text>
</svg>
<figcaption>Half the points are in the data: if the per-user table or the reject log is wrong, the statistics on top cannot save it.</figcaption>
</figure>

## The nine criteria

### 1. Data handling: encodings, rejects, dedupe, window, join (15)

**Excellent.** BOM and latin-1 handled; every rejected row has a reason and a count; duplicates deduped by id with conflicts counted; the window comes from `experiments.csv`; orphans are counted before they are dropped.

**Fails.** Crashes on one encoding, silently drops rows, dedupes by whole row, keeps out-of-window events.

### 2. Per-user table (15)

**Excellent.** One row per assigned user, zeros included; A + B = total; revenue reconciles with the kept purchases.

**Fails.** Only buyers, duplicated users, revenue that does not add up.

### 3. Metrics and uncertainty (15)

**Excellent.** Point estimate and 95% interval for conversion and revenue; the interval method is named and justified; the bootstrap is seeded; Welford and `logsumexp` are correct.

**Fails.** A bare p-value, no interval, an unseeded bootstrap, variance from `E[x^2] - E[x]^2` on huge values.

### 4. Trust checks (10)

**Excellent.** SRM against the planned split, A/A false-positive rate, reject log reviewed for arm imbalance, all before interpreting anything.

**Fails.** None at all, or run after the fact and only the passing ones reported.

### 5. Segments and multiple comparisons (10)

**Excellent.** Per-device (and one more cut) lift with intervals, a correction applied, "not significant" said when it is true.

**Fails.** Five uncorrected p-values, and the best one called a win.

### 6. SQL (10)

**Excellent.** Four queries that answer business questions, window functions, a CTE, results cross-checked against pandas.

**Fails.** `SELECT *`, no aggregation, answers that disagree with the analysis.

### 7. Figures (5)

**Excellent.** Four panels, labelled axes, readable at 400 px, intervals drawn, saved from code.

**Fails.** Default matplotlib, unreadable labels, screenshots of a notebook.

### 8. Memo and decision (15)

**Excellent.** Decision first; headline table with intervals; trust checks; segments; what would change your mind; next steps. Every number traceable.

**Fails.** A decision that contradicts the table, no uncertainty, story before evidence.

### 9. Code and tests (5)

**Excellent.** Small modules, named functions, at least one test per module, a deterministic rerun.

**Fails.** One 600-line script, no tests, outputs that differ between runs.

## Fatal errors

These cap the score at 50, however nice the rest is:

- Revenue computed per buyer instead of per assigned user.
- Events outside the experiment window kept (or the window never applied).
- Duplicates resolved by dropping whole identical rows only, so conflicting ids survive.
- A headline decision made from a point estimate with no interval.
- Segments reported as wins without a multiple-comparison correction.
- A memo decision that the memo's own table does not support.

The mirror image also counts: an interval so wide it includes zero, presented as "significant" because the p-value was 0.049.

## Grade yourself

1. Can I regenerate the data and rerun everything in one command each? (part of #9)
2. Does `parsed + rejected == lines` hold for both CSVs? (#1)
3. Does revenue in the per-user table equal revenue of kept purchases? (#2)
4. Do I have an interval for both headline metrics, and is the point estimate inside it? (#3)
5. Would a deliberately broken split fail my SRM check? Did I try it? (#4)
6. Did any segment change sign after the correction? Did I say so? (#5)
7. Does my SQL conversion table equal the pandas one? (#6)
8. Is my figure readable on a phone? (#7)
9. Can I point to the output row behind every number in the memo? (#8)
10. Does a fresh rerun produce byte-identical outputs? (#9)

Ten yeses is a 90+. Anything else: fix the weakest one first, then regrade.

Ready to compare answers? [04. The reference solution](04-reference-solution.html).
