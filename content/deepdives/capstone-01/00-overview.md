# Capstone 01: The A/B Test Autopsy

You are the data scientist. A teammate ran a pricing-page experiment, the product manager already wants to ship the new page, and the exports are messy. Your job is to find out what really happened and to put a decision in front of the team, with numbers they can check.

This is the Part 01 capstone: one project that uses the whole part, from reading text and objects to NumPy, SciPy, pandas, plots and SQL.

## The brief

The company sells a subscription product. The pricing page was tested as A (the old page) and B (the new page): users were assigned 50/50 for four weeks. Three CSV exports came out of the analytics system:

- `events.csv`: every page view, cart and purchase, with a timestamp and a revenue column.
- `users.csv`: one row per assigned user: variant, country, device, signup date.
- `experiments.csv`: the experiment id, its start and end, and the planned split.

The exports are real-world messy: mixed encodings, duplicate rows, a few broken timestamps, missing values, one refund, and some users the export lost. Nothing is on fire; nothing is clean either.

**The deliverable** is a short memo (about one page) that answers four questions:

1. Did the new page change conversion? By how much, with a 95% interval?
2. Did revenue per user change? By how much, with a 95% interval?
3. Where does the effect live: which device, country or buyer group?
4. Can the numbers be trusted at all: is the split sane, is the pipeline losing one arm more than the other, would a fake experiment have "found" an effect?

The memo ends with one decision: `SHIP`, `SHIP TO DESKTOP, HOLD MOBILE`, `KILL`, or `RERUN WITH MORE DATA`.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Four question boxes inside one dashed trust-check frame: conversion, revenue per user, segments, significance. The frame says sample ratio mismatch, A/A splits and rejects come first.">
<text class="h" x="20" y="18">The four questions, wrapped in trust checks</text>
<rect class="bx dash" x="12" y="28" width="456" height="198" rx="8"/>
<text class="s m" x="24" y="48">check first: sample ratio · A/A splits · reject log</text>
<rect class="bxa" x="30" y="60" width="204" height="68" rx="6"/>
<text class="h" x="42" y="84">1. Conversion</text>
<text class="s m" x="42" y="106">did more users buy?</text>
<text class="s m" x="42" y="120">effect + 95% interval</text>
<rect class="bxa" x="246" y="60" width="204" height="68" rx="6"/>
<text class="h" x="258" y="84">2. Revenue</text>
<text class="s m" x="258" y="106">per assigned user,</text>
<text class="s m" x="258" y="120">not per buyer</text>
<rect class="bxa" x="30" y="146" width="204" height="68" rx="6"/>
<text class="h" x="42" y="170">3. Segments</text>
<text class="s m" x="42" y="192">device, country, buyers</text>
<text class="s m" x="42" y="206">where it helped or hurt</text>
<rect class="bxa" x="246" y="146" width="204" height="68" rx="6"/>
<text class="h" x="258" y="170">4. Significance</text>
<text class="s m" x="258" y="192">an interval, not just a p</text>
<text class="s m" x="258" y="206">corrected for many looks</text>
</svg>
<figcaption>The trust checks are the outer frame: if the split or the pipeline is broken, none of the four answers mean anything.</figcaption>
</figure>

## The shape of the work

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Pipeline: three CSV exports go through ingest and cleaning to a per-user table, then to statistics, SQL and figures, and finally into one memo with a decision.">
<defs><marker id="cp00a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="20" width="360" height="40" rx="6"/>
<text class="s mono" x="240" y="45" text-anchor="middle">events.csv · users.csv · experiments.csv</text>
<path class="ln" d="M240,60 V88" marker-end="url(#cp00a)"/>
<rect class="bx" x="120" y="90" width="240" height="40" rx="6"/>
<text class="s" x="240" y="115" text-anchor="middle">ingest: parse rows, log rejects</text>
<path class="ln" d="M240,130 V158" marker-end="url(#cp00a)"/>
<rect class="bx" x="120" y="160" width="240" height="40" rx="6"/>
<text class="s" x="240" y="185" text-anchor="middle">clean: dedupe, window, join users</text>
<path class="ln" d="M240,200 V228" marker-end="url(#cp00a)"/>
<rect class="bx" x="120" y="230" width="240" height="40" rx="6"/>
<text class="s" x="240" y="255" text-anchor="middle">per-user table: one row per assigned user</text>
<path class="ln" d="M240,270 V285 H85 V298" marker-end="url(#cp00a)"/>
<path class="ln" d="M240,270 V298" marker-end="url(#cp00a)"/>
<path class="ln" d="M240,270 V285 H395 V298" marker-end="url(#cp00a)"/>
<rect class="bxo" x="20" y="300" width="130" height="44" rx="6"/>
<text class="s" x="85" y="326" text-anchor="middle">stats + intervals</text>
<rect class="bxo" x="175" y="300" width="130" height="44" rx="6"/>
<text class="s" x="240" y="326" text-anchor="middle">SQLite + SQL</text>
<rect class="bxo" x="330" y="300" width="130" height="44" rx="6"/>
<text class="s" x="395" y="326" text-anchor="middle">figures</text>
<path class="ln" d="M85,344 V398 H118" marker-end="url(#cp00a)"/>
<path class="ln" d="M240,344 V378" marker-end="url(#cp00a)"/>
<path class="ln" d="M395,344 V398 H362" marker-end="url(#cp00a)"/>
<rect class="bxa" x="120" y="380" width="240" height="36" rx="6"/>
<text class="s" x="240" y="403" text-anchor="middle">memo: decision + evidence</text>
</svg>
<figcaption>One pipeline, three exits: the statistics feed the memo, SQL answers the business questions, and the figures show where the effect lives.</figcaption>
</figure>

Every stage is a place where Part 01 skills show up:

| Part 01 area | Where it shows up in this project |
| - | - |
| Language core, text | Reading CSV text, stripping whitespace, parsing timestamps and money, `Enum` for event types |
| Objects & the memory model | Frozen dataclasses for `Event`, `User`, `Experiment`; why a list of 65k small objects is fine but a 4000 x 24000 index matrix is not |
| Functions, decorators, context managers | A `@timed` stage decorator and a `timer` context manager; a `database()` context manager that commits or closes |
| Classes, OOP | `RejectLog`, `QualityReport`, `Metric`, `EventType`; composition instead of a god object |
| Concurrency | The bootstrap batches; reading three files without pretending Python threads make NumPy faster |
| NumPy & the ndarray | Vectorised per-user aggregation, boolean masks, batched bootstrap indices, `np.percentile` |
| Numerics & SciPy | Welford variance, stable `logsumexp`, `symlog`, t / normal / chi-square / Mann-Whitney tests |
| pandas | Categoricals, `merge(validate=...)`, `groupby`, `drop_duplicates`, memory accounting |
| Visualization, SQL & Postgres | The four-panel matplotlib report; SQLite window functions, CTEs and a self-check against pandas |

## How to use this guide

1. **Get the data.** Run `starter/make_data.py` (see [01. The dataset and the starter](01-dataset-and-starter.html)). It is seeded: everyone gets the same files.
2. **Build it in milestones.** [02. Milestones](02-milestones.html) cuts the project into seven steps, each with a done-check. Stop at each check; do not move on with a wrong table.
3. **Grade yourself.** [03. Rubric](03-rubric.html) has 100 points and what a failing answer looks like. A working script with a wrong per-user table should score badly.
4. **Compare only at the end.** [04. The reference solution](04-reference-solution.html) walks through one complete answer, including the defects it found and the decision it reached.

## What you need

Python 3.10 or newer, and `numpy`, `pandas`, `scipy`, `matplotlib`, `pytest` (the `solution/requirements.txt` file lists them). No GPU, no database server: SQLite is in the standard library. Expect about 8 to 12 hours, or two or three evenings.

## Ground rules

- Every number in your memo must come from a script, not from a notebook cell you edited by hand. Re-running must give the same numbers.
- Every row you drop must be counted somewhere with a reason. "I cleaned the data" is not a sentence; "1309 duplicate event rows dropped, 26 of them disagreed on revenue" is.
- Peeking at `solution/` before you finish is allowed, but then it is no longer a test of what you can do. Try the first milestone blind.
