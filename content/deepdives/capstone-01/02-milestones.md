# 02. Milestones

Eight steps, about 12 hours in total. Each one ends with a check you can run. Do not start the next step while the check fails: later numbers are built on earlier tables, and a wrong table gives confident nonsense.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Eight milestones on a vertical timeline: setup, ingest, clean and per-user, metrics, trust checks, segments and SQL, report and memo, review and tests.">
<path class="gr" d="M40,24 V314"/>
<rect class="bx" x="28" y="24" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="41" text-anchor="middle">0</text>
<text class="s" x="66" y="41">setup and skeleton</text>
<text class="s m" x="460" y="41" text-anchor="end">1 h</text>
<rect class="bxa" x="28" y="62" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="79" text-anchor="middle">1</text>
<text class="s" x="66" y="79">ingest and reject log</text>
<text class="s m" x="460" y="79" text-anchor="end">1.5 h</text>
<rect class="bxa" x="28" y="100" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="117" text-anchor="middle">2</text>
<text class="s" x="66" y="117">clean and per-user table</text>
<text class="s m" x="460" y="117" text-anchor="end">2 h</text>
<rect class="bxa" x="28" y="138" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="155" text-anchor="middle">3</text>
<text class="s" x="66" y="155">headline metrics and intervals</text>
<text class="s m" x="460" y="155" text-anchor="end">2 h</text>
<rect class="bxa" x="28" y="176" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="193" text-anchor="middle">4</text>
<text class="s" x="66" y="193">trust checks</text>
<text class="s m" x="460" y="193" text-anchor="end">1 h</text>
<rect class="bxa" x="28" y="214" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="231" text-anchor="middle">5</text>
<text class="s" x="66" y="231">segments, corrections, SQL</text>
<text class="s m" x="460" y="231" text-anchor="end">1.5 h</text>
<rect class="bxa" x="28" y="252" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="269" text-anchor="middle">6</text>
<text class="s" x="66" y="269">figures, memo, decision</text>
<text class="s m" x="460" y="269" text-anchor="end">2 h</text>
<rect class="bxo" x="28" y="290" width="24" height="24" rx="4"/>
<text class="s mono" x="40" y="307" text-anchor="middle">7</text>
<text class="s" x="66" y="307">review, tests, package</text>
<text class="s m" x="460" y="307" text-anchor="end">1 h</text>
</svg>
<figcaption>The order matters: ingest before cleaning, cleaning before metrics, metrics before trust checks, trust before interpretation.</figcaption>
</figure>

## M0: Setup and skeleton (1 h)

**Build.** Generate the data. Create a package `abtest/` with `pipeline.py`, a `cli.py` and an empty test folder. Pin the requirements. Add a `.gitignore` for `data/`, `outputs/` and caches.

**Done check.**

```bash
python make_data.py --out data
python -m abtest.cli --data data
python -m pytest -q
```

The CLI runs and exits 0, and pytest collects, even with 0 tests.

**Trap.** Starting with the statistics. You cannot test an estimator before you can load a row.

## M1: Ingest and reject log (1.5 h)

**Build.** A reader that decodes the two encodings, parses every row into typed objects (`Event`, `User`, `Experiment`, an `EventType` enum), and sends bad rows to a reject log with line number and reason. Money and timestamps are parsed here, once.

**Done check.**

- On the full files: `parsed + rejected == data lines` for both CSVs.
- Run it twice: identical counts.
- No traceback on any row of the real file. Break one row on purpose in a copy: it lands in the log, the rest still parse.

**Trap.** `float("")` raising in the middle of a 65k-row loop, or a bad row shifting the columns of the next one. Reject whole rows, never patch them silently.

## M2: Clean and the per-user table (2 h)

**Build.** Dedupe events by id (count conflicts), filter to the experiment window (count what leaves), left-join users with an indicator (count orphans and unassigned), normalise device case and missing country. Then aggregate: one row per assigned user with revenue, orders and converted, zeros included.

**Done check.** These are assertions, not eyeballing:

- one row per `user_id`, no duplicates;
- `len(per_user) == assigned users`, and `A + B == total`;
- `per_user.revenue.sum() == kept purchase events revenue.sum()`;
- no event outside the window, no event whose user is missing;
- the quality report has a number for every check you ran.

**Trap.** Dropping users with no purchases. That quietly changes "revenue per user" into "revenue per buyer" and inflates both arms.

## M3: Headline metrics and intervals (2 h)

**Build.** Conversion: a two-proportion z-test and a Newcombe interval. Revenue per user: Welch's t-test and a seeded user-level bootstrap. Order value among buyers: Mann-Whitney. Implement Welford's mean/variance and a stable `logsumexp` yourself before you call the library.

**Done check.**

- Compare against a slow, obvious implementation on 100 rows (a loop with a calculator-level formula). They must agree to 1e-9.
- The point estimate is inside its own interval, always.
- Two runs with the same seed give identical bootstrap arrays.

**Trap.** Bootstrapping rows instead of users, or forgetting that `p` is not the probability that B is better. Write the sentence you would say out loud next to each number.

## M4: Trust checks (1 h)

**Build.** Sample-ratio check: chi-square of A/B counts against the planned 50/50. A/A check: split arm A in half many times and count how often a t-test at 5% says "significant". Review the reject log: does it lose one arm more than the other?

**Done check.**

- SRM p is not tiny on the real data; then edit a copy of `users.csv` to 55/45 and watch it fail.
- A/A rate is roughly 5% (anywhere from 1% to 10% with a few hundred splits is fine).
- Every rejected-row reason has a count and an example.

**Trap.** Running these after the analysis and only reporting the ones that pass. Run them first, put them first in the memo.

## M5: Segments, corrections, SQL (1.5 h)

**Build.** Conversion lift per device (and one more cut of your choice), with a Benjamini-Hochberg correction across the segments. Load the clean tables into SQLite and answer four business questions in SQL: conversion by variant and device, daily running revenue, top buyers per arm, day-over-day change.

**Done check.**

- The SQL conversion table equals `pandas.groupby` on the same table (join on keys, compare with a tolerance).
- Running revenue is monotone within each arm.
- Top buyers: exactly the first N by revenue, ties broken deterministically.
- With the BH correction applied, at least one segment's conclusion is honestly labelled "not significant".

**Trap.** Reading "mobile is significant" from an uncorrected p-value after looking at five segments. Corrections are cheap; do them.

## M6: Figures, memo, decision (2 h)

**Build.** One four-panel figure: conversion with intervals, order-value distribution, cumulative revenue from SQL, segment lift as a dot-and-interval plot. One memo: decision at the top, headline table, trust checks, segment table, "what would change my mind", next steps.

**Done check.**

- Every number in the memo appears in a CSV or JSON output; grep for it.
- The decision rule is written down and the data actually satisfies it (`if mobile CI is below 0 and conversion is up: ship desktop only`).
- The figure is readable at 400 px wide: no clipped labels, no 8 px text.

**Trap.** Writing the memo first and bending the analysis to fit it. Write the decision rule before you look at the segments.

## M7: Review, tests, package (1 h)

**Build.** At least one test per module: a BOM/latin-1 read, a dedupe conflict, a bootstrap seed, a known BH value, a SQL-vs-pandas check. A README with the run command. Remove generated files from the tree.

**Done check.**

```bash
rm -rf /tmp/repro && cp -r . /tmp/repro
cd /tmp/repro
rm -rf data outputs
python make_data.py --out data
python -m abtest.cli --data data --out outputs
diff -r outputs /path/to/your/first/outputs
python -m pytest -q
```

**Trap.** "It works on my machine, with my data." Regenerate in a fresh folder and diff the outputs.

## Definition of done

- ☐ One command regenerates the data; one command runs the analysis.
- ☐ Every dropped row is counted, with a reason.
- ☐ Conversion and revenue have a point estimate and a 95% interval.
- ☐ The split and the pipeline passed a trust check before the numbers were read.
- ☐ Segments are corrected for multiple comparisons.
- ☐ Four SQL questions answered and cross-checked against pandas.
- ☐ One figure, one memo, one explicit decision.
- ☐ Tests pass, and a fresh rerun gives byte-identical outputs.

Then grade it: [03. Rubric](03-rubric.html).
