# 04. The reference solution

The complete answer lives in `content/deepdives/capstone-01/solution/`: a small package, twelve tests, and a CLI that writes the memo, the figure, the metrics and the SQL results. Read it only after your own numbers exist.

```bash
cd solution
python ../starter/make_data.py --out data
python -m abtest.cli --data data --out outputs
python -m pytest -q
```

## The package

```text
solution/
├── abtest/
│   ├── schema.py
│   ├── io.py
│   ├── clean.py
│   ├── metrics.py
│   ├── stats.py
│   ├── store.py
│   ├── viz.py
│   ├── pipeline.py
│   └── cli.py
├── tests/
│   ├── test_io_clean.py
│   ├── test_metrics_stats.py
│   └── test_store.py
└── requirements.txt
```

| Module | Job |
| - | - |
| `schema.py` | frozen dataclasses: `Event`, `User`, `Experiment`, `EventType` |
| `io.py` | encoding-tolerant readers, `RejectLog` |
| `clean.py` | dedupe, window, join, `QualityReport`, per-user table |
| `metrics.py` | Welford, `logsumexp`, batched bootstrap, Wilson, Newcombe |
| `stats.py` | Welch, two-prop z, Mann-Whitney, SRM, BH, A/A splits |
| `store.py` | SQLite load and four window-function queries |
| `viz.py` | the four-panel figure |
| `pipeline.py` | stages, timing decorator, memo, decision rule |
| `cli.py` | argparse entry point |

About 1,000 lines of library code and 170 of tests. The point is not the size; it is that each module has one job and a test that would fail if the job were done wrong.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Layers: data modules schema, io and clean; inference modules metrics and stats; output modules store and viz. All feed the pipeline, which feeds the CLI.">
<defs><marker id="cp04a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="15" y="20" width="140" height="64" rx="6"/>
<text class="h" x="85" y="42" text-anchor="middle">data</text>
<text class="s" x="85" y="62" text-anchor="middle">schema → io</text>
<text class="s" x="85" y="76" text-anchor="middle">→ clean</text>
<rect class="bxa" x="170" y="20" width="140" height="64" rx="6"/>
<text class="h" x="240" y="42" text-anchor="middle">inference</text>
<text class="s" x="240" y="62" text-anchor="middle">metrics</text>
<text class="s" x="240" y="76" text-anchor="middle">→ stats</text>
<rect class="bxa" x="325" y="20" width="140" height="64" rx="6"/>
<text class="h" x="395" y="42" text-anchor="middle">outputs</text>
<text class="s" x="395" y="62" text-anchor="middle">store (SQLite)</text>
<text class="s" x="395" y="76" text-anchor="middle">viz (figure)</text>
<path class="ln" d="M85,84 V128" marker-end="url(#cp04a)"/>
<path class="ln" d="M240,84 V128" marker-end="url(#cp04a)"/>
<path class="ln" d="M395,84 V128" marker-end="url(#cp04a)"/>
<rect class="bxo" x="90" y="130" width="300" height="44" rx="6"/>
<text class="s" x="240" y="156" text-anchor="middle">pipeline: run, memo, decision rule</text>
<path class="ln" d="M240,174 V208" marker-end="url(#cp04a)"/>
<rect class="bx" x="165" y="210" width="150" height="40" rx="6"/>
<text class="s mono" x="240" y="235" text-anchor="middle">cli.py</text>
</svg>
<figcaption>Three layers with one orchestrator: data in, inference, outputs out. The CLI knows nothing about statistics.</figcaption>
</figure>

## What it found in the exports

Two stages, two logs. **Ingest** refused 14 rows: 12 impossible timestamps (`2026-02-30 25:61:00`) and 2 rows with the wrong number of fields. **Cleaning** dropped or flagged the rest, each with a count:

| What | Rows | What the solution does |
| - | -: | - |
| duplicate event rows | 1,309 | keep the latest row per `event_id` |
| duplicate ids that disagreed on revenue | 26 | keep the latest, count the conflict |
| events outside the experiment window | 24 | drop after counting |
| events from users not in `users.csv` | 28 | count, then drop in the join |
| events from users with no variant | 73 | count, then drop |
| purchase rows with empty revenue | 19 | parse as 0.0 and count them |
| purchase rows with negative revenue (refund) | 1 | keep: a refund is real money |
| users with no variant | 25 | keep the row, exclude from the analysis |
| users with an unparsed signup date | 1 | keep the user, date is NaT |
| users with a missing country | ~1,200 | keep as `(unknown)` |

A reject log is not a trash can. Each line has to say why, and the memo has to show the total. The one thing the log must never hide is an imbalance: if B lost twice as many events as A, the result is a pipeline bug, not a finding.

## The choices worth defending

- **The per-user table is intent-to-treat.** Every assigned user is a row, with zeros for non-buyers. Dropping zeros would turn "revenue per user" into "revenue per buyer" and inflate both arms (and their difference).
- **Decode at the edge.** `utf-8-sig` first (it strips the BOM), `latin-1` only as a last resort because it never fails. After that, all code works with `str`, never bytes.
- **Bad rows do not kill the run.** A parse error becomes a log line; a structurally wrong file raises `DataQualityError` and stops the run. The difference: one bad row is data, a bad header is a broken pipeline.
- **Intervals, not just p-values.** Conversion uses a two-proportion z-test with a Newcombe score interval; revenue uses Welch's t-test with a seeded user-level bootstrap. A p-value answers "could this be noise"; the interval answers "how big could it be", which is the question the business has.
- **Bootstrap in batches.** A `(4000, 24000)` integer index matrix is ~800 MB. Drawing 500 rows at a time and keeping only the 4000 means keeps it small.
- **Welford and `logsumexp`.** `E[x^2] - E[x]^2` cancels catastrophically on large values; `log(sum(exp(x)))` overflows for `x = 1000`. Both have one-pass stable versions, ten lines each.
- **Segments get a correction.** Three device tests (more if you add country) are three chances to be fooled; Benjamini-Hochberg keeps the expected share of false discoveries at 5%.

## The answer

| Metric | A | B | Diff [95% CI] |
| - | -: | -: | - |
| conversion | 7.37% | 8.51% | +1.14 pp [+0.46, +1.83] |
| revenue per user | 3.224 | 5.082 | +1.858 [-0.362, +5.572] |

| Device | A | B | Diff [95% CI] |
| - | -: | -: | - |
| desktop (13,242) | 7.74% | 11.27% | +3.53 pp [+2.54, +4.53] |
| mobile (9,552) | 6.93% | 4.95% | −1.98 pp [−2.93, −1.03] |
| tablet (1,181) | 6.69% | 6.19% | −0.50 pp [−3.36, +2.33] |

After the Benjamini-Hochberg correction, desktop and mobile are still significant (p below 0.001) and tablet is not (p = 0.73).

Trust checks: sample-ratio mismatch p = 0.995 (fine), A/A false-positive rate 0.4% over 1000 splits of arm A (fine). Order value among buyers: Mann-Whitney p = 0.73, no evidence the order size changed.

**Decision: `SHIP TO DESKTOP, HOLD MOBILE`.** Conversion is up, revenue per user is not significantly up (whales), and the mobile segment is significantly worse. Shipping B everywhere would hurt phone users.

## How close the solution gets to the truth

The generator knows the real probabilities. Run `python make_data.py --out data --truth` and compare:

<details><summary>The truth (open only after your own numbers)</summary>

```text
A: users 11997  conversion 7.39%  revenue/user   2.958
B: users 12003  conversion 8.55%  revenue/user   3.464
desktop  A 7.75%  B 11.32%
mobile   A 6.97%  B  4.97%
tablet   A 6.69%  B  6.34%
```

Conversion is recovered almost exactly (7.37 vs 7.39, 8.51 vs 8.55) and every segment lands within a tenth of a point. Revenue per user is another story: the true difference is +0.51, the estimate is +1.86, because a handful of whale orders landed in B. The 95% interval [-0.36, +5.57] still covers the truth, which is exactly why the interval, not the point estimate, is the deliverable.

</details>

This is the lesson of the whole capstone: the pipeline can be correct and the mean still unstable, because the mean of a heavy tail is unstable.

## Tests

Twelve tests, one idea each:

- `test_io_clean.py`: BOM and latin-1 are read; malformed rows are logged while good rows survive; duplicates keep the latest and count the conflict; users with no events still get a row with zeros.
- `test_metrics_stats.py`: Welford matches NumPy; `logsumexp` survives huge values; the bootstrap is seeded and centred; Wilson and Newcombe match known values; the two-proportion z matches a hand calculation; BH matches known adjusted p-values; A/A lands near 5%.
- `test_store.py`: the SQL answers agree with pandas on the same table, running revenue is monotone, top buyers are deterministic.

Run them with the pinned environment; old SciPy and new NumPy do not mix (`numpy.dtype size changed`).

## What it leaves out, on purpose

- **CUPED.** Pre-experiment spend as a covariate would shrink the revenue interval. The data has a signup date but no pre-period spend; a real version would.
- **Sequential testing.** The product manager peeked, which inflates false positives. An always-valid interval or a fixed horizon would handle it.
- **Winsorising or modelling revenue.** A zero-inflated lognormal or a trimmed mean would be more stable than the raw mean, at the cost of explaining what the number means.
- **Postgres.** SQLite is enough here, and the window functions (`SUM() OVER`, `LAG()`, `ROW_NUMBER()`) transfer unchanged.

Each is a good extension: pick one, write the paragraph, see whether the decision changes.

## What the project teaches

1. Most of the work is making the table trustworthy. The statistics are the easy part.
2. The interval is the honest part of a number. A point estimate without one is a story.
3. The headline can hide two opposite segments. Always cut once before deciding.
4. Check the split and the losses before you read the effect. A broken pipeline can manufacture any result.
5. SQL and pandas must agree. When they do not, one of them is wrong, and you do not know which.
