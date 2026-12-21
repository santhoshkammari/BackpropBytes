# Capstone 01 reference solution

One complete answer to the A/B test autopsy: a small `abtest` package, twelve tests, and a CLI that writes a memo, a figure, metrics, quality logs and SQL results.

This is for comparison after you have your own numbers. There is more than one correct solution; the rubric is about the reasoning, not matching this file.

## Run it

```bash
cd solution
python ../starter/make_data.py --out data
python -m abtest.cli --data data --out outputs
```

Needs `numpy`, `pandas`, `scipy`, `matplotlib`. With `uv`:

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## Outputs

```text
outputs/
├── memo.md                  the decision and the evidence
├── report.png               four panels
├── per_user.csv             one row per assigned user
├── metrics.csv              headline metrics with intervals
├── segments.csv             per-device lift, raw and BH-adjusted p
├── quality.csv              every cleaning check and its count
├── rejects.csv              rows refused at ingest, by reason
├── stats.json               the tests and the trust checks
└── sql/
    ├── conversion_by_device.csv
    ├── daily_running_revenue.csv
    ├── top_buyers.csv
    └── daily_change.csv
```

## Tests

```bash
python -m pytest -q
```

Twelve tests: encodings and malformed rows, dedupe conflicts, zero-event users, Welford, `logsumexp`, seeded bootstrap, Wilson/Newcombe, two-proportion z, Benjamini-Hochberg, A/A rate, and SQL against pandas.

## Module map

| Module | Job |
| - | - |
| `schema.py` | frozen dataclasses for the parsed rows |
| `io.py` | encoding-tolerant readers, reject log |
| `clean.py` | dedupe, window, join, quality report, per-user table |
| `metrics.py` | Welford, logsumexp, batched bootstrap, Wilson, Newcombe |
| `stats.py` | Welch, two-proportion z, Mann-Whitney, SRM, BH, A/A |
| `store.py` | SQLite load and four window-function queries |
| `viz.py` | the four-panel figure |
| `pipeline.py` | stages, timing, memo, decision rule |
| `cli.py` | command line |

Generated `data/`, `outputs/` and caches are git-ignored.
