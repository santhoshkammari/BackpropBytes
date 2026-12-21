# Capstone 11 reference solution

One complete answer to the Evidence Desk: a small `desk` package, 30 tests, and a CLI that writes a report, the answer files, the metrics and the index benchmark.

This is for comparison after you have your own numbers. There is more than one correct solution; the rubric is about the reasoning, not matching this file.

## Run it

```bash
cd solution
python ../starter/make_corpus.py --out data
python -m desk.cli --data data --out outputs
```

Needs `numpy`, and `pytest` for the tests. With `uv`:

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Ask one question:

```bash
python -m desk.cli --data data --ask "why was i billed twice after upgrading"
```

## Outputs

```text
outputs/
├── report.md                  every table and the decision
├── data_card.csv              every audit check and its count
├── clean_articles.jsonl       redacted, deduplicated articles
├── graph.json                 article/product/ticket links
├── retrieval_metrics.csv      per query, per policy
├── index_bench.csv            nprobe x int8: recall and latency
├── recommender_metrics.csv    ALS vs popularity, slices
├── threshold_calibration.csv  the abstention sweep on dev
├── answers_extractive.jsonl   one row per test query, per generator
├── answers_template.jsonl
├── answers_bigram.jsonl
├── answer_metrics.csv         the generator comparison
└── bandit.json                regret curves and the best arm per product
```

## Tests

```bash
python -m pytest -q
```

Thirty tests: PII removal, offset round-trips, dedupe winner, audit counts, BM25 order, LSA determinism, RRF agreement, IVF recall and filters, ranker direction, ALS blocks, the guard, bigram determinism, abstention, every metric and the bootstrap sign.

## Module map

| Module | Job |
| - | - |
| `desk/text.py` | normalise, tokenise, stem, sentences with offsets, redact, spellfix |
| `desk/corpus.py` | typed rows, audit, dedupe, chunk, graph |
| `desk/index.py` | BM25, LSA, RRF, IVF (probes, int8, filters) |
| `desk/rank.py` | features, pairwise ranker, ALS |
| `desk/answer.py` | evidence choice, abstention, three generators, one guard |
| `desk/evaluate.py` | recall, MRR, nDCG, bootstrap, slices, kappa |
| `desk/bandit.py` | Thompson sampling replay |
| `desk/cli.py` | the stages and the report |

Generated `data/`, `outputs/` and caches are git-ignored.
