# Capstone 11 starter: the Evidence Desk corpus

`make_corpus.py` writes the seeded corpus for the Part 11 capstone. It is plain Python, no dependencies, and the same seed writes byte-identical files.

## Run

```bash
python make_corpus.py --out data
```

Options:

- `--seed 11`: change it and you get a different corpus, not a better one.
- `--tickets 500`: the number of ticket rows before planted duplicates.
- `--truth`: print the hidden answer key (article and answer per issue). Do not read it before you have your own numbers.

## What you get

```text
data/
├── articles.jsonl     37 rows: help articles, old copies, policies, noise
├── tickets.jsonl      510 rows: 500 tickets plus 10 planted duplicates
├── clicks.csv         3060 impressions: the old search box's click log
├── eval_queries.jsonl 100 queries: gold articles and sentences, dev/test split
└── meta.json          seed, counts, products
```

The schemas and the planted defects are described in [01. The dataset and the starter](../01-dataset-and-starter.html).

## Rules

- Never edit the files by hand. Fix the reader.
- Keep `data/` out of git.
- Every dropped row is counted somewhere in your report.
- Redact PII before you chunk or index, not only in the answer.
