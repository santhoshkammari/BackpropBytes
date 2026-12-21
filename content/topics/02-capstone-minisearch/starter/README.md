# The starter repo

A skeleton of `minisearch` with the public shape in place. The test suite next door
(`../tests`) is the spec: every test names the behaviour you must build.

## Run

```bash
cd content/topics/02-capstone-minisearch
PYTHONPATH=starter python3 -m unittest discover -s tests      # your code
PYTHONPATH=solution python3 -m unittest discover -s tests     # the reference
```

The first run fails with `NotImplementedError`. That is the starting line, not a bug.

## What is given

- `tokenize.py` - the one tokenizer both the index and the query parser use.
- `cli.py` - the command line, so you can search from a shell as soon as `Engine` works.
- `index.py` - `Document` and `read_docs` (the data format is fixed).
- `engine.py` - `Hit` and the public `Engine` API.
- Every other module: signatures, docstrings, and `TODO Mx` markers.

## What you write

| Module | Milestone | What it does |
|---|---|---|
| `ops.py` | M2 | set operations on sorted posting lists |
| `index.py` | M1 | inverted index, positions, lengths, dates, tags |
| `query.py` | M2 | lexer, shunting-yard parser, postfix evaluation |
| `rank.py` | M3 | BM25, top-k heap, snippet window |
| `autocomplete.py` | M4 | trie suggestions, banded edit distance |
| `cache.py` | M4 | LRU cache |
| `bloom.py` | M5 | Bloom filter |
| `metrics.py` | M5 | sliding-window max, reservoir sampling |
| `engine.py` | M2-M5 | wire it all together |

## Rules

- Python 3.10+, standard library only for `minisearch/`.
- Docstrings state the complexity of each function. If you cannot write it, you are not done.
- Do not edit the tests to make them pass. Add new tests for edge cases you find.
