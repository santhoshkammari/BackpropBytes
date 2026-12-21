# Reference solution

The full implementation of `minisearch`. Same tests as the starter, all green:

```bash
cd content/topics/02-capstone-minisearch
PYTHONPATH=solution python3 -m unittest discover -s tests -v
PYTHONPATH=solution python3 bench.py                          # 30 docs
PYTHONPATH=solution python3 bench.py --corpus /tmp/big.jsonl  # after make_corpus.py --n 100000
```

## Modules and where the cost goes

| Module | Structure | Cost |
|---|---|---|
| `tokenize.py` | one regex | O(chars) |
| `ops.py` | sorted lists, two pointers | O(a + b) per op |
| `index.py` | `dict` term -> sorted doc ids, `dict` term -> doc -> positions, sorted `(date, doc)`, tag lists, Bloom filter | add O(tokens), phrase O(sum positions), date filter O(log n + matches), tag filter O(postings) |
| `query.py` | shunting-yard + operand stack | lex O(chars), parse O(tokens), eval O(sum of posting lengths) |
| `rank.py` | BM25, min-heap of size k, sliding window | score O(query terms), top-k O(candidates log k), snippet O(doc tokens) |
| `autocomplete.py` | trie, banded DP | suggest O(prefix + subtree), edit distance O(len * maxd) |
| `cache.py` | hash map + doubly linked list | O(1) get/put |
| `bloom.py` | bit array + k probes | O(k) |
| `metrics.py` | monotonic deque, reservoir | O(1) amortized per item |

## Measured

`bench.py` on the bundled query set, Python 3.12, one core of a shared Linux box:

| docs | terms | build | p50 | p95 | qps | peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 397 | 1.5 ms | 0.015 ms | 0.049 ms | 49,393 | - |
| 20,000 | 397 | 396 ms | 1.76 ms | 4.12 ms | 533 | - |
| 100,000 | 397 | 2.59 s | 10.24 ms | 26.83 ms | 91 | 655 MB |

The scaled corpus repeats the 30 hand-written docs with seeded noise, so it grows
the posting lists, not the vocabulary. Real documents would have more distinct
terms and a larger trie, but the same asymptotic shape.

## The bug this project is built to catch

The first version had `avgdl` as a property:

```python
@property
def avgdl(self):
    return sum(self.lengths) / self.n
```

BM25 asks every candidate document for `avgdl`, so at 20k docs that is
`20,000 * 20,000` additions: p95 was **583 ms**. Computing it once in
`finish()` (an attribute, not a property) brought p95 to **4.1 ms** - the same
results, 140x faster. An O(n) property called inside an O(n) loop is the most
common O(n^2) bug in data code.

## What changes at 10M docs

- Postings on disk with skip pointers (or compressed blocks), not Python lists.
- The trie becomes a finite-state transducer or a prefix-to-top-k map.
- BM25 scores are computed on a WAND/block-max upper bound, not on every candidate.
- The cache becomes per shard, with an LRU per replica.
- The Bloom filter per index segment, to skip segments on a term miss.
