# Capstone 02: minisearch - a search engine for a support knowledge base

**Part:** Data Structures & Algorithms (Coding Interviews)<br>
**Type:** Capstone project · **Time:** 10 to 14 days · **Language:** Python 3.10+, standard library only<br>
**Uses most of the part:** Big-O, arrays, hash maps, stacks and queues, two pointers, sliding window, tries, heaps, binary search, dynamic programming, bit manipulation, reservoir sampling.

## The brief

Acme Cloud's support team has a knowledge base of help articles and a search box that is a `grep` over a JSON file. It takes two seconds per query, cannot rank, cannot spell, and cannot filter. You are the engineer they hired to replace it.

You have ten days and one hard rule: no search framework. Build `minisearch` yourself, in Python, with the data structures you learned in this part. The test suite in the starter repo is the contract: 80 tests that describe the behaviour, from a phrase query on one document to a cache hit on the hundredth. You are done when they all pass, the benchmark numbers are in, and you can explain every structure you chose - and the ones you rejected.

This is not a toy: every piece is the same idea a real engine uses, at a scale you can hold in your head.

## What you deliver

1. The `minisearch` package, passing the whole test suite.
2. A design note, one to two pages: the structure behind each operation, its complexity, the benchmark table, and what you would change at 10 million documents.
3. Optional stretch work (see the end), which does not count toward the 100 points.

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="Two lanes: the corpus is indexed once into postings, positions, lengths, dates, tags, vocabulary and a Bloom filter; a query is lexed, parsed to RPN, evaluated with a stack of document lists that reads the postings, then ranked into the top-k hits.">
<defs><marker id="c02a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">build once</text>
<text class="h" x="284" y="20">per query</text>
<rect class="bxa" x="16" y="32" width="220" height="40" rx="6"/>
<text x="126" y="57" text-anchor="middle">corpus.jsonl</text>
<path class="ln" d="M126,72 V94" marker-end="url(#c02a1)"/>
<rect class="bx" x="16" y="96" width="220" height="56" rx="6"/>
<text x="126" y="119" text-anchor="middle">Index</text>
<text class="s m" x="126" y="138" text-anchor="middle">postings · positions · lengths</text>
<path class="gr" d="M126,152 V164 M68,164 H184 M68,164 V174 M184,164 V174 M126,164 V228"/>
<rect class="bx" x="16" y="176" width="104" height="38" rx="6"/>
<text class="s" x="68" y="200" text-anchor="middle">by_date</text>
<rect class="bx" x="132" y="176" width="104" height="38" rx="6"/>
<text class="s" x="184" y="200" text-anchor="middle">by_tag</text>
<rect class="bx" x="16" y="230" width="220" height="38" rx="6"/>
<text class="s" x="126" y="254" text-anchor="middle">vocab → trie · bloom</text>
<rect class="bxa" x="284" y="32" width="220" height="40" rx="6"/>
<text x="394" y="57" text-anchor="middle">query text</text>
<path class="ln" d="M394,72 V94" marker-end="url(#c02a1)"/>
<rect class="bx" x="284" y="96" width="220" height="40" rx="6"/>
<text x="394" y="121" text-anchor="middle">lexer</text>
<path class="ln" d="M394,136 V158" marker-end="url(#c02a1)"/>
<rect class="bx" x="284" y="160" width="220" height="48" rx="6"/>
<text x="394" y="180" text-anchor="middle">shunting-yard</text>
<text class="s m" x="394" y="197" text-anchor="middle">tokens → RPN</text>
<path class="ln" d="M394,208 V230" marker-end="url(#c02a1)"/>
<rect class="bx" x="284" y="232" width="220" height="48" rx="6"/>
<text x="394" y="252" text-anchor="middle">evaluator</text>
<text class="s m" x="394" y="269" text-anchor="middle">operand stack of doc lists</text>
<path class="ln" d="M394,280 V302" marker-end="url(#c02a1)"/>
<rect class="bx" x="284" y="304" width="220" height="32" rx="6"/>
<text x="394" y="325" text-anchor="middle">rank → top-k hits</text>
<path class="ln" d="M236,124 L278,254" marker-end="url(#c02a1)"/>
</svg>
<figcaption>Left: everything built once from the corpus. Right: one query, from text to ranked hits. The diagonal arrow is the only connection: the evaluator reads posting lists from the index.</figcaption>
</figure>

## The contract

The public API is small on purpose. Everything else is yours to design.

```python
engine = Engine.from_jsonl("data/corpus.jsonl")
engine.search("refund AND card", k=5)              # -> [Hit(id, title, score, snippet), ...]
engine.search("", tags=("billing",), k=100)         # filters work without a query text
engine.suggest("ref")                              # -> ["refunds", "refund", "refundable"]
engine.did_you_mean("pawword")                      # -> ["password"]
engine.stats()                                     # -> cache hit rate, p95 and peak latency
```

The query language is the part written in the tests:

| You type | It means |
|---|---|
| `refund card` | `refund AND card` - juxtaposition is AND |
| `"api key"` | the two words next to each other, in that order |
| `card AND refund` | both |
| `card OR bank` | either |
| `NOT billing` | every document without the word |
| `(card OR bank) AND NOT invoice` | parentheses group; `NOT` binds tighter than `AND`, `AND` tighter than `OR` |
| `api-key` | two terms: `api`, `key` |

<figure class="dg">
<svg viewBox="0 0 520 230" role="img" aria-label="Three stack states for the postfix query card refund AND: push card, push refund, then AND pops both and pushes their intersection.">
<defs><marker id="c02a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">1 · push card</text>
<text class="h" x="184" y="24">2 · push refund</text>
<text class="h" x="352" y="24">3 · AND: pop 2</text>
<path class="gr dash" d="M16,36 H166 V170 H16 Z"/>
<path class="gr dash" d="M184,36 H334 V170 H184 Z"/>
<path class="gr dash" d="M352,36 H504 V170 H352 Z"/>
<rect class="bxa" x="26" y="124" width="130" height="34" rx="4"/>
<text class="s" x="91" y="146" text-anchor="middle">card → {6, 9}</text>
<rect class="bx" x="194" y="124" width="130" height="34" rx="4"/>
<text class="s" x="259" y="146" text-anchor="middle">card → {6, 9}</text>
<rect class="bxa" x="194" y="80" width="130" height="34" rx="4"/>
<text class="s" x="259" y="102" text-anchor="middle">refund → {6}</text>
<rect class="bxo" x="362" y="124" width="132" height="34" rx="4"/>
<text class="s" x="428" y="146" text-anchor="middle">{6, 9} ∩ {6} = {6}</text>
<text class="s m" x="362" y="102">one list left</text>
<path class="ln" d="M166,100 H182" marker-end="url(#c02a2)"/>
<path class="ln" d="M334,100 H350" marker-end="url(#c02a2)"/>
<text class="s m" x="16" y="198">AND pops two doc lists and pushes their intersection</text>
</svg>
<figcaption>The RPN program <code>card refund AND</code> as a stack machine. Every box is one posting list, and the stack never holds more than the query's nesting depth.</figcaption>
</figure>

## The dataset

`data/corpus.jsonl` is a 30-document support knowledge base for a fictional API company. One JSON object per line:

```json
{"id": 6, "title": "Refund policy", "date": "2025-03-02", "tags": ["billing"],
 "body": "We refund unused subscription time within 14 days of a charge. Hardware is refundable within 30 days if unopened. Refunds return to the original card within 5 business days."}
```

- `id`: 1 to 30, the number you see in results.
- `title` and `body`: both are indexed, the title is just the first tokens of the document.
- `date`: ISO `YYYY-MM-DD`, so plain string order is date order - that is what makes binary search possible.
- `tags`: a list of strings such as `billing`, `api`, `security`.

`data/queries.jsonl` holds ten queries used by the benchmark, including `refund`, `card AND refund`, `"API key"`, `(card OR bank) AND NOT invoice` and `NOT billing`.

The corpus scales without downloading anything:

```bash
python3 data/make_corpus.py --n 100000 --out /tmp/big.jsonl
```

That repeats the hand-written documents with seeded noise words. It grows the posting lists, not the vocabulary, which is exactly what you want to stress the merge operations - and it is a fair warning that a benchmark on repeated documents flatters your index.

## The starter repo

Everything lives in `content/topics/02-capstone-minisearch/` on GitHub:

```
starter/minisearch/   the skeleton: signatures, docstrings, TODO M1..M5
tests/                the spec: 80 unittest tests (read them first)
data/                 corpus.jsonl, queries.jsonl, make_corpus.py
bench.py              build + query timing, prints p50/p95/p99 and qps
solution/             the reference implementation - do not read it until you ship
```

Links: [starter](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/02-capstone-minisearch/starter) · [tests](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/02-capstone-minisearch/tests) · [data](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/02-capstone-minisearch/data) · [reference solution](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/02-capstone-minisearch/solution)

Run, from `content/topics/02-capstone-minisearch/`:

```bash
PYTHONPATH=starter python3 -m unittest discover -s tests     # your code: fails at first
PYTHONPATH=starter python3 -m minisearch.cli --corpus data/corpus.jsonl search "refund"
PYTHONPATH=solution python3 -m unittest discover -s tests     # the reference: green
```

## Milestones

Six milestones over about two weeks. Each one has a deliverable and an acceptance check you can run yourself. Do them in order: every later stage assumes the posting lists from the one before.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="A 14-day timeline: M0 read for half a day, M1 index two days, M2 query language three days, M3 ranking two days, M4 speed features three days, M5 measure and write-up three and a half days.">
<path class="gr" d="M100,210 H500"/>
<path class="gr" d="M100,210 V216 M157,210 V216 M214,210 V216 M271,210 V216 M329,210 V216 M386,210 V216 M443,210 V216 M500,210 V216"/>
<text class="s m" x="100" y="232" text-anchor="middle">0</text>
<text class="s m" x="157" y="232" text-anchor="middle">2</text>
<text class="s m" x="214" y="232" text-anchor="middle">4</text>
<text class="s m" x="271" y="232" text-anchor="middle">6</text>
<text class="s m" x="329" y="232" text-anchor="middle">8</text>
<text class="s m" x="386" y="232" text-anchor="middle">10</text>
<text class="s m" x="443" y="232" text-anchor="middle">12</text>
<text class="s m" x="500" y="232" text-anchor="middle">14 days</text>
<text class="s" x="16" y="48">M0 read</text>
<text class="s" x="16" y="76">M1 index</text>
<text class="s" x="16" y="104">M2 query</text>
<text class="s" x="16" y="132">M3 rank</text>
<text class="s" x="16" y="160">M4 speed</text>
<text class="s" x="16" y="188">M5 measure</text>
<rect class="bxa" x="100" y="36" width="14" height="16" rx="3"/>
<rect class="bxa" x="114" y="64" width="57" height="16" rx="3"/>
<rect class="bxa" x="171" y="92" width="86" height="16" rx="3"/>
<rect class="bxa" x="257" y="120" width="57" height="16" rx="3"/>
<rect class="bxa" x="314" y="148" width="86" height="16" rx="3"/>
<rect class="bxo" x="400" y="176" width="100" height="16" rx="3"/>
<text class="s" x="179" y="105">parser + evaluator</text>
<text class="s" x="406" y="189">bench + note</text>
</svg>
<figcaption>Two weeks, six milestones. The last three days are for measuring and writing, not for new features - that is the part everyone skips.</figcaption>
</figure>

### M0 - Read, sketch, budget (half a day)

Read the tests in `tests/` end to end and the syllabus sections below. Draw the architecture on one page and write a complexity budget: for each operation (`search`, `phrase`, `filter by date`, `top-k`, `suggest`, `did you mean`, cache `get`) the target cost you will hold yourself to.

**Acceptance:** `NOTES.md` with the sketch and the budget table committed.

### M1 - The index (2 days)

Load the corpus, tokenize, and build the inverted index with positions, document lengths, the date list and the tag lists. Implement `Index.phrase` by intersecting shifted position sets, not by scanning every window. Implement the date filter with `bisect` and the tag filter as an intersection of sorted lists.

**Topics it brings back:** [Arrays](../learn/41-arrays.html), [Hash maps & sets](../learn/42-hash-maps-sets.html), [Big-O](../learn/37-big-o-big-theta-big-omega-notation.html).

**Acceptance:** `python -m unittest tests.test_index` green, and `Index.from_jsonl("data/corpus.jsonl")` gives `avgdl` around 27 tokens.

### M2 - The query language (3 days)

Write `ops.py` (intersect, union, difference, complement - two pointers on sorted lists), then the lexer, the shunting-yard parser and the postfix evaluator. Handle implicit `AND`, unary `NOT` and parentheses. Raise `QueryError` with a useful message on bad input.

**Topics it brings back:** [Stacks & queues](../learn/44-stacks-queues.html), [Recursion vs iteration](../learn/38-recursion-call-stack-iterative-vs-recursive.html), [Two pointers](../learn/45-two-pointers.html).

**Acceptance:** `python -m unittest tests.test_query` green, and in the CLI `(card OR bank) AND NOT invoice` returns docs 6 and 9.

### M3 - Ranking (2 days)

Implement BM25 with the standard `k1=1.2`, `b=0.75` and the non-negative Lucene IDF. Collect the top-k with a min-heap of size k instead of sorting every candidate. Build the snippet around the densest window of query words with a sliding window.

**Topics it brings back:** [Heaps and priority queues](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps), [Sliding window](../learn/46-sliding-window.html), [Sorting](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals).

**Acceptance:** `python -m unittest tests.test_rank` green, and `search("refund policy")` puts document 6 first.

### M4 - The speed features (3 days)

Trie autocomplete with a heap of size k, banded edit distance for typos, an LRU cache (hash map plus doubly linked list) and the date/tag filters wired into `search`. The cache key must include every argument that changes the result.

**Topics it brings back:** [Tries](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps), [Linked lists](../learn/43-linked-lists.html), [Binary search](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals), [Dynamic programming](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy).

**Acceptance:** `python -m unittest tests.test_features` green, `suggest("ref")` returns three words, `did_you_mean("pawword")` returns `password`, and a repeated query in the REPL reports a cache hit.

### M5 - Measure and explain (2 to 3 days)

Add the Bloom filter pre-check, the sliding-window latency maximum and the reservoir sample of queries. Run `bench.py` on the 30 docs and on 100k generated docs. Fill the table below with your numbers and write the design note.

**Topics it brings back:** [Bit manipulation](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math), [Reservoir sampling](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math), [Amortized analysis](../parts/02-data-structures-algorithms-coding-interviews.html#complexity-the-problem-solving-loop).

**Acceptance:** `python -m unittest discover -s tests` green; your benchmark table; the design note.

## Rubric

100 points. A criterion at "full" means the note or the code shows the thing, not that the tests happen to pass.

| Criterion | Points | Full marks looks like |
|---|---:|---|
| Correctness | 30 | All 80 tests pass, plus your own tests for edge cases: empty query, `NOT` alone, a phrase at the last token, a term that appears in every document, unicode text. |
| Complexity and structure | 20 | Posting operations are two-pointer merges; top-k is O(n log k); no O(n) work inside an O(n) loop; every docstring states its cost. |
| Performance, measured | 15 | You report build time and p50/p95 on 100k docs from `bench.py`, and p95 is under 50 ms on a normal laptop. |
| Code quality | 15 | Small functions, names that say what they do, no dead code, no copy-paste between starter and solution. |
| Design note | 20 | Why each structure, what you rejected and why, the benchmark table, the O(n^2) trap you found, and what changes at 10M docs. |
| **Total** | **100** | |

A partial score is normal: 60 to 75 means a working engine with a thin note, 85+ means you could defend every line in an interview.

## Reference solution

The full implementation is in [solution/](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/02-capstone-minisearch/solution), with its own README and the measured numbers.

`bench.py` on the bundled query set, Python 3.12, one core of a shared Linux box:

| docs | terms | build | p50 | p95 | qps | peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 397 | 1.5 ms | 0.015 ms | 0.049 ms | 49,393 | - |
| 20,000 | 397 | 396 ms | 1.76 ms | 4.12 ms | 533 | - |
| 100,000 | 397 | 2.59 s | 10.24 ms | 26.83 ms | 91 | 655 MB |

The most useful thing in the solution is a bug, not a feature. The first version had `avgdl` as a property:

```python
@property
def avgdl(self):
    return sum(self.lengths) / self.n
```

BM25 asks every candidate document for `avgdl`, so at 20,000 docs that is 20,000 sums of 20,000 lengths: p95 was **583 ms**. Computing it once in `finish()` - an attribute instead of a property - made it **4.12 ms**: same results, 140x faster. An O(n) property called inside an O(n) loop is the most common O(n^2) bug in data code, and this project is shaped so you can find it yourself.

The solution's module map, for a comparison with your own design:

| Module | Your structure might be | Reference |
|---|---|---|
| `ops.py` | sorted lists, two pointers | same |
| `index.py` | dict of term to sorted ids; dict of term to positions | same, plus Bloom pre-check |
| `query.py` | shunting-yard to RPN, stack evaluator | same |
| `rank.py` | BM25, heap of size k | same |
| `autocomplete.py` | trie + heap; banded DP | same |
| `cache.py` | OrderedDict, or map + linked list | map + doubly linked list |
| `metrics.py` | deque | monotonic deque + reservoir |

Different choices are fine. `OrderedDict` for the LRU is a good answer too - the rubric is about knowing what it costs and saying so.

## Stretch goals

Not part of the 100 points. Pick one only after the core is green and the note is written.

- **Related documents.** Build a graph: an edge between documents that share two or more tags or five or more terms. `related(doc_id)` returns the three closest by BFS. This is the graph section of the part.
- **Persistence.** Save the index to disk and load it in under a second; think about what a posting file looks like.
- **Skip pointers.** Add skip pointers to long posting lists and measure the intersection speedup.
- **Title boost.** BM25F: weight title term frequency three times the body, then measure whether the ranking improves on ten queries you judged by hand.
- **HTTP API.** Wrap the engine in a tiny server with `/search` and `/suggest`, and a JSON response.
- **A query log.** Append every query to a file, and at startup use the reservoir sample to report the ten most common ones.

## Self-check before you submit

- [ ] `PYTHONPATH=starter python3 -m unittest discover -s tests` is green.
- [ ] `bench.py` prints a table on 30 docs and on 100k docs.
- [ ] Every function has a docstring that states its complexity.
- [ ] No `list.index`, no nested loop over all documents, no `set()` copy per posting list in a hot path.
- [ ] An empty query, a query of only `NOT`, and a phrase with one word do not crash.
- [ ] The cache key covers the query, `k`, dates and tags.
- [ ] The design note has the rejected alternatives, not only the chosen ones.
- [ ] No attribution line in the commit. The work is yours.

## Where to go back to

If a piece feels unfamiliar, the part's sections are the map: [the part overview](../parts/02-data-structures-algorithms-coding-interviews.html) lists every topic in order, and the [full syllabus](../syllabus/02-data-structures-algorithms-coding-interviews.html) has all 118 subtopics with what each one covers.
