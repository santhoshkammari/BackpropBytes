# 400 — Lexical retrieval and classical IR

**Part:** Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-20
**Method:** Read primary sources (papers, docs, code docs) → pull the numbers → write the page from the notes.

## What we are looking at

Given a collection of N documents and a query q, return the documents that answer q, best first.
The classical IR pipeline is: **normalize text → build an inverted index → score each candidate → rank**.
This topic is the *lexical* half of that pipeline: matching the words that are actually there
(after normalization), with models that turn term matches into a ranked list.

Two families of matching:

- **Lexical / keyword / sparse** — match the query terms, or their stems, in the document.
  Scores come from term statistics: how often the term occurs, how rare it is, how long the document is.
- **Semantic / dense** — embed query and document into vectors and match in that space.
  It can match "car" to "automobile", at the cost of a trained model and an approximate index.

Neither wins everywhere. Lexical is exact, cheap, needs no training, and is unbeatable on names,
codes, numbers and rare words. Dense is better on paraphrase and natural-language questions.
Modern systems are usually **hybrid**: lexical recall, then a neural reranker.

---

## The vocabulary mismatch problem

The core weakness of pure lexical matching: the user and the author use different words for the
same thing.

- Furnas et al. (1987), *The Vocabulary Problem in Human-System Communication*: on average people
  named the same thing differently about **80% of the time**, even domain experts. There are usually
  tens of possible names for one concept.
- Zhao and Callan (2010), *Term Necessity Prediction*: in a retrieval setting, an average query term
  is missing from **30–40% of the documents that are relevant**. That is the mismatch probability,
  and it sits at the centre of the Binary Independence Model (below).
- Causes: inflection (`car` vs `cars`), synonyms (`car` vs `automobile`), terminology drift
  (`juvenile diabetes` → `type 1 diabetes mellitus`), spelling, and the reverse problem, polysemy:
  the same word with different meanings (`bank`).
- Mitigations: normalization (lowercase, stemming/lemmatization), query expansion, relevance feedback,
  controlled vocabularies, and dense retrieval.

Sources:
- https://en.wikipedia.org/wiki/Vocabulary_mismatch
- Furnas, G. et al., *The Vocabulary Problem in Human-System Communication*, CACM 30(11), 1987.
- Zhao, L. and Callan, J., *Term Necessity Prediction*, CIKM 2010.

---

## Boolean retrieval

The oldest model. A document is a set of terms; the query is a Boolean expression over terms
(AND, OR, NOT). The system returns **every** document that satisfies the expression, in no order.

- Pros: exact, predictable, explainable, no scoring needed.
- Cons: no ranking (a 10-line doc and a 100-page doc match equally), hard for users to write,
  AND is too strict while OR is too loose.
- Extended Boolean (Salton, Fox and Wu, 1983) keeps the operators but ranks matches, e.g. p-norm
  scoring, so documents that match more query terms rank higher.

### Postings lists

For each term, an inverted index stores a **postings list**: the sorted list of document IDs that
contain it (plus frequency and positions, if needed).

```
search  -> [3, 17, 20, 45]
engine  -> [3, 20, 21]
```

- `AND` = intersection of sorted lists: walk both, keep equal IDs. O(|A| + |B|).
- `OR` = union, `NOT` = complement (as difference against the universe).
- Order matters: process the **rarest** terms first, so the intermediate list stays short.
- Skip pointers: every √|L| entries, store a shortcut, so the merge can jump blocks.
- Phrase queries need **positions**, not just doc IDs: `"search engine"` = same doc, positions
  adjacent. That is why position data is a large part of the index (see compression).

---

## Inverted index

A **forward index** maps document → terms. An **inverted index** flips it: term → documents.

```
forward:  doc 1 -> ["the", "search", "index"]
inverted: "search" -> [1, 3, 7, ...]
          "index"  -> [1, 2, 7, ...]
```

Two pieces:

- **Dictionary** (term → offset): the sorted vocabulary, often stored with front coding
  (shared prefix length + suffix) to save space.
- **Postings file**: for each term, doc IDs + tf (+ positions + payloads).

### Building it

1. Tokenize, lowercase, (stopwords), (stem).
2. Emit `(term, docID, tf, positions)` pairs.
3. Sort by term, then docID.
4. Merge duplicates; write the postings.

Big collections do not fit in RAM: **SPIMI**-style builders fill memory, write a sorted block
to disk, then k-way merge the blocks.

### Lucene / Elasticsearch / Tantivy shape

- The index is a set of **immutable segments**. Each segment has its own dictionary and postings.
- Deletes are tombstones; background **merges** combine segments and drop deleted docs.
- Files: `.tim`/`.tip` (term dictionary and its index), `.doc` (doc IDs + freqs), `.pos` (positions),
  `.pay` (payloads). Postings are stored in packed blocks of **128** doc IDs with d-gaps and skip data.
- Fields are indexed separately; doc values support sorting and aggregation without touching postings.

Sources:
- https://en.wikipedia.org/wiki/Inverted_index
- https://en.wikipedia.org/wiki/Search_engine_indexing
- https://lucene.apache.org/core/9_0_0/core/org/apache/lucene/codecs/lucene90/Lucene90PostingsFormat.html
- https://docs.rs/tantivy/latest/tantivy/

---

## Index compression

Postings dominate index size, so they are compressed aggressively. The goal is not only disk:
compressed lists are smaller, fit in cache, and can be decoded faster than they are read.

**1. d-gaps.** Store docID differences, not absolute IDs: `[3, 17, 20] → [3, 14, 3]`.
Gaps are small, and small numbers have short codes.

**2. Integer codes.**

- Unary: n−1 ones followed by 0. Optimal for tiny gaps, terrible for large ones.
- Elias gamma: unary(length) + the bits. `x` uses `2*floor(log2 x)+1` bits.
- Elias delta: gamma(length) + bits; better for larger numbers.
- Golomb / Rice: optimal when gaps follow a geometric distribution (a good model for term gaps).
- Variable byte (LEB128): 7 data bits per byte, continuation bit. Simple and fast, ~1 byte per 7 bits.
- Bit packing / PForDelta: pack a block (e.g. 128) of integers into b bits each; exceptions stored
  separately. Fast SIMD-friendly decoding, used by Lucene and others.

**3. Dictionary compression.** Terms are sorted, so store the longest common prefix once:
`search`, `searcher` → `search`, `6er`.

**4. Bitmaps for frequent terms.** When a term is in a large fraction of documents, a bitmap beats a
list. **Roaring bitmaps** partition 32-bit IDs into chunks of 2^16; a chunk with at most **4096** IDs
is a sorted array of 16-bit ints, a denser chunk is a 2^16-bit bitmap. The 4096 threshold guarantees
at most 16 bits per integer either way.

**5. Position data is the expensive part.** SQLite FTS5 measured on a 1636 MiB email corpus:
the index was **743 MiB with `detail=full`** (positions), **340 MiB with `detail=column`**, and
**134 MiB with `detail=none`** (row IDs only). Same text, ~5.5× smaller without positions.
That is why skipping position data is a common knob when phrase search is not needed.

Sources:
- https://en.wikipedia.org/wiki/Golomb_coding
- https://en.wikipedia.org/wiki/Elias_gamma_coding
- https://en.wikipedia.org/wiki/Elias_delta_coding
- https://en.wikipedia.org/wiki/Variable-length_integer
- https://en.wikipedia.org/wiki/Bitmap_index
- https://arxiv.org/html/1402.6407v10 (Roaring bitmaps)
- https://www.sqlite.org/fts5.html

---

## Probabilistic IR

### Probability Ranking Principle (PRP)

Rank documents by decreasing probability of relevance:

```
d1 > d2   iff   P(R = 1 | d1, q) > P(R = 1 | d2, q)
```

Robertson (1977): if relevance is binary and the cost of a miss does not depend on which document
missed, this ranking is optimal. Only the *order* matters, so any monotone transformation of the
score is equivalent ("rank equivalence"). This is why idf, BM25 and language models can look
different but rank similarly.

### Binary Independence Model (BIM)

Assumptions:

- Each document is a binary vector: term present (1) or absent (0). No tf, no length.
- Terms are independent given relevance.
- Only query terms matter.

Then by Bayes and the odds form:

```
P(R=1 | d, q) / P(R=0 | d, q)
 = [P(R=1)/P(R=0)] * Π_{t in q, present in d} [ p_t * (1 - q_t) ] / [ q_t * (1 - p_t) ]
```

with `p_t = P(t present | relevant)` and `q_t = P(t present | non-relevant)`.
Drop the constant document-independent parts and take logs:

```
score_BIM(d, q) = Σ_{t in q ∩ d} log( p_t (1 - q_t) / (q_t (1 - p_t)) )
```

With relevance feedback (R relevant docs, r_t containing term t; N total, df_t containing t):

```
p_t ≈ (r_t + 0.5) / (R + 1)        q_t ≈ (df_t - r_t + 0.5) / (N - R + 1)
```

The Robertson–Spärck Jones (RSJ) weight:

```
w_t = log [ (r_t + 0.5) / (R - r_t + 0.5) ] / [ (df_t - r_t + 0.5) / (N - df_t - R + r_t + 0.5) ]
```

Without judgments (r_t = 0, R = 0), the common approximation is `log((N - df + 0.5)/(df + 0.5))`,
or simply `log(N/df)`.

What BIM gives: the principled origin of **idf**. What it lacks: term frequency, document length,
proximity. Those come next.

Source: Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*,
FnTIR 3(4), 2009. https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf

---

## BM25

BM25 extends BIM with a model of *why tf varies*: **eliteness**.

- A hidden binary property E: is the document "about" the term?
- Term occurrences depend on E; relevance depends on E.
- Given E, tf is independent of relevance.

From a two-Poisson mixture over eliteness, the term-frequency factor saturates:

```
saturation(tf) = tf / (tf + k1)
```

Diminishing returns: the 20th occurrence adds much less than the 2nd. `k1` controls how fast it
saturates (small k1 = fast).

Document length normalization: a long document naturally has more occurrences, so divide by a
normalized length:

```
norm(d) = 1 - b + b * |d| / avgdl
```

`b = 0`: no length normalization. `b = 1`: full. `b = 0.75`: the usual default.

Final BM25:

```
score_BM25(q, d) = Σ_{t in q} idf(t) * [ tf(t,d) * (k1 + 1) ] / [ tf(t,d) + k1 * (1 - b + b * |d|/avgdl) ]
```

`(k1 + 1)` is a constant per query term (it does not change the ranking) but keeps the score bounded.

### Numbers that matter

- Lucene/Elasticsearch defaults: **k1 = 1.2, b = 0.75**.
  idf in Lucene is `log(1 + (N - df + 0.5) / (df + 0.5))`, the +1 keeping idf non-negative even
  for terms in more than half the collection.
- Robertson and Zaragoza's tuning advice: **0.5 < b < 0.8** and **1.2 < k1 < 2**.
- `k1 = 0` turns BM25 into a binary (BIM-like) model; large k1 approaches a plain tf model.

### Variants

- **BM25+**: adds a lower bound δ so very long documents are not over-penalized: `tf + δ`.
- **BM25F**: multiple fields (title, body, anchor), each with its own length normalization and
  weight, summed before saturation.
- Tuning k1, b on a dev set usually helps a few points; the defaults are a strong start.

Why it survives: it is cheap (a dot product over postings), needs no training, has two interpretable
knobs, and is hard to beat out of domain. BEIR uses BM25 as the zero-shot baseline that dense
retrievers must beat.

Sources:
- Robertson and Zaragoza (2009), above.
- https://lucene.apache.org/core/9_0_0/core/org/apache/lucene/search/similarities/BM25Similarity.html
- https://www.elastic.co/guide/en/elasticsearch/reference/current/index-modules-similarity.html
- https://arxiv.org/abs/2104.08663 (BEIR)

---

## Language models for IR

Flip the question: instead of `P(relevant | document)`, score `P(query | document)`.
Each document is a language model; the query is text generated from the relevant document's model.

```
score_LM(d, q) = P(q | d) = Π_{t in q} P(t | d)^{tf(t,q)}
```

The document model is a unigram multinomial over the vocabulary.

### Smoothing is the model

The maximum-likelihood estimate `P(t|d) = tf(t,d)/|d|` gives zero to any query term not in the
document, and a single zero kills the whole product. Smoothing mixes the document model with the
collection model, and that mixture is exactly what produces idf-like behavior.

**Dirichlet (Bayesian) smoothing:**

```
P(t | d) = [ tf(t,d) + μ * P(t | C) ] / [ |d| + μ ]
```

- `μ` is the "number of pseudo-words" taken from the collection.
- Large μ → more smoothing, more like the collection; small μ → trust the document.
- Lucene's `LMDirichletSimilarity` default: **μ = 2000**.

**Jelinek–Mercer (interpolation):**

```
P(t | d) = λ * P_ML(t | d) + (1 - λ) * P(t | C)
```

- `λ` near 1 trusts the document; near 0 trusts the collection.
- Typical tuning (Zhai and Lafferty): **λ ≈ 0.1 for short title queries**, **λ ≈ 0.7 for long queries**.
- Lucene's `LMJelinekMercerSimilarity` takes λ explicitly (no default constructor).

### Why it works

Expanding Dirichlet and dropping document-independent constants:

```
log P(t|d) ∝ log(1 + tf(t,d) / (μ P(t|C))) + log( μ / (|d| + μ) )
```

For a rare term, `P(t|C)` is small, so the term is worth a lot when present: idf falls out of
smoothing. `tf` is saturated by the `1 + ...` form, and `|d| + μ` normalizes length, like BM25.

KL-divergence ranking (rank documents by `-KL(d || q)`, query as the model) is equivalent to query
likelihood up to a query-only constant. Relevance models (RM3) extend this with pseudo-relevance
feedback.

BM25 vs LM: they land in similar places on standard collections. BM25 has the explicit `b` knob
and often wins on short keyword queries; language models handle long natural-language queries well
and give a clean probabilistic story.

Sources:
- https://en.wikipedia.org/wiki/Query_likelihood_model
- https://en.wikipedia.org/wiki/Kneser%E2%80%93Ney_smoothing
- https://lucene.apache.org/core/9_0_0/core/org/apache/lucene/search/similarities/LMDirichletSimilarity.html
- https://lucene.apache.org/core/9_0_0/core/org/apache/lucene/search/similarities/LMJelinekMercerSimilarity.html
- Ponte and Croft, *A Language Modeling Approach to Information Retrieval*, SIGIR 1998.

---

## Evaluation

Ranking systems are compared with pooled judgments (qrels) and standard measures:

- **Precision@k / Recall@k** — what fraction of the top k is relevant / of all relevant is found.
- **MAP** (mean average precision) — area under precision–recall, averaged over queries.
- **MRR** (mean reciprocal rank) — 1/rank of the first relevant result.
- **nDCG** — graded relevance, discounted by position, normalized by the ideal ranking.
- **Recall@k** is the usual retrieval-stage metric in RAG (did the right chunk survive?).

Pitfalls: pooling bias (unjudged is treated as irrelevant), cherry-picked queries, and comparing
systems on a single dataset. BEIR's contribution is exactly this: 18 heterogeneous datasets, zero
shot, so a retriever has to generalize instead of memorizing one collection.

---

## Where lexical still wins

- Exact strings: names, product codes, error messages, IDs, numbers, dates.
- Rare terms and out-of-domain text: no training data needed.
- Latency and cost: CPU, seconds to index, no embedding model.
- Interpretability: a score decomposes into term contributions.
- Negation and phrase constraints.

Dense retrieval wins on paraphrase and natural questions: DPR reported **9–19 points absolute
improvement in top-20 retrieval accuracy** over Lucene BM25 on open-domain QA benchmarks.

The practical answer is hybrid: BM25 (or a tuned lexical system) for recall, a cross-encoder for
reranking, dense vectors for the semantic gaps. See topic 401 for the retriever lineage and 402
for evaluation and systems.

Sources:
- https://arxiv.org/abs/2004.04906 (DPR)
- https://arxiv.org/abs/2010.06467 (Pretrained Transformers for Text Ranking)
- https://arxiv.org/abs/2104.08663 (BEIR)
- https://trec.nist.gov/

---

## Tooling map

| System | Type | Notes |
|---|---|---|
| Lucene / Elasticsearch / OpenSearch | library / server | BM25 default, segments, postings blocks of 128 |
| Tantivy | Rust library | Lucene-like segment model |
| SQLite FTS5 | embedded | virtual table, detail=full/column/none |
| PostgreSQL full-text search | database | tsvector/tsquery + GIN/GiST index |
| Anserini / Pyserini | research toolkit | Lucene-based BM25 baselines, reproductions |
| rank_bm25, bm25s | Python | small implementations, good for experiments |

Sources:
- https://www.postgresql.org/docs/current/textsearch.html
- https://www.sqlite.org/fts5.html
- https://docs.rs/tantivy/latest/tantivy/
- https://github.com/castorini/anserini

---

## Recall

1. Why does the Boolean model need a ranking extension?
2. Which assumptions does BM25 relax compared with the Binary Independence Model?
3. Why is smoothing mandatory in the query-likelihood model?

<details><summary>Answers</summary>

1. Boolean matching returns an unordered set: every satisfying document is equally good, so a
   long document that mentions a term once ranks with one that is about it. Extended Boolean
   models add a score (p-norm) while keeping the operators.
2. BIM assumes binary term presence, no term frequency and no document length. BM25 keeps the
   independence and eliteness machinery but models tf (saturated by `k1`) and document length
   (normalized by `b`).
3. The maximum-likelihood document model assigns probability zero to any query term absent from
   the document, and one zero makes the whole product zero. Smoothing with the collection model
   gives those terms a small non-zero probability, and the amount of smoothing is what produces
   idf-like weighting.

</details>

---

## Open questions / next

- How much does BM25 tuning (`k1`, `b`) move BEIR-style zero-shot numbers?
- Where exactly does hybrid fusion (RRF, weighted score) beat a BM25 → cross-encoder cascade?
- How do learned sparse models (SPLADE) relate to this classical machinery? (Topic 401.)
