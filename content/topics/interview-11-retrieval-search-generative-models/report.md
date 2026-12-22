# Interview question bank: Part 11 Retrieval, Search & Generative Models

**Part:** 11 Retrieval, Search & Generative Models

**What this is:** 72 original questions on the material in Part 11, grouped by its nine sections. Each question is tagged concept, math, code or system design, has a short model answer (the 30-second version you would say out loud), and ends with a link to the topic, or long read, that explains it. None of the questions is copied from another site; answer out loud before reading the answer.

The questions are about reasoning, not trivia. A strong answer states the idea, gives the shape or formula, and names the trade-off.

**A note on links:** most Part 11 topic pages are not written yet, so a topic link goes to that topic's row on the [Part 11 page](../parts/11-retrieval-search-generative-models.html). Long reads that already exist are linked directly, for example [RAG & Semantic Search](../notes/rag-semantic-search.html).

## What is inside

| Section | Questions |
| - | - |
| 1 · Search & Retrieval: Lexical → Dense → Hybrid | 8 |
| 2 · Vector Indexes & Databases | 8 |
| 3 · Question Answering & RAG | 8 |
| 4 · Ranking & Recommender Systems | 8 |
| 5 · Reinforcement Learning, Simulation & Embodied AI | 8 |
| 6 · Generative Model Families & Their Evaluation | 8 |
| 7 · Diffusion → Flow Matching & Generative Applications | 8 |
| 8 · Trustworthy ML: Fairness, Privacy, Explainability | 8 |
| 9 · Applied Domains | 8 |
| **Total** | **72** |

## 1. Search & Retrieval: Lexical → Dense → Hybrid

```mermaid
flowchart LR
  Q["query"] --> L["BM25<br/>inverted index"]
  Q --> D["dense encoder<br/>+ ANN"]
  L --> H["hybrid fusion<br/>RRF or weighted"]
  D --> H
  H --> R["cross-encoder rerank"]
  R --> A["top-k to the reader"]
```

**Q1 · concept.** A user searches "car won't start in cold" and the document says "vehicle fails to crank at low temperature". Why does BM25 miss it, and what does a dense retriever change?

**Model answer.** Vocabulary mismatch: BM25 scores exact term overlap weighted by IDF, and these two strings share almost nothing, so the document scores near zero however relevant it is. A dense bi-encoder maps query and document into a shared embedding space trained on relevance pairs, so paraphrases and synonyms land close even with no shared token. The trade is symmetric: dense retrieval loses exact-match signals such as names, error codes, part numbers and rare identifiers, which BM25 scores sharply. That is exactly why hybrid search exists.

**Where it lives:** [t400 · Lexical retrieval & classical IR](../parts/11-retrieval-search-generative-models.html#t400)

**Q2 · math.** Write the BM25 score. What do `k1` and `b` control, and why does repeating a query term stop helping?

**Model answer.** `score(D,Q) = Σ_i IDF(q_i) · f_i(k1+1) / (f_i + k1(1 − b + b·|D|/avgdl))`, with `IDF(q) = ln(1 + (N − n(q) + 0.5)/(n(q) + 0.5))`. `k1` sets term-frequency saturation: as `f_i` grows the term's contribution approaches `k1+1`, and `k1 = 0` gives binary matching. `b` sets length normalization: `b = 0` ignores document length, `b = 1` fully divides by `|D|/avgdl`. Saturation exists because a document that says "cold" ten times is not ten times more relevant than one that says it once; the underlying probabilistic model is about term presence, and the formula is a smooth interpolation. Defaults are usually `k1` in 1.2–2.0 and `b = 0.75`.

**Where it lives:** [t400 · Lexical retrieval & classical IR](../parts/11-retrieval-search-generative-models.html#t400)

**Q3 · concept.** Why are postings lists stored sorted by document ID, and how does that enable index compression?

**Model answer.** A postings list for a term holds the document IDs that contain it (plus term frequencies and positions). Sorted IDs let you intersect two lists in one merge pass, `O(len(a)+len(b))`, and skip ahead during conjunctive queries. Sorted IDs also enable delta encoding: store the gap between consecutive IDs instead of the absolute IDs. Gaps are small, especially for frequent terms, and small integers fit in one byte with variable-byte or bit-packing, so a collection of hundreds of millions of documents stays in memory. Compression is not cosmetic; it is what makes the index cache-friendly.

**Where it lives:** [t400 · Lexical retrieval & classical IR](../parts/11-retrieval-search-generative-models.html#t400)

**Q4 · concept.** State the probability ranking principle and how the binary independence model turns it into a scoring function. Which assumption is doing all the work?

**Model answer.** The probability ranking principle says the optimal order is by `P(R = 1 | d, q)`, the probability that a document is relevant given its representation and the query, because that order maximizes expected utility under a per-document loss. The binary independence model represents a document as a vector of term presence/absence, assumes terms are independent given relevance, and applies Bayes. Terms not in the query cancel; what remains is a sum over query terms of log-odds weights, the ancestor of BM25's IDF. Independence is the load-bearing assumption, and it is false (words correlate), which is why modern systems keep the ranking function but add saturation, length normalization and proximity features.

**Where it lives:** [t400 · Lexical retrieval & classical IR](../parts/11-retrieval-search-generative-models.html#t400)

**Q5 · concept.** Bi-encoder, cross-encoder, late interaction: what is each, and where does each belong in a real pipeline?

**Model answer.** A bi-encoder encodes query and document separately and scores with a dot product; document vectors are precomputed, so it can search millions with ANN, but it never sees query and document together. A cross-encoder concatenates the pair and runs one transformer to output a relevance score; it is far more accurate and far more expensive, one forward pass per candidate, so it cannot precompute. Late interaction (ColBERT) encodes both separately but keeps per-token vectors and scores with MaxSim: for each query token take the max similarity over document tokens, then sum. That keeps document work offline while modelling fine-grained matching. The standard pipeline is bi-encoder recall over millions → late interaction or cross-encoder rerank over the top 100 → the LLM reader.

**Where it lives:** [t401 · Retriever lineage: sparse → dense → late interaction → hybrid](../parts/11-retrieval-search-generative-models.html#t401)

**Q6 · math.** A ranking returns relevance grades `[3, 0, 2]` at ranks 1–3, and the ideal order is `[3, 2, 0]`. Compute NDCG@3 using the exponential gain form.

**Model answer.** `DCG@p = Σ (2^{rel_i} − 1) / log2(i+1)`. Here `DCG@3 = 7/1 + 0/1.585 + 3/2 = 8.5`. Ideal: `IDCG@3 = 7/1 + 3/1.585 + 0/2 ≈ 8.893`. So `NDCG@3 ≈ 0.956`. Exponential gain rewards a highly relevant document at rank 1, and the log discount punishes burying it. With binary grades NDCG@k becomes position-weighted recall, and it is usually preferred to MRR when there are several relevant documents per query.

**Where it lives:** [t402 · Search evaluation & systems](../parts/11-retrieval-search-generative-models.html#t402)

**Q7 · code.** Implement reciprocal rank fusion for two ranked lists. Why does it need no score normalization, and what is its failure mode?

**Model answer.** RRF ignores scores and uses ranks only: `score(d) = Σ_i 1/(k + rank_i(d))`, with `k = 60` the usual constant.

```python
def rrf(rankings, k=60):
    score = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0) + 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)
```

Ranks are comparable by construction, so no score calibration is needed, and a document both retrievers like gets two contributions. It is robust when one retriever is badly calibrated. Failure modes: it throws away margins, so a retriever's confident rank 1 counts the same as a lucky rank 1 from another; it treats a short list and a long list alike; and a fixed `k` may suit one query distribution and not another. Alternatives are normalized score fusion (z-score or min-max per query) or learned fusion, tuned on a dev set with judged queries.

**Where it lives:** [t401 · Retriever lineage: sparse → dense → late interaction → hybrid](../parts/11-retrieval-search-generative-models.html#t401)

**Q8 · system design.** Offline NDCG@10 improves 6% after shipping hybrid search, but online CTR is flat and the zero-result rate rises. What do you check?

**Model answer.** First the measurement: are offline judgments pooled from the old system only? If new-system results were never judged, NDCG is biased. Second, zero results: fusion may be dropping the lexical branch, or metadata filters may run after fusion and starve queries, so check per query type (brand names, error codes, long tail) and the empty-result rate by slice. Third, CTR is position-biased and confounded by the ranking itself; use interleaving or a bandit to compare lists fairly. Fourth, latency: if rerank times out, users may silently get the unfused fallback. Fifth, index freshness and embedding-version skew between query and document encoders. Fix the metric before the ranker.

**Where it lives:** [t402 · Search evaluation & systems](../parts/11-retrieval-search-generative-models.html#t402)

## 2. Vector Indexes & Databases

```mermaid
flowchart LR
  V["vectors"] --> IVF["IVF: coarse k-means<br/>scan nprobe lists"]
  V --> PQ["PQ: m subvectors<br/>8 bits each"]
  IVF --> IP["IVF-PQ"]
  PQ --> IP
  V --> H["HNSW graph<br/>greedy + beam"]
  H --> DA["DiskANN<br/>graph in RAM, vectors on SSD"]
```

**Q9 · concept.** Why can't you just scan every vector? When is a flat index the right answer?

**Model answer.** Brute force costs `N·d` multiply-adds per query: 100M × 768 is about 7.7×10^10 operations, tens of milliseconds on a GPU but hundreds on CPU, and it grows linearly with N. ANN indexes trade a little recall for sublinear search by pruning the space with clusters, graphs or hashes. Flat is right when N is small (roughly up to 10^5–10^6), when exact recall is required (legal, deduplication), when a filter has already cut the candidate set to a handful, or as the ground truth you measure every ANN index against.

**Where it lives:** [t404 · Vector database motivation](../parts/11-retrieval-search-generative-models.html#t404)

**Q10 · math.** One million vectors of dimension 768 as float32: how much memory? With product quantization using 96 subquantizers of 8 bits? What does the compression buy and cost?

**Model answer.** Float32: `10^6 × 768 × 4 = 3.07 GB`. PQ with `m = 96`: one byte per subquantizer, so 96 bytes per vector = 96 MB, 32× less, plus codebooks of `96 × 256 × 8` floats ≈ 0.8 MB. Each subvector is replaced by the ID of its nearest centroid among 256. The cost is quantization error, so distances are approximate; with asymmetric distance computation you precompute query-to-centroid distances and sum table lookups. Recall drops, and you recover it by reranking the top candidates with exact vectors kept on disk or in a second tier.

**Where it lives:** [t405 · ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN](../parts/11-retrieval-search-generative-models.html#t405)

**Q11 · concept.** Explain IVF and how `nlist` and `nprobe` trade recall for latency.

**Model answer.** IVF runs k-means on the vectors into `nlist` coarse clusters, stores each vector in its nearest list, and at query time compares the query to the centroids only, then scans the `nprobe` closest lists. `nprobe = 1` is fast but misses neighbors that sit across a cluster boundary; raising `nprobe` scans more vectors, which raises recall roughly linearly in latency. Typical `nlist` is a small multiple of `sqrt(N)`, and `nprobe` is tuned to a recall target such as 0.95@10. IVF combines naturally with PQ: lists are scanned using compressed codes.

**Where it lives:** [t405 · ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN](../parts/11-retrieval-search-generative-models.html#t405)

**Q12 · concept.** Walk through HNSW insert and search. What do `M`, `efConstruction` and `efSearch` each control?

**Model answer.** HNSW is a hierarchy of navigable graphs. Insert: draw a random level, descend greedily from the top to find the entry point, then at each layer from that level down to 0 connect the new node to its `M` nearest neighbors, pruning for diverse links so clusters stay reachable. Search: greedy descent through the sparse upper layers, then best-first beam search at layer 0 with a candidate heap of size `efSearch`, returning the top k. `M` is the maximum degree (memory and connectivity), `efConstruction` the candidate list while building (index quality and build time), `efSearch` the beam at query time (recall versus latency; increasing it can only help recall). Query time is logarithmic-ish, but memory is high and deletes/updates are awkward.

**Where it lives:** [t405 · ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN](../parts/11-retrieval-search-generative-models.html#t405)

**Q13 · concept.** What problem does DiskANN solve, and how does it split state between RAM and SSD?

**Model answer.** At billion scale, holding a graph plus full vectors in RAM is too expensive. DiskANN keeps PQ-compressed vectors in RAM for distance estimation, puts the graph adjacency and full-precision vectors on SSD, and caches the hottest nodes. Its Vamana graph is single-layer with a robust pruning rule that keeps long-range edges, so a few SSD hops reach the right neighborhood. Latency is dominated by random SSD reads, so it batches candidate fetches to use the device's parallelism. The trade is high recall at billion scale on commodity hardware, paid for with SSD latency and a more complex build and update story.

**Where it lives:** [t405 · ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN](../parts/11-retrieval-search-generative-models.html#t405)

**Q14 · concept.** How does LSH turn similarity search into hashing, and why did graph indexes overtake it in practice?

**Model answer.** For cosine similarity, sample random hyperplanes and hash a vector by the signs of its projections. Two vectors collide with probability `1 − θ/π`, where θ is the angle between them, so similar vectors land in the same bucket with high probability. Build many tables, look up the query's buckets, and treat the union as candidates. It has clean guarantees and streams trivially. In practice, high recall needs many tables, which costs memory and candidate scanning; HNSW and IVF-PQ achieve better recall at the same latency on real data, so LSH survives in niches such as very-high-dimensional, distributed or update-heavy settings.

**Where it lives:** [t405 · ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN](../parts/11-retrieval-search-generative-models.html#t405)

**Q15 · concept.** Cosine, dot product and Euclidean distance: how are they related, and why does it matter for an index?

**Model answer.** For unit vectors, `||a−b||² = 2 − 2a·b`, so L2 ranking equals inner-product ranking and cosine equals dot product. Without normalization, dot product also rewards magnitude, which may be a feature (popularity-aware embeddings) or a bug. Most ANN indexes implement one metric: HNSW often uses L2, so cosine is emulated by normalizing at write and query time; PQ codebooks are trained for a metric too. Normalize once, document which metric the index really uses, and test a known neighbor: a cosine-trained embedding served through unnormalized L2 is a classic silent recall bug.

**Where it lives:** [t404 · Vector database motivation](../parts/11-retrieval-search-generative-models.html#t404)

**Q16 · system design.** 500M chunks with tenant and date metadata, p95 latency 150 ms, strict tenant isolation. How do you design filtering and sharding?

**Model answer.** Decide the filter strategy first. Post-filtering (search, then drop) collapses at low selectivity: a tenant holding 0.1% of the corpus would need a thousand candidates per hit. Pre-filtering is safe but can disconnect a graph index. Use a hybrid: shard or partition by tenant, so tenant isolation is a routing decision (and a security boundary that is easy to audit and delete), then inside a tenant apply date filters with a filtered graph walk (allowed-set traversal) or IVF lists whose metadata ranges match. Keep a sparse index per shard for hybrid recall. Replicate for throughput, cap `k`, cache hot queries, and measure recall with filters against brute force per shard.

**Where it lives:** [t406 · Tooling & production](../parts/11-retrieval-search-generative-models.html#t406)

## 3. Question Answering & RAG

```mermaid
flowchart LR
  Q["question"] --> T["query transform<br/>rewrite, expand, decompose"]
  T --> R["retrieve top-k<br/>hybrid"]
  R --> RR["rerank"]
  RR --> C["assemble context<br/>with citations"]
  C --> G["LLM answer"]
  G --> E["groundedness check"]
  E -->|weak| T
  E -->|ok| A["answer + sources"]
```

**Q17 · concept.** Extractive QA, generative QA, open-domain QA: what changes at each step, and why does open-domain need a retriever?

**Model answer.** Extractive QA takes a question and a passage and predicts a span in it (the SQuAD setup). Generative QA produces a free-form answer, usually conditioned on context. Open-domain QA gives no passage at all, so the system must find evidence among millions of documents: that is the retriever-reader architecture. A retriever is needed because parametric memory is lossy, stale and uncitable, while retrieval is exact, updatable and attributable. Multi-hop questions need several retrievals chained, since one passage rarely holds the whole answer.

**Where it lives:** [t407 · From QA to RAG](../parts/11-retrieval-search-generative-models.html#t407)

**Q18 · concept.** When do you fine-tune instead of using RAG, and when do you do both?

**Model answer.** RAG is for knowledge: facts that change, private or large corpora, and answers that must cite sources. Fine-tuning is for behavior: output format, tone, tool-calling, domain vocabulary, and reasoning style. If the model knows the facts but cannot follow the house format, fine-tune; if it follows the format but invents facts, retrieve. Many systems do both: fine-tune the small model for the task's shape, then feed retrieved evidence at inference. Consider the costs too: fine-tuning can shorten prompts, while RAG adds retrieval latency and an index to maintain.

**Where it lives:** [t407 · From QA to RAG](../parts/11-retrieval-search-generative-models.html#t407)

**Q19 · concept.** How do you choose chunk size and chunking strategy? What is parent-child chunking?

**Model answer.** Chunk size trades retrieval precision against answer completeness: small chunks embed one idea and match queries sharply, large chunks keep the surrounding context the answer needs. A common start is 200–800 tokens with 10–15% overlap, split on structure (headings, tables, code blocks) rather than fixed windows, because a table cut in half is worse than a slightly larger chunk. Parent-child chunking indexes small child chunks for matching but stores and passes the parent (or a neighbor window) to the generator, so matching is precise and the answer has context. Choose by measuring recall@k of the gold evidence and end-to-end answer quality on a dev set.

**Where it lives:** [t408 · The basic pipeline](../parts/11-retrieval-search-generative-models.html#t408)

**Q20 · math.** A query has one gold chunk. The retriever's recall@10 is 0.8 and recall@100 is 0.95. You rerank with a perfect reranker. What is the maximum end-to-end recall at each depth, and what does that say about where to spend effort?

**Model answer.** Reranking cannot create documents that were never retrieved, so with a perfect reranker end-to-end recall equals retrieval recall at the rerank depth: 0.8 for top 10, 0.95 for top 100. If you retrieve 100 but rerank only 10, you are back to 0.8. This is the recall ceiling: improve the first stage or raise `k` before tuning the reranker. Reranker latency grows with depth, so choose depth from the measured recall-versus-latency curve, not by default.

**Where it lives:** [t409 · Evaluating RAG](../parts/11-retrieval-search-generative-models.html#t409)

**Q21 · concept.** How do you evaluate a RAG system? Separate component metrics from end-to-end metrics.

**Model answer.** Component metrics: retrieval (recall@k, MRR, NDCG), context quality (context precision and recall: was the needed evidence retrieved, and was the context mostly relevant), and generation (faithfulness to the context, answer correctness, citation accuracy). End-to-end: correctness judged by humans or a validated LLM judge, refusal rate on unanswerable questions, latency and cost. RAGAS-style frameworks score faithfulness, answer relevancy, context precision and context recall with LLM judges. Debug component-wise: for a wrong answer ask first whether the evidence was missing (retrieval) or misused (generation). Synthetic test sets are cheap but must be validated against human labels.

**Where it lives:** [t409 · Evaluating RAG](../parts/11-retrieval-search-generative-models.html#t409) · [RAG & Semantic Search](../notes/rag-semantic-search.html)

**Q22 · concept.** What is Self-RAG, and what is corrective RAG (CRAG)? Which failure does each address?

**Model answer.** Self-RAG trains the model to emit reflection tokens: whether to retrieve at all, whether each passage is relevant (ISREL), whether it supports the claim (ISSUP), and whether the final answer is useful (ISUSE). Retrieval becomes on-demand and the model critiques its own evidence. CRAG grades retrieved passages with a lightweight retrieval evaluator into correct, incorrect or ambiguous: correct passages are refined (decomposed and recomposed, dropping irrelevant sentences), incorrect ones trigger a web-search fallback, ambiguous ones do both. Self-RAG targets unnecessary retrieval and unsupported answers; CRAG targets bad retrieval. Both add model calls, and a weak critic can bless bad evidence.

**Where it lives:** [t410 · RAG lineage: naive → advanced → corrective → graph / agentic](../parts/11-retrieval-search-generative-models.html#t410)

**Q23 · concept.** Why GraphRAG? When does a graph beat plain vector RAG?

**Model answer.** Vector RAG fetches chunks that resemble the query, which fails for global questions ("what themes run through these 500 reports?") and for multi-hop questions whose evidence does not lexically resemble the question. GraphRAG extracts entities and relations into a knowledge graph, clusters it into communities, summarizes each community, and answers either from local neighborhoods or by map-reduce over the summaries. It earns the indexing cost when the corpus is large, relational and queried globally or with multi-hop chains. For simple lookup questions, plain vector RAG is cheaper and usually better.

**Where it lives:** [t410 · RAG lineage: naive → advanced → corrective → graph / agentic](../parts/11-retrieval-search-generative-models.html#t410)

**Q24 · system design.** Design a production RAG service: 50M documents, daily updates, p95 3 s, must cite sources. What are the layers, and where does it fail?

**Model answer.** Layers: ingestion (parse, dedupe, chunk, embed, index with versioned document IDs and incremental updates); query understanding (rewrite or expand, decide whether to retrieve at all); hybrid retrieval with tenant and date filters; rerank; context assembly (dedupe, order, token budget, citation spans); grounded generation; post-checks (citation validity, groundedness); logging and evaluation. Typical failures: freshness lag after updates, chunks that split tables, embedding-version skew between index and query, filters that starve recall, context overflow, fabricated citations and reranker tail latency. Mitigate with cached embeddings and hot answers, async reindex, a lexical fallback, a capped rerank depth, span-checked citations and per-stage latency dashboards.

**Where it lives:** [t411 · Shipping it](../parts/11-retrieval-search-generative-models.html#t411)

## 4. Ranking & Recommender Systems

```mermaid
flowchart LR
  U["user + context"] --> CG["candidate generation<br/>two-tower + ANN"]
  CG --> RK["ranking model<br/>features, DLRM or GBDT"]
  RK --> RR["re-ranking<br/>diversity, business rules"]
  RR --> SL["slate shown"]
  SL --> FB["bandit / A-B feedback"]
  FB --> CG
```

**Q25 · concept.** Why two stages, retrieval then ranking, in both search and recommenders?

**Model answer.** Candidate generation must be cheap and high-recall over millions of items; ranking can afford an expensive model over a few hundred candidates. One model accurate over all items is too slow, and one cheap enough for all items is too coarse. Each stage optimizes a different objective: recall@k for candidates, NDCG or calibrated probability for ranking, and business rules for re-ranking. Errors compound: a ranker cannot recover an item that was never retrieved, so candidate recall is the ceiling for the whole system.

**Where it lives:** [t412 · Learning to rank](../parts/11-retrieval-search-generative-models.html#t412)

**Q26 · concept.** Pointwise, pairwise and listwise ranking: what is the loss and label in each, and when does the choice matter?

**Model answer.** Pointwise scores each item independently against a relevance or binary label (regression or logistic loss). Pairwise uses the label "A should outrank B" and penalizes the score difference (RankNet, BPR, margin hinge). Listwise optimizes a whole-list objective: LambdaMART uses NDCG deltas as lambdas, ListNet uses permutation probabilities. The choice matters when the metric is ranking-based, because pointwise treats rank 1 and rank 9 as independent examples and ignores position. LambdaMART remains a strong classic baseline; neural rankers are usually trained pairwise or by distillation from a listwise teacher.

**Where it lives:** [t412 · Learning to rank](../parts/11-retrieval-search-generative-models.html#t412)

**Q27 · math.** In LambdaMART, what is the lambda for a document pair, and why does it look like a gradient?

**Model answer.** For a pair (i, j) where i is more relevant: `λ_ij = |ΔNDCG_ij| / (1 + e^{s_i − s_j})`, where ΔNDCG is the metric change if the pair swaps and the denominator is the derivative of the pairwise logistic loss with respect to `s_i`. Summing over pairs gives `λ_i`, and each boosting round fits a regression tree to those lambdas. The ΔNDCG factor makes the push proportional to how much the metric cares about that particular swap, so mistakes at the top of the list get larger gradients. It is gradient boosting on a smooth surrogate for NDCG.

**Where it lives:** [t412 · Learning to rank](../parts/11-retrieval-search-generative-models.html#t412)

**Q28 · concept.** Matrix factorization for implicit feedback: what objective, and why not plain MSE on the observed matrix?

**Model answer.** The interaction matrix is mostly missing-not-at-random: a zero means "unknown", not "disliked". MSE over all entries treats unknown as negative and is dominated by zeros. Two standard fixes: BPR, a pairwise objective that pushes observed items above sampled unobserved ones, and weighted ALS, which treats positives with confidence `1 + α·r` and zeros with weight 1 and alternates closed-form least-squares solves over users and items. Both still assume unobserved items are mostly negative, so sampled negatives, popularity correction and content features help.

**Where it lives:** [t413 · Recommender lineage: CF → MF → deep/two-tower → sequential → generative](../parts/11-retrieval-search-generative-models.html#t413)

**Q29 · concept.** Explain two-tower retrieval. Why dot product and ANN, and what goes wrong with in-batch negatives?

**Model answer.** Separate encoders produce a user (query) embedding and an item embedding; the score is their dot product or cosine. Item vectors are precomputed and indexed, so serving costs one user encode plus one ANN lookup. A dot product makes that lookup a standard metric-space problem and lets the item tower refresh offline. In-batch negatives treat the other items in the batch as negatives: cheap, but popular items appear constantly and get over-penalized, and most negatives are easy. Fixes are the logQ correction for sampling bias, hard negatives mined from the index (ANCE-style) and a freshness-aware item tower.

**Where it lives:** [t413 · Recommender lineage: CF → MF → deep/two-tower → sequential → generative](../parts/11-retrieval-search-generative-models.html#t413)

**Q30 · concept.** SASRec, BERT4Rec, TIGER and HSTU: what is the modeling idea in each?

**Model answer.** SASRec (2018): causal self-attention over a user's item sequence, next-item prediction, decoder-style. BERT4Rec (2019): a bidirectional transformer trained with masked-item prediction (Cloze), which uses both sides but is not causal. TIGER (2023): items get semantic IDs (tuples of RQ-VAE codewords) and a seq2seq transformer generates the next item's ID autoregressively, which unifies retrieval and ranking and generalizes to cold items through shared codewords. HSTU (2024): a generative-recommender architecture for high-cardinality, non-stationary interaction streams, reformulating recommendation as sequential transduction and scaling to trillion-parameter models.

**Where it lives:** [t413 · Recommender lineage: CF → MF → deep/two-tower → sequential → generative](../parts/11-retrieval-search-generative-models.html#t413)

**Q31 · system design.** Design a recommender for an e-commerce home page: candidates, ranking, business rules. Where do cold start and feedback loops bite?

**Model answer.** Candidates: two-tower retrieval from user history and context, co-visitation ("users who bought"), trending by category, and content-based recall for new items. Features: user (history embedding, demographics), item (price, category, quality), context (device, hour), and crosses, served point-in-time-correct from a feature store. Rank with a DLRM or GBDT, then re-rank for diversity (MMR), margin, stock, ad slots and freshness. Cold start: content embeddings, bandit exploration and cross-domain signals. Feedback loops: popularity amplifies what is shown, so correct position bias, keep holdout traffic, log propensities and evaluate off-policy. Cold items and unpopular categories otherwise starve.

**Where it lives:** [t414 · Production recommender stack](../parts/11-retrieval-search-generative-models.html#t414)

**Q32 · concept.** Contextual bandits in a recommender: what is explored, what is exploited, and how do you evaluate offline?

**Model answer.** Each request is a context, each candidate is an arm with an unknown reward, and you pick an arm (or slate) to maximize cumulative reward while learning. LinUCB fits a ridge regression per arm and adds an exploration bonus `α·sqrt(xᵀA⁻¹x)` that is large where the arm is uncertain; Thompson sampling draws weights from the posterior and picks the best. Explore on a small traffic slice, not everywhere. Offline evaluation uses inverse propensity scoring: `reward / propensity(logged action)`, unbiased if the logs have full support; SNIPS normalizes for lower variance, and doubly robust estimators combine a reward model. Small propensities cause huge variance, so clip or bound them.

**Where it lives:** [t414 · Production recommender stack](../parts/11-retrieval-search-generative-models.html#t414)

## 5. Reinforcement Learning, Simulation & Embodied AI

```mermaid
flowchart LR
  S["state s"] --> P["policy π(a, s)"]
  P --> A["action a"]
  A --> E["environment<br/>or simulator"]
  E --> R["reward r<br/>next state s'"]
  R --> U["update<br/>value or policy"]
  U --> P
```

**Q33 · math.** Write the Bellman expectation and optimality equations. What is the value-iteration update, and why does it converge?

**Model answer.** `V^π(s) = Σ_a π(a|s)[R(s,a) + γ Σ_s' P(s'|s,a) V^π(s')]`, and `Q^π(s,a) = R(s,a) + γ Σ_s' P(s'|s,a) V^π(s')`. Optimality: `V*(s) = max_a [R + γ Σ P V*]` and `Q*(s,a) = R + γ Σ P max_a' Q*(s',a')`. Value iteration applies the optimality backup: `V_{k+1}(s) = max_a [R + γ Σ P V_k]`. It is a γ-contraction in the sup norm, so by the Banach fixed-point theorem it converges geometrically to the unique fixed point `V*`, with error bounded by `γ^k/(1−γ)` times the initial error.

**Where it lives:** [t415 · RL foundations](../parts/11-retrieval-search-generative-models.html#t415)

**Q34 · math.** Write the Q-learning and SARSA updates. Why does one take a max, and what does that change on the cliff walk?

**Model answer.** Q-learning: `Q(s,a) ← Q + α[r + γ max_a' Q(s',a') − Q]`. SARSA: `Q(s,a) ← Q + α[r + γ Q(s',a') − Q]`, where `a'` is the action the current policy actually takes. Q-learning is off-policy: it learns the greedy target regardless of behavior. SARSA is on-policy: it learns the value of the ε-greedy policy including its mistakes. On the cliff walk, Q-learning learns the shortest path hugging the cliff, while SARSA learns a safer path further away, because its target includes exploratory steps that can fall off. Q-learning's max causes overestimation bias, fixed by double Q-learning; with function approximation and off-policy data, both can diverge (the deadly triad).

**Where it lives:** [t415 · RL foundations](../parts/11-retrieval-search-generative-models.html#t415)

**Q35 · concept.** Why does DQN need a replay buffer and a target network?

**Model answer.** The replay buffer breaks the correlation between consecutive transitions (SGD assumes i.i.d. samples) and lets each transition be reused many times, which improves sample efficiency. The target network freezes the bootstrap target for a few thousand steps: with a target that moves on every update, the regression chases itself and can oscillate or diverge, especially with off-policy data, bootstrapping and function approximation. Freezing turns training into a sequence of supervised regressions. Reward clipping, Huber loss, ε decay, double DQN, dueling heads and prioritized replay are further stabilizers.

**Where it lives:** [t415 · RL foundations](../parts/11-retrieval-search-generative-models.html#t415)

**Q36 · math.** Write the REINFORCE gradient with a baseline. Why does the baseline not bias the estimate? What does an actor-critic add?

**Model answer.** `∇J(θ) = E[Σ_t ∇ log π_θ(a_t|s_t) (G_t − b(s_t))]`. The baseline does not change the expectation because `E[∇ log π(a|s) b(s)] = b(s) Σ_a ∇π(a|s) = b(s) ∇1 = 0`; it only reduces variance, and the best state-dependent baseline is close to `V(s)`. `G_t` is a high-variance Monte Carlo return. An actor-critic bootstraps a critic `V_φ` or `Q_φ` and uses the advantage `A = Q − V` (or `r + γV(s') − V(s)`) as both return estimate and baseline: lower variance, some bias, and the critic must be trained alongside the actor.

**Where it lives:** [t415 · RL foundations](../parts/11-retrieval-search-generative-models.html#t415)

**Q37 · concept.** Explain the PPO clipped objective. Why clip, and what does GRPO change?

**Model answer.** `L_CLIP = E[min(r_t Â_t, clip(r_t, 1−ε, 1+ε) Â_t)]` with `r_t = π_new/π_old`. The ratio lets you reuse a batch for several epochs; clipping removes the incentive to push the ratio outside the band when the advantage is positive (or inside when negative), a cheap surrogate for a trust region. Without it, multiple epochs on the same data move the policy too far and collapse. GRPO drops the value network: sample a group of answers per prompt, use the group's mean and standard deviation as the baseline, so `Â = (r − mean)/std`, then apply a PPO-like clipped ratio. That saves critic memory and avoids critic bias, but needs several samples per prompt and only works when rewards are comparable within a group.

**Where it lives:** [t415 · RL foundations](../parts/11-retrieval-search-generative-models.html#t415)

**Q38 · concept.** Exploration versus exploitation: give UCB1 and Thompson sampling, and define regret.

**Model answer.** Regret is `T·best arm reward − reward actually collected`; good algorithms keep it sublinear. UCB1 pulls each arm once, then picks `argmax(mean_i + sqrt(2 ln t / n_i))`: the bonus shrinks as an arm is tried, giving logarithmic regret for stationary rewards. Thompson sampling keeps a posterior per arm (Beta for Bernoulli), draws one value per arm, and plays the argmax: Bayesian, empirically strong, and good with delayed feedback. Both buy information (uncertainty) with reward. Neither handles non-stationarity without discounting or sliding windows, which is why recommenders use discounted or contextual variants.

**Where it lives:** [t415 · RL foundations](../parts/11-retrieval-search-generative-models.html#t415)

**Q39 · concept.** Model-based RL and Dyna: what do you gain, what can go wrong, and how does sim-to-real reuse the idea?

**Model answer.** Learn or assume a dynamics model and plan inside it (value iteration on the model, or model-predictive control), which greatly improves sample efficiency when real steps are expensive. Risks: model error compounds over long rollouts, and the policy optimizes against model flaws ("model exploitation"). Mitigate with short rollouts, ensembles or uncertainty penalties, and real-data correction. Dyna interleaves real updates with imagined ones: after each real transition, run several Q-updates using the learned model on stored state-actions. Robotics sim-to-real is this pattern with a physics simulator as the model: domain randomization samples friction, mass, latency and visuals during training so the real world looks like one more sample, and system identification tunes the simulator toward measured reality. Randomize where uncertain, identify where measurable, then validate on hardware inside a safety envelope.

**Where it lives:** [t416 · Simulation & digital twins](../parts/11-retrieval-search-generative-models.html#t416)

**Q40 · concept.** Behavior cloning versus RL for robot policies: what breaks in imitation, and where do vision-language-action models fit?

**Model answer.** Behavior cloning is supervised learning on expert state-action pairs: simple and stable, but it learns `p(a|s)` only on the expert's state distribution, so small errors drift into states the expert never visited, where it has no data; error compounds roughly quadratically in the horizon. DAgger fixes the distribution by querying the expert in the student's own states. RL optimizes the actual task reward but needs a simulator or safe real-world exploration and a reward design. VLA models (RT-2, π0) pretrain a vision-language model and fine-tune it to emit actions (RT-2 as text tokens, π0 with a flow-matching action head): they inherit semantic generalization and can be refined with RL. The practical stack is pretrain on web data, imitate robot data, then refine with RL in simulation.

**Where it lives:** [t417 · Embodied AI](../parts/11-retrieval-search-generative-models.html#t417)

## 6. Generative Model Families & Their Evaluation

```mermaid
flowchart LR
  AE["autoencoder idea"] --> VAE["VAE<br/>ELBO"]
  AE --> GAN["GAN<br/>adversarial"]
  AE --> FL["flows<br/>invertible, exact likelihood"]
  AE --> AR["autoregressive<br/>exact likelihood, slow"]
  AE --> EBM["energy / score<br/>Langevin sampling"]
  VAE --> EV["evaluation:<br/>IS, FID, precision/recall, CLIP, humans"]
  GAN --> EV
  FL --> EV
  AR --> EV
  EBM --> EV
```

**Q41 · math.** Derive the VAE evidence lower bound. What are its two terms, and where does the reparameterization trick come in?

**Model answer.** `log p(x) = log ∫ p(x|z)p(z) dz`. Introduce `q(z|x)`: `log p(x) = log E_q[p(x,z)/q(z|x)] ≥ E_q[log p(x,z) − log q(z|x)]` by Jensen. That splits into `E_q[log p(x|z)] − KL(q(z|x) || p(z))`: a reconstruction term and a regularizer pulling the posterior toward the prior. The gap is exactly `KL(q(z|x) || p(z|x))`, so a better `q` tightens the bound. Sampling `z ~ q` blocks gradients, so reparameterize `z = μ + σ ⊙ ε` with `ε ~ N(0,I)`, which moves randomness to `ε` and leaves a differentiable path through `μ` and `σ`. The KL between diagonal Gaussians is closed form: `½ Σ (σ² + μ² − 1 − log σ²)`. The same KL is why VAEs blur (Gaussian likelihood hedges over ambiguity) and why strong decoders suffer posterior collapse (the KL drives `q` to the prior and the latent is ignored); β-VAE, free bits and KL warm-up trade reconstruction against that.

**Where it lives:** [t418 · Autoencoders → VAEs](../parts/11-retrieval-search-generative-models.html#t418)

**Q42 · math.** Write the GAN minimax objective. What is the optimal discriminator, and what does the generator minimize then?

**Model answer.** `min_G max_D E_{x~p_data}[log D(x)] + E_{z~p_z}[log(1 − D(G(z)))]`. For fixed G, pointwise maximization gives `D*(x) = p_data(x)/(p_data(x) + p_g(x))`. Substituting back gives `−log 4 + 2·JSD(p_data || p_g)`, so the generator minimizes the Jensen-Shannon divergence. Two consequences: when supports are nearly disjoint the JS is saturated and the generator's gradient vanishes, which is why practice uses the non-saturating `−log D(G(z))`; and the game is a saddle-point search, not a single loss to descend, so it can cycle instead of converge.

**Where it lives:** [t419 · GANs](../parts/11-retrieval-search-generative-models.html#t419)

**Q43 · concept.** Mode collapse: why does it happen, and what actually helps? Where does WGAN fit?

**Model answer.** The generator maximizes the discriminator's score, and a few extremely convincing samples can do that while ignoring the rest of the distribution; the discriminator only sees samples, never the modes that were missed, and saturated JS gives no gradient toward them. What helps: minibatch features (the discriminator sees a batch and can spot low diversity), spectral normalization, unrolled GANs, class-conditional training, and evaluation that measures coverage (precision/recall) rather than only FID. WGAN replaces JS with the Wasserstein-1 distance, estimated by a 1-Lipschitz critic (weight clipping, then the gradient penalty WGAN-GP): the distance still has useful gradients when distributions are disjoint and correlates better with sample quality, though it does not guarantee mode coverage.

**Where it lives:** [t419 · GANs](../parts/11-retrieval-search-generative-models.html#t419)

**Q44 · concept.** Normalizing flows: state the change-of-variables formula. Why must the map be invertible with a cheap Jacobian determinant?

**Model answer.** `log p_x(x) = log p_z(f(x)) + log |det ∂f(x)/∂x|`, with the inverse form `p_x(x) = p_z(f^{-1}(x)) |det ∂f^{-1}(x)/∂x|`. The determinant of the full Jacobian is O(d³) naively, so each layer is designed so it is cheap: coupling layers (RealNVP) split the vector, transform one half conditioned on the other, giving a triangular Jacobian whose determinant is the product of the diagonal; autoregressive flows do the same with a causal structure; invertible 1×1 convolutions mix channels. Invertibility is needed for both training (x → z, likelihood) and sampling (z → x). The trade-off is exact likelihood and fast sampling in a fixed number of steps, versus an architecture constrained to bijections, which limits expressivity at a given depth.

**Where it lives:** [t420 · Flows, energy & score models, autoregressive](../parts/11-retrieval-search-generative-models.html#t420)

**Q45 · concept.** Energy-based models and score-based generation: how is `p(x)` defined, and how do you sample from it without knowing the normalizer?

**Model answer.** `p_θ(x) = exp(−E_θ(x))/Z_θ`, with `Z` intractable, so neither maximum likelihood nor direct sampling is easy. But `∇_x log p(x) = −∇_x E(x)`: the normalizer disappears in the gradient. Langevin dynamics samples with `x_{t+1} = x_t + η ∇_x log p(x_t) + sqrt(2η) ε_t`, which converges to `p` for small steps and enough iterations. Score matching trains the score without knowing `Z`; denoising score matching adds noise and regresses the score of the noisy distribution, whose target is `(x_0 − x_t)/σ²` (equivalently `−ε/σ`). Diffusion is the multi-noise-level version of this same idea.

**Where it lives:** [t420 · Flows, energy & score models, autoregressive](../parts/11-retrieval-search-generative-models.html#t420)

**Q46 · concept.** Autoregressive image models from PixelCNN to VQGAN: what is the likelihood, what is the cost, and why did VQGAN split it into two stages?

**Model answer.** Autoregressive models factor `p(x) = Π_i p(x_i | x_<i)` and maximize exact likelihood. PixelCNN masks convolutions so each pixel sees only earlier ones (and keeps a receptive field, unlike a plain RNN), which gives exact log-likelihood but slow sequential sampling. Modeling raw 256-level pixels spends capacity on imperceptible low-level detail. VQGAN first learns a discrete codebook latent with a VQ-VAE (perceptual plus adversarial reconstruction loss), then models the code sequence autoregressively with a transformer: shorter sequences, better perceptual quality, and the transformer handles long-range structure while the codebook handles pixels.

**Where it lives:** [t420 · Flows, energy & score models, autoregressive](../parts/11-retrieval-search-generative-models.html#t420)

**Q47 · math.** Write the Inception Score and FID. What is wrong with each, and what do precision and recall add?

**Model answer.** `IS = exp(E_{x~p_g} KL(p(y|x) || p(y)))`, with `y` from an Inception classifier: it rewards confident and class-diverse samples. Flaws: it never looks at real data (garbage can score high if the classifier is confident), it is tied to ImageNet classes, it cannot see within-class collapse, and it depends on preprocessing. `FID = ||μ_r − μ_g||² + Tr(Σ_r + Σ_g − 2(Σ_rΣ_g)^{1/2})` between Gaussians fitted to Inception features of real and generated sets. Flaws: the Gaussian assumption, sample-size bias (fewer samples gives worse FID), dependence on the feature space (not calibrated to human judgment), and it entangles quality with diversity. Precision/recall for generators separate the two: precision is the share of fakes near the real manifold, recall is the share of the real manifold covered. Report FID with precision/recall and, for text-conditioned models, a CLIP-style alignment score plus human checks.

**Where it lives:** [t421 · Evaluating generative models](../parts/11-retrieval-search-generative-models.html#t421) · [Evaluating Generative Models](../notes/evaluating-generative-models.html)

**Q48 · concept.** How do you evaluate and harden a generative model against misuse, such as deepfakes and adversarial inputs?

**Model answer.** Misuse evaluation: probe for impersonation (faces, voices), provenance bypass (stripping watermarks or metadata), and policy violations, with red-team prompts and a labelled set of generated fakes. Detection is an arms race: classifiers on frequency artifacts or learned features, watermarking (provenance signals embedded at generation), and content credentials. No detector is reliable under compression or re-generation, so the deployment answer is layered: provenance at generation, detection at distribution, rate limits and abuse monitoring, and disclosure. For adversarial robustness, test small perturbations to the conditioning input (image edits, prompt noise, adversarial patches) that flip the output, and report attack success rate alongside clean quality; adversarial training or input purification helps a little, and per-pixel guarantees are not achievable for these models.

**Where it lives:** [t422 · Misuse & robustness](../parts/11-retrieval-search-generative-models.html#t422)

## 7. Diffusion → Flow Matching & Generative Applications

```mermaid
flowchart LR
  X0["x0 data"] --> Q["forward: add noise<br/>q(xt given x0)"]
  Q --> XT["xT ~ N(0, I)"]
  XT --> REV["reverse: denoise<br/>εθ or vθ"]
  T["text / control"] --> REV
  REV --> CFG["classifier-free<br/>guidance"]
  CFG --> OUT["sample"]
```

**Q49 · code.** Write the forward process in closed form and the DDPM training loss in five lines of PyTorch. Why does predicting noise work when the goal is to generate data?

**Model answer.** With `α_t = 1 − β_t` and `ᾱ_t = Π α_s`: `q(x_t|x_0) = N(sqrt(ᾱ_t) x_0, (1 − ᾱ_t) I)`, so `x_t = sqrt(ᾱ_t) x_0 + sqrt(1 − ᾱ_t) ε`.

```python
t = torch.randint(0, T, (B,))
ab = alphas_bar[t][:, None, None, None]
xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
pred = model(xt, t)
loss = F.mse_loss(pred, noise)
```

The variational bound reduces to a weighted sum of denoising terms, and dropping the weights gives this simple loss. Predicting noise is equivalent to predicting the score, since `∇ log q(x_t) = −ε / sqrt(1 − ᾱ_t)`; the network learns the direction from noise back toward data, and sampling iterates that with a known Gaussian transition. The same network can instead predict `x_0` or `v = sqrt(ᾱ) ε − sqrt(1 − ᾱ) x_0`; the targets are algebraically related but differently weighted, which changes stability at high noise.

**Where it lives:** [t423 · Diffusion mechanics](../parts/11-retrieval-search-generative-models.html#t423)

**Q50 · concept.** DDPM, DDIM and consistency models all sample from the same trained denoiser. What does each change, and how many steps does each need?

**Model answer.** DDPM samples the Markov reverse chain, injecting fresh noise at every step: 1000 steps for the original models, and stochastic. DDIM constructs a non-Markovian forward family with the same marginals, hence the same training objective, but its reverse process becomes deterministic when `η = 0`: `x_{t-1} = sqrt(ᾱ_{t-1}) x̂_0 + sqrt(1 − ᾱ_{t-1}) ε̂`, following an ODE. Because the marginals match, you can skip steps, taking a subsequence of 10–50 and still landing near the data manifold; `η` interpolates back to DDPM. Consistency models go further: they train a map `f(x_t, t) ≈ x_0` with a self-consistency loss over pairs on the same ODE trajectory, so one to four steps suffice. The direction is always the same trade: fewer steps, less diversity and quality headroom, more distillation complexity.

**Where it lives:** [t424 · Lineage: DDPM → DDIM → latent → DiT → consistency / flow matching](../parts/11-retrieval-search-generative-models.html#t424)

**Q51 · math.** Classifier-free guidance: write the update. Why does `w > 1` improve prompt adherence and hurt diversity?

**Model answer.** Train one network both conditionally and unconditionally (drop the condition with probability `p_uncond`, often 10–20%), then sample with `ε̃ = ε_uncond + w(ε_cond − ε_uncond)`, equivalently `(1+w) ε_cond − w ε_uncond`, with `w ≥ 1`. This sharpens the conditional distribution: it amplifies the score direction that makes the condition more likely, so samples sit in high `p(c|x)` regions and follow the prompt more literally. Sharpening necessarily removes modes, so diversity falls, and too large `w` produces saturation artifacts. Classifier guidance did the same with `∇ log p(c|x)` from a separate classifier; CFG removes that classifier by training the unconditional branch. The useful range is model- and task-specific, typically a few units to about ten for images.

**Where it lives:** [t424 · Lineage: DDPM → DDIM → latent → DiT → consistency / flow matching](../parts/11-retrieval-search-generative-models.html#t424)

**Q52 · concept.** Latent diffusion and DiT: what does each change, and what do you gain?

**Model answer.** Latent diffusion moves the whole diffusion process into the latent space of a pretrained autoencoder: Stable Diffusion encodes 512×512×3 to 64×64×4, a 48× reduction in elements, runs the denoiser there, and decodes at the end. That makes attention and convolution far cheaper and lets the denoiser focus on semantics while the VAE handles pixels; text enters through cross-attention. The cost is a reconstruction ceiling (small text and faces suffer) and a two-stage pipeline. DiT replaces the U-Net with a transformer on patchified latents, conditioned by AdaLN-Zero: it scales cleanly with Gflops and inherits the transformer toolkit. MMDiT goes further, keeping text and image tokens in separate streams with joint attention (used by SD3 and FLUX), so each modality has its own parameters but they interact. Trade-offs: attention is quadratic in image tokens, so high resolution needs compression, windows or more VAE downsampling.

**Where it lives:** [t424 · Lineage: DDPM → DDIM → latent → DiT → consistency / flow matching](../parts/11-retrieval-search-generative-models.html#t424)

**Q53 · math.** Flow matching: define the interpolant, the velocity target and the loss. Why is it simulation-free?

**Model answer.** Pick `x_0 ~ p_data`, `x_1 ~ N(0,I)`, and the straight path `x_t = (1−t)x_0 + t x_1`. Along it `v_t = dx_t/dt = x_1 − x_0`, a constant. The conditional flow-matching loss is `E ||v_θ(x_t, t) − (x_1 − x_0)||²`, regressing the network on that known velocity. It is simulation-free because you never integrate the ODE to get training targets: for a fixed conditional path the velocity is known in closed form, and the marginal velocity field equals the conditional one in expectation. Sampling integrates `dx/dt = v_θ(x,t)` from noise to data, with Euler or a higher-order solver in a handful of steps. Diffusion is the variance-preserving special case; optimal-transport paths are straighter, and rectified-flow reflow straightens them further, trading an extra training pass for fewer sampling steps.

**Where it lives:** [t424 · Lineage: DDPM → DDIM → latent → DiT → consistency / flow matching](../parts/11-retrieval-search-generative-models.html#t424)

**Q54 · concept.** ControlNet and image editing: how do you condition a frozen text-to-image model on a pose map, and how do inpainting and img2img differ?

**Model answer.** ControlNet copies the encoder blocks of the frozen diffusion model, keeps the original weights locked, trains the copy on the control signal (pose, depth, edges, segmentation), and injects its features through zero-initialized convolutions. At initialization the injected features are zero, so the model is unchanged and training starts from identity; the pretrained prior is preserved while the control branch learns. Inpainting keeps the known pixels as conditioning (or as extra channels with the mask) and denoises only the hole, so surrounding context constrains the fill. img2img encodes the input, adds noise up to a chosen strength, then denoises: low strength keeps structure, high strength allows a new image that follows the prompt. Both reuse the same latent machinery, and inversion-based variants extend them to editing real images; the same machinery does outpainting and super-resolution.

**Where it lives:** [t425 · Controllable text-to-image & editing](../parts/11-retrieval-search-generative-models.html#t425)

**Q55 · concept.** Beyond images: how does video diffusion differ from image diffusion, and what changes for 3D and audio?

**Model answer.** Video adds time, so the latent is 3D (a video VAE compresses frames and time), attention alternates spatial and temporal blocks (or does full 3D attention in small windows), and the model must keep objects consistent across frames while modelling motion; compute, memory and long-sequence attention are the bottlenecks, and evaluation is harder because temporal artefacts (flicker, drift) matter. 3D is often generated through 2D priors: multi-view diffusion, NeRFs or Gaussian splats optimized from generated views, and score distillation that pushes a 3D representation to look good from every angle. Audio is usually tokenized with a neural codec and then generated autoregressively or with diffusion over the tokens, with duration and text conditioning. Open flow-matching DiT video models such as Wan 2.2 and HunyuanVideo 1.5 are the current wave; the shared pattern is a compressed latent, a conditional denoiser and a decoder.

**Where it lives:** [t426 · Beyond images](../parts/11-retrieval-search-generative-models.html#t426)

**Q56 · concept.** Synthetic data for training: how do you generate it, filter it, and avoid contamination? When does it hurt?

**Model answer.** Generation: self-instruct bootstraps a seed set of tasks by prompting a strong model to write new instructions and answers, then filtering and adding the survivors back; evol-instruct mutates prompts to be deeper or broader; distillation samples a teacher on a target distribution. Filtering: dedupe (exact and near), quality classifiers or judges, execution or verifier checks for code and math, and diversity control by clustering prompts and sampling per cluster. Contamination: n-gram match against benchmark test sets and drop overlaps, and keep the generation prompt from quoting the benchmark. It helps when real labels are scarce, when you need reasoning traces or a specific format, or to balance rare classes; it hurts when recursively trained on the model's own output (drift and collapse), when the teacher's errors are copied at scale, or when synthetic data shifts the style away from the deployment distribution. Mix with real data and measure on a held-out real set.

**Where it lives:** [t427 · Synthetic data for training](../parts/11-retrieval-search-generative-models.html#t427)

## 8. Trustworthy ML: Fairness, Privacy, Explainability

```mermaid
flowchart TB
  F["fairness<br/>parity, equalized odds, calibration"] --> M["model + documentation"]
  P["privacy<br/>DP, federated, MPC"] --> M
  E["explainability<br/>SHAP, LIME, PDP/ALE, attention"] --> M
  M --> A["audit, contestability, monitoring"]
```

**Q57 · concept.** Define demographic parity, equalized odds and calibration. Why can you not have all three?

**Model answer.** Demographic parity: `P(Ŷ=1|A=0) = P(Ŷ=1|A=1)`, equal positive rates. Equalized odds: equal true-positive and false-positive rates across groups. Equal opportunity: equal TPR only. Calibration within groups: `P(Y=1 | Ŝ=s, A=a) = s` for every group. If base rates differ and the predictor is imperfect, calibration plus equal TPR plus equal FPR is impossible (Kleinberg, Mullainathan and Raghavan 2016; Chouldechova 2017 showed the same for PPV). Intuition: with different prevalence, matching both error rates forces different PPV, and matching PPV forces different error rates. Choosing among them is a policy decision about which errors cost whom, informed by the legal context, not a purely technical one.

**Where it lives:** [t428 · Fairness](../parts/11-retrieval-search-generative-models.html#t428)

**Q58 · concept.** Pre-, in- and post-processing mitigation: give an example of each and when you would choose it.

**Model answer.** Pre-processing repairs data or labels: reweighting or resampling, removing proxy features, relabeling biased targets. It is model-agnostic but needs the sensitive attribute and cannot fix a model you do not train. In-processing builds fairness into training: an equalized-odds penalty, adversarial removal of the attribute, constrained optimization, or fair representation learning. It gives the best accuracy/fairness frontier but is harder to tune and its guarantee only holds on the training distribution. Post-processing adjusts outputs: group-specific thresholds for equalized odds, calibrated probability adjustments, or rejecting a model. It is cheapest, works on black boxes and vendors, but needs the attribute at inference and may look like explicit differential treatment. Choose by what you control: data team → pre, you own the model → in, you must fix someone else's → post; document the trade-off.

**Where it lives:** [t428 · Fairness](../parts/11-retrieval-search-generative-models.html#t428)

**Q59 · math.** Define (ε, δ)-differential privacy. Derive the Laplace noise for a query of sensitivity Δ, and state composition.

**Model answer.** A randomized mechanism `M` is `(ε,δ)`-DP if for all neighboring datasets `D, D'` and all events `S`: `P(M(D) ∈ S) ≤ e^ε P(M(D') ∈ S) + δ`. It bounds how much one person's record can change the output distribution. For `f` with `Δ_1 = max_{D~D'} ||f(D) − f(D')||_1`, the Laplace mechanism returns `f(D) + Lap(Δ/ε)`: the density ratio is `exp(−|x|ε/Δ) ≤ e^ε`. Sensitivity is a property of the query, not the data (count: 1; mean over bounded range: `range/n`). Composition: sequential mechanisms give `(Σε_i, Σδ_i)`-DP, and advanced or moments accounting gives roughly `sqrt(k)·ε` for `k` Gaussian mechanisms. Post-processing is free. δ allows rare catastrophic events; for `(ε,δ)` use the Gaussian mechanism with `σ = sqrt(2 ln(1.25/δ))·Δ_2/ε`.

**Where it lives:** [t429 · Privacy](../parts/11-retrieval-search-generative-models.html#t429)

**Q60 · concept.** DP-SGD and federated learning: what does each protect, and what is the privacy cost?

**Model answer.** DP-SGD: compute per-example gradients, clip each to norm `C`, sum, add `N(0, σ²C²I)`, average, step. Clipping bounds the sensitivity to one example and the noise hides it; a moments accountant tracks the budget across steps. Costs: clipping biases updates (large-gradient examples are shrunk), noise slows convergence, the budget grows with epochs, and even `ε ≈ 8` can cost accuracy on small datasets. Federated learning keeps raw data on clients and averages local updates (FedAvg), so it protects data locality, but not privacy: updates leak through gradient inversion and membership inference, and the server sees individual contributions. Make it private with secure aggregation (the server sees only the sum, via secret sharing or MPC), client-level DP (clip each client's update, add noise to the aggregate), and contribution limits. Non-IID data and communication cost are the practical pains (FedProx, compression).

**Where it lives:** [t429 · Privacy](../parts/11-retrieval-search-generative-models.html#t429)

**Q61 · concept.** What is membership inference, what is model inversion, and which defenses actually reduce them?

**Model answer.** Membership inference asks, given a model and a candidate record, whether that record was in training; the signal is overconfidence or lower loss on training points, and shadow models calibrate a threshold. Model inversion reconstructs a representative input (or sensitive attributes) from queries to the model. Defenses that help: regularization and early stopping (shrink the generalization gap), output perturbation and confidence rounding, and differentially private training, which is the only one with a formal guarantee. Limiting per-record influence (data pruning, deduplication) helps too. Evaluate attacks by AUC or TPR at a fixed low FPR on canaries with a known membership split, not by attack accuracy alone.

**Where it lives:** [t429 · Privacy](../parts/11-retrieval-search-generative-models.html#t429)

**Q62 · concept.** SHAP: which axioms does it satisfy, how is it computed for trees versus arbitrary models, and when does it mislead?

**Model answer.** Shapley values from cooperative game theory: feature `i` gets its average marginal contribution over all orderings, `φ_i = Σ_{S⊆F\{i}} |S|!(|F|−|S|−1)!/|F|! · [v(S∪{i}) − v(S)]`. Axioms: local accuracy (values sum to the prediction minus the baseline), missingness (an absent feature gets zero), consistency (if a feature matters more in a new model, its value cannot decrease). Exact computation is exponential. KernelSHAP samples coalitions with a kernel weighting; TreeSHAP is exact and polynomial-time for tree ensembles. It misleads when features are correlated (credit is shared arbitrarily and the "missingness" background is unrealistic), when the baseline is arbitrary, and when it is read causally: SHAP attributes the prediction, not the outcome. It is also unstable under model changes and expensive at scale.

**Where it lives:** [t430 · Explainability & interpretability](../parts/11-retrieval-search-generative-models.html#t430)

**Q63 · concept.** LIME, PDP/ICE/ALE: what does each show, and where does each lie?

**Model answer.** LIME fits a sparse linear surrogate on samples perturbed around the instance, weighted by proximity: local and model-agnostic, but unstable (perturbations can be off-manifold, sampling noise changes the explanation) and only as faithful as the surrogate. PDP varies one feature over its grid, averages predictions over the data's marginal distribution of the others: it shows the average effect, but when features correlate it extrapolates to combinations that never occur. ICE plots the per-instance curves that PDP averages, exposing heterogeneity. ALE accumulates prediction differences in small windows along the feature, so it never evaluates off-manifold points, at the cost of being less directly interpretable. Use PDP to see the shape, ICE to see disagreement, ALE when correlation is strong, and validate any of them with a perturbation test.

**Where it lives:** [t430 · Explainability & interpretability](../parts/11-retrieval-search-generative-models.html#t430)

**Q64 · concept.** Attention maps as explanations: what do they show, why are they not explanations, and what makes an explanation actionable in a high-stakes setting?

**Model answer.** An attention map shows the normalized weights a layer used, i.e. where it looked, not what caused the prediction. Downstream layers may ignore attended information, attention weights can be changed without changing predictions, and many attention distributions give the same output. Jain and Wallace show attention can be unfaithful; Wiegreffe and Pinter reply that it can still be useful as one signal if tested for faithfulness. High-stakes explanations need provenance, a stable method, a stated baseline, human-evaluated comprehensibility, and contestability: the person can see the reason, challenge it, and get a correction. That is why documentation (model cards, datasheets) and a human-review path matter as much as the attribution method; "explanation theater" is a pretty plot with no decision attached.

**Where it lives:** [t430 · Explainability & interpretability](../parts/11-retrieval-search-generative-models.html#t430)

## 9. Applied Domains

```mermaid
flowchart LR
  DOC["document image"] --> DET["text detection<br/>DBNet"]
  DET --> REC["recognition<br/>CRNN + CTC"]
  REC --> LAY["layout, tables, forms"]
  LAY --> EXT["information extraction"]
  EXT --> OUT["database / search / RAG"]
```

**Q65 · concept.** Walk through a document-AI pipeline from page image to structured fields. Where do errors compound, and when do you replace it with a VLM?

**Model answer.** Detection finds text regions (EAST or DBNet, which predicts a probability map and a threshold map and binarizes differentiably), recognition turns each crop into a string (CRNN: CNN features, a sequence model, CTC loss that marginalizes over alignments with a blank token), layout analysis groups blocks, tables and form fields (LayoutLM fuses text, bounding boxes and image), and extraction maps them to fields. Errors compound: a missed region is unrecoverable, a bad crop hurts recognition, and a wrong table structure corrupts the extraction. End-to-end VLMs (Donut, PaddleOCR-VL, DeepSeek-OCR, olmOCR) read the page image to Markdown in one pass and handle messy layouts and tables better, but are slower, costlier and can hallucinate text. Choose the pipeline when you need control and per-stage debugging, the VLM when the layout is wild and the volume is manageable, and often a hybrid: detection for crops, VLM for structure. Evaluate per-field exact match and table accuracy, not only character error rate.

**Where it lives:** [t431 · Document AI & OCR: pipeline → end-to-end → VLM](../parts/11-retrieval-search-generative-models.html#t431)

**Q66 · concept.** Anomaly detection: compare statistical baselines, isolation forests and autoencoders. How do you set a threshold without labels?

**Model answer.** Statistical baselines (z-score, seasonal decomposition, changepoint detection) are interpretable and cheap but assume a distribution. Isolation forests isolate points with random splits: anomalies need fewer splits, scored as `2^(−E[h(x)]/c(n))`, with no distance metric or density estimate, fast and robust in low-to-moderate dimension. Autoencoders learn to reconstruct normal structure; high reconstruction error flags anomalies, and they handle high-dimensional or image data, at the price of needing normal training data and careful capacity (too strong an AE reconstructs anomalies too). Without labels, set the threshold from the score distribution (top-q by the alert budget), or label a small uncertain set actively; measure precision at the budget by injecting known anomalies and by a shadow deployment. Drift is the real enemy: the "normal" distribution moves, so monitor scores and retrain or adapt the threshold.

**Where it lives:** [t432 · Anomaly detection](../parts/11-retrieval-search-generative-models.html#t432)

**Q67 · concept.** Tabular ML in production: when does deep learning beat gradient boosting, and what do you monitor?

**Model answer.** On medium tabular data, GBDTs (XGBoost, LightGBM, CatBoost) usually match or beat neural nets with less tuning; deep learning wins with very large datasets, mixed text/image fields, multi-task or transfer settings, or when you need end-to-end embeddings. Production quality comes mostly from features and the pipeline, not the model choice. Monitor input drift per feature (PSI, KS), prediction drift, label delay and realized performance, segment-level performance, upstream null/type changes, and training-serving skew (point-in-time correctness of features). Batch scoring is simpler and right for daily decisions; online needs a feature store and low latency. Version data and models, keep a shadow model, and retrain on drift.

**Where it lives:** [t433 · Tabular ML in production](../parts/11-retrieval-search-generative-models.html#t433)

**Q68 · concept.** Time-series deep learning: why dilated causal convolutions, what do transformer forecasters add, and what is probabilistic forecasting?

**Model answer.** A TCN (WaveNet-style) stacks dilated causal convolutions: the receptive field grows exponentially with depth, training parallelizes with no recurrence, and the causal mask prevents leakage. Transformers add content-based attention over long context and handle irregular patterns; patching cuts sequence length and helps. Probabilistic forecasting predicts a distribution rather than a point (quantiles, mixture densities, samples), because decisions need uncertainty: train quantiles with the pinball loss, evaluate with CRPS and calibration. Foundation models (TimesFM, Chronos, TiRex) forecast zero-shot across series, but always check they beat a seasonal naive baseline on your data. Split by time, and never let future values leak into features.

**Where it lives:** [t434 · Time-series deep learning](../parts/11-retrieval-search-generative-models.html#t434)

**Q69 · concept.** Biology and AI: where do protein language models and structure predictors fit, and what do you do for single-cell data?

**Model answer.** Protein language models (ESM-style) are transformers trained on masked amino-acid prediction over millions of sequences; the learned embeddings transfer to function prediction, variant effects and design, because evolutionary constraints are encoded in the weights. Structure prediction (AlphaFold 2: Evoformer plus a structure module; AlphaFold 3: Pairformer plus a diffusion module for complexes) solves the folding problem given a sequence and multiple-sequence alignment. In design the loop is generate sequence → predict structure/function → filter. Single-cell: log-normalize and select highly variable genes, embed (PCA), cluster (Leiden), annotate with marker genes, then infer trajectories or condition-specific differential expression; foundation models are emerging but classical pipelines remain the baseline. Beware batch effects and leakage across donors.

**Where it lives:** [t435 · Biology & AI](../parts/11-retrieval-search-generative-models.html#t435)

**Q70 · concept.** Entity resolution: how do blocking, Fellegi-Sunter and thresholds fit together, and why does active learning help?

**Model answer.** Comparing all pairs is `O(n²)`, so blocking groups records by cheap keys (n-grams, phonetic codes, embedding ANN) and compares only within blocks; the trade is candidate recall versus volume. Fellegi-Sunter is probabilistic matching: assume a latent match/non-match, estimate `m` (probability of a field agreement given a match) and `u` (given a non-match), and the match weight is `Σ log(m/u)` over agreeing and disagreeing fields; the sum compares to thresholds. Thresholds come from a cost model (false link versus missed link) plus a review band for clerks. Active learning labels the most uncertain pairs (entropy, disagreement), which is much cheaper than random labeling and adapts to the domain. Evaluate with pair precision/recall and cluster metrics (BCubed, cluster F1), not just accuracy.

**Where it lives:** [t436 · Entity resolution](../parts/11-retrieval-search-generative-models.html#t436)

**Q71 · concept.** Knowledge graphs: RDF versus property graphs, and how do TransE, RotatE and ComplEx embed them?

**Model answer.** RDF stores triples (subject, predicate, object) with URIs, is mergeable and schema-light, and queries with SPARQL. Property graphs have nodes and edges with key-value properties and query with Cypher; they fit application data more directly. Embeddings score triples: TransE models `h + r ≈ t`, cheap but weak on symmetric and one-to-many relations; RotatE rotates in complex space, `h ∘ r ≈ t` with `|r_i| = 1`, which handles symmetry and composition; ComplEx uses a Hermitian dot product in complex space and models antisymmetry. They train with a margin or cross-entropy over negative triples. For generation, a KG grounds the LLM: retrieve a subgraph, verbalize triples, cite them, which reduces hallucination and adds provenance.

**Where it lives:** [t437 · Knowledge graphs](../parts/11-retrieval-search-generative-models.html#t437)

**Q72 · concept.** Neurosymbolic AI: give one neural→symbolic and one symbolic→neural example, and one limitation.

**Model answer.** Neural→symbolic: a model extracts entities or proposes a program, then a symbolic engine does exact reasoning (the LLM writes SQL, SPARQL or Datalog, and the engine executes and checks it). Symbolic→neural: rules or a solver generate training signal, such as constraints in the loss, a Datalog teacher, or program synthesis where the model searches programs scored by execution. Differentiable programming blurs the two with soft logic and differentiable interpreters. The limitation is the interface: extraction errors poison the reasoner, rigid constraints fit noisy data badly, and credit assignment across the boundary is awkward. LLM tool use is the practical version: the model plans and the tool guarantees arithmetic or verifiable execution.

**Where it lives:** [t438 · Neurosymbolic AI](../parts/11-retrieval-search-generative-models.html#t438)

---

*Every question above was written for this page. Where a claim is a specific number, it comes from the primary paper or the standard reference in the linked topic.*

