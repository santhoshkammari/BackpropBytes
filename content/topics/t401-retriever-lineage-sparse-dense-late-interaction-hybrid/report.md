# 401 — Retriever lineage: sparse → dense → late interaction → hybrid

**Part:** 11 Retrieval, Search & Generative Models > Search & Retrieval: Lexical → Dense → Hybrid
**Status:** done
**Started:** 2026-12-20
**Method:** primary papers + official docs → cross-check → notes

## The short version

A retriever is the first stage of search: it turns a query into a short candidate list out of millions of documents. Every generation in the lineage is a different answer to one question: **what is a document's representation, and how do we compare it to the query cheaply enough to index?**

- **Sparse lexical (BM25):** a document is a bag of term weights in a huge, mostly-zero vector; an inverted index scores only documents that share terms.
- **Dense (DPR):** a document is one learned vector; an ANN index finds the nearest query vectors.
- **Learned sparse (SPLADE):** a transformer writes term weights *and expansion terms* into the same inverted index, keeping exact matching while adding semantics.
- **Late interaction (ColBERT):** a document is one vector *per token*; scoring is a cheap MaxSim, so document vectors are precomputed offline.
- **Hybrid:** run more than one of the above and fuse the rankings (RRF, or a weighted score sum), then rerank.

Each step keeps what the previous one lacked. That is why production stacks still contain BM25.

## 1. What a retriever is

Open-domain QA is a two-stage pipeline (Chen et al. 2017, cited in DPR): a **retriever** selects a small set of passages, then a **reader** extracts or generates the answer. DPR states the job formally: a retriever is a function `R(q, C) → C_F` with `|C_F| = k ≪ |C|` (https://arxiv.org/abs/2004.04906).

Two consequences drive every design in this note:

1. **The document side must be precomputable.** The retriever may only use a similarity function that decomposes into a query part and a document part, `sim(q, d) = f(E_q(q), E_d(d))`. A cross-attention model that reads query and document together cannot be used as a first-stage retriever over a million documents; it can only rerank a short list (DPR, §3.1; https://arxiv.org/abs/2004.04906).
2. **The metric is recall at k, not elegance.** Top-k accuracy asks whether any retrieved passage contains the answer. MRR@10 and nDCG@10 are the ranked variants used on MS MARCO and TREC DL. If the gold document is not in the candidate set, no reranker can save it.

## 2. Text to vector

A vector is just a list of numbers that stands for a piece of text; retrieval is geometry on those vectors.

- **Bag of words / TF-IDF:** one dimension per vocabulary term, weight = term frequency × inverse document frequency. Millions of dimensions and almost all zeros. BM25 is the tuned probabilistic descendant of this idea.
- **Static word embeddings:** word2vec learns dense word vectors from co-occurrence (Mikolov et al. 2013; https://arxiv.org/abs/1301.3781). Averaging word vectors gives a document vector, but word order and context are lost.
- **Contextual embeddings:** BERT (Devlin et al. 2018) produces a different vector for a word in each context; Sentence-BERT pools them into one sentence vector (Reimers & Gurevych 2019; https://arxiv.org/abs/1908.10084).
- **Dual encoders:** two separately trained encoders, one for queries and one for documents, so that every document can be embedded once, offline (DPR uses two BERT-base encoders and the `[CLS]` vector, d = 768).
- **Multi-vector encoders:** keep one vector per token instead of pooling (ColBERT).

The representation is not the interesting part; the **training objective** is. It decides which documents land near which queries.

## 3. Similarity metrics

For vectors `q, d ∈ R^d`:

- **Dot product:** `q · d = Σ_i q_i d_i`. Fast, and it is what a matrix multiply gives you.
- **Cosine:** `q · d / (‖q‖ ‖d‖)`. It ignores vector length, so it measures direction only.
- **Euclidean (L2):** `‖q − d‖`.

They are more related than they look. For unit-length vectors, cosine is exactly the dot product. And

`‖q − d‖² = ‖q‖² + ‖d‖² − 2 q·d`,

so for normalized vectors `‖q − d‖² = 2 − 2 q·d`: nearest in L2 is the same as highest dot product (https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).

That matters because maximum inner product search (MIPS) is the primitive that vector indexes implement. To search by cosine, normalize both sides and use an inner-product index. FAISS supports L2 and inner product directly, and notes the equivalence above (https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).

DPR's ablation found L2 comparable to dot product and both better than cosine on its retrieval task (https://arxiv.org/abs/2004.04906, §5.2). The lesson is not "one metric is best"; it is that the encoder is trained against a metric, so the metric and the training loss must agree.

## 4. Sparse lexical retrieval: BM25 and the inverted index

### The index

An inverted index maps each term to a posting list: the documents containing it, with term frequencies and positions. A query touches only the posting lists of its terms. That is why BM25 is fast and cheap to update: cost scales with postings matched, not with collection size.

### The score

Okapi BM25 ranks a document `D` for a query `Q` with terms `q_i` (https://en.wikipedia.org/wiki/Okapi_BM25; Robertson & Zaragoza 2009, *The Probabilistic Relevance Framework: BM25 and Beyond*, https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf):

`score(D, Q) = Σ_i IDF(q_i) · f(q_i, D)(k1 + 1) / (f(q_i, D) + k1(1 − b + b|D|/avgdl))`

with

`IDF(q_i) = ln(1 + (N − n(q_i) + 0.5) / (n(q_i) + 0.5))`.

`f` is term frequency, `|D|` is document length, `avgdl` the average length, `N` the collection size, `n` the number of documents containing the term. The two knobs:

- `k1` controls term-frequency saturation: repeating a term helps, then stops helping. Typical range 1.2–2.0.
- `b` controls length normalization: `b = 0` ignores length, `b = 1` fully normalizes. Typical value 0.75.

The "typical" ranges are from the BM25 article; deployed systems tune them. DPR, for instance, tuned `b = 0.4` and `k1 = 0.9` on development data for its Lucene baseline (https://arxiv.org/abs/2004.04906).

### What it is good and bad at

Good: exact matches of names, IDs, numbers and rare words; no training; tiny index; strong out-of-domain behavior (BEIR calls BM25 "a robust baseline", https://arxiv.org/abs/2104.08663); interpretable scores.

Bad: **vocabulary mismatch**. DPR's example: "Who is the bad guy in lord of the rings?" against "Sala Baker is best known for portraying the villain Sauron…". No shared content term connects "bad guy" to "villain" (https://arxiv.org/abs/2004.04906).

The classical fix is **query expansion**: add synonyms or terms from top-ranked documents. Rocchio's relevance feedback and its blind version, pseudo-relevance feedback (PRF), are the textbook forms (https://en.wikipedia.org/wiki/Query_expansion). doc2query expands documents with predicted queries; SPLADE learns expansion end to end.

## 5. Dense bi-encoder retrieval: DPR

### The model

DPR (Karpukhin et al., EMNLP 2020; https://arxiv.org/abs/2004.04906) is deliberately simple:

- Question encoder and passage encoder are independent BERT-base (uncased) models; the `[CLS]` vector is the representation; `d = 768`.
- Similarity is the dot product: `sim(q, p) = E_Q(q)ᵀ E_P(p)`.
- At inference, all 21,015,324 Wikipedia passages (100-word blocks) are embedded and indexed with FAISS; a question is embedded and its top-k nearest passages are returned.

### Training

Given a question, a positive passage and `n` negatives, the loss is the negative log-likelihood of the positive:

`L = −log( e^{sim(q, p+)} / (e^{sim(q, p+)} + Σ_j e^{sim(q, p_j−)}) )`.

The clever part is **in-batch negatives**. With a batch of `B` question–passage pairs, form `S = Q Pᵀ`, a `B × B` score matrix. Every off-diagonal entry is a free negative: the passage paired with a *different* question. One batch yields `B²` scored pairs, `B` positives and `B(B−1)` negatives, with no extra encoding (https://arxiv.org/abs/2004.04906, §3.2).

DPR's best setup combined gold in-batch negatives with **one BM25 hard negative** per question, at batch size 128. Hard negatives matter: they look relevant lexically but do not contain the answer. Adding a second BM25 negative did not help further (§5.2).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A batch of B question-passage pairs produces a B by B score matrix. The diagonal holds the positive pairs and every off-diagonal cell is a free in-batch negative. With B equal to 4 there are 16 scored pairs; with B equal to 128 there are 16,384.">
<defs><marker id="p401b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One batch is a matrix of free negatives</text>
<rect class="bxa" x="20" y="46" width="78" height="30" rx="4"/>
<text class="mono" x="59" y="66" text-anchor="middle">Q (B×d)</text>
<rect class="bxa" x="20" y="100" width="78" height="30" rx="4"/>
<text class="mono" x="59" y="120" text-anchor="middle">P (B×d)</text>
<path class="ln" d="M98,61 H136" marker-end="url(#p401b)"/>
<path class="ln" d="M98,115 H136" marker-end="url(#p401b)"/>
<text class="mono" x="144" y="84">S = Q · Pᵀ</text>
<text class="s m" x="144" y="102">B×B scores</text>
<text class="s m" x="144" y="132">4×4 here</text>
<text class="s mono m" x="272" y="42" text-anchor="middle">p1</text>
<text class="s mono m" x="310" y="42" text-anchor="middle">p2</text>
<text class="s mono m" x="348" y="42" text-anchor="middle">p3</text>
<text class="s mono m" x="386" y="42" text-anchor="middle">p4</text>
<text class="s mono m" x="244" y="66" text-anchor="end">q1</text>
<text class="s mono m" x="244" y="104" text-anchor="end">q2</text>
<text class="s mono m" x="244" y="142" text-anchor="end">q3</text>
<text class="s mono m" x="244" y="180" text-anchor="end">q4</text>
<rect class="bxo" x="254" y="50" width="36" height="36"/>
<rect class="bx" x="292" y="50" width="36" height="36"/>
<rect class="bx" x="330" y="50" width="36" height="36"/>
<rect class="bx" x="368" y="50" width="36" height="36"/>
<rect class="bx" x="254" y="88" width="36" height="36"/>
<rect class="bxo" x="292" y="88" width="36" height="36"/>
<rect class="bx" x="330" y="88" width="36" height="36"/>
<rect class="bx" x="368" y="88" width="36" height="36"/>
<rect class="bx" x="254" y="126" width="36" height="36"/>
<rect class="bx" x="292" y="126" width="36" height="36"/>
<rect class="bxo" x="330" y="126" width="36" height="36"/>
<rect class="bx" x="368" y="126" width="36" height="36"/>
<rect class="bx" x="254" y="164" width="36" height="36"/>
<rect class="bx" x="292" y="164" width="36" height="36"/>
<rect class="bx" x="330" y="164" width="36" height="36"/>
<rect class="bxo" x="368" y="164" width="36" height="36"/>
<text class="s ok" x="430" y="72" text-anchor="middle">pos</text>
<text class="s m" x="430" y="110" text-anchor="middle">neg</text>
<text class="s m" x="430" y="148" text-anchor="middle">neg</text>
<text class="s m" x="430" y="186" text-anchor="middle">neg</text>
<text class="s m" x="20" y="232">B = 4 → 16 pairs from 4 labels</text>
<text class="s" x="20" y="252">B = 128 → 16,384 pairs, 128 positives,</text>
<text class="s" x="20" y="270">16,256 negatives, one forward pass each side</text>
</svg>
<figcaption>The batch itself supplies the negatives: the diagonal is positive, every other cell pairs a question with someone else's passage.</figcaption>
</figure>

### Results

On top-20 passage retrieval accuracy, DPR beat a strong Lucene-BM25 baseline on Natural Questions 78.4 vs 59.1, TriviaQA 79.4 vs 66.9, WebQuestions 73.2 vs 55.0 and CuratedTREC 79.8 vs 70.9. Across the QA datasets the paper reports 9–19 points absolute improvement at top-20 (https://arxiv.org/abs/2004.04906). End-to-end QA exact match on NQ was 41.5 vs 32.6 for BM25.

Two honest caveats from the same paper:

- **SQuAD is the exception:** BM25 68.8 vs DPR 63.2 at top-20. SQuAD questions were written while looking at the passage, so they share words with it; the collection also comes from only ~500 articles, so the training distribution is biased.
- **DPR was not literally the first dense retriever to beat BM25.** The paper credits ORQA (Lee et al. 2019) with that, but ORQA needed expensive inverse-cloze-task pretraining and joint training. DPR's contribution was showing a plain dual encoder, trained only on question–passage pairs, beats BM25 by a wide margin. That simplicity is why DPR became the template.

### Efficiency, both ways

DPR processes 995 questions/s returning top-100, against 23.7 questions/s per CPU thread for BM25/Lucene on the same server. But dense retrieval moves cost to indexing: embedding 21M passages took ~8.8 hours on 8 GPUs, and building the FAISS index took 8.5 hours on one server, versus ~30 minutes for the Lucene inverted index (https://arxiv.org/abs/2004.04906, §5.4). Dense retrieval is cheap at query time and expensive to build; sparse retrieval is the reverse.

### Better negatives: ANCE

ANCE (Xiong et al., ICLR 2021; https://arxiv.org/abs/2007.00808) targets the mismatch between training negatives and the documents the retriever actually gets wrong at test time. It mines hard negatives from an ANN index of the corpus and refreshes that index in parallel with training. The paper reports that this lets a BERT-Siamese retriever outperform all competitive dense and sparse baselines, nearly match "sparse retrieval + BERT reranking" with a dot product, and do it with almost 100× speedup.

### Why bi-encoders at all

Sentence-BERT makes the cost argument concrete: finding the most similar pair among 10,000 sentences takes ~50 million BERT inference computations, about 65 hours; with siamese sentence embeddings it takes about 5 seconds, because each sentence is embedded once (https://arxiv.org/abs/1908.10084).

## 6. Limits of plain dense retrieval

A bi-encoder compresses a whole passage into one vector. That is the source of both its speed and its weaknesses.

- **The matching bottleneck.** One vector must carry every fact in the passage. Fine-grained matches (a number, a name, a negation) get averaged away. This is exactly what late interaction and cross-encoders fix.
- **Negatives define the geometry.** With random negatives the model learns a coarse topic space; in-batch negatives help; ANN-mined hard negatives help more (ANCE). False negatives (a "negative" that is actually relevant) teach the model to push relevant documents away, which is a data problem, not a model problem.
- **Domain shift.** BEIR evaluated 10 systems over 18 datasets: BM25 is a robust baseline, reranking and late interaction achieve the best average zero-shot performance but at high cost, and dense/sparse retrievers are cheaper but "often underperform other approaches" (https://arxiv.org/abs/2104.08663). In-domain wins do not automatically transfer.
- **Exact match is not guaranteed.** Rare entities, IDs, product codes and out-of-vocabulary strings are where a dense vector can silently fail and BM25 cannot.
- **Operational cost.** Storing `N × d` floats (21M × 768 × 4 bytes ≈ 64 GB before compression), building and refreshing the ANN index, re-embedding everything when the encoder changes, and explaining a dot product to a user are all real.

None of this says dense retrieval is bad. It says a single dense retriever is a point in a trade-off space, not the endpoint.

## 7. Learned sparse retrieval: SPLADE

Learned sparse models keep the inverted index but learn its term weights with a transformer. The lineage is worth knowing:

- **DeepCT / DeepImpact:** a transformer predicts a weight for each *input token*; DeepImpact adds doc2query-style expansion. Still bag-of-words shaped.
- **uniCOIL:** one learned impact per term, a simple extension of COIL that was state of the art in sparse retrieval on MS MARCO at the time (Lin & Ma 2021; https://arxiv.org/abs/2106.14807).
- **SPLADE (2021):** expansion and weighting trained end to end with an explicit sparsity objective (Formal et al., SIGIR 2021; https://arxiv.org/abs/2107.05720).

### Mechanics

For an input sequence of tokens `t_1 … t_N` with BERT hidden states `h_i`, compute an importance for every vocabulary term `j`:

`w_ij = transform(h_i)ᵀ E_j + b_j`,  `j ∈ {1 … |V|}`, `|V| = 30,522`.

That is the masked-language-model head: one score per vocabulary word per input token. Aggregate over input tokens:

`w_j = Σ_i log(1 + ReLU(w_ij))`.

The ReLU makes weights non-negative; the log saturates so one term cannot dominate. SPLADE v2 switched the sum to a max and gained about 2 points of MRR@10 (https://arxiv.org/abs/2109.10086). The document representation is a sparse vector over the whole vocabulary: terms that appeared are reweighted, and terms that did not appear can still get weight. That is **expansion**.

Score is the sparse dot product `s(q, d) = Σ_j w_j(q) w_j(d)`, which an inverted index computes by intersecting the non-zero terms of query and document.

### Training

The ranking loss is a contrastive softmax over the positive, a hard negative, and in-batch negatives:

`L_rank = −log( e^{s(q, d+)} / (e^{s(q, d+)} + e^{s(q, d−)} + Σ_j e^{s(q, d_j−)}) )`.

The sparsity comes from a regularizer on the *expected* retrieval cost, the FLOPS regularizer:

`ℓ_FLOPS = Σ_j ( (1/N) Σ_i w_j(d_i) )²`.

Minimizing the average weight per vocabulary term pushes down exactly the posting lists that would cost the most, which is better than plain ℓ1 (Paria et al. 2020, cited in both SPLADE papers). Total loss: `L_rank + λ_q · reg(q) + λ_d · reg(d)`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A document goes through BERT, then the masked-language-model head gives one score per vocabulary word for each token. After ReLU, log saturation and summing over tokens, the document becomes a sparse vector with weights on its own words plus expansion words. That vector is stored in an inverted index.">
<defs><marker id="p401c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">SPLADE: a transformer writes a sparse vector</text>
<rect class="bxa" x="20" y="40" width="110" height="30" rx="4"/>
<text class="mono" x="75" y="60" text-anchor="middle">"bow legs"</text>
<rect class="bx" x="20" y="96" width="110" height="30" rx="4"/>
<text class="mono" x="75" y="116" text-anchor="middle">BERT</text>
<rect class="bx" x="20" y="152" width="110" height="46" rx="4"/>
<text class="s" x="75" y="171" text-anchor="middle">MLM head</text>
<text class="s m" x="75" y="188" text-anchor="middle">|V| = 30,522</text>
<path class="ln" d="M75,70 V92" marker-end="url(#p401c)"/>
<path class="ln" d="M75,126 V148" marker-end="url(#p401c)"/>
<path class="ln" d="M130,175 H170" marker-end="url(#p401c)"/>
<text class="s m" x="180" y="30">ReLU → log(1+x) → sum</text>
<text class="mono" x="180" y="58">bow</text>
<rect class="bxo" x="240" y="44" width="150" height="16"/>
<text class="s mono" x="398" y="57">2.6</text>
<text class="mono" x="180" y="86">leg</text>
<rect class="bxo" x="240" y="72" width="92" height="16"/>
<text class="s mono" x="340" y="85">1.6</text>
<text class="mono" x="180" y="114">arrow</text>
<rect class="bxa" x="240" y="100" width="40" height="16"/>
<text class="s mono" x="288" y="113">0.7</text>
<text class="mono" x="180" y="142">exercise</text>
<rect class="bxa" x="240" y="128" width="34" height="16"/>
<text class="s mono" x="282" y="141">0.6</text>
<text class="mono" x="180" y="170">treatment</text>
<rect class="bxa" x="240" y="156" width="22" height="16"/>
<text class="s mono" x="270" y="169">0.4</text>
<text class="s m" x="180" y="196">green = own words · blue = expansions</text>
<path class="ln" d="M240,214 H410" marker-end="url(#p401c)"/>
<text class="s m" x="325" y="234" text-anchor="middle">inverted index</text>
<rect class="bx" x="180" y="248" width="250" height="30" rx="4"/>
<text class="s mono" x="305" y="268" text-anchor="middle">bow: 1·2.6, 7·0.9 …   leg: 3·1.6 …</text>
</svg>
<figcaption>Every vocabulary word gets a weight; the log and the FLOPS penalty keep almost all of them at zero, so the result still fits an inverted index.</figcaption>
</figure>

### Results

On MS MARCO passage dev, SPLADE-ℓ1 reached MRR@10 0.322 versus BM25 0.184, at an estimated 0.88 FLOPS per query–document pair versus 0.13 for BM25. SPLADE-ℓFLOPS matched 0.322 at 0.73 FLOPS. On average a document lost 20 terms and gained 32 expansion terms; the most efficient model had only 18 non-zero document terms and 6 query terms, and needed less than 1.4 GB for the index (https://arxiv.org/abs/2107.05720).

SPLADE v2 added max pooling, a document-only variant and distillation, reaching MRR@10 0.340 (SPLADE-max) and 0.368 (DistilSPLADE-max), and averaging nDCG@10 0.506 zero-shot on BEIR versus 0.456 for BM25 and 0.457 for ColBERT (https://arxiv.org/abs/2109.10086).

The trade-off: the index can be bigger than BM25's, expansion terms can add noise, and the representation still ignores token order. But it inherits exact matching and inverted-index economics, which is why it is a common middle ground.

## 8. Late interaction: ColBERT

ColBERT (Khattab & Zaharia, SIGIR 2020; https://arxiv.org/abs/2004.12832) keeps a vector per token instead of pooling:

- Query encoder: BERT with a `[Q]` marker and `[mask]` padding (query augmentation), a linear layer to `m = 128` dimensions, L2 normalization. `E_q` is a bag of up to `N_q = 32` vectors.
- Document encoder: BERT with a `[D]` marker, same projection, punctuation filtered out. `E_d` is a bag of `N_d` vectors.
- Relevance is **MaxSim**, summed over query tokens: `S(q, d) = Σ_{i ∈ E_q} max_{j ∈ E_d} (E_q[i] · E_d[j])`.

Each query token finds its best match anywhere in the document, and the matches are summed. That is a much finer signal than one dot product, but much cheaper than running attention across the pair.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A three by four matrix of similarities between query tokens q1 to q3 and document tokens d1 to d4. The maximum of each query row is 0.9, 0.8 and 0.6, and the ColBERT score is their sum, 2.3.">
<text class="h" x="20" y="22">MaxSim: best document token per query token</text>
<text class="s mono m" x="106" y="50" text-anchor="middle">d1</text>
<text class="s mono m" x="156" y="50" text-anchor="middle">d2</text>
<text class="s mono m" x="206" y="50" text-anchor="middle">d3</text>
<text class="s mono m" x="256" y="50" text-anchor="middle">d4</text>
<text class="s mono m" x="72" y="86" text-anchor="end">q1</text>
<text class="s mono m" x="72" y="126" text-anchor="end">q2</text>
<text class="s mono m" x="72" y="166" text-anchor="end">q3</text>
<rect class="bx" x="82" y="62" width="48" height="32"/><text class="mono" x="106" y="83" text-anchor="middle">0.7</text>
<rect class="bxo" x="132" y="62" width="48" height="32"/><text class="mono" x="156" y="83" text-anchor="middle">0.9</text>
<rect class="bx" x="182" y="62" width="48" height="32"/><text class="mono" x="206" y="83" text-anchor="middle">0.2</text>
<rect class="bx" x="232" y="62" width="48" height="32"/><text class="mono" x="256" y="83" text-anchor="middle">0.1</text>
<rect class="bx" x="82" y="102" width="48" height="32"/><text class="mono" x="106" y="123" text-anchor="middle">0.3</text>
<rect class="bx" x="132" y="102" width="48" height="32"/><text class="mono" x="156" y="123" text-anchor="middle">0.1</text>
<rect class="bxo" x="182" y="102" width="48" height="32"/><text class="mono" x="206" y="123" text-anchor="middle">0.8</text>
<rect class="bx" x="232" y="102" width="48" height="32"/><text class="mono" x="256" y="123" text-anchor="middle">0.4</text>
<rect class="bx" x="82" y="142" width="48" height="32"/><text class="mono" x="106" y="163" text-anchor="middle">0.2</text>
<rect class="bx" x="132" y="142" width="48" height="32"/><text class="mono" x="156" y="163" text-anchor="middle">0.2</text>
<rect class="bx" x="182" y="142" width="48" height="32"/><text class="mono" x="206" y="163" text-anchor="middle">0.3</text>
<rect class="bxo" x="232" y="142" width="48" height="32"/><text class="mono" x="256" y="163" text-anchor="middle">0.6</text>
<text class="s m" x="300" y="82">max 0.9</text>
<text class="s m" x="300" y="122">max 0.8</text>
<text class="s m" x="300" y="162">max 0.6</text>
<text class="s" x="300" y="200">score = 0.9 + 0.8 + 0.6</text>
<text class="s ok" x="300" y="220">= 2.3</text>
</svg>
<figcaption>Each query token picks its best document token; the picked scores are summed. Document token vectors are computed once, offline.</figcaption>
</figure>

### Why it is efficient

Almost all computation is between the query and document encoders, separately, so document representations are precomputed offline. MaxSim is "pruning-friendly": for each query vector, an ANN index can return candidate document tokens, and only the union of those documents needs the full MaxSim. ColBERT indexes every document token embedding in FAISS (IVFPQ) and uses this two-stage retrieve-then-refine procedure.

Reported numbers: indexing the 9M MS MARCO passages takes about 3 hours on four GPUs; re-ranking reaches MRR@10 34.9 in 61 ms versus 36.0 in 10,700 ms for a BERT-base reranker; the paper reports over 170× speedup and 14,000× fewer FLOPs; end-to-end retrieval reaches MRR@10 36.0 at 458 ms with Recall@1000 96.8, versus 85.7 for BM25 (https://arxiv.org/abs/2004.12832).

The cost is storage: one vector per token, not per document. **ColBERTv2** adds residual compression and denoised supervision, reducing the space footprint 6–10× (https://arxiv.org/abs/2112.01488). **PLAID** prunes passages with centroid interaction, cutting latency up to 7× on GPU and 45× on CPU at up to 140M passages (https://arxiv.org/abs/2205.09707).

**ColPali** (Faysse et al. 2024; https://arxiv.org/abs/2407.01449) applies the same late-interaction idea to page images: a vision-language model produces patch vectors, MaxSim matches them, and no OCR or text extraction is needed. It introduced the ViDoRe benchmark. The lesson is that "token" is whatever the encoder emits.

## 9. Cross-encoder reranking

A cross-encoder concatenates query and document and runs one transformer over the pair:

`score(q, d) = BERT([CLS] q [SEP] d)[CLS] · w`.

Because every token of the query can attend to every token of the document (and vice versa), it is the most expressive family in this note. It is also the least indexable: you cannot precompute a document representation, because the document's encoding depends on the query. The cost is one full forward pass per candidate.

That is exactly why it belongs in a second stage. Nogueira and Cho's BERT passage reranker took the top of the MS MARCO leaderboard and improved the previous state of the art by 27% relative in MRR@10 (https://arxiv.org/abs/1901.04085).

The standard pipeline:

1. **Retrieve** cheaply (BM25, dense, or hybrid) top 100–1000.
2. **Rerank** with a cross-encoder, keep top 10–50.
3. **Read or generate** the answer from the survivors.

Each stage trades recall for precision: high recall at low cost first, high precision at high cost last. The same pattern appears in recommender stacks (candidate generation → ranking).

## 10. Hybrid search

Sparse and dense fail differently. BM25 is strong on rare exact terms and robust out of domain; dense is strong on paraphrase and in-domain semantics. Fusing them is cheap insurance, and it is why production systems expose "hybrid" as a mode (Weaviate combines a vector search and a BM25F search; https://docs.weaviate.io/weaviate/search/hybrid).

### Score fusion

Normalize each retriever's scores, then take a weighted sum:

`score(d) = α · norm(score_dense(d)) + (1 − α) · norm(score_sparse(d))`.

Weaviate's `alpha` follows this convention: `alpha = 1` is pure vector, `alpha = 0` is pure keyword (https://docs.weaviate.io/weaviate/search/hybrid). The hard part is `norm`: BM25 scores are unbounded, cosine is in [−1, 1], and the distributions differ per query. Min-max, z-score and per-query rank normalization are all used; none is free.

### Rank fusion: RRF

Reciprocal Rank Fusion ignores scores entirely:

`RRF(d) = Σ_{r ∈ R} 1 / (k + rank_r(d))`, with `k = 60`.

Cormack, Clarke and Büttcher introduced it at SIGIR 2009 and fixed `k = 60` during a pilot study, keeping it for validation (https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf). The constant softens the dominance of top ranks and makes the fusion robust to one bad list. Elasticsearch's RRF retriever uses `rank_constant = 60` by default (https://www.elastic.co/guide/en/elasticsearch/reference/8.15/rrf.html).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two rankings, BM25 A, B, C and dense C, A, D, are fused with k equal to 60. Document A scores 1 over 61 plus 1 over 62, 0.0325. Document C scores 1 over 63 plus 1 over 61, 0.0323. B scores 0.0161 and D 0.0159, so the fused order is A, C, B, D.">
<text class="h" x="20" y="22">Reciprocal rank fusion, k = 60</text>
<text class="s mono m" x="70" y="52" text-anchor="middle">BM25</text>
<text class="s mono m" x="190" y="52" text-anchor="middle">dense</text>
<text class="s mono m" x="350" y="52" text-anchor="middle">RRF score</text>
<text class="s mono m" x="70" y="78" text-anchor="middle">rank</text>
<text class="s mono m" x="190" y="78" text-anchor="middle">rank</text>
<text class="s m" x="350" y="78" text-anchor="middle">1/(60+r) summed</text>
<rect class="bx" x="30" y="90" width="80" height="30"/><text class="mono" x="70" y="110" text-anchor="middle">A · 1</text>
<rect class="bx" x="30" y="128" width="80" height="30"/><text class="mono" x="70" y="148" text-anchor="middle">B · 2</text>
<rect class="bx" x="30" y="166" width="80" height="30"/><text class="mono" x="70" y="186" text-anchor="middle">C · 3</text>
<rect class="bx" x="150" y="90" width="80" height="30"/><text class="mono" x="190" y="110" text-anchor="middle">C · 1</text>
<rect class="bx" x="150" y="128" width="80" height="30"/><text class="mono" x="190" y="148" text-anchor="middle">A · 2</text>
<rect class="bx" x="150" y="166" width="80" height="30"/><text class="mono" x="190" y="186" text-anchor="middle">D · 3</text>
<rect class="bxo" x="270" y="90" width="180" height="30"/><text class="s mono" x="280" y="110">A  1/61 + 1/62 = 0.0325</text>
<rect class="bxo" x="270" y="128" width="180" height="30"/><text class="s mono" x="280" y="148">C  1/63 + 1/61 = 0.0323</text>
<rect class="bx" x="270" y="166" width="180" height="30"/><text class="s mono" x="280" y="186">B  1/62 = 0.0161</text>
<rect class="bx" x="270" y="204" width="180" height="30"/><text class="s mono" x="280" y="224">D  1/63 = 0.0159</text>
<text class="s m" x="20" y="264">fused order: A, C, B, D</text>
<text class="s m" x="20" y="284">A wins by being near the top of both lists,</text>
<text class="s m" x="20" y="300">even though it is never rank 1 in either.</text>
</svg>
<figcaption>Rank fusion needs no score normalization: each list contributes 1/(60 + rank), and documents near the top of several lists win.</figcaption>
</figure>

### Query expansion and ranking loops

Hybrid search is one turn of a loop that can repeat:

- **Expand the query** with synonyms, PRF terms from the first result set, LLM rewrites, or SPLADE's learned expansion.
- **Retrieve** with each representation.
- **Fuse and rerank.**
- **Feed back** the useful results: Rocchio-style relevance feedback in classical IR, index refresh in ANCE training, or query rewriting in modern RAG.

A "ranking loop" is this retrieve → inspect → refine cycle. It buys recall at the cost of latency and the risk of drift, so production loops are bounded (one expansion, one rerank) and measured at every step.

## 11. Choosing a retriever

| Situation | Start with | Why |
|---|---|---|
| Small corpus, exact terms, no labels | BM25 | No training, exact match, strong baseline |
| Labelled in-domain pairs, semantic queries | Dense (DPR-style) + hard negatives | Learned paraphrase matching |
| Inverted-index infrastructure, need exact match and semantics | SPLADE | Sparse vector, same index family |
| Quality first, storage available | ColBERT + cross-encoder rerank | Token-level matching, precomputed docs |
| Mixed or unknown domains, production | Hybrid BM25 + dense, RRF, then rerank | Covers both failure modes |

The pattern behind the table: **cheap and broad first, expensive and precise last**; and when two cheap retrievers fail differently, run both.

## 12. What to remember

- Retrieval quality is bounded by recall: a reranker cannot recover a document the retriever never returned.
- Sparse, dense, learned-sparse and late-interaction differ in *representation*, not just model size: bag of terms, one vector, sparse vocabulary vector, bag of token vectors.
- DPR's real trick was training (in-batch + hard negatives), not architecture; ANCE pushed the same idea further.
- One dense vector per document is a lossy summary. Late interaction and cross-encoders buy accuracy with storage and compute.
- BM25 remains the robustness baseline; BEIR is the evidence. Hybrid search exists because no single retriever dominates everywhere.
- Fusion can be on scores (normalize, weight) or ranks (RRF, k = 60). Rank fusion is the low-maintenance default.
- The pipeline shape is stable: retrieve wide → fuse → rerank narrow → read.

## Sources

- Karpukhin et al. 2020, *Dense Passage Retrieval for Open-Domain Question Answering*: https://arxiv.org/abs/2004.04906
- Khattab & Zaharia 2020, *ColBERT*: https://arxiv.org/abs/2004.12832
- Formal et al. 2021, *SPLADE*: https://arxiv.org/abs/2107.05720
- Formal et al. 2021, *SPLADE v2*: https://arxiv.org/abs/2109.10086
- Reimers & Gurevych 2019, *Sentence-BERT*: https://arxiv.org/abs/1908.10084
- Mikolov et al. 2013, *word2vec*: https://arxiv.org/abs/1301.3781
- Xiong et al. 2021, *ANCE*: https://arxiv.org/abs/2007.00808
- Thakur et al. 2021, *BEIR*: https://arxiv.org/abs/2104.08663
- Santhanam et al. 2022, *ColBERTv2*: https://arxiv.org/abs/2112.01488
- Santhanam et al. 2022, *PLAID*: https://arxiv.org/abs/2205.09707
- Faysse et al. 2024, *ColPali*: https://arxiv.org/abs/2407.01449
- Nogueira & Cho 2019, *Passage Re-ranking with BERT*: https://arxiv.org/abs/1901.04085
- Lin & Ma 2021, *DeepImpact, COIL and uniCOIL notes*: https://arxiv.org/abs/2106.14807
- Cormack, Clarke & Büttcher 2009, *Reciprocal Rank Fusion*: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- Robertson & Zaragoza 2009, *BM25 and Beyond*: https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- Okapi BM25: https://en.wikipedia.org/wiki/Okapi_BM25
- FAISS metric types: https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances
- Elasticsearch RRF retriever: https://www.elastic.co/guide/en/elasticsearch/reference/8.15/rrf.html
- Weaviate hybrid search: https://docs.weaviate.io/weaviate/search/hybrid
- Zhao et al. 2022, *Dense Text Retrieval based on Pretrained Language Models: A Survey*: https://arxiv.org/abs/2211.14876
- Query expansion: https://en.wikipedia.org/wiki/Query_expansion
