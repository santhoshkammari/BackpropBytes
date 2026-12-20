# 609 — Late interaction retrieval (ColBERT, ColPali)

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Search & Retrieval: Lexical → Dense → Hybrid
**Status:** done

## What it is

Late interaction is the middle ground between a bi-encoder and a cross-encoder.

- A **bi-encoder** (DPR and friends) turns the query and each document into one vector each, then compares them with a dot product. Documents can be indexed once, so search is cheap, but the document has been squeezed into a single point before the query is ever seen.
- A **cross-encoder** feeds query and document through one transformer together. It sees every token pair, so it is accurate, but it needs a full forward pass for every document and every query. That is affordable only for re-ranking a short list.
- **Late interaction** keeps the separate encoding of the bi-encoder and the token-level matching of the cross-encoder. Each side becomes a *matrix* of token vectors. The query matrix and document matrix meet only at scoring time.

The score is **MaxSim**: for every query token, find the most similar document token; then sum those best similarities.

```
score(q, d) = Σ_i max_j (q_i · d_j)
```

`i` runs over query tokens, `j` over document tokens, and both sides are L2-normalized, so the dot product is cosine similarity.

The name says exactly what is deferred: the *interaction* between query and document happens *late*, after both have been encoded independently. That is what makes the document side precomputable and indexable while keeping fine-grained matching at query time.

## ColBERT: the recipe

ColBERT ("Contextualized Late Interaction over BERT", Khattab & Zaharia, SIGIR 2020, https://arxiv.org/abs/2004.12832) is the paper that named the pattern.

- Two BERT encoders, one for queries and one for documents. The query gets a `[Q]` marker, the document a `[D]` marker.
- Each token's contextual output is linearly projected down to `m = 128` dimensions and L2-normalized. One vector per token, not one per sequence.
- Queries are padded to a fixed `Nq = 32` tokens. The padding is masked tokens, and the paper calls this **query augmentation**: BERT produces embeddings at those mask positions, so the model can softly expand or re-weight the query. Documents keep however many tokens they have, `Nd`.
- Training is contrastive: the positive passage must score above sampled negatives under the MaxSim score.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="ColBERT encodes query and passage separately with BERT, projects each token to 128 dimensions and normalizes it, then combines the 32 query vectors and the passage vectors with MaxSim, which sums per-query-token best matches into one score.">
<defs><marker id="r609a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Two encoders, one score</text>
<text class="s m" x="90" y="44" text-anchor="middle">query</text>
<text class="s m" x="390" y="44" text-anchor="middle">passage</text>
<rect class="bxa" x="20" y="52" width="140" height="34" rx="5"/><text class="s" x="90" y="74" text-anchor="middle">text + [Q] marker</text>
<rect class="bxa" x="320" y="52" width="140" height="34" rx="5"/><text class="s" x="390" y="74" text-anchor="middle">text + [D] marker</text>
<path class="la" d="M90,86 V100" marker-end="url(#r609a)"/>
<path class="la" d="M390,86 V100" marker-end="url(#r609a)"/>
<rect class="bx" x="20" y="104" width="140" height="34" rx="5"/><text class="s" x="90" y="126" text-anchor="middle">BERT encoder</text>
<rect class="bx" x="320" y="104" width="140" height="34" rx="5"/><text class="s" x="390" y="126" text-anchor="middle">BERT encoder</text>
<path class="ln" d="M90,138 V152" marker-end="url(#r609a)"/>
<path class="ln" d="M390,138 V152" marker-end="url(#r609a)"/>
<rect class="bx" x="20" y="156" width="140" height="34" rx="5"/><text class="s" x="90" y="178" text-anchor="middle">project to 128, L2</text>
<rect class="bx" x="320" y="156" width="140" height="34" rx="5"/><text class="s" x="390" y="178" text-anchor="middle">project to 128, L2</text>
<text class="s ac" x="90" y="212" text-anchor="middle">32 query vectors</text>
<text class="s ac" x="390" y="212" text-anchor="middle">Nd passage vectors</text>
<path class="la" d="M120,220 L190,244" marker-end="url(#r609a)"/>
<path class="la" d="M360,220 L290,244" marker-end="url(#r609a)"/>
<rect class="bxo" x="150" y="248" width="180" height="40" rx="5"/><text class="s" x="240" y="265" text-anchor="middle">MaxSim</text><text class="s m" x="240" y="281" text-anchor="middle">sum of per-token maxima</text>
<text class="s m" x="240" y="312" text-anchor="middle">one relevance score per (query, passage) pair</text>
</svg>
<figcaption>The document is encoded once and stored; at query time only the short query passes through BERT, and MaxSim compares the two sets of token vectors.</figcaption>
</figure>

## MaxSim in detail

For a query of `Nq` tokens and a document of `Nd` tokens, compute the full `Nq × Nd` matrix of cosine similarities, take the maximum of each query row, and sum the `Nq` maxima. The result is one scalar.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A three-token query against a five-token document gives a 3 by 5 similarity matrix. The best value of each query row is highlighted: .8, .7 and .9. Their sum, 2.4, is the MaxSim score.">
<text class="h" x="16" y="22">MaxSim on a 3 × 5 similarity matrix</text>
<text class="s m" x="157" y="46" text-anchor="middle">d1</text><text class="s m" x="211" y="46" text-anchor="middle">d2</text><text class="s m" x="265" y="46" text-anchor="middle">d3</text><text class="s m" x="319" y="46" text-anchor="middle">d4</text><text class="s m" x="373" y="46" text-anchor="middle">d5</text>
<text class="s m" x="120" y="79" text-anchor="end">q1</text><text class="s m" x="120" y="115" text-anchor="end">q2</text><text class="s m" x="120" y="151" text-anchor="end">q3</text>
<rect class="bx" x="130" y="56" width="54" height="36"/><text class="s" x="157" y="79" text-anchor="middle">.2</text>
<rect class="bx" x="184" y="56" width="54" height="36"/><text class="s" x="211" y="79" text-anchor="middle">.8</text>
<rect class="bx" x="238" y="56" width="54" height="36"/><text class="s" x="265" y="79" text-anchor="middle">.1</text>
<rect class="bx" x="292" y="56" width="54" height="36"/><text class="s" x="319" y="79" text-anchor="middle">.4</text>
<rect class="bx" x="346" y="56" width="54" height="36"/><text class="s" x="373" y="79" text-anchor="middle">.3</text>
<rect class="bx" x="130" y="92" width="54" height="36"/><text class="s" x="157" y="115" text-anchor="middle">.1</text>
<rect class="bx" x="184" y="92" width="54" height="36"/><text class="s" x="211" y="115" text-anchor="middle">.2</text>
<rect class="bx" x="238" y="92" width="54" height="36"/><text class="s" x="265" y="115" text-anchor="middle">.7</text>
<rect class="bx" x="292" y="92" width="54" height="36"/><text class="s" x="319" y="115" text-anchor="middle">.3</text>
<rect class="bx" x="346" y="92" width="54" height="36"/><text class="s" x="373" y="115" text-anchor="middle">.2</text>
<rect class="bx" x="130" y="128" width="54" height="36"/><text class="s" x="157" y="151" text-anchor="middle">.3</text>
<rect class="bx" x="184" y="128" width="54" height="36"/><text class="s" x="211" y="151" text-anchor="middle">.1</text>
<rect class="bx" x="238" y="128" width="54" height="36"/><text class="s" x="265" y="151" text-anchor="middle">.2</text>
<rect class="bx" x="292" y="128" width="54" height="36"/><text class="s" x="319" y="151" text-anchor="middle">.4</text>
<rect class="bx" x="346" y="128" width="54" height="36"/><text class="s" x="373" y="151" text-anchor="middle">.9</text>
<rect class="bxo" x="184" y="56" width="54" height="36"/><text class="s" x="211" y="79" text-anchor="middle">.8</text>
<rect class="bxo" x="238" y="92" width="54" height="36"/><text class="s" x="265" y="115" text-anchor="middle">.7</text>
<rect class="bxo" x="346" y="128" width="54" height="36"/><text class="s" x="373" y="151" text-anchor="middle">.9</text>
<text class="s" x="130" y="196">best per query token: .8 + .7 + .9 = 2.4</text>
<text class="s m" x="130" y="224">(3 × 128) @ (128 × 5) → (3 × 5), then max per row and sum</text>
<text class="s m" x="130" y="248">cost grows with Nq × Nd, not with one dot product</text>
</svg>
<figcaption>Each query token contributes its single best match, so the score rewards covering every part of the query without penalizing long documents for having many tokens.</figcaption>
</figure>

The shape has a nice consequence: a long document with many extra tokens is not penalized for them, because each query row still takes only its maximum. The flip side is that every document token has to be compared against every query token, so the work per candidate grows with `Nd`.

## End-to-end retrieval: making it fast

Scoring is only half the job; the model also has to find candidates among millions of passages. ColBERT does it with a per-token ANN lookup:

1. Index every document token vector in a Faiss IVFPQ index: 2,000 partitions, 10 probes, 16 sub-vectors of 1 byte each.
2. For each of the 32 query vectors, run one lookup and take its nearest document-token ids.
3. Union the 32 result lists into a candidate passage set.
4. Re-score only those candidates with exact MaxSim and keep the top-k.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Each of the 32 query token vectors runs its own approximate nearest-neighbour lookup. The 32 result lists are unioned into candidate passage ids, which are re-scored exactly with MaxSim and cut to the top-k passages.">
<defs><marker id="r609b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Candidate generation for late interaction</text>
<rect class="bxa" x="120" y="34" width="240" height="34" rx="5"/><text class="s" x="240" y="56" text-anchor="middle">32 query token vectors</text>
<path class="ln" d="M180,68 L95,88" marker-end="url(#r609b)"/>
<path class="ln" d="M240,68 V88" marker-end="url(#r609b)"/>
<path class="ln" d="M300,68 L385,88" marker-end="url(#r609b)"/>
<rect class="bx" x="30" y="90" width="130" height="32" rx="5"/><text class="s" x="95" y="111" text-anchor="middle">ANN lookup 1</text>
<rect class="bx" x="175" y="90" width="130" height="32" rx="5"/><text class="s" x="240" y="111" text-anchor="middle">ANN lookup 2</text>
<rect class="bx" x="320" y="90" width="130" height="32" rx="5"/><text class="s" x="385" y="111" text-anchor="middle">… lookup 32</text>
<text class="s m" x="240" y="144" text-anchor="middle">one Faiss IVFPQ lookup per query token</text>
<text class="s m" x="240" y="160" text-anchor="middle">2,000 partitions, probe 10, 16 × 1 byte</text>
<path class="ln" d="M95,122 L150,178" marker-end="url(#r609b)"/>
<path class="ln" d="M240,122 V178" marker-end="url(#r609b)"/>
<path class="ln" d="M385,122 L330,178" marker-end="url(#r609b)"/>
<rect class="bx" x="90" y="180" width="300" height="34" rx="5"/><text class="s" x="240" y="202" text-anchor="middle">union of candidate passage ids</text>
<path class="ln" d="M240,214 V230" marker-end="url(#r609b)"/>
<rect class="bxo" x="90" y="232" width="300" height="34" rx="5"/><text class="s" x="240" y="254" text-anchor="middle">exact MaxSim on the candidates</text>
<text class="s ac" x="240" y="288" text-anchor="middle">→ top-k passages</text>
</svg>
<figcaption>Approximate search happens per token vector, but the exact late-interaction score is only computed on the union of the candidates.</figcaption>
</figure>

The paper reports indexing 9 million passages in about 3 hours on 4 GPUs (https://arxiv.org/abs/2004.12832).

## The real cost: storage, and ColBERTv2

A single-vector index stores one 128-d vector per passage. ColBERT stores one per token: roughly 100 vectors for a 100-token passage, at 256 bytes each (128 dimensions × 16 bits). For MS MARCO that is a **154 GiB** index. Storage, not scoring, became the wall.

ColBERTv2 (Santhanam et al., NAACL 2022, https://arxiv.org/abs/2112.01488) attacks exactly that with **residual compression**:

- Cluster all token vectors into centroids.
- Store each vector as its nearest centroid id (4 bytes) plus a quantized residual (1 or 2 bits per dimension → 16 or 32 bytes).
- A vector costs **20 or 36 bytes** instead of 256.
- The MS MARCO index drops from 154 GiB to **16 GiB** (1-bit) or **25 GiB** (2-bit): a 6–10× reduction, including the 4.5 GiB inverted list.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A 128-dimension 16-bit token vector is 256 bytes. ColBERTv2 stores a 4-byte centroid id plus a 16- or 32-byte quantized residual, 20 or 36 bytes. The MS MARCO index falls from 154 GiB to 16 GiB at one bit or 25 GiB at two bits.">
<text class="h" x="16" y="22">Residual compression (ColBERTv2)</text>
<text class="s m" x="30" y="44">one token vector</text>
<rect class="bx" x="30" y="52" width="380" height="26" rx="4"/><text class="s" x="220" y="69" text-anchor="middle">128 dims × 16 bits = 256 bytes</text>
<path class="ln" d="M220,78 V96" marker-end="url(#r609c)"/>
<defs><marker id="r609c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="232" y="92">quantize against centroids</text>
<rect class="bxa" x="30" y="104" width="90" height="30" rx="4"/><text class="s" x="75" y="124" text-anchor="middle">4 B id</text>
<rect class="bxa" x="128" y="104" width="200" height="30" rx="4"/><text class="s" x="228" y="124" text-anchor="middle">16 or 32 B residual</text>
<text class="s" x="340" y="124">= 20 or 36 B</text>
<text class="s m" x="30" y="170">MS MARCO index</text>
<rect class="bx" x="30" y="180" width="330" height="22" rx="3"/><text class="s" x="370" y="196">154 GiB</text>
<rect class="bxo" x="30" y="210" width="34" height="22" rx="3"/><text class="s" x="74" y="226">16 GiB (1-bit)</text>
<rect class="bxa" x="30" y="240" width="54" height="22" rx="3"/><text class="s" x="94" y="256">25 GiB (2-bit)</text>
</svg>
<figcaption>Most of the information in a token vector survives as a coarse centroid plus a few bits of correction; the index shrinks by roughly an order of magnitude.</figcaption>
</figure>

Compression is not free, but it is cheap: the 2-bit variant keeps 36.2 MRR@10 and a Recall@50 of 82.3 versus 82.1 uncompressed. The full ColBERTv2 model reaches **39.7 MRR@10**, 86.8 Recall@50 and 98.4 Recall@1k on MS MARCO, and it was best on 22 of 28 out-of-domain tests, up to 8% relative better than the strongest baseline. Part of that quality comes from **denoised supervision**: distillation from a cross-encoder plus hard-negative mining.

## PLAID: prune before you score

PLAID (Santhanam et al., 2022, https://arxiv.org/abs/2205.09707) speeds up the same idea with **centroid interaction** and **centroid pruning**. Instead of scoring every candidate passage fully, it first estimates each candidate's score from the centroid ids, prunes the hopeless ones, and only then runs exact MaxSim on the survivors. The reported result is up to 7× faster on GPU and 45× on CPU than vanilla ColBERTv2, reaching tens of milliseconds per query on GPU at 140M passages.

## ColPali: late interaction on page images

ColPali (Faysse et al., 2024, https://arxiv.org/abs/2407.01449, ICLR 2025) replaces text tokens with page-image patches.

- Backbone: **PaliGemma-3B**, a SigLIP-So400m/14 vision encoder feeding a Gemma-2B language model.
- Each page is rendered at **448 × 448**, giving 32 × 32 = **1024 patch vectors**, plus 6 text-token vectors from the prompt. That is **1030 vectors** per page, each projected to **128 dimensions**.
- At 2 bytes per dimension in bf16 that is **257.5 KB per page**. For comparison, a single-vector page embedding would be a few hundred bytes; this is the storage tax of late interaction.
- Queries are text. Five extra tokens (the model's `[unused0]` slots) act like ColBERT's query augmentation.
- Training used **118,695 query-page pairs**: 63% from open academic datasets, 37% synthetic, generated from web-crawled PDFs with Claude-3 Sonnet pseudo-questions.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A page image is cut into a 32 by 32 grid of 1024 patches plus 6 text tokens, 1030 vectors of 128 dimensions, 257.5 kilobytes per page. A text query becomes a few token vectors, and MaxSim scores the page.">
<text class="h" x="16" y="22">What ColPali encodes</text>
<rect class="bx" x="30" y="46" width="144" height="144" rx="3"/>
<path class="gr" d="M48,46 V190 M66,46 V190 M84,46 V190 M102,46 V190 M120,46 V190 M138,46 V190 M156,46 V190"/>
<path class="gr" d="M30,64 H174 M30,82 H174 M30,100 H174 M30,118 H174 M30,136 H174 M30,154 H174 M30,172 H174"/>
<text class="s m" x="102" y="210" text-anchor="middle">1024 patches (32 × 32)</text>
<rect class="bxa" x="210" y="46" width="18" height="18"/><rect class="bxa" x="232" y="46" width="18" height="18"/><rect class="bxa" x="254" y="46" width="18" height="18"/><rect class="bxa" x="276" y="46" width="18" height="18"/><rect class="bxa" x="298" y="46" width="18" height="18"/><rect class="bxa" x="320" y="46" width="18" height="18"/>
<text class="s m" x="210" y="84">6 text tokens</text>
<text class="s" x="210" y="116">1030 vectors</text>
<text class="s" x="210" y="138">× 128 dims</text>
<text class="s" x="210" y="160">× 2 bytes</text>
<text class="s ok" x="210" y="184">= 257.5 KB per page</text>
<text class="s m" x="30" y="240">query: text tokens + 5 augmentation tokens</text>
<text class="s m" x="30" y="262">MaxSim against the 1030 page vectors → one page score</text>
</svg>
<figcaption>The page is never OCR'd, segmented or chunked: the visual token grid is the document, and a text query is matched against it token by token.</figcaption>
</figure>

The benchmark is **ViDoRe** (Visual Document Retrieval), which scores page-level nDCG@5. ColPali averages **81.3** on ViDoRe v1, ahead of the OCR-then-text pipelines it was compared against. Removing OCR, layout analysis and chunking also removes their error cascades, and because MaxSim keeps a similarity per query token, the model can show which patches matched: a built-in interpretability map.

## ColQwen2 and the moving benchmark

The same recipe works with other vision-language backbones. **ColQwen2** (Hugging Face `vidore/colqwen2-v1.0`) swaps PaliGemma for Qwen2-VL-2B, keeps dynamic image resolution (up to 768 patches instead of a fixed 1024), trains on 127,460 pairs, and reaches **89.3** average nDCG@5 on ViDoRe v1. ColPali v1.3 is at 84.8 and ColQwen2.5-v0.2 at 89.4.

ViDoRe v1 is now close to saturation, with top models above 90% nDCG@5. **ViDoRe v2** (https://arxiv.org/abs/2505.17166) raises the difficulty with blind contextual queries, long and cross-document queries, and four multilingual datasets. Gains on v2 are a better signal than the v1 leaderboard.

## Making it cheaper

Late interaction's bill is storage and per-candidate work. Known levers:

- **Token pooling** (Clavié et al., 2024, https://arxiv.org/abs/2409.14683): merge adjacent token vectors. Halving the vectors costs virtually nothing in quality; 66–75% fewer vectors stays within 5% degradation on most datasets.
- **Binary quantization**: a 128-d vector becomes 16 bytes. Hamming MaxSim is about 3.5× faster than float dot products. On DocVQA, Vespa reports nDCG@5 of 52.4 with float vectors, 49.5 with binary only, and 51.6 when binary candidates are reranked with float vectors (https://blog.vespa.ai/retrieval-with-vision-language-models-colpali/).
- **MUVERA** (https://arxiv.org/abs/2405.19504): encode each multi-vector document into a fixed-dimensional single vector, so a normal MIPS index can retrieve candidates. On BEIR it reports 2–5× fewer candidates and about 10% better recall at about 90% lower latency.
- **Pooling for the index, full vectors for the rerank**: Qdrant describes mean-pooling ColPali patches by rows and columns down to 32 vectors for roughly 10× faster indexing with comparable quality, then reranking with the full multivectors (https://qdrant.tech/documentation/advanced-tutorials/pdf-retrieval-at-scale/).

## When to use it

- **Use late interaction** when fine-grained matching or out-of-domain generalization matters more than storage, and when a single vector has been losing recall. It also shines for visual documents, where ColPali removes an entire OCR-plus-layout pipeline.
- **Prefer a single-vector index** when latency and cost dominate: one HNSW lookup is much cheaper than hundreds of vectors per document.
- **Keep a cross-encoder at the end** if you need the last few points: late interaction is a strong first stage, not a replacement for a joint reranker on the top 20–50.
- **Budget storage first.** 1030 vectors per page at 257.5 KB adds up fast; decide on compression, pooling or binary quantization before you index millions of pages.

## Key numbers

| Item | Value |
| --- | --- |
| ColBERT per-token dimension | 128, L2-normalized |
| Query vectors | Nq = 32 (padded with query augmentation) |
| MaxSim | Σ over query tokens of max cosine over document tokens |
| ColBERT MS MARCO MRR@10 | 34.9 (BERT-base reranker: 36.0) |
| ColBERT latency / FLOPs | 61 ms, 7B vs 10,700 ms, 97T (13,900×) |
| ColBERT indexing | 9M passages in about 3 h on 4 GPUs |
| ColBERTv2 vector size | 20 B (1-bit) or 36 B (2-bit) vs 256 B |
| ColBERTv2 MS MARCO index | 16 GiB or 25 GiB vs 154 GiB (6–10×) |
| ColBERTv2 MRR@10 | 39.7 (R@50 86.8, R@1k 98.4) |
| PLAID speedup | up to 7× GPU, 45× CPU vs ColBERTv2 |
| ColPali page vectors | 1024 patches + 6 text = 1030 × 128-d |
| ColPali storage | 257.5 KB per page (bf16) |
| ColPali training pairs | 118,695 |
| ColPali ViDoRe v1 | 81.3 nDCG@5 average |
| ColQwen2 ViDoRe v1 | 89.3 nDCG@5 average |

## Sources

- ColBERT: https://arxiv.org/abs/2004.12832 · code https://github.com/stanford-futuredata/ColBERT
- ColBERTv2: https://arxiv.org/abs/2112.01488
- PLAID: https://arxiv.org/abs/2205.09707
- ColPali: https://arxiv.org/abs/2407.01449 · https://github.com/illuin-tech/colpali · https://huggingface.co/blog/manu/colpali
- ColQwen2 model card: https://huggingface.co/vidore/colqwen2-v1.0
- ViDoRe v2: https://arxiv.org/abs/2505.17166
- Token pooling: https://arxiv.org/abs/2409.14683
- MUVERA: https://arxiv.org/abs/2405.19504
- Vespa on ColPali: https://blog.vespa.ai/retrieval-with-vision-language-models-colpali/ · https://blog.vespa.ai/scaling-colpali-to-billions/
- Qdrant on PDF retrieval at scale: https://qdrant.tech/documentation/advanced-tutorials/pdf-retrieval-at-scale/
- Weaviate overview: https://weaviate.io/blog/late-interaction-overview
