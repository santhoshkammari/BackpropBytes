# 333 — Training embedding models

**Part:** 09 Large Language Models > Embeddings — LLMs as Representation Models > Training embedding models
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

**Main sources:** Sentence-BERT (Reimers & Gurevych 2019, https://arxiv.org/abs/1908.10084) · SimCSE (Gao et al. 2021, https://arxiv.org/abs/2104.08821) · Contrastive Predictive Coding / InfoNCE (van den Oord et al. 2018, https://arxiv.org/abs/1807.03748) · DPR (Karpukhin et al. 2020, https://arxiv.org/abs/2004.04906) · ANCE (Xiong et al. 2020, https://arxiv.org/abs/2007.00808) · Contriever (Izacard et al. 2021, https://arxiv.org/abs/2112.09118) · GradCache (Gao et al. 2021, https://arxiv.org/abs/2101.06983) · Matryoshka (Kusupati et al. 2022, https://arxiv.org/abs/2205.13147) · E5 (Wang et al. 2022, https://arxiv.org/abs/2212.03533) · C-Pack/BGE (Xiao et al. 2023, https://arxiv.org/abs/2309.07597) · GTE (Li et al. 2023, https://arxiv.org/abs/2308.03281) · MTEB (Muennighoff et al. 2022, https://arxiv.org/abs/2210.07316) · NV-Retriever (Moreira et al. 2024, https://arxiv.org/abs/2407.15831) · Sentence Transformers docs (https://www.sbert.net)

## 0. The one-paragraph version

A language model learns `p(next token | previous tokens)`. An embedding model learns something different: a **geometry**, a map from text to vectors where distance means relevance. Training that map needs (query, relevant document) pairs, some documents that are not relevant, a similarity function, and a loss that pulls each pair together while pushing the rest apart. The workhorse loss is **InfoNCE**: a softmax over one positive and many negatives, with the in-batch documents supplying most negatives for free and hard-negative mining supplying the ones that still hurt. The Sentence Transformers library packages this loop, and E5, BGE and GTE are three well-documented recipes built on it.

## 1. Retrieval beyond language modeling

### 1.1 A different objective

Language modeling is *generative*: the model must assign probability to the next token, and the loss is a cross-entropy over the vocabulary. Retrieval is *discriminative*: given a query `q`, the model must give a higher score to the relevant document `d+` than to any other document `d-`. Nothing is generated, no token is predicted. The output is a ranking.

The difference matters in practice:

- **The output is reusable.** A document vector is computed once and stored in an index; millions of queries then reuse it. A language model has to see the query and the document together, every time.
- **The corpus changes, not the model.** New documents only need re-encoding, not retraining.
- **The objective is relative.** The loss only cares about the *ordering* of scores, so the absolute scale of the embeddings is irrelevant; only directions matter.

### 1.2 Two architectures: cross-encoder and bi-encoder

A **cross-encoder** feeds `[query; document]` through the transformer together. Attention lets every query token look at every document token, so the score is accurate, but the pair must be run through the network for every candidate. A **bi-encoder** (dual encoder) encodes query and document independently into vectors and compares them with a dot product. Each side is encoded once, so the comparison is a matrix multiply.

The SBERT paper makes the cost concrete: finding the most similar pair among 10,000 sentences needs about 50 million BERT inference computations, roughly **65 hours** with a cross-encoder, versus about **5 seconds** with independently encoded sentence embeddings (https://arxiv.org/abs/1908.10084). That gap is the reason embedding models exist as a separate class.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Cross-encoder: each query and document pair goes through BERT together, 10,000 times, about 65 hours. Bi-encoder: documents go through the encoder once into an index, the query goes through the same encoder once, then a dot product finds the top-k results in about 5 seconds.">
<text class="h" x="20" y="22">Same job, two architectures</text>
<text class="s m" x="20" y="46">cross-encoder: one forward pass per (query, doc) pair</text>
<rect class="bxa" x="20" y="56" width="140" height="32" rx="5"/>
<text x="90" y="77" text-anchor="middle">query + doc</text>
<rect class="bx" x="190" y="56" width="110" height="32" rx="5"/>
<text x="245" y="77" text-anchor="middle">BERT</text>
<path class="ln" d="M160,72 H190" marker-end="url(#t333r1)"/>
<text class="s mono" x="325" y="77">score</text>
<text class="s wa" x="20" y="110">× 10,000 documents → ~65 hours</text>
<path class="gr" d="M20,126 H460"/>
<text class="s m" x="20" y="150">bi-encoder: encode each side once, then a dot product</text>
<rect class="bx" x="20" y="160" width="100" height="30" rx="5"/>
<text x="70" y="180" text-anchor="middle">docs</text>
<rect class="bxa" x="140" y="160" width="110" height="30" rx="5"/>
<text x="195" y="180" text-anchor="middle">encoder</text>
<rect class="bxo" x="270" y="160" width="90" height="30" rx="5"/>
<text x="315" y="180" text-anchor="middle">index</text>
<path class="ln" d="M120,175 H140" marker-end="url(#t333r1)"/>
<path class="ln" d="M250,175 H270" marker-end="url(#t333r1)"/>
<rect class="bx" x="20" y="206" width="100" height="30" rx="5"/>
<text x="70" y="226" text-anchor="middle">query</text>
<rect class="bxa" x="140" y="206" width="110" height="30" rx="5"/>
<text x="195" y="226" text-anchor="middle">encoder</text>
<path class="ln" d="M120,221 H140" marker-end="url(#t333r1)"/>
<text class="s ok" x="270" y="226">dot → top-k</text>
<text class="s ok" x="390" y="226">~5 s</text>
<defs><marker id="t333r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Accuracy lives in the cross-encoder, speed in the bi-encoder. Production retrieval usually runs the bi-encoder first, then a cross-encoder reranks the top-k.</figcaption>
</figure>

### 1.3 The retrieval stack

1. **Offline:** encode every document, normalize, store the vectors in an index (FAISS, HNSW, IVF, or a vector database such as Milvus).
2. **Query time:** encode the query with the same encoder, search the index for the top-k by cosine or inner product.
3. **Rerank (optional):** score the top-k with a cross-encoder, which is far slower but much more precise.
4. **Downstream:** feed the retrieved passages to an LLM as context (RAG).

### 1.4 What "similar" means is a choice

The Sentence Transformers training guide makes the point with two news headlines: "Apple launches the new iPad" and "NVIDIA is gearing up for the next GPU generation" (https://www.sbert.net/docs/sentence_transformer/training_overview.html). A classifier that wants topic labels should place them close, both being Technology. A semantic similarity model should place them far apart, since they say different things. There is no universal embedding: **the loss and the data define the notion of similarity**, and a model fine-tuned for one task can be worse at another. This is why the same base model appears in many variants.

### 1.5 Evaluation

STS benchmarks only measure sentence-level similarity. **MTEB** (Massive Text Embedding Benchmark) collects many task types in one suite: retrieval, reranking, classification, clustering, pair classification, STS, summarization and bitext mining (https://arxiv.org/abs/2210.07316). Retrieval is usually reported as `nDCG@10` or `recall@k` on BEIR-style datasets. A model can be top of STS and mediocre at retrieval, so always check the task column that matches your use case.

## 2. Positive and negative pairs

### 2.1 The three roles

Every contrastive training example has three roles:

- **Anchor** `a`: the thing being queried (a question, a sentence, an image).
- **Positive** `p`: something that should be close to the anchor (the answer passage, a paraphrase, an entailment).
- **Negative** `n`: something that should be far (an unrelated passage, a contradiction, a random document).

In the pair-only formulation, each row is just `(anchor, positive)` and the negatives are taken from other rows in the same batch (section 3.2). In the triplet formulation, the negative is explicit. In the regression formulation (STS), there is no positive/negative at all: each pair carries a graded similarity label from 0 to 5 and the model learns to reproduce it.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Number line of similarity scores for one query. An easy negative at 0.12 is already far. A hard negative at 0.60 is close but wrong. A false negative at 0.78 is close and actually relevant. The positive is at 0.88. The useful mining band lies just below the positive.">
<text class="h" x="20" y="22">Which negatives teach the most?</text>
<path class="ln" d="M40,160 H450"/>
<path class="ln" d="M40,154 V166"/>
<path class="ln" d="M142,154 V166"/>
<path class="ln" d="M245,154 V166"/>
<path class="ln" d="M348,154 V166"/>
<path class="ln" d="M450,154 V166"/>
<text class="s m" x="40" y="184" text-anchor="middle">0</text>
<text class="s m" x="142" y="184" text-anchor="middle">0.25</text>
<text class="s m" x="245" y="184" text-anchor="middle">0.50</text>
<text class="s m" x="348" y="184" text-anchor="middle">0.75</text>
<text class="s m" x="450" y="184" text-anchor="middle">1</text>
<text class="s m" x="20" y="202">score of a doc for this query</text>
<rect class="bx dash" x="266" y="140" width="123" height="40"/>
<text class="s ac" x="342" y="130" text-anchor="middle">mining band</text>
<circle class="fo" cx="89" cy="160" r="5"/>
<text class="s m" x="89" y="120" text-anchor="middle">easy</text>
<circle class="fw" cx="286" cy="160" r="5"/>
<text class="s wa" x="286" y="100" text-anchor="middle">hard</text>
<circle class="fb" cx="360" cy="160" r="5"/>
<text class="s m" x="360" y="76" text-anchor="middle">false negative</text>
<circle class="fa" cx="401" cy="160" r="5"/>
<text class="s ac" x="416" y="120" text-anchor="middle">positive</text>
<text class="s" x="20" y="232">Random negatives are easy once the model is trained:</text>
<text class="s m" x="20" y="252">the loss goes flat. Sample negatives near the positive,</text>
<text class="s m" x="20" y="268">but not so near that they are actually relevant.</text>
</svg>
<figcaption>A negative that is already far contributes almost no gradient. The useful ones sit just below the positive, which is exactly what hard-negative mining tries to find.</figcaption>
</figure>

### 2.2 Where pairs come from

| Source | Example | Signal |
|---|---|---|
| NLI | (premise, entailment) positive; (premise, contradiction) negative | strong labels, sentence-level (SimCSE) |
| Duplicate questions | Quora question pairs | paraphrase positives |
| Web structure | (title, page body), (question, answer), (anchor, linked page) | huge, noisy (E5 CCPairs) |
| Click logs | (query, clicked passage) | implicit relevance, biased |
| BM25 / dense index | (query, top-k retrieved passage) | hard negatives, no labels needed |
| Cross-encoder or LLM | scores or generated pairs | expensive but high quality |

Weak supervision is how modern general-purpose embedders get scale: E5 mines hundreds of millions of pairs from web data and treats them as positives (https://arxiv.org/abs/2212.03533). Clean supervised pairs are then used to fine-tune.

Pairs do not even need to be semantic. Contriever builds them from a document and a randomly cropped span of itself (the inverse cloze task), and trains a dense retriever with no relevance labels at all (https://arxiv.org/abs/2112.09118). The pair only has to be *more related than random*, which is a low bar that web data clears easily.

### 2.3 False negatives

The single most important data bug: a document labelled negative that is actually relevant. It happens constantly with mined negatives, because the mining model's top-k contains true answers it failed to rank first. Training on it teaches the model to push a correct answer away. NV-Retriever studies exactly this and recommends positive-aware mining: filter out any candidate that is relevant to the query, using the positive set or a cross-encoder threshold (https://arxiv.org/abs/2407.15831). The symptom is a loss that keeps dropping while retrieval metrics stall or fall.

## 3. Cosine similarity training

### 3.1 Normalize, then compare

The similarity between a query vector `q` and a document vector `d` is

`cos(q, d) = (q · d) / (||q|| ||d||)`.

If both are L2-normalized, `||q|| = ||d|| = 1` and cosine is just the dot product. Normalization is therefore not a detail: it removes the length of the vector from the score. An unnormalized dot product lets a document win simply by having a larger norm (longer text, more tokens, larger activations), which is a well-known length bias. The standard pipeline is `encoder → pooling → normalize → dot product`.

Cosine is bounded in `[-1, 1]`, which makes it convenient with losses that assume a fixed range (MSE on similarity labels) and with temperature scaling. Euclidean distance and cosine give the same ranking on normalized vectors, since `||q - d||² = 2 - 2 q·d`.

### 3.2 The three loss shapes

**Regression on similarity (SBERT STS).** Given a pair and a label `y ∈ [0, 5]`, minimize `MSE(cos(q, d), y / 5)`. This is `CosineSimilarityLoss` in Sentence Transformers (https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html). It teaches graded similarity but says nothing about ranking, and it needs labels.

**Triplet margin.** Given `(a, p, n)`, minimize `max(||a - p|| - ||a - n|| + margin, 0)`. The positive must be closer than the negative by at least `margin`. This is classic SBERT triplet training and `TripletLoss` in the library.

**Contrastive softmax (InfoNCE).** Given one positive and many negatives, treat the positive as the correct class and run a softmax. This is what most modern embedding training uses, and the rest of this section is about it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A four by four similarity matrix for a batch of four query-document pairs. Rows are queries, columns are documents. The diagonal cells are the positive pairs, the other cells are in-batch negatives. Each row goes through a softmax and the loss is minus log of the probability at the positive column.">
<text class="h" x="20" y="22">In-batch negatives: one matrix, B² scores</text>
<text class="s m" x="198" y="44" text-anchor="middle">documents</text>
<text class="s m" x="94" y="62" text-anchor="end">d1</text>
<text class="s m" x="138" y="62" text-anchor="end">d2</text>
<text class="s m" x="182" y="62" text-anchor="end">d3</text>
<text class="s m" x="226" y="62" text-anchor="end">d4</text>
<text class="s m" x="52" y="92" text-anchor="end">q1</text>
<text class="s m" x="52" y="136" text-anchor="end">q2</text>
<text class="s m" x="52" y="180" text-anchor="end">q3</text>
<text class="s m" x="52" y="224" text-anchor="end">q4</text>
<rect class="bxo" x="100" y="70" width="44" height="44"/>
<rect class="bx" x="144" y="70" width="44" height="44"/>
<rect class="bx" x="188" y="70" width="44" height="44"/>
<rect class="bx" x="232" y="70" width="44" height="44"/>
<rect class="bx" x="100" y="114" width="44" height="44"/>
<rect class="bxo" x="144" y="114" width="44" height="44"/>
<rect class="bx" x="188" y="114" width="44" height="44"/>
<rect class="bx" x="232" y="114" width="44" height="44"/>
<rect class="bx" x="100" y="158" width="44" height="44"/>
<rect class="bx" x="144" y="158" width="44" height="44"/>
<rect class="bxo" x="188" y="158" width="44" height="44"/>
<rect class="bx" x="232" y="158" width="44" height="44"/>
<rect class="bx" x="100" y="202" width="44" height="44"/>
<rect class="bx" x="144" y="202" width="44" height="44"/>
<rect class="bx" x="188" y="202" width="44" height="44"/>
<rect class="bxo" x="232" y="202" width="44" height="44"/>
<text class="s ok" x="296" y="90">green = positive</text>
<text class="s m" x="296" y="112">plain = negative</text>
<text class="s m" x="296" y="140">softmax each row</text>
<text class="s mono m" x="296" y="162">loss = −log p(pos)</text>
<text class="s m" x="20" y="272">B pairs → B encodings per side → B×B scores.</text>
<text class="s ok" x="20" y="290">Each query gets B−1 negatives for free.</text>
</svg>
<figcaption>Every row is one InfoNCE problem: the diagonal entry is the correct class, all other entries in the row are negatives. A batch of B pairs yields B separate softmaxes at once.</figcaption>
</figure>

### 3.3 InfoNCE softmax

InfoNCE comes from Contrastive Predictive Coding (van den Oord et al. 2018, https://arxiv.org/abs/1807.03748). Given an anchor `q`, one positive `k+` and `K` negatives `k_i`, with similarity `s` and temperature `τ`:

`L = -log( exp(s(q, k+) / τ) / Σ_{i=0}^{K} exp(s(q, k_i) / τ) )`

That is exactly a cross-entropy over `K+1` classes where the label is the positive. The name comes from the fact that minimizing it maximizes a lower bound on the mutual information between `q` and `k+`: `I(q; k+) ≥ log(K) − L_InfoNCE`. More negatives, or better negatives, means a tighter bound.

Why it works, in gradient terms. Write `p_i = softmax(s_i / τ)`. Then

`∂L/∂q = (1/τ) ( Σ_i p_i k_i − k+ )`.

The positive is pulled toward the query with weight 1, and every negative is pushed away with weight `p_i`. A negative that the model already scores low has `p_i ≈ 0` and gets almost no push. A negative that scores near the positive gets a large `p_i` and dominates the gradient. **The loss automatically focuses on the hardest negatives currently in the batch**; this is why supplying harder ones changes learning so much.

Temperature controls the sharpness of that weighting. `τ → 0` makes the softmax one-hot: only the top negative matters, gradients are huge, and training can collapse. Large `τ` spreads the weight and makes everything look similar. Common values are `τ = 0.05` (Sentence Transformers' `MultipleNegativesRankingLoss` uses `scale = 20 = 1/0.05`) and `τ = 0.01` (E5). SimCLR uses the same loss for images, called NT-Xent, and shows that temperature matters a lot (https://arxiv.org/abs/2002.05709).

A detail: the softmax is usually applied in both directions, `q → d` and `d → q`, and the two losses are averaged. Each query then gets all documents as negatives, and each document gets all queries.

### 3.4 In-batch negatives

In a batch of `B` pairs `(q_i, d_i)`, compute the `B × B` matrix `S_ij = cos(q_i, d_j) / τ`. For row `i`, the correct class is column `i`. The other `B - 1` documents are negatives *for free*: they were already encoded as positives for their own rows. This is the trick that makes contrastive training cheap. You pay `2B` encoder calls and get `B(B-1)` negative pairs.

Consequences:

- **Batch size is a hyperparameter of the loss.** Bigger batches mean more negatives, a tighter InfoNCE bound, and usually better retrieval. DPR trains with in-batch negatives plus BM25 hard negatives (https://arxiv.org/abs/2004.04906).
- **Memory is the limit.** The `B × B` logits and the activations of `2B` encodings must fit on the GPU. **GradCache** solves this by splitting the batch into chunks, encoding each chunk without keeping its graph, and recomputing the chunk in the backward pass to get gradients; the loss still sees the full batch (https://arxiv.org/abs/2101.06983). Sentence Transformers exposes this as `CachedMultipleNegativesRankingLoss`.
- **In-batch negatives drift toward easy.** As the model improves, random documents in the batch become trivially far, `p_i → 0`, and the loss flattens. This is the motivation for hard negatives.
- **False negatives are baked in.** Two documents in a batch can be near-duplicates, and the loss then punishes a correct match. Large weakly-supervised datasets have many duplicates, which is one reason BGE and NV-Retriever care about filtering.

### 3.5 Hard negative mining

A hard negative is a document that is close to the query in embedding space but not relevant. After a few epochs of in-batch training, those are the only examples that still produce gradient.

Mining methods, roughly in increasing cost:

1. **BM25 top-k:** cheap, no model needed, good lexical overlap. DPR uses BM25 negatives.
2. **Dense index top-k from the current model:** ANCE does this, refreshing the index during training. The negatives are then the model's own mistakes, and the sampled softmax approximates the full-corpus softmax (https://arxiv.org/abs/2007.00808).
3. **A stronger embedder or cross-encoder:** score the top-100 with a good reranker and keep the ones just below the positive. This is the quality ceiling and how frontier embedders are trained.
4. **LLM-generated or adversarial negatives:** expensive, used for small high-value sets.

The trade-off is a U-curve. Too easy: no learning. Too hard: the negative may be a false negative, or the loss explodes because the model cannot separate them yet. Standard practice is a curriculum: start with in-batch and BM25, then add mined hard negatives, and filter by score range so that a candidate must be clearly below the positive before it is used as a negative.

Sentence Transformers implements this as `mine_hard_negatives`: it encodes the corpus, retrieves candidates per query, and keeps those in a score range controlled by `range_min`/`range_max`, with `absolute_margin` or `relative_margin` (default 0.05) keeping out candidates too close to the positive (likely false negatives). `sampling_strategy` picks the hardest (`top`) or random ones, and `num_negatives` sets how many per positive (https://www.sbert.net/docs/package_reference/util/hard_negatives.html).

## 4. Sentence Transformers: library deep dive

Docs: https://www.sbert.net. The library is the reference implementation of the training loop above, and its abstractions map one-to-one onto the concepts.

### 4.1 Anatomy of a model

A `SentenceTransformer` is a stack of modules, saved in `modules.json`:

1. **Transformer:** the Hugging Face backbone, e.g. `bert-base-uncased`. Output `(B, T, H)`.
2. **Pooling:** turns token states into one vector per text. The default is mean pooling, `(B, T, H) → (B, H)`; `cls` takes the first token, `max` takes the elementwise max, and `lasttoken` takes the last non-padding token. SBERT's default is `MEAN` (https://arxiv.org/abs/1908.10084); GTE and E5 use average pooling, BGE uses CLS.
3. **Optional Dense / Normalize:** a projection head, then L2 normalization so the output can be compared with a dot product.

The encoder is shared between the query and document sides, which is what makes the bi-encoder a *siamese* network. Nothing about the architecture is special: any transformer plus a pooling head qualifies. The training is what makes it an embedder.

### 4.2 Anatomy of a training example

A dataset is a table with named columns, and the loss decides which columns it needs:

| Columns | Loss family |
|---|---|
| `(anchor, positive)` | `MultipleNegativesRankingLoss`, `CachedMultipleNegativesRankingLoss` |
| `(anchor, positive, negative)` | `TripletLoss`, `MultipleNegativesRankingLoss` with explicit negatives |
| `(sentence_a, sentence_b, score)` | `CosineSimilarityLoss`, `CoSENTLoss`, `AnglELoss` |
| `(sentence, label)` | `SoftmaxLoss` (classification) |

### 4.3 The loss catalogue

| Loss | What it optimizes | When to use |
|---|---|---|
| `CosineSimilarityLoss` | `MSE(cos(a, b), label)` with `cos_score_transform` | graded STS labels |
| `ContrastiveLoss` | pulls a pair together, pushes pairs with distance below margin apart | binary pairs |
| `TripletLoss` | `max(‖a−p‖ − ‖a−n‖ + margin, 0)` | explicit triplets |
| `MultipleNegativesRankingLoss` | InfoNCE with in-batch negatives, cosine, `scale=20` (τ=0.05) | only positive pairs: the default modern choice |
| `CachedMultipleNegativesRankingLoss` | the same with gradient caching | large effective batch on one GPU |
| `MatryoshkaLoss` | wraps another loss, applies it to truncated dimensions (768, 512, 256, …) | shorter vectors without retraining (https://arxiv.org/abs/2205.13147) |
| `CoSENTLoss` / `AnglELoss` | ranking losses over STS scores | STS when only the order matters |
| `SoftmaxLoss` | cross-entropy over class labels | classification-style embeddings |

`MultipleNegativesRankingLoss` is where the vocabulary of this topic collapses: the docs describe it as the loss for positive pairs, and note it is equivalent to InfoNCE and to the SimCSE loss, with in-batch negatives. The `scale` parameter is `1/τ`, so `scale=20` is `τ=0.05`.

### 4.4 The training loop

```python
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers import losses

model = SentenceTransformer("BAAI/bge-base-en-v1.5")
train = load_dataset("sentence-transformers/all-nli", "pair", split="train[:100000]")
loss = losses.MultipleNegativesRankingLoss(model)
args = SentenceTransformerTrainingArguments(output_dir="out", num_train_epochs=1, per_device_train_batch_size=64)
SentenceTransformerTrainer(model=model, args=args, train_dataset=train, loss=loss).train()
model.save_pretrained("my-embedder")
```

Since v3, `SentenceTransformer.fit()` still exists but just builds a `SentenceTransformerTrainer`; the docs recommend the trainer directly for control over evaluation, callbacks and checkpoints (https://www.sbert.net/docs/sentence_transformer/training_overview.html). A typical run also evaluates every N steps with an `InformationRetrievalEvaluator` (corpus, queries, qrels) and tracks `nDCG@10` and `MRR@10`, so that the checkpoint is chosen by a retrieval metric and not by the training loss.

### 4.5 Practical notes from the docs

- **Start from a strong base.** Fine-tuning a general embedder on your pairs usually beats training from a random BERT, because the base already has a notion of similarity.
- **Pick the loss from the data you have**, not the other way around. Only pairs? MNRL. Graded scores? CosineSimilarity. Triplets? TripletLoss.
- **Hard negatives multiply the value of the same data.** `mine_hard_negatives` is the library's bridge from a pair dataset to a hard-negative dataset.
- **Watch the false negatives.** If retrieval metrics fall while the loss falls, your mined negatives are probably relevant documents.
- **Normalize at inference.** If training used cosine, the deployed index must use cosine (or normalized dot product); mixing metrics silently changes rankings.

## 5. The E5, BGE and GTE families

These three families are the best-documented general-purpose English embedders of the 2022-2023 wave, and each is a different answer to "where do the pairs come from".

| | E5 (Wang et al. 2022) | BGE / C-Pack (Xiao et al. 2023) | GTE (Li et al. 2023) |
|---|---|---|---|
| Paper | https://arxiv.org/abs/2212.03533 | https://arxiv.org/abs/2309.07597 | https://arxiv.org/abs/2308.03281 |
| Backbone | BERT-style encoder | RetroMAE pretraining, then contrastive | BERT |
| Data | CCPairs, web-mined weak pairs | large Chinese + English weak pairs, hard negatives | web pairs, then labelled sets |
| Stages | contrastive pretrain → supervised fine-tune | pretrain → contrastive fine-tune | unsupervised stage → supervised stage |
| Pooling | average | CLS | average |
| Input trick | prefixes `query:` / `passage:` | instruction on the query only | none |
| Context | 512 tokens | 512 tokens | 512 tokens |
| Card | https://huggingface.co/intfloat/e5-large-v2 | https://huggingface.co/BAAI/bge-large-en-v1.5 | https://huggingface.co/thenlper/gte-large |

**E5** (EmbEddings from bidirEctional Encoder rEpresentations) is the clearest example of weak supervision at scale. It mines pairs from web data (CCPairs), uses them as positives with in-batch negatives, then fine-tunes on labelled datasets. The model card is explicit about the contract: prepend `query: ` to questions and `passage: ` to documents, use average pooling, temperature 0.01, and 512 tokens max (https://huggingface.co/intfloat/e5-large-v2). Forgetting the prefixes is the classic E5 mistake and silently costs several points.

**BGE** (BAAI General Embedding) comes from C-Pack: the C-MTEB benchmark, the C-M3 dataset and the model family (https://arxiv.org/abs/2309.07597). Its pretraining uses RetroMAE, a masked-autoencoder objective with an asymmetric decoder, before contrastive fine-tuning with hard negatives. The card specifies CLS pooling, 512 tokens, 1024 dimensions for `bge-large`, and an instruction only on the query side for retrieval; `bge-*-v1.5` removed the need for the instruction on many tasks (https://huggingface.co/BAAI/bge-large-en-v1.5).

**GTE** (General Text Embeddings) uses multi-stage contrastive learning on a unified text format: an unsupervised contrastive stage on web pairs, then a supervised stage on labelled data, with average pooling and a 512-token limit (https://arxiv.org/abs/2308.03281; https://huggingface.co/thenlper/gte-large).

The shared pattern is more instructive than the differences: **pretrain a transformer, get a huge noisy pair set, train InfoNCE with in-batch negatives, then add harder negatives and cleaner labels, and evaluate on MTEB.**

## 6. Putting it together: a training recipe

1. **Define the task.** What is a query, what is a document, what counts as relevant? Write 20 real queries and judge the results by hand before training anything.
2. **Choose a base.** A good general embedder of the right size and context limit.
3. **Collect pairs.** Clicks, NLI, duplicates, LLM-generated, or weak web pairs.
4. **Clean.** Deduplicate, drop empty text, and check 50 rows by hand. False negatives here poison everything later.
5. **Baseline.** Evaluate the base model on your 20 queries, with `recall@10` and `nDCG@10`. No baseline, no proof of improvement.
6. **First round: in-batch negatives.** `MultipleNegativesRankingLoss`, large batch (GradCache if needed), 1 epoch, eval every few hundred steps.
7. **Mine hard negatives.** With the current model or a stronger one, keep the band just below the positive, filter likely false negatives.
8. **Second round.** Train on `(anchor, positive, hard negative)`, with a lower learning rate.
9. **Check the metric, not the loss.** Compare on held-out retrieval data and on an MTEB subset.
10. **Compress if needed.** Matryoshka training for shorter vectors, quantization for the index.

## 7. Failure modes checklist

- **Loss down, recall flat or down:** false negatives, or a train/test distribution mismatch.
- **Everything collapses to one vector:** temperature too low, learning rate too high, or a batch with no informative negatives. Check the mean pairwise cosine.
- **Great on STS, bad at retrieval:** STS-trained models learn symmetric similarity; retrieval needs asymmetric `(short query, long passage)` behaviour. Train with real query/passage pairs.
- **No gain from more negatives:** the batch negatives are too easy; switch to mined ones.
- **Train/serve mismatch:** different pooling, missing prefix, unnormalized vectors, or a different max length at inference.

## 8. Sources

- Reimers & Gurevych, *Sentence-BERT*, 2019: https://arxiv.org/abs/1908.10084
- Gao, Yao & Chen, *SimCSE*, 2021: https://arxiv.org/abs/2104.08821
- van den Oord, Li & Vinyals, *Representation Learning with Contrastive Predictive Coding*, 2018: https://arxiv.org/abs/1807.03748
- Karpukhin et al., *Dense Passage Retrieval*, 2020: https://arxiv.org/abs/2004.04906
- Xiong et al., *ANCE*, 2020: https://arxiv.org/abs/2007.00808
- Izacard et al., *Contriever*, 2021: https://arxiv.org/abs/2112.09118
- Gao et al., *GradCache*, 2021: https://arxiv.org/abs/2101.06983
- Kusupati et al., *Matryoshka Representation Learning*, 2022: https://arxiv.org/abs/2205.13147
- Wang et al., *E5*, 2022: https://arxiv.org/abs/2212.03533
- Xiao et al., *C-Pack: Packed Resources For General Chinese Embeddings*, 2023: https://arxiv.org/abs/2309.07597
- Li et al., *GTE*, 2023: https://arxiv.org/abs/2308.03281
- Muennighoff et al., *MTEB*, 2022: https://arxiv.org/abs/2210.07316
- Moreira et al., *NV-Retriever*, 2024: https://arxiv.org/abs/2407.15831
- Chen et al., *SimCLR*, 2020: https://arxiv.org/abs/2002.05709
- Sentence Transformers documentation: https://www.sbert.net/docs/sentence_transformer/training_overview.html , https://www.sbert.net/docs/sentence_transformer/loss_overview.html , https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html , https://www.sbert.net/docs/package_reference/util/hard_negatives.html
- Model cards: https://huggingface.co/intfloat/e5-large-v2 , https://huggingface.co/BAAI/bge-large-en-v1.5 , https://huggingface.co/thenlper/gte-large
