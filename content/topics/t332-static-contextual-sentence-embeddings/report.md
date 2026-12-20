# 332 — Static → contextual → sentence embeddings

**Part:** 09 Large Language Models > Embeddings — LLMs as Representation Models
**Status:** done
**Started:** 2026-12-20
**Method:** Primary papers → cross-check → notes
**Prereq:** word embeddings (Word2Vec, GloVe), recapped in section 1.

## The chain in one line

A token becomes a vector by lookup (static), then a vector that depends on its sentence (contextual), then one vector for the whole sentence (sentence embedding), and finally a shortlist of nearest vectors from an index (similarity search).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four stages. Static, 2013 to 2014: one row per word, Word2Vec and GloVe. Contextual, 2018: one vector per occurrence, ELMo LSTM and BERT transformer. Sentence, 2019: one vector per text, SBERT siamese network with pooling. Trained embedders, 2021 and after: SimCSE, E5, BGE, GTE, evaluated on MTEB.">
<defs><marker id="t332r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Four stages of a text vector</text>
<path class="ln" d="M78,60 V282" marker-end="url(#t332r1a)"/>
<text class="s mono m" x="20" y="66">2013-14</text>
<rect class="bx" x="92" y="42" width="368" height="52" rx="5"/>
<text class="h" x="104" y="64">Static: one row per word</text>
<text class="s m" x="104" y="82">Word2Vec, GloVe, fastText</text>
<text class="s mono m" x="20" y="132">2018</text>
<rect class="bxa" x="92" y="108" width="368" height="52" rx="5"/>
<text class="h" x="104" y="130">Contextual: one vector per occurrence</text>
<text class="s m" x="104" y="148">ELMo (biLSTM), BERT (transformer)</text>
<text class="s mono m" x="20" y="198">2019</text>
<rect class="bxo" x="92" y="174" width="368" height="52" rx="5"/>
<text class="h" x="104" y="196">Sentence: one vector per text</text>
<text class="s m" x="104" y="214">SBERT siamese encoder + pooling</text>
<text class="s mono m" x="20" y="264">2021+</text>
<rect class="bx" x="92" y="240" width="368" height="52" rx="5"/>
<text class="h" x="104" y="262">Trained embedders at scale</text>
<text class="s m" x="104" y="280">SimCSE, E5, BGE, GTE, MTEB</text>
</svg>
<figcaption>Each stage adds one thing: context to a word vector, then a single vector to a whole sentence, then training that makes cosine similarity mean something.</figcaption>
</figure>

## 1. Prereq recap: Word2Vec and GloVe

The distributional idea: a word's meaning is summarized by the contexts it appears in ("you shall know a word by the company it keeps", Firth). Static embeddings learn one dense vector per vocabulary word and keep it in a lookup table.

### Word2Vec (Mikolov et al., 2013)

Two shallow architectures trained on a sliding window (https://arxiv.org/abs/1301.3781):

- **CBOW**: predict the center word from the surrounding context words.
- **Skip-gram**: predict each surrounding word from the center word. It creates several training pairs per position, which is why it is slower but better on rare words and on semantic accuracy. The paper's Table 3 shows skip-gram clearly ahead on semantic analogies and slightly behind CBOW on syntactic ones.

Two tricks made it practical (https://arxiv.org/abs/1310.4546):

- **Negative sampling**: replace the V-way softmax with a binary logistic loss on the true word-context pair plus `k` random ("negative") pairs. `k = 2-5` is enough on large data, `5-20` on small data.
- **Subsampling of frequent words**: drop words with probability tied to frequency (`t = 1e-5`), giving a 2x-10x speedup and better vectors for rare words.

The famous result is analogy arithmetic: `vector("king") - vector("man") + vector("woman")` is closest to `queen`. The evaluation set in the first paper has 8,869 semantic and 10,675 syntactic questions.

### GloVe (Pennington, Socher, Manning, 2014)

GloVe starts from the global co-occurrence matrix `X`, where `X_ij` counts how often word `j` appears near word `i` in the corpus. It trains vectors so that

```
w_i · w_j + b_i + b_j  ≈  log X_ij
```

with a weighted least-squares loss: a weighting function `f(X_ij)` caps the influence of very frequent pairs and downweights rare ones. The key insight is that the *ratio* of co-occurrence probabilities carries meaning: for the targets `ice` and `steam`, `P(solid|ice)/P(solid|steam)` is large, for `gas` it is small, and for `water` it is near 1. Ratios cancel out the noise that raw probabilities share. The paper reports 75% accuracy on the word analogy task (https://aclanthology.org/D14-1162.pdf).

Word2Vec and GloVe look different but land in a similar place. Levy and Goldberg showed that skip-gram with negative sampling implicitly factorizes a shifted PMI matrix. Levy, Goldberg and Dagan (2015) then showed that much of the reported gap between "neural" embeddings and old count-based methods comes from hyperparameters (negative sampling, subsampling, context distribution smoothing), not from the algorithms themselves (https://aclanthology.org/Q15-1016.pdf).

### What static embeddings give, and what they miss

They give: a tiny `V × d` table (often `d = 300`), O(1) lookup, real geometric structure, and cheap similarity. They miss:

- **Polysemy**: "bank" is one row, a blend of the financial and river senses, dominated by whichever was more frequent in training.
- **Context**: no way for a word to change meaning with its neighbors.
- **Unknown words**: fixed vocabulary. FastText reduces the damage with character n-grams, so "loveable" shares pieces with "love" (https://arxiv.org/abs/1607.04606).

## 2. ELMo: context-dependent vectors

ELMo = **E**mbeddings from **L**anguage **M**odels (Peters et al., 2018, NAACL: https://arxiv.org/abs/1802.05365). The idea: stop looking up a row and instead run the whole sentence through a deep network, then use its internal states as the word representations.

### The biLM

- Two LSTMs: a **forward** one that reads left to right and predicts `t+1` from `t1..t`, and a **backward** one that reads right to left and predicts `t-1` from `t..T`.
- They are trained jointly in one biLM by maximizing the sum of both log-likelihoods.
- The token representation and the output softmax are tied between directions; the LSTM parameters stay separate per direction (`Θx` and `Θs` shared, LSTM weights not).

### The forward pass, step by step

1. **Character CNN (context-free).** 2,048 character n-gram convolution filters, then two highway layers, then a linear projection to **512**. This handles morphology and words never seen in training.
2. **biLSTM layer 1.** Each direction is a 4,096-unit LSTM with a **512-dimension projection**. Concatenate forward and backward → **1024** numbers per token.
3. **biLSTM layer 2.** Same shape, with a residual connection from layer 1 to layer 2 → **1024** per token.
4. **Weighted sum.** `ELMo_k = γ · Σ_{j=0..2} s_j · h_{k,j}`, where `s` is a softmax over the three layers and `γ` is a learned scalar. Layer 0 is the context-free projection, layer 1 is more syntactic, layer 2 is more semantic.
5. **Downstream use.** Freeze the biLM, concatenate `ELMo_k` with the task's own token input `x_k`, and let the task learn `s` and `γ`. Different tasks learn different mixes: a POS tagger leans on layer 1, a sentiment classifier on layer 2.

Shapes for a batch of `T` tokens: `(T,)` token ids → `(T, 512)` context-free → `(T, 1024)` layer 1 → `(T, 1024)` layer 2 → `(T, 1024)` ELMo vector.

Why it matters: the representation is now a *function* of the sentence, so "bank" in "money at the bank" and in "the river bank" gets two different vectors. ELMo improved the state of the art on six NLP tasks when published. On the 1B Word Benchmark, the biLM averaged 39.7 perplexity after 10 epochs versus 30.0 for a forward-only CNN-BIG-LSTM.

The cost: an LSTM is sequential. Token `t` depends on `t-1`, so `T` steps cannot run in parallel. That is the opening for BERT.

## 3. BERT: bidirectional reading

BERT (Devlin et al., 2018: https://arxiv.org/abs/1810.04805) is a Transformer encoder. Self-attention has no causal mask, so every position can read every other position in one parallel step.

A plain next-token objective cannot train that: if a token can see itself, predicting it is trivial. So BERT changes the objective:

- **Masked LM (MLM)**: choose 15% of WordPiece tokens. Of those, 80% become `[MASK]`, 10% a random token, and 10% stay unchanged. The loss is computed only on the chosen positions.
- **Next Sentence Prediction (NSP)**: 50% of the time B is the real next sentence, 50% a random one; `[CLS]` classifies IsNext / NotNext.

Sizes: **BERT_base** = 12 layers, 768 hidden, 12 heads, 110M parameters; **BERT_large** = 24 layers, 1024 hidden, 16 heads, 340M. WordPiece vocabulary of 30,000, maximum 512 tokens.

"Bidirectional" here is a property of the *objective*, not of a two-directional LSTM: the model never sees the token it must predict, but it sees both sides of it. GPT is the contrast: a causal mask plus next-token prediction, so a position only reads its left.

For embeddings, the output is a `(T, 768)` matrix of contextual states (base). The `[CLS]` state is trained for NSP and classification, not for cosine similarity, and that gap is the next section. A practical detail: the `pooler_output` that Hugging Face returns is a `tanh` dense layer applied to `[CLS]`, not the raw `[CLS]` hidden state.

## 4. Sentence embeddings: one vector for a whole sentence

### Why we need them

Most uses compare texts: search, RAG, deduplication, clustering, topic modeling, recommendations.

A **cross-encoder** concatenates both texts into one BERT and scores the pair. It is accurate but needs one forward pass per pair. For 10,000 sentences there are about 50 million pairs, roughly **65 hours** on a V100 (SBERT paper). A **bi-encoder** encodes each text once: 10,000 passes take about **5 seconds**, and cosine over the vectors takes microseconds. That four-orders-of-magnitude change is the reason sentence embeddings exist.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two panels. Left, cross-encoder: query and document go together through BERT for one score, so N texts need N times N over 2 passes. Right, bi-encoder: query and document each go through the same encoder once, giving vectors q hat and d hat whose cosine is the score.">
<defs><marker id="t332r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t332r2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t332r2c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Cross-encoder</text>
<rect class="bx" x="20" y="34" width="180" height="24" rx="4"/>
<text class="s" x="110" y="50" text-anchor="middle">query + document</text>
<path class="ln" d="M110,58 V76" marker-end="url(#t332r2a)"/>
<rect class="bxa" x="20" y="78" width="180" height="30" rx="4"/>
<text class="s" x="110" y="97" text-anchor="middle">BERT reads the pair</text>
<path class="ln" d="M110,108 V126" marker-end="url(#t332r2a)"/>
<rect class="bx" x="20" y="128" width="180" height="26" rx="4"/>
<text class="s mono" x="110" y="145" text-anchor="middle">score</text>
<text class="s wa" x="20" y="182">one pass per pair</text>
<text class="s m" x="20" y="202">N texts → N × N / 2 pairs</text>
<text class="s m" x="20" y="222">10k → about 50M passes</text>
<line class="gr" x1="240" y1="10" x2="240" y2="240"/>
<text class="h" x="260" y="20">Bi-encoder</text>
<rect class="bx" x="260" y="34" width="86" height="24" rx="4"/>
<text class="s" x="303" y="50" text-anchor="middle">query</text>
<rect class="bx" x="354" y="34" width="86" height="24" rx="4"/>
<text class="s" x="397" y="50" text-anchor="middle">document</text>
<path class="la" d="M303,58 V76" marker-end="url(#t332r2b)"/>
<path class="la" d="M397,58 V76" marker-end="url(#t332r2b)"/>
<rect class="bxa" x="260" y="78" width="86" height="30" rx="4"/>
<text class="s" x="303" y="97" text-anchor="middle">encoder</text>
<rect class="bxa" x="354" y="78" width="86" height="30" rx="4"/>
<text class="s" x="397" y="97" text-anchor="middle">encoder</text>
<text class="s m" x="350" y="122" text-anchor="middle">same weights</text>
<path class="lo" d="M303,108 V126" marker-end="url(#t332r2c)"/>
<path class="lo" d="M397,108 V126" marker-end="url(#t332r2c)"/>
<rect class="bxo" x="275" y="128" width="56" height="26" rx="4"/>
<text class="s mono" x="303" y="145" text-anchor="middle">q̂</text>
<rect class="bxo" x="369" y="128" width="56" height="26" rx="4"/>
<text class="s mono" x="397" y="145" text-anchor="middle">d̂</text>
<path class="lo" d="M331,141 H369"/>
<text class="s ok" x="350" y="178" text-anchor="middle">cos = q̂ · d̂</text>
<text class="s m" x="260" y="202">one pass per text</text>
<text class="s ok" x="260" y="222">10k → 10k passes</text>
</svg>
<figcaption>Cross-encoder: the pair is scored together, so cost grows with pairs. Bi-encoder: each text is encoded once, then cosine is a dot product.</figcaption>
</figure>

### Pooling strategies

From a `(T, d)` matrix of token states to one `(d)` vector:

- **`[CLS]`**: take position 0. Cheap, and it is a summary token, but it was not trained for similarity.
- **Mean**: average over tokens, using the attention mask to skip padding. SBERT's default.
- **Max**: elementwise maximum over tokens.
- **Weighted mean**: weights from attention, from a task prefix, or learned.
- **Last token**: for decoder-only embedders the last position has seen everything. E5-Mistral uses last-token pooling and produces 4,096-d embeddings (https://arxiv.org/abs/2401.00368).

SBERT (Reimers and Gurevych, 2019: https://arxiv.org/abs/1908.10084) fine-tuned BERT as a siamese/triplet network on SNLI (570k pairs) + MultiNLI (430k), for one epoch with Adam at 2e-5, using three objectives: classification on `(u, v, |u−v|)`, regression on cosine, and triplet loss. Its measurements are the useful part:

- Raw BERT with mean pooling: **54.81** average Spearman on STS. Raw `[CLS]`: **29.19**. Both are worse than averaged GloVe.
- After siamese training, pooling matters much less. With the classification objective on the STS-b development split: mean 80.78, CLS 79.80, max 79.07. With the regression objective: mean 87.44, CLS 86.62, max **69.92**.

So the lesson is not "mean always beats CLS". It is that the vector must be *trained* so that cosine similarity means semantic similarity; max pooling is the one that clearly loses under a cosine regression objective.

### Anisotropy: why raw cosine is misleading

Ethayarajh (2019: https://arxiv.org/abs/1909.00512) measured contextual representations in every layer of ELMo, BERT and GPT-2. They are not isotropic: they occupy a narrow cone of the vector space, so even unrelated words have high cosine similarity. In GPT-2's last layer two random words are almost perfectly cosine-similar on average. If everything is similar to everything, cosine has almost no dynamic range.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Before and after. Left: all sentence vectors sit in a narrow cone, so any two of them have a high cosine. Right: after centering or contrastive training the vectors spread around the circle, so unrelated sentences have cosine near zero.">
<text class="h" x="20" y="20">Raw contextual vectors</text>
<path class="gr" d="M120,190 L52,46"/>
<path class="gr" d="M120,190 L188,46"/>
<path class="la" d="M120,190 L78,60"/>
<path class="la" d="M120,190 L92,56"/>
<path class="la" d="M120,190 L106,54"/>
<path class="la" d="M120,190 L120,52"/>
<path class="la" d="M120,190 L134,54"/>
<path class="la" d="M120,190 L148,56"/>
<path class="la" d="M120,190 L162,60"/>
<text class="s m" x="120" y="212" text-anchor="middle">narrow cone: every pair looks similar</text>
<text class="h" x="260" y="20">After whitening or contrastive training</text>
<circle class="gr" cx="360" cy="120" r="62"/>
<path class="lo" d="M360,120 L360,58"/>
<path class="lo" d="M360,120 L418,90"/>
<path class="lo" d="M360,120 L412,150"/>
<path class="lo" d="M360,120 L360,182"/>
<path class="lo" d="M360,120 L308,150"/>
<path class="lo" d="M360,120 L302,90"/>
<path class="lo" d="M360,120 L330,62"/>
<path class="lo" d="M360,120 L392,166"/>
<text class="s m" x="360" y="212" text-anchor="middle">spread out: cosine tracks meaning</text>
</svg>
<figcaption>Anisotropy compresses all vectors into a cone, so raw cosine is high for everything. Centering, whitening or contrastive training spreads them out again.</figcaption>
</figure>

Two families of fixes:

- **Post-processing, no training**: BERT-flow learns a normalizing flow that maps sentence embeddings to an isotropic Gaussian (https://arxiv.org/abs/2011.05864); whitening subtracts the mean and makes the covariance the identity matrix, and can also reduce dimensionality (https://arxiv.org/abs/2103.15316).
- **Training with contrastive objectives**: SimCSE (dropout as augmentation, or NLI entailment pairs; https://arxiv.org/abs/2104.08821), E5 (web-scale pairs, in-batch negatives; https://arxiv.org/abs/2212.03533), BGE (https://arxiv.org/abs/2309.07597), GTE (multi-stage contrastive; https://arxiv.org/abs/2308.03281). These shape the space directly so cosine is meaningful. Topic 333 covers the training objectives.

### Evaluating: STS is not enough

MTEB (Muennighoff et al., 2022: https://arxiv.org/abs/2210.07316) covers **8 task types** (bitext mining, classification, clustering, pair classification, reranking, retrieval, STS, summarization), **58 datasets** and **112 languages**. The paper's point is that a model at the top of STS can be mediocre at clustering or retrieval. Pick the model by the tasks you actually run.

## 5. Similarity search

Once every text is a row of a matrix `E ∈ R^{N×d}`:

- **Normalize rows** first: `cos(q, x) = q̂ · x̂`. Cosine becomes a plain dot product, so any inner-product index works.
- **Exact top-k** scores all `N` rows: `O(N·d)` per query. Fine up to ~10^5-10^6 vectors, but memory is the first limit: 1M vectors at 768-d float32 is about **3 GB**.
- **IVF** (inverted file): k-means the vectors into `C` cells, then search only the `nprobe` nearest cells. Faster, but a true neighbor in an unprobed cell is missed.
- **PQ** (product quantization): split `d` into `m` subvectors and store one 8-bit code per subvector. 768-d float32 = 3,072 bytes becomes 96 bytes at `m = 96`, a 32× compression, at the cost of accuracy.
- **IVF-PQ**: both together, the classic billion-scale FAISS combination (https://arxiv.org/abs/1702.08734).
- **HNSW**: a multi-layer proximity graph. Greedy descent from a sparse top layer, then refinement at the bottom. The paper reports logarithmic complexity scaling (Malkov and Yashunin, 2018: https://arxiv.org/abs/1603.09320). High recall and low latency, but the graph itself costs memory.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Three index structures. Flat: compare the query with every vector, exact but linear. IVF: compare only with vectors in the nearest cells, fast but may miss. HNSW: descend through a layered graph from a few long links to many short ones, fast with high recall.">
<defs><marker id="t332r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t332r4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Flat: compare with every vector</text>
<rect class="bx" x="20" y="34" width="34" height="26"/><rect class="bx" x="60" y="34" width="34" height="26"/><rect class="bx" x="100" y="34" width="34" height="26"/><rect class="bxa" x="140" y="34" width="34" height="26"/><rect class="bx" x="180" y="34" width="34" height="26"/><rect class="bx" x="220" y="34" width="34" height="26"/><rect class="bx" x="260" y="34" width="34" height="26"/><rect class="bx" x="300" y="34" width="34" height="26"/><rect class="bx" x="340" y="34" width="34" height="26"/><rect class="bx" x="380" y="34" width="34" height="26"/>
<text class="s m" x="20" y="82">exact, O(N·d) per query</text>
<text class="h" x="20" y="116">IVF: only the nearest cells</text>
<rect class="bx" x="20" y="130" width="70" height="34"/><rect class="bx" x="94" y="130" width="70" height="34"/><rect class="bxa" x="168" y="130" width="70" height="34"/><rect class="bx" x="20" y="168" width="70" height="34"/><rect class="bxa" x="94" y="168" width="70" height="34"/><rect class="bx" x="168" y="168" width="70" height="34"/>
<circle class="fa" cx="200" cy="185" r="4"/>
<text class="s m" x="260" y="152">query lands in one cell</text>
<text class="s m" x="260" y="172">probe nprobe cells</text>
<text class="s wa" x="260" y="192">a neighbor outside is missed</text>
<text class="s m" x="20" y="222">lossy but fast</text>
<text class="h" x="20" y="252">HNSW: descend a layered graph</text>
<circle class="fa" cx="40" cy="272" r="3"/><circle class="fa" cx="180" cy="272" r="3"/><circle class="fa" cx="320" cy="272" r="3"/>
<path class="gr" d="M40,272 H180 H320"/>
<circle class="fa" cx="40" cy="292" r="3"/><circle class="fa" cx="110" cy="292" r="3"/><circle class="fa" cx="180" cy="292" r="3"/><circle class="fa" cx="250" cy="292" r="3"/><circle class="fa" cx="320" cy="292" r="3"/>
<path class="gr" d="M40,292 H110 H180 H250 H320"/>
<circle class="fo" cx="380" cy="292" r="4"/>
<path class="lo dash" d="M320,272 L380,292" marker-end="url(#t332r4b)"/>
<text class="s m" x="20" y="314">greedy descent: long links first, then short</text>
</svg>
<figcaption>Exact search is linear per query. IVF probes a few cells and can miss. HNSW walks a hierarchy from long links to short ones.</figcaption>
</figure>

The trade-off is always **recall@k vs latency vs memory**. The common production pattern is two stages: ANN shortlist with a bi-encoder, then a cross-encoder reranks the top 50-100.

## 6. Analogies and neighborhoods

- **Analogy arithmetic is approximate.** `king - man + woman` is not exactly `queen`; `queen` is simply the nearest neighbor in a large vocabulary. GloVe reports 75% on the analogy set; word2vec's evaluation has about 19,500 questions, and many analogies fail.
- **Neighborhoods show what the space encodes.** In static embeddings the neighbors of "bank" mix senses, and antonyms often sit close because "good" and "bad" appear in the same slots. Contextual vectors separate the senses.
- **Bias is inherited.** Bolukbasi et al. (2016: https://arxiv.org/abs/1607.06520) found that Google News word2vec produced "man is to computer programmer as woman is to homemaker", and proposed debiasing methods. The bias comes from the corpus, not the algorithm.
- **Sentence-level neighborhoods are what search uses.** Paraphrases cluster, and inspecting nearest neighbors is the fastest way to debug an embedding model.

## 7. Contextual embedding impact

- Contextual embeddings became the default after BERT (2018-19): GPT, RoBERTa, XLNet, ALBERT. Words genuinely change meaning with context, and the gain on downstream tasks was real.
- Static embeddings survive where cost matters: tiny models, on-device, keyword-style recall, and interpretable axes.
- Sentence embeddings became the retrieval layer of RAG and semantic search, and the representation behind clustering, deduplication and recommendation.
- The cost moved: from a lookup table to a forward pass, from one vector per word to one per occurrence, from a fixed space to a trained one.

## Recap

| era | unit | vector | trained with | limit |
|---|---|---|---|---|
| one-hot | word | sparse, V-dim | nothing | huge, no meaning |
| static | word | dense, often 300-d | local prediction (Word2Vec) or co-occurrence (GloVe) | one vector per word, no context |
| contextual | token occurrence | 1024-d (ELMo) or 768-d (BERT base) | biLM (ELMo) or MLM + NSP (BERT) | no single sentence vector |
| sentence | text | 384-4096-d | siamese or contrastive objectives | needs the right training and benchmark |
| index | stored vector | same d, quantized | ANN structures | recall vs latency vs memory |

## Sources

- Mikolov et al., Efficient Estimation of Word Representations in Vector Space (2013): https://arxiv.org/abs/1301.3781
- Mikolov et al., Distributed Representations of Words and Phrases and their Compositionality (2013): https://arxiv.org/abs/1310.4546
- Pennington, Socher, Manning, GloVe (2014): https://aclanthology.org/D14-1162.pdf
- Levy, Goldberg, Dagan, Improving Distributional Similarity with Lessons Learned from Word Embeddings (2015): https://aclanthology.org/Q15-1016.pdf
- Bojanowski et al., Enriching Word Vectors with Subword Information (fastText, 2016): https://arxiv.org/abs/1607.04606
- Peters et al., Deep contextualized word representations (ELMo, 2018): https://arxiv.org/abs/1802.05365
- Devlin et al., BERT (2018): https://arxiv.org/abs/1810.04805
- Reimers, Gurevych, Sentence-BERT (2019): https://arxiv.org/abs/1908.10084
- Ethayarajh, How Contextual are Contextualized Word Representations? (2019): https://arxiv.org/abs/1909.00512
- Li et al., On the Sentence Embeddings from Pre-trained Language Models (BERT-flow, 2020): https://arxiv.org/abs/2011.05864
- Su et al., Whitening Sentence Representations (2021): https://arxiv.org/abs/2103.15316
- Gao, Yao, Chen, SimCSE (2021): https://arxiv.org/abs/2104.08821
- Wang et al., E5 (2022): https://arxiv.org/abs/2212.03533
- Xiao et al., BGE / C-Pack (2023): https://arxiv.org/abs/2309.07597
- Li et al., GTE (2023): https://arxiv.org/abs/2308.03281
- Wang et al., E5-Mistral (2024): https://arxiv.org/abs/2401.00368
- Kusupati et al., Matryoshka Representation Learning (2022): https://arxiv.org/abs/2205.13147
- Muennighoff et al., MTEB (2022): https://arxiv.org/abs/2210.07316
- Karpukhin et al., Dense Passage Retrieval (2020): https://arxiv.org/abs/2004.04906
- Malkov, Yashunin, HNSW (2018): https://arxiv.org/abs/1603.09320
- Johnson, Douze, Jégou, Billion-scale similarity search with GPUs (FAISS, 2019): https://arxiv.org/abs/1702.08734
- Bolukbasi et al., Man is to Computer Programmer as Woman is to Homemaker? (2016): https://arxiv.org/abs/1607.06520
- Alammar, The Illustrated Word2vec (2019): https://jalammar.github.io/illustrated-word2vec/
- BackpropBytes book, Embeddings & Tokenization: `content/book/ch11/02-embeddings-tokenization.md`
- BackpropBytes book, Semantic Similarity: `content/book/ch11/03-the-nlp-task-landscape.md`
