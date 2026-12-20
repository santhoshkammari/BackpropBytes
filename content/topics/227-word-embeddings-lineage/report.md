# 227 — Word embeddings: one-hot → word2vec → GloVe → fastText → contextual

**Part:** 06 Sequence Models & Transformers > Tokens and Embeddings: The Model's Input > Word embeddings
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers -> cross-checked surveys and lecture notes -> point notes -> report

## What we are looking at

An **embedding** is a learned map from a discrete symbol (a word, a subword, a token) to a short dense vector of real numbers. The vector is not an arbitrary code: it is trained so that geometry carries meaning, so `cos(cat, dog)` is large while `cos(cat, democracy)` is small, and so directions like *gender* or *capital-of* line up across word pairs.

This note follows one lineage: **one-hot addresses → word2vec (skip-gram, CBOW) → GloVe → fastText → contextual vectors**. Each step solves a problem the previous one left open:

| Step | Representation | What it adds | What it still misses |
|---|---|---|---|
| one-hot | a V-dimensional corner | identity, nothing else | no similarity, no sharing, huge |
| word2vec (2013) | dense d-dim vector per word | meaning from local prediction | one vector per word, no morphology |
| GloVe (2014) | dense d-dim vector per word | global co-occurrence statistics | one vector per word, no morphology |
| fastText (2016) | sum of subword vectors | morphology, out-of-vocabulary words | one vector per word |
| contextual (2018) | one vector per token occurrence | sense disambiguation | heavier compute; needs a sequence model |

The through-line: **all of them are ways of compressing a word–context co-occurrence matrix**. The differences are which cells they look at, how they weight them, and whether the output depends on the sentence.

## The single core idea

The **distributional hypothesis**: words that appear in similar contexts have similar meanings. Harris states it as "difference of meaning correlates with difference of distribution" (Harris 1954, *Distributional Structure*, https://doi.org/10.1080/00437956.1954.11659520), and Firth's "you shall know a word by the company it keeps" (Firth 1957, *A Synopsis of Linguistic Theory*) is the slogan version. Boleda's modern phrasing is "similarity in meaning results in similarity of linguistic distribution" (Boleda 2020, *Distributional Semantics and Linguistic Theory*, Annual Review of Linguistics).

That hypothesis turns meaning into a statistical estimation problem: build some matrix of word–context counts, then find short vectors that preserve its useful structure. One-hot encoding is the degenerate version of this: a word's "context vector" is just its own identity, so every pair of words is equally unrelated.

## 1. One-hot vectors: an address, not a meaning

With a vocabulary of V words, one-hot gives word i a vector `e_i` of length V with a single 1 at position i.

What goes wrong:

- **Scale.** V is 50k–1M for real vocabularies, so each token costs V numbers and the first layer of a network needs V x D weights. Google's crash course on embeddings lists exactly this: large input vectors mean a huge number of weights, which needs more data, compute and memory (https://developers.google.com/machine-learning/crash-course/embeddings).
- **No similarity.** For distinct words i and j, `e_i · e_j = 0` and the cosine is 0. Cat is as far from dog as from democracy. Dive into Deep Learning makes the same point: "since the cosine similarity between one-hot vectors of any two different words is 0, one-hot vectors cannot encode similarities among words" (https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html).
- **No sharing.** Every word is an independent parameter. A model that has seen "the cat sat" learns nothing that helps with "the dog sat".
- **No meaningful arithmetic.** `e_king - e_man + e_woman` is just another sparse corner vector, not a point near `e_queen`.

Bengio et al. framed the fix in 2003: fight the **curse of dimensionality** by learning a *distributed* representation, "a real-valued vector in R^m" per word, so that "each training sentence informs the model about an exponential number of semantically neighboring sentences" (Bengio, Ducharme, Vincent & Jauvin 2003, *A Neural Probabilistic Language Model*, JMLR 3:1137–1155, https://jmlr.org/papers/v3/bengio03a.html). This is the conceptual birth of the embedding table: `C ∈ R^{V×d}`, where a word indexes a row.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: three one-hot rows over a vocabulary of six, each with a single 1, so every pair has cosine 0. Right: three dense three-dimensional embedding rows where cat and dog point in similar directions and tea does not.">
<text class="h" x="20" y="22">one-hot (V = 6)</text>
<text class="h" x="266" y="22">embedding (d = 3)</text>
<text class="s" x="54" y="52" text-anchor="end">cat</text>
<rect class="bxa" x="62" y="38" width="26" height="22"/><text class="s" x="75" y="54" text-anchor="middle">1</text>
<rect class="bx" x="88" y="38" width="26" height="22"/><text class="s m" x="101" y="54" text-anchor="middle">0</text>
<rect class="bx" x="114" y="38" width="26" height="22"/><text class="s m" x="127" y="54" text-anchor="middle">0</text>
<rect class="bx" x="140" y="38" width="26" height="22"/><text class="s m" x="153" y="54" text-anchor="middle">0</text>
<rect class="bx" x="166" y="38" width="26" height="22"/><text class="s m" x="179" y="54" text-anchor="middle">0</text>
<rect class="bx" x="192" y="38" width="26" height="22"/><text class="s m" x="205" y="54" text-anchor="middle">0</text>
<text class="s" x="54" y="84" text-anchor="end">dog</text>
<rect class="bx" x="62" y="70" width="26" height="22"/><text class="s m" x="75" y="86" text-anchor="middle">0</text>
<rect class="bxa" x="88" y="70" width="26" height="22"/><text class="s" x="101" y="86" text-anchor="middle">1</text>
<rect class="bx" x="114" y="70" width="26" height="22"/><text class="s m" x="127" y="86" text-anchor="middle">0</text>
<rect class="bx" x="140" y="70" width="26" height="22"/><text class="s m" x="153" y="86" text-anchor="middle">0</text>
<rect class="bx" x="166" y="70" width="26" height="22"/><text class="s m" x="179" y="86" text-anchor="middle">0</text>
<rect class="bx" x="192" y="70" width="26" height="22"/><text class="s m" x="205" y="86" text-anchor="middle">0</text>
<text class="s" x="54" y="116" text-anchor="end">tea</text>
<rect class="bx" x="62" y="102" width="26" height="22"/><text class="s m" x="75" y="118" text-anchor="middle">0</text>
<rect class="bx" x="88" y="102" width="26" height="22"/><text class="s m" x="101" y="118" text-anchor="middle">0</text>
<rect class="bxa" x="114" y="102" width="26" height="22"/><text class="s" x="127" y="118" text-anchor="middle">1</text>
<rect class="bx" x="140" y="102" width="26" height="22"/><text class="s m" x="153" y="118" text-anchor="middle">0</text>
<rect class="bx" x="166" y="102" width="26" height="22"/><text class="s m" x="179" y="118" text-anchor="middle">0</text>
<rect class="bx" x="192" y="102" width="26" height="22"/><text class="s m" x="205" y="118" text-anchor="middle">0</text>
<text class="s wa" x="20" y="152">every pair: cos = 0</text>
<text class="s wa" x="20" y="172">V = 50k: 50k weights per input</text>
<rect class="bx" x="266" y="38" width="180" height="24" rx="4"/><text class="s mono" x="275" y="55">0.8  -0.3   0.5</text>
<rect class="bx" x="266" y="70" width="180" height="24" rx="4"/><text class="s mono" x="275" y="87">0.7  -0.2   0.4</text>
<rect class="bx" x="266" y="102" width="180" height="24" rx="4"/><text class="s mono" x="275" y="119">-0.5  0.9   0.1</text>
<text class="s ok" x="266" y="152">cat and dog: cos &gt; 0</text>
<text class="s ok" x="266" y="172">d = 300: 300 weights per input</text>
<text class="s m" x="20" y="204">A one-hot vector is an address: it selects a row and says nothing about its neighbours.</text>
<text class="s m" x="20" y="224">A dense embedding shares every dimension across words, so learning for cat helps dog.</text>
<text class="s m" x="20" y="244">Both are lookups. The difference is what training puts in the table.</text>
</svg>
<figcaption>One-hot: one 1 per word, all pairs perpendicular. Embedding: every dimension is shared, so similar words can land close.</figcaption>
</figure>

## 2. word2vec: learn the table by predicting neighbours

Mikolov, Chen, Corrado & Dean (2013, *Efficient Estimation of Word Representations in Vector Space*, https://arxiv.org/abs/1301.3781) dropped the nonlinear hidden layer of the neural language model and kept only a projection. Two architectures came out of it.

### Skip-gram: a word predicts its context

For each position t with center word `w_t` and window m, the model maximizes

```
(1/T) Σ_t Σ_{−m ≤ j ≤ m, j ≠ 0} log p(w_{t+j} | w_t)
p(w_o | w_c) = exp(v'_wo · v_wc) / Σ_{w=1..V} exp(v'_w · v_wc)
```

Each word has two vectors: an input (center) vector `v_w` and an output (context) vector `v'_w`. The center vector is asked to be a good predictor of every neighbour. In the released tool the window is not fixed: it is sampled uniformly from 1 to the maximum for each position, so closer words are seen more often (Levy, Goldberg & Dagan 2015, https://aclanthology.org/Q15-1016/). That is also why small windows give syntactic neighbours and large ones give topical neighbours.

### CBOW: the context predicts the word

**Continuous bag-of-words** reverses the conditional: average the context vectors and predict the center.

```
p(w_t | context) = softmax( (1/2m) Σ_j v_{w_{t+j}} ) · v'_{w_t}
```

The order of words inside the window is thrown away (hence "bag"), and the model does one prediction per window instead of 2m, so it is faster. Mikolov et al.'s best CBOW used four history and four future words. The usual folklore, confirmed by the original experiments, is CBOW for speed and skip-gram for rare words and small corpora.

### The cost problem

The softmax denominator touches all V words. The paper's cost per training example:

```
CBOW:      Q = N·D + D·log2(V)
Skip-gram: Q = C·(D + D·log2(V))
```

with N context words, C the maximum window, D dimensions, V vocabulary. Two escapes:

- **Hierarchical softmax.** Put words at the leaves of a Huffman tree; a word's probability is the product of left/right sigmoid decisions on the root-to-leaf path. Cost falls from V to about `log2(V)`, and frequent words get short codes (Mikolov et al. 2013a, §2.1).
- **Negative sampling.** See below.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: skip-gram takes the center word sat and predicts each neighbour the, cat, on, mat. Bottom: CBOW averages the four neighbours and predicts sat once.">
<defs><marker id="p227c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">skip-gram: one center, many targets</text>
<rect class="bxa" x="30" y="84" width="90" height="40" rx="6"/>
<text x="75" y="109" text-anchor="middle">sat</text>
<rect class="bx" x="270" y="44" width="90" height="28" rx="4"/><text class="s" x="315" y="63" text-anchor="middle">the</text>
<rect class="bx" x="270" y="80" width="90" height="28" rx="4"/><text class="s" x="315" y="99" text-anchor="middle">cat</text>
<rect class="bx" x="270" y="116" width="90" height="28" rx="4"/><text class="s" x="315" y="135" text-anchor="middle">on</text>
<rect class="bx" x="270" y="152" width="90" height="28" rx="4"/><text class="s" x="315" y="171" text-anchor="middle">mat</text>
<path class="ln" d="M120,100 L270,58" marker-end="url(#p227c)"/>
<path class="ln" d="M120,102 L270,94" marker-end="url(#p227c)"/>
<path class="ln" d="M120,108 L270,130" marker-end="url(#p227c)"/>
<path class="ln" d="M120,110 L270,166" marker-end="url(#p227c)"/>
<text class="s m" x="195" y="202" text-anchor="middle">one update for each (center, neighbour) pair</text>
<text class="h" x="20" y="232">CBOW: many centers, one target</text>
<rect class="bx" x="20" y="248" width="90" height="20" rx="3"/><text class="s" x="65" y="262" text-anchor="middle">the</text>
<rect class="bx" x="20" y="272" width="90" height="20" rx="3"/><text class="s" x="65" y="286" text-anchor="middle">cat</text>
<rect class="bx" x="20" y="296" width="90" height="20" rx="3"/><text class="s" x="65" y="310" text-anchor="middle">on</text>
<rect class="bx" x="20" y="320" width="90" height="20" rx="3"/><text class="s" x="65" y="334" text-anchor="middle">mat</text>
<rect class="bxo" x="160" y="276" width="70" height="32" rx="6"/><text class="s" x="195" y="296" text-anchor="middle">mean</text>
<rect class="bxa" x="290" y="276" width="90" height="32" rx="6"/><text x="335" y="297" text-anchor="middle">sat</text>
<path class="ln" d="M110,258 L160,284" marker-end="url(#p227c)"/>
<path class="ln" d="M110,282 L160,290" marker-end="url(#p227c)"/>
<path class="ln" d="M110,306 L160,298" marker-end="url(#p227c)"/>
<path class="ln" d="M110,330 L160,304" marker-end="url(#p227c)"/>
<path class="lo" d="M230,292 H290" marker-end="url(#p227c)"/>
</svg>
<figcaption>Skip-gram predicts each neighbour from the center; CBOW averages the neighbours and predicts the center once.</figcaption>
</figure>

## 3. Negative sampling: turn the softmax into k+1 coin flips

The full softmax is wasteful because we do not actually need a normalized probability distribution; we need good vectors. **Negative sampling** (Mikolov, Sutskever, Chen, Corrado & Dean 2013, *Distributed Representations of Words and Phrases and their Compositionality*, https://arxiv.org/abs/1310.4546) turns the problem into binary classification:

```
maximize  log σ(v'_{w_O} · v_{w_I})  +  Σ_{i=1..k} E_{w_i ~ P_n(w)} [ log σ(−v'_{w_i} · v_{w_I}) ]
```

For every observed (center, context) pair, draw k random words as negatives and train the model to say yes to the real pair and no to the fakes. The cost per step is `(k+1)` dot products of length d instead of a dot product against every word: `O(k·d)` instead of `O(V·d)`.

Two details carry much of the quality:

- **Noise distribution `P_n(w) ∝ U(w)^{3/4}`**, the unigram frequency raised to the 3/4 power. Flattening the distribution makes rare words appear as negatives more often than their raw frequency would allow; Mikolov et al. report it beat both the plain unigram and the uniform distribution on every task tried.
- **Subsampling of frequent words.** Each token with frequency `f(w_i)` is discarded with probability `1 − sqrt(t / f(w_i))`, with `t ≈ 10^{-5}`. Frequent words such as "the" carry little information about their neighbours, so dropping most of their occurrences speeds training by roughly 2–10× and improves rare-word vectors.

The paper's recommendation: **k between 5 and 20 for small training sets, 2 to 5 for large ones**. Goldberg & Levy's derivation (2014, *word2vec Explained*, https://arxiv.org/abs/1402.3722) walks through the same objective as logistic regression on positive and negative pairs.

### Why it works: SGNS is implicit matrix factorization

Levy & Goldberg (2014, *Neural Word Embedding as Implicit Matrix Factorization*, NIPS, https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization) proved that at the optimum of skip-gram with negative sampling (SGNS),

```
w · c = PMI(w, c) − log k
PMI(w, c) = log( #(w,c) · |D| / (#(w) · #(c)) )
```

So SGNS is factorizing a shifted pointwise mutual information matrix, with a loss that up-weights frequent pairs. This is the bridge to GloVe: prediction-based and count-based methods are not two worlds, they are different factorizations of the same co-occurrence statistics. Levy et al. (2015) then showed that many word2vec "tricks" (subsampling, window weighting, context distribution smoothing, more negatives) also improve classical count-based vectors, so the gap between the families is mostly hyperparameters.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The center word France is paired with the real context Paris, labelled 1, and with k random negatives the, banana and quick, labelled 0. Cost is k plus 1 dot products instead of a softmax over the vocabulary.">
<defs><marker id="p227d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p227e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Negative sampling (k = 3)</text>
<rect class="bxa" x="20" y="112" width="100" height="40" rx="6"/><text x="70" y="137" text-anchor="middle">France</text>
<rect class="bxo" x="300" y="30" width="120" height="32" rx="4"/><text class="s" x="360" y="50" text-anchor="middle">Paris</text>
<path class="lo" d="M120,124 L300,48" marker-end="url(#p227d)"/>
<text class="s ok" x="210" y="78">real pair</text>
<text class="s ok" x="430" y="50">1</text>
<rect class="bxw" x="300" y="92" width="120" height="28" rx="4"/><text class="s" x="360" y="111" text-anchor="middle">the</text>
<rect class="bxw" x="300" y="136" width="120" height="28" rx="4"/><text class="s" x="360" y="155" text-anchor="middle">banana</text>
<rect class="bxw" x="300" y="180" width="120" height="28" rx="4"/><text class="s" x="360" y="199" text-anchor="middle">quick</text>
<path class="lw" d="M120,132 L300,106" marker-end="url(#p227e)"/>
<path class="lw" d="M120,136 L300,150" marker-end="url(#p227e)"/>
<path class="lw" d="M120,140 L300,194" marker-end="url(#p227e)"/>
<text class="s wa" x="210" y="176">random words</text>
<text class="s wa" x="430" y="111">0</text>
<text class="s wa" x="430" y="155">0</text>
<text class="s wa" x="430" y="199">0</text>
<text class="s mono" x="20" y="236">loss = log sigmoid(w.c) + sum log sigmoid(-w.c_neg)</text>
<text class="s m" x="20" y="260">Cost per step: (k + 1) dot products, not V. Noise is drawn from freq^3/4.</text>
</svg>
<figcaption>One true pair plus k random ones: a binary yes/no per pair instead of a softmax over the whole vocabulary.</figcaption>
</figure>

## 4. Analogy arithmetic: king − man + woman ≈ queen

Mikolov, Yih & Zweig (2013, *Linguistic Regularities in Continuous Space Word Representations*, NAACL, https://aclanthology.org/N13-1090/) observed that relations behave like constant offsets: `queen − king ≈ woman − man`. To answer "a is to a* as b is to ?", compute `y = b − a + a*` and return the word whose vector has the highest cosine with y.

Mikolov et al. (2013a) built a 19,544-question set (8,869 semantic, 10,675 syntactic) and used it as the headline benchmark. Numbers worth keeping straight:

- 300-dim skip-gram on 783M words: **53.3%** total (semantic 50.0, syntactic 55.9).
- 1,000-dim skip-gram on 6B words: **65.6%**.
- GloVe 300-dim on 42B tokens: **75.0%**.

Two cautions. The offset method is fragile: Levy & Goldberg (2014, *Linguistic Regularities in Sparse and Explicit Word Representations*, CoNLL) showed that simple count vectors reproduce many of the regularities, and reformulated the task as a combination of three pairwise similarities. The 3CosAdd rule `argmax cos(x, b−a+a*)` can be rewritten as `argmax [cos(x,b) + cos(x,a*) − cos(x,a)]`, and 3CosMul replaces the sum with a product of similarities. Later work (Rogers et al. 2017, *The (too many) problems of analogical reasoning with word vectors*) shows accuracy depends heavily on the analogy-solving method, not only on the vectors. Mikolov's own test set is also imbalanced: country–capital pairs dominate the semantic half.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A parallelogram: man to woman is the same arrow as king to queen, and man to king is the same arrow as woman to queen. So king minus man plus woman lands near queen.">
<defs><marker id="p227f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p227g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The offset is the relation</text>
<circle class="fa" cx="90" cy="230" r="4"/><text x="90" y="252" text-anchor="middle">man</text>
<circle class="fa" cx="250" cy="230" r="4"/><text x="250" y="252" text-anchor="middle">woman</text>
<circle class="fa" cx="90" cy="110" r="4"/><text x="90" y="102" text-anchor="middle">king</text>
<circle class="fa" cx="250" cy="110" r="4"/><text x="250" y="102" text-anchor="middle">queen</text>
<path class="la" d="M96,226 H244" marker-end="url(#p227f)"/>
<path class="la" d="M96,106 H244" marker-end="url(#p227f)"/>
<path class="lo" d="M94,224 V116" marker-end="url(#p227g)"/>
<path class="lo" d="M254,224 V116" marker-end="url(#p227g)"/>
<text class="s ac" x="176" y="222" text-anchor="middle">gender</text>
<text class="s ac" x="176" y="102" text-anchor="middle">gender</text>
<text class="s ok" x="76" y="172" text-anchor="end">royalty</text>
<text class="s ok" x="270" y="172">royalty</text>
<text class="s mono" x="20" y="282">argmax cos(x, king - man + woman) = queen</text>
</svg>
<figcaption>The same offset answers both rows: gender is one arrow, royalty the other. The analogy is the missing corner of the parallelogram.</figcaption>
</figure>

## 5. GloVe: count the whole corpus, then fit a log-bilinear model

Pennington, Socher & Manning (2014, *GloVe: Global Vectors for Word Representation*, EMNLP, https://aclanthology.org/D14-1162/) start from the observation that word2vec only sees local windows and discards much of the corpus statistics, while count-based methods (LSA/SVD) keep the global counts but are dominated by frequent words.

Let `X_ij` be how often word j occurs in the context of word i, `X_i = Σ_k X_ik`, and `P_ij = X_ij / X_i`. The key example is the ratio `P_ik / P_jk`:

| probe k | P(k \| ice) | P(k \| steam) | ratio |
|---|---|---|---|
| solid | 1.9e-4 | 2.2e-5 | 8.9 |
| gas | 6.6e-5 | 7.8e-4 | 8.5e-2 |
| water | 3.0e-3 | 2.2e-3 | 1.36 |
| fashion | 1.7e-5 | 1.8e-5 | 0.96 |

The ratio is large for words related to ice but not steam, small for the reverse, and near 1 for words related to both or neither. Raw probabilities do not separate these cases as cleanly; the ratio does. So GloVe asks vectors to satisfy `F(w_i, w_j, w̃_k) = P_ik / P_jk`. Taking F as exp and the arguments as a dot product gives `exp(w_i · w̃_k) = P_ik = X_ik / X_i`, and adding biases to absorb `log X_i`:

```
w_i · w̃_k + b_i + b̃_k = log X_ik
```

This is a huge system with one equation per observed pair, so it is solved as weighted least squares:

```
J = Σ_{i,j=1..V} f(X_ij) (w_i · w̃_j + b_i + b̃_j − log X_ij)^2
f(x) = (x / x_max)^α  if x < x_max,  else 1
```

with `x_max = 100` and `α = 3/4`. The weighting function handles the two failure modes: `f(0) = 0` means the 75–95% of matrix cells that are zero contribute nothing (training only touches nonzero entries), rare noisy pairs are down-weighted, and very frequent pairs are capped so "the" cannot dominate. The reported result: **75.0%** on the analogy task with 300-dim vectors on 42B Common Crawl tokens; 71.7% on 6B vs skip-gram 69.1% and CBOW 65.7% trained by the authors under matched settings.

The 3/4 exponent is the same exponent as word2vec's noise distribution, which is a nice hint that both methods are shaped by the same heavy-tailed frequency statistics.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A table of co-occurrence probability ratios for ice and steam with probes solid, gas, water and fashion. Solid gives 8.9, gas gives 0.085, water gives 1.36 and fashion gives 0.96. The ratio is what the vectors must reproduce as a dot product.">
<text class="h" x="20" y="24">GloVe: the ratio carries the meaning</text>
<text class="s m" x="30" y="56">probe k</text>
<text class="s m" x="130" y="56">P(k | ice)</text>
<text class="s m" x="240" y="56">P(k | steam)</text>
<text class="s m" x="360" y="56">ratio</text>
<text class="s" x="30" y="84">solid</text><text class="s mono" x="130" y="84">1.9e-4</text><text class="s mono" x="240" y="84">2.2e-5</text><text class="s ok mono" x="360" y="84">8.9</text>
<text class="s" x="30" y="112">gas</text><text class="s mono" x="130" y="112">6.6e-5</text><text class="s mono" x="240" y="112">7.8e-4</text><text class="s wa mono" x="360" y="112">8.5e-2</text>
<text class="s" x="30" y="140">water</text><text class="s mono" x="130" y="140">3.0e-3</text><text class="s mono" x="240" y="140">2.2e-3</text><text class="s mono" x="360" y="140">1.36</text>
<text class="s" x="30" y="168">fashion</text><text class="s mono" x="130" y="168">1.7e-5</text><text class="s mono" x="240" y="168">1.8e-5</text><text class="s mono" x="360" y="168">0.96</text>
<path class="gr" d="M20,178 H460"/>
<text class="s m" x="20" y="204">large ratio: k goes with ice, not steam. small: the reverse.</text>
<text class="s m" x="20" y="224">near 1: k goes with both, or with neither.</text>
<rect class="bxa" x="20" y="242" width="440" height="30" rx="4"/>
<text class="s mono" x="240" y="262" text-anchor="middle">w_i . w_k + b_i + b_k = log X_ik</text>
<text class="s m" x="20" y="292">weighted least squares over nonzero cells, f(X) = (X/100)^0.75</text>
</svg>
<figcaption>Ice and steam are separated by the ratio, not by either probability alone; the vectors are fitted so their dot product equals the log count.</figcaption>
</figure>

## 6. fastText: give the word internal structure

Bojanowski, Grave, Joulin & Mikolov (2017, *Enriching Word Vectors with Subword Information*, TACL 5:135–146, https://aclanthology.org/Q17-1010/) keep the skip-gram objective but change what a word vector is. A word is represented as a bag of character n-grams plus the word itself:

- add boundary symbols: `where` becomes `<where>`;
- take all n-grams with 3 ≤ n ≤ 6: `<wh, <whe, <wher, <where, whe, wher, where, where>, her, here, here>, ere, ere>, re>`;
- hash each n-gram into a fixed table of B = 2,000,000 buckets (FNV-1a hashing);
- define the word vector as the sum of its n-gram vectors.

```
s(w, c) = Σ_{g ∈ G_w} z_g · v_c
v_w = Σ_{g ∈ G_w} z_g
```

Because pieces are shared, "running" and "runner" share most of their n-grams, and a word never seen in training still gets a vector by summing its pieces. That is a real advantage over word2vec/GloVe, which have no vector at all for an OOV word. The cost is more parameters and more compute per word: a word of m characters has roughly 4m n-grams for n = 3..6.

The follow-up Grave, Bojanowski, Gupta, Joulin & Mikolov (2018, *Learning Word Vectors for 157 Languages*, LREC, https://aclanthology.org/L18-1550/) released 300-dim pre-trained vectors for **157 languages** trained on Wikipedia and Common Crawl. The fasttext.cc page for those vectors says they use CBOW with position weights, character n-grams of length 5, window 5 and 10 negatives (https://fasttext.cc/docs/en/crawl-vectors).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The word where is padded to angle-bracket where angle-bracket and split into trigrams. Each trigram has a vector, and the word vector is their sum, so an unseen word also gets a vector from its pieces.">
<defs><marker id="p227h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">fastText: a word is a sum of pieces</text>
<rect class="bxa" x="160" y="40" width="160" height="34" rx="6"/><text class="mono" x="240" y="63" text-anchor="middle">&lt;where&gt;</text>
<text class="s m" x="240" y="92" text-anchor="middle">add boundary marks, take n = 3..6</text>
<rect class="bx" x="22" y="112" width="76" height="30" rx="4"/><text class="s mono" x="60" y="132" text-anchor="middle">&lt;wh</text>
<rect class="bx" x="110" y="112" width="76" height="30" rx="4"/><text class="s mono" x="148" y="132" text-anchor="middle">whe</text>
<rect class="bx" x="198" y="112" width="76" height="30" rx="4"/><text class="s mono" x="236" y="132" text-anchor="middle">her</text>
<rect class="bx" x="286" y="112" width="76" height="30" rx="4"/><text class="s mono" x="324" y="132" text-anchor="middle">ere</text>
<rect class="bx" x="374" y="112" width="76" height="30" rx="4"/><text class="s mono" x="412" y="132" text-anchor="middle">re&gt;</text>
<rect class="bx" x="160" y="156" width="160" height="30" rx="4"/><text class="s mono" x="240" y="176" text-anchor="middle">&lt;where&gt; (whole word)</text>
<rect class="bxo" x="180" y="210" width="120" height="32" rx="16"/><text class="s" x="240" y="231" text-anchor="middle">sum</text>
<path class="ln" d="M60,142 V196 H180" marker-end="url(#p227h)"/>
<path class="ln" d="M148,142 V196 H180" marker-end="url(#p227h)"/>
<path class="ln" d="M236,142 V210" marker-end="url(#p227h)"/>
<path class="ln" d="M324,142 V196 H300" marker-end="url(#p227h)"/>
<path class="ln" d="M412,142 V196 H300" marker-end="url(#p227h)"/>
<path class="ln" d="M240,186 V210" marker-end="url(#p227h)"/>
<rect class="bxa" x="150" y="262" width="180" height="30" rx="4"/><text class="s" x="240" y="282" text-anchor="middle">vector for where</text>
<path class="lo" d="M240,242 V262" marker-end="url(#p227h)"/>
<text class="s m" x="20" y="312">unseen word: sum its n-grams and you still get a vector</text>
</svg>
<figcaption>Each character n-gram owns a vector; a word is their sum. Shared pieces give morphology and a fallback for unseen words.</figcaption>
</figure>

## 7. Contextual: one vector per occurrence, not per word

Everything above is **static**: a dictionary with one row per word. That row must serve every sense. `bank` in "river bank" and "bank loan" gets the same vector, a blend of all its contexts. Surveys of the field call this the meaning-conflation problem (Pilehvar & Camacho-Collados 2020; Kutuzov et al. 2023, *From Word Types to Tokens and Back*, Computational Linguistics, https://aclanthology.org/2023.cl-2.7/).

The contextual turn:

- **ELMo** (Peters et al. 2018, *Deep Contextualized Word Representations*, NAACL, https://aclanthology.org/N18-1202/): pre-train a two-layer bidirectional LSTM language model, then take a learned, task-specific weighted combination of all its layers (`2L + 1` representations per token). The vector for a token is a function of the whole sentence.
- **BERT** (Devlin, Chang, Lee & Toutanova 2019, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL, https://aclanthology.org/N19-1423/): a Transformer encoder trained with a masked language model (mask 15% of tokens, predict them from both sides) plus next-sentence prediction. Its representations are deeply bidirectional, unlike ELMo's concatenation of a left-to-right and a right-to-left model.

The important continuity: a contextual model still starts with an embedding table and a lookup. The one-hot vector goes in, a dense vector comes out, and then attention mixes it with the other positions. What changed is that the *output* for a token is no longer just its row: it is the row plus everything the context says about it. In modern LLMs the lookup table is the bottom of the stack, and "word embedding" usually means the contextual output.

## 8. The through-line

Read as one story:

1. **one-hot** is a lookup with no learned geometry: V independent coordinates.
2. **word2vec** learns the geometry by local prediction: skip-gram or CBOW, with negative sampling or a hierarchical softmax.
3. **GloVe** learns the same kind of geometry by fitting global log co-occurrence counts with weighted least squares.
4. **Levy & Goldberg** show 2 and 3 are both factorizing (shifted) PMI; the families are closer than they look.
5. **fastText** makes the unit smaller than a word, sharing statistics across morphology and covering OOV words.
6. **contextual models** make the vector depend on the sentence, so polysemy stops being one blended row.

The recurring numbers to remember: 300 dimensions is the classic default; V is 50k–1M; negative samples 5–20 for small corpora and 2–5 for large; the noise and GloVe weighting both use a 3/4 power; GloVe hit 75.0% on the analogy test with 42B tokens; fastText shipped 157 languages.

## Recap

- One-hot: V dims, one 1, all pairs cosine 0. It is an address, not a meaning.
- Distributional hypothesis: meaning ≈ contexts. That is the assumption every method below shares.
- Skip-gram: center → each neighbour. CBOW: mean of neighbours → center.
- Negative sampling: k+1 binary decisions per pair, noise ∝ freq^3/4, cost O(k·d).
- SGNS is implicitly factorizing PMI − log k.
- Analogies: `king − man + woman ≈ queen`, solved by 3CosAdd or 3CosMul; fragile but informative.
- GloVe: fit `w_i·w̃_j + b_i + b̃_j = log X_ij` by weighted least squares, `x_max = 100`, `α = 3/4`.
- fastText: sum of character n-gram vectors, n = 3..6, 2M hashed buckets, works for OOV words.
- Contextual: one vector per token occurrence (ELMo, BERT); static embeddings give one per word type.

## Related

- Long read in this repo: *Embeddings & Tokenization* (`content/book/ch11/02-embeddings-tokenization.md`) covers the same lineage and continues into BPE/WordPiece and positional embeddings.
- Topic 226: *Tokenization lineage: word → character → subword → byte-level* is the other half of the model's input.
- Topic 332: *Static → contextual → sentence embeddings* picks up the story at the contextual end.

## References (primary sources)

1. Harris, Z. S. (1954). *Distributional Structure*. Word 10(2–3):146–162. https://doi.org/10.1080/00437956.1954.11659520
2. Firth, J. R. (1957). *A Synopsis of Linguistic Theory, 1930–1955*. In Studies in Linguistic Analysis. Blackwell.
3. Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). *A Neural Probabilistic Language Model*. JMLR 3:1137–1155. https://jmlr.org/papers/v3/bengio03a.html
4. Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781. https://arxiv.org/abs/1301.3781
5. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality*. NIPS. https://arxiv.org/abs/1310.4546
6. Mikolov, T., Yih, W., Zweig, G. (2013). *Linguistic Regularities in Continuous Space Word Representations*. NAACL. https://aclanthology.org/N13-1090/
7. Pennington, J., Socher, R., Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation*. EMNLP. https://aclanthology.org/D14-1162/
8. Levy, O., Goldberg, Y. (2014). *Neural Word Embedding as Implicit Matrix Factorization*. NIPS. https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization
9. Levy, O., Goldberg, Y., Dagan, I. (2015). *Improving Distributional Similarity with Lessons Learned from Word Embeddings*. TACL 3:211–225. https://aclanthology.org/Q15-1016/
10. Baroni, M., Dinu, G., Kruszewski, G. (2014). *Don't count, predict! A systematic comparison of context-counting vs. context-predicting semantic vectors*. ACL. https://aclanthology.org/P14-1023/
11. Bojanowski, P., Grave, E., Joulin, A., Mikolov, T. (2017). *Enriching Word Vectors with Subword Information*. TACL 5:135–146. https://aclanthology.org/Q17-1010/
12. Grave, E., Bojanowski, P., Gupta, P., Joulin, A., Mikolov, T. (2018). *Learning Word Vectors for 157 Languages*. LREC. https://aclanthology.org/L18-1550/
13. Peters, M. E. et al. (2018). *Deep Contextualized Word Representations*. NAACL. https://aclanthology.org/N18-1202/
14. Devlin, J., Chang, M., Lee, K., Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL. https://aclanthology.org/N19-1423/
