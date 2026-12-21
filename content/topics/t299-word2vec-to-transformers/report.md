# 299 — Word2Vec to transformers

**Part:** 08 NLP & Applications > Representation Lineage: How Text Becomes Numbers > Word2Vec to transformers
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The spine topic of the chapter: the arc from "a word is an ID" to "a word is a function of its sentence". The sibling topics take one era each (Sparse counts, Static dense embeddings, Subword vocabularies, Contextual embeddings); this note keeps the whole ladder in view and shows what each rung fixed.

The one-sentence version: **a word representation is a lossy summary of the contexts the word appears in**, and every method here is a different compression of that co-occurrence information.

## The single core idea: meaning is context

Harris (1954), *Distributional Structure*: words that occur in the same environments have the same meaning. Firth (1957), *A Synopsis of Linguistic Theory*: "You shall know a word by the company it keeps."

No method below escapes that idea. They differ in three choices:

1. **Unit** — word, subword, character, byte.
2. **Summary** — raw counts, a matrix factorization, a prediction objective, or a neural function.
3. **When context is used** — during training only (static) or at inference too (contextual).

Write the whole ladder as a function `f(w, c) -> vector in R^d`:

- one-hot: `f(w, c) = e_w`. Context ignored, `d = V`.
- word2vec / GloVe / fastText: `f(w, c) = E[w]`. Context ignored at inference, `d` typically 100-300.
- ELMo / BERT / SBERT / LLM embedders: `f(w, c) = Transformer(E[p(w)], position, c)`. Context used, `d` typically 768-4096.

The move from the first line to the second is the whole story: once the vector is a function, polysemy dissolves, but so does the cheap lookup table.

## Era 0: counts, the baseline everything else beats

**One-hot**: a word is a V-dimensional vector with a single 1. Every pair has dot product 0, so "love" is as far from "great" as from "boring"; storage grows with the vocabulary; nothing generalizes to a new word.

**Bag of words**: a document is the sum of its word counts. Loses order. **N-grams** put a little order back by counting short sequences, at the price of a combinatorial vocabulary. **TF-IDF** reweights counts by `tf × log(N / df)`, so a word that appears everywhere ("the") counts for little and a rare, discriminative word counts for much.

These are still the right first baseline for text classification: exact, fast, interpretable, and strong when labels are few. Their wall is the one the whole lineage climbs: a sparse V-dimensional vector does not know that "car" and "automobile" are related unless they literally share counts. Full treatment: topic 300, *Sparse counts*.

## Era 1: static dense vectors

The idea of learning a low-dimensional vector per word predates word2vec: Bengio et al. (2003) used an embedding layer in a neural language model, and Collobert & Weston (2008) trained embeddings with a CNN over word windows. Word2vec's contribution was making it cheap enough to train on billions of words.

### word2vec (Mikolov et al., 2013)

Two architectures, one network with no hidden nonlinearity:

- **CBOW**: average the context embeddings, predict the center word.
- **Skip-gram**: take the center word, predict each context word.

The parameters are `W (V × d)` and `W' (d × V)`. `W` is the embedding table; `W'` is the output table. After training only `W` is kept.

The bottleneck is the softmax over the whole vocabulary: `O(V)` per example, for billions of examples. Two fixes:

- **Hierarchical softmax**: represent the vocabulary as a binary tree, so each prediction costs `O(log V)`.
- **Negative sampling**: replace "which of V words?" with V yes/no questions. For each real `(center, context)` pair, draw `k` noise words and train a logistic classifier to separate real from fake. Cost `O(k)`, with `k` typically 5-20 on small corpora and 2-5 on large ones.

Two details with outsize effect:

- Noise words are sampled proportional to `freq^(3/4)`, a flattened distribution: rare words get sampled more than raw frequency would give them.
- Frequent words are **subsampled** during training (drop probability rises with frequency, threshold `t = 1e-5`), which speeds training and improves the vectors.

The original paper trained on a 1.6 billion word corpus, used 300-dimensional vectors, and reported "less than a day" on a single machine (https://arxiv.org/abs/1301.3781). The follow-up paper added negative sampling, subsampling and phrase vectors (https://arxiv.org/abs/1310.4546).

The famous result is vector arithmetic: `king - man + woman ≈ queen`. It works because directions in the space correlate with attributes, not because the model reasons. The same linear structure also carries the corpus's stereotypes: Bolukbasi et al. (2016) showed `doctor - man + woman` returning "nurse" and profession vectors clustering by gender. Embeddings mirror their data.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Skip-gram with negative sampling. A one-hot row for great, 1 by V, times the embedding matrix W of shape V by d, gives v of shape 1 by d. Dotting v with the real context row movie gives a high sigmoid, and with two noise rows elephant and Tuesday gives low sigmoids.">
<defs><marker id="t299d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Skip-gram: one center word, k + 1 scores</text>
<rect class="bx" x="20" y="44" width="18" height="20"/><rect class="bx" x="38" y="44" width="18" height="20"/><rect class="fa" x="56" y="44" width="18" height="20"/><rect class="bx" x="74" y="44" width="18" height="20"/><rect class="bx" x="92" y="44" width="18" height="20"/><rect class="bx" x="110" y="44" width="18" height="20"/>
<text class="s m" x="74" y="82" text-anchor="middle">one-hot (1 × V)</text>
<path class="ln" d="M130,54 H154" marker-end="url(#t299d1a)"/>
<rect class="bxa" x="158" y="26" width="12" height="12"/><rect class="bxa" x="170" y="26" width="12" height="12"/><rect class="bxa" x="182" y="26" width="12" height="12"/><rect class="bxa" x="194" y="26" width="12" height="12"/>
<rect class="bxa" x="158" y="38" width="12" height="12"/><rect class="bxa" x="170" y="38" width="12" height="12"/><rect class="bxa" x="182" y="38" width="12" height="12"/><rect class="bxa" x="194" y="38" width="12" height="12"/>
<rect class="bxa" x="158" y="50" width="12" height="12"/><rect class="bxa" x="170" y="50" width="12" height="12"/><rect class="bxa" x="182" y="50" width="12" height="12"/><rect class="bxa" x="194" y="50" width="12" height="12"/>
<rect class="bxa" x="158" y="62" width="12" height="12"/><rect class="bxa" x="170" y="62" width="12" height="12"/><rect class="bxa" x="182" y="62" width="12" height="12"/><rect class="bxa" x="194" y="62" width="12" height="12"/>
<rect class="bxa" x="158" y="74" width="12" height="12"/><rect class="bxa" x="170" y="74" width="12" height="12"/><rect class="bxa" x="182" y="74" width="12" height="12"/><rect class="bxa" x="194" y="74" width="12" height="12"/>
<rect class="bxa" x="158" y="86" width="12" height="12"/><rect class="bxa" x="170" y="86" width="12" height="12"/><rect class="bxa" x="182" y="86" width="12" height="12"/><rect class="bxa" x="194" y="86" width="12" height="12"/>
<text class="s m" x="182" y="120" text-anchor="middle">W (V × d)</text>
<path class="ln" d="M206,62 H226" marker-end="url(#t299d1a)"/>
<rect class="bx" x="228" y="54" width="14" height="14"/><rect class="bx" x="242" y="54" width="14" height="14"/><rect class="bx" x="256" y="54" width="14" height="14"/><rect class="bx" x="270" y="54" width="14" height="14"/>
<text class="s m" x="256" y="88" text-anchor="middle">v (1 × d)</text>
<path class="lo" d="M284,61 L326,47" marker-end="url(#t299d1a)"/>
<path class="lw" d="M284,61 L326,102" marker-end="url(#t299d1a)"/>
<path class="lw" d="M284,61 L326,157" marker-end="url(#t299d1a)"/>
<rect class="bxo" x="330" y="40" width="14" height="14"/><rect class="bxo" x="344" y="40" width="14" height="14"/><rect class="bxo" x="358" y="40" width="14" height="14"/><rect class="bxo" x="372" y="40" width="14" height="14"/>
<rect class="bxw" x="330" y="95" width="14" height="14"/><rect class="bxw" x="344" y="95" width="14" height="14"/><rect class="bxw" x="358" y="95" width="14" height="14"/><rect class="bxw" x="372" y="95" width="14" height="14"/>
<rect class="bxw" x="330" y="150" width="14" height="14"/><rect class="bxw" x="344" y="150" width="14" height="14"/><rect class="bxw" x="358" y="150" width="14" height="14"/><rect class="bxw" x="372" y="150" width="14" height="14"/>
<text class="s mono ok" x="394" y="51">movie</text>
<text class="s m" x="394" y="65">real: up</text>
<text class="s mono wa" x="394" y="106">elephant</text>
<text class="s m" x="394" y="120">noise: down</text>
<text class="s mono wa" x="394" y="161">Tuesday</text>
<text class="s m" x="394" y="175">noise: down</text>
<text class="s m" x="310" y="204" text-anchor="middle">each row is a column of W′ (d × V)</text>
<text class="s mono" x="20" y="232">loss = −log σ(v·u_pos) − Σ log σ(−v·u_neg)</text>
<text class="s m" x="20" y="254">k negatives, noise ∝ freq^(3/4): cost O(k), not O(V).</text>
<text class="s m" x="20" y="272">Only W is kept; W′ is thrown away after training.</text>
</svg>
<figcaption>The center word becomes a d-vector, then each real or noise context word gets one sigmoid score.</figcaption>
</figure>

### GloVe (Pennington, Socher, Manning, 2014)

Start from the global co-occurrence matrix `X`, where `X_ij` counts how often word `j` appears near word `i`. Learn vectors such that `w_i · w_j + b_i + b_j ≈ log X_ij`, with a weighted squared loss:

`L = Σ_ij f(X_ij) (w_i · w_j + b_i + b_j − log X_ij)²`

`f(x) = (x / x_max)^α` below `x_max`, else 1, with `x_max = 100` and `α = 3/4` in the paper (https://aclanthology.org/D14-1162/). The weighting stops very frequent pairs from dominating and very rare pairs from adding noise.

Why log counts? Counts span orders of magnitude, and the informative quantity is the *ratio* of co-occurrence probabilities: for "ice" vs "steam", `P(solid | ice) / P(solid | steam)` is large while `P(water | ...)` is near 1. The dot product is trained to reproduce those ratios.

The released vectors: 6B tokens / 400K vocabulary, 42B, and 840B (Common Crawl), the classic ones all 300d (https://github.com/stanfordnlp/GloVe).

**word2vec and GloVe are closer than their names suggest.** Levy & Goldberg (2014) proved that skip-gram with negative sampling implicitly factorizes a shifted PMI matrix (`PMI − log k`). GloVe factorizes log co-occurrence with a weighting. Both are matrix factorization in disguise, which is why good word2vec and good GloVe vectors perform similarly.

### fastText (Bojanowski et al., 2017)

Words are bags of character n-grams plus the whole word, with boundary markers:

`loving → <lo, lov, ovi, vin, ing, ng> ... + <loving>`

The word vector is the sum of the n-gram vectors, and skip-gram training is otherwise unchanged. Defaults are 3 to 6 characters and 100 dimensions (https://fasttext.cc/docs/en/unsupervised-tutorial.html).

Two wins: an unseen word still gets a vector from its pieces, and morphology comes for free (`love`, `loved`, `loving` share `lov`). Cost: more parameters and compute per word, and still one vector per word type.

### The geometry

- **Cosine similarity** `a·b / (|a| |b|)` compares direction, not length. Length often tracks frequency, so cosine is the default.
- Antonyms score high ("good"/"bad" often 0.5-0.7): distributional similarity is similarity of *use*, not of sentiment.
- Analogy arithmetic works on average, not for every pair, and inherits bias.

## Era 2: subwords

### The vocabulary problem

A word-level vocabulary has to map anything unseen to `[UNK]`. In messy domains (medical records, legal text, social media) 10-15% of tokens can be unknown, which is like blacking out every seventh word. Character-level tokenization never goes unknown, but sequences get 3-5× longer and attention cost grows with the square of length. Subwords are the compromise: frequent words stay whole, rare words split into reusable pieces.

### Byte Pair Encoding (BPE)

BPE is a 1994 compression algorithm (Gage, *A New Algorithm for Data Compression*). Sennrich, Haddow and Birch (2016) repurposed it for NMT to remove `[UNK]` (https://arxiv.org/abs/1508.07909):

1. Start with characters (plus an end-of-word marker).
2. Count every adjacent pair, weighted by word frequency.
3. Merge the most frequent pair into a new token.
4. Repeat until the vocabulary reaches the target size.

Inference replays the learned merges in the learned order; the merge table is part of the model, not an implementation detail. A different merge table means different token IDs and an embedding layer that means something else.

**Byte-level BPE** (GPT-2, 2019) starts from the 256 byte values instead of Unicode characters, so nothing is unknown. GPT-2's vocabulary is 50,257 = 256 bytes + 50,000 merges + 1 end-of-text token; the original GPT used 40,478 = 478 base tokens + 40,000 merges (https://huggingface.co/docs/transformers/tokenizer_summary).

### WordPiece

Schuster & Nakajima (2012) built it for Japanese and Korean voice search; it became famous as BERT's tokenizer. The loop looks like BPE, but the merge criterion is different: instead of the most frequent pair, merge the pair that most increases the likelihood of the training data. That score works out to `freq(ab) / (freq(a) × freq(b))`, a PMI-like measure: two pieces that appear together far more than chance get merged first. Continuation pieces carry a `##` prefix (`un`, `##bel`, `##ie`...), so a word can be rebuilt by stripping and joining.

### Unigram and SentencePiece

Kudo (2018) inverted the direction (https://arxiv.org/abs/1804.10959): start with a large candidate vocabulary, fit a unigram language model with EM, and repeatedly drop the tokens whose removal hurts the corpus likelihood least (bottom 10-20% per round), always keeping single characters. Segmentation is probabilistic, which enables **subword regularization**: sample a segmentation during training instead of always taking the best one.

SentencePiece (Kudo & Richardson, 2018) works on raw text and treats the space as a `▁` symbol, so it needs no language-specific pre-tokenizer and handles Chinese and Japanese as naturally as English. It implements both BPE and Unigram (https://arxiv.org/abs/1808.06226).

### Vocabulary size is a cost knob

The embedding table has `V × d` parameters, and attention cost grows with sequence length `T`. Bigger `V` means shorter sequences but a bigger table, a softer probability mass per token, and weaker gradients for rare tokens. Concrete sizes: BERT-base `30,522 × 768 ≈ 23.4M` embedding parameters; GPT-2 small `50,257 × 768 ≈ 38.6M`. Modern LLMs sit around 100k-256k tokens (LLaMA 3 is about 128k).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A V by V co-occurrence matrix is factorized into a V by d embedding table, then contextualized by transformer layers into a T by d output, one row per token.">
<defs><marker id="t299d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Each era compresses the same statistics further</text>
<rect class="bx" x="20" y="46" width="16" height="16"/><rect class="bx" x="36" y="46" width="16" height="16"/><rect class="bx" x="52" y="46" width="16" height="16"/><rect class="bx" x="68" y="46" width="16" height="16"/><rect class="bx" x="84" y="46" width="16" height="16"/><rect class="bx" x="100" y="46" width="16" height="16"/>
<rect class="bx" x="20" y="62" width="16" height="16"/><rect class="bx" x="36" y="62" width="16" height="16"/><rect class="bx" x="52" y="62" width="16" height="16"/><rect class="bx" x="68" y="62" width="16" height="16"/><rect class="bx" x="84" y="62" width="16" height="16"/><rect class="bx" x="100" y="62" width="16" height="16"/>
<rect class="bx" x="20" y="78" width="16" height="16"/><rect class="bx" x="36" y="78" width="16" height="16"/><rect class="bx" x="52" y="78" width="16" height="16"/><rect class="bx" x="68" y="78" width="16" height="16"/><rect class="bx" x="84" y="78" width="16" height="16"/><rect class="bx" x="100" y="78" width="16" height="16"/>
<rect class="bx" x="20" y="94" width="16" height="16"/><rect class="bx" x="36" y="94" width="16" height="16"/><rect class="bx" x="52" y="94" width="16" height="16"/><rect class="bx" x="68" y="94" width="16" height="16"/><rect class="bx" x="84" y="94" width="16" height="16"/><rect class="bx" x="100" y="94" width="16" height="16"/>
<rect class="bx" x="20" y="110" width="16" height="16"/><rect class="bx" x="36" y="110" width="16" height="16"/><rect class="bx" x="52" y="110" width="16" height="16"/><rect class="bx" x="68" y="110" width="16" height="16"/><rect class="bx" x="84" y="110" width="16" height="16"/><rect class="bx" x="100" y="110" width="16" height="16"/>
<rect class="bx" x="20" y="126" width="16" height="16"/><rect class="bx" x="36" y="126" width="16" height="16"/><rect class="bx" x="52" y="126" width="16" height="16"/><rect class="bx" x="68" y="126" width="16" height="16"/><rect class="bx" x="84" y="126" width="16" height="16"/><rect class="bx" x="100" y="126" width="16" height="16"/>
<text class="s m" x="68" y="162" text-anchor="middle">X: V × V counts</text>
<text class="s m" x="68" y="178" text-anchor="middle">sparse, huge</text>
<path class="ln" d="M126,94 H154" marker-end="url(#t299d3a)"/>
<rect class="bxa" x="158" y="46" width="16" height="16"/><rect class="bxa" x="174" y="46" width="16" height="16"/><rect class="bxa" x="190" y="46" width="16" height="16"/>
<rect class="bxa" x="158" y="62" width="16" height="16"/><rect class="bxa" x="174" y="62" width="16" height="16"/><rect class="bxa" x="190" y="62" width="16" height="16"/>
<rect class="bxa" x="158" y="78" width="16" height="16"/><rect class="bxa" x="174" y="78" width="16" height="16"/><rect class="bxa" x="190" y="78" width="16" height="16"/>
<rect class="bxa" x="158" y="94" width="16" height="16"/><rect class="bxa" x="174" y="94" width="16" height="16"/><rect class="bxa" x="190" y="94" width="16" height="16"/>
<rect class="bxa" x="158" y="110" width="16" height="16"/><rect class="bxa" x="174" y="110" width="16" height="16"/><rect class="bxa" x="190" y="110" width="16" height="16"/>
<rect class="bxa" x="158" y="126" width="16" height="16"/><rect class="bxa" x="174" y="126" width="16" height="16"/><rect class="bxa" x="190" y="126" width="16" height="16"/>
<text class="s m" x="182" y="162" text-anchor="middle">E: V × d</text>
<text class="s m" x="182" y="178" text-anchor="middle">dense</text>
<path class="la" d="M216,94 H244" marker-end="url(#t299d3a)"/>
<rect class="bx" x="248" y="46" width="196" height="28" rx="4"/><text class="s" x="346" y="64" text-anchor="middle">self-attention + MLP</text>
<rect class="bx" x="248" y="82" width="196" height="28" rx="4"/><text class="s" x="346" y="100" text-anchor="middle">… × 12 layers</text>
<rect class="bxo" x="248" y="118" width="196" height="28" rx="4"/><text class="s" x="346" y="136" text-anchor="middle">H: T × d per sentence</text>
<text class="s m" x="346" y="166" text-anchor="middle">per-token rows</text>
</svg>
<figcaption>The table never disappears: it is the first layer. What changes is how much work happens after the lookup.</figcaption>
</figure>

### Position: attention is order-blind

Self-attention is permutation-invariant: without a position signal, "dog bites man" and "man bites dog" are the same bag. Options:

- **Absolute, learned**: a position embedding added to each token (BERT, GPT-2).
- **Sinusoidal, fixed**: the original Transformer's `sin/cos` table.
- **Relative**: bias or embeddings indexed by the distance between tokens (Shaw et al., 2018; T5).
- **RoPE** (Su et al., 2021): rotate query and key by an angle proportional to position, so the dot product depends on the relative offset (https://arxiv.org/abs/2104.09864).
- **ALiBi** (Press et al., 2021): no position embedding at all; subtract a linear penalty proportional to distance from the attention scores (https://arxiv.org/abs/2108.12409).

## Era 3: contextual

### The polysemy problem

"bank" in a static table is one vector, a frequency-weighted blend of finance and river. No later layer can recover which sense was meant, because the information is already gone. Antonyms and homonyms are the same failure: the representation is per word *type*, while meaning is per word *token*.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: two sentences with bank both go through a lookup table and produce the same mixed vector. Right: the same two sentences go through a transformer and bank gets a different vector in each, one for money and one for river.">
<defs><marker id="t299d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Static: one row per word</text>
<text class="h" x="250" y="22">Contextual: per use</text>
<path class="gr" d="M236,10 V282"/>
<rect class="bx" x="20" y="38" width="196" height="26" rx="4"/><text class="s" x="118" y="55" text-anchor="middle">… money at the bank</text>
<rect class="bx" x="20" y="72" width="196" height="26" rx="4"/><text class="s" x="118" y="89" text-anchor="middle">… the river bank</text>
<path class="ln" d="M80,98 V124" marker-end="url(#t299d2a)"/>
<path class="ln" d="M156,98 V124" marker-end="url(#t299d2a)"/>
<rect class="bxa" x="60" y="126" width="116" height="26" rx="4"/><text class="s" x="118" y="143" text-anchor="middle">lookup "bank"</text>
<path class="ln" d="M118,152 V176" marker-end="url(#t299d2a)"/>
<rect class="bxw" x="60" y="178" width="24" height="22"/><rect class="bxw" x="84" y="178" width="24" height="22"/><rect class="bxw" x="108" y="178" width="24" height="22"/><rect class="bxw" x="132" y="178" width="24" height="22"/><rect class="bxw" x="156" y="178" width="24" height="22"/>
<text class="s wa" x="118" y="218" text-anchor="middle">one vector</text>
<text class="s m" x="118" y="234" text-anchor="middle">money and river mixed</text>
<rect class="bx" x="250" y="38" width="196" height="26" rx="4"/><text class="s" x="348" y="55" text-anchor="middle">… money at the bank</text>
<rect class="bx" x="250" y="72" width="196" height="26" rx="4"/><text class="s" x="348" y="89" text-anchor="middle">… the river bank</text>
<path class="la" d="M310,98 V124" marker-end="url(#t299d2a)"/>
<path class="la" d="M386,98 V124" marker-end="url(#t299d2a)"/>
<rect class="bxa" x="250" y="126" width="196" height="26" rx="4"/><text class="s" x="348" y="143" text-anchor="middle">transformer reads both</text>
<path class="la" d="M300,152 V176" marker-end="url(#t299d2a)"/>
<path class="la" d="M396,152 V176" marker-end="url(#t299d2a)"/>
<rect class="bxo" x="264" y="178" width="22" height="22"/><rect class="bxo" x="286" y="178" width="22" height="22"/><rect class="bxo" x="308" y="178" width="22" height="22"/><rect class="bxo" x="330" y="178" width="22" height="22"/>
<rect class="bxo" x="360" y="178" width="22" height="22"/><rect class="bxo" x="382" y="178" width="22" height="22"/><rect class="bxo" x="404" y="178" width="22" height="22"/><rect class="bxo" x="426" y="178" width="22" height="22"/>
<text class="s ok" x="310" y="218" text-anchor="middle">money</text>
<text class="s ok" x="406" y="218" text-anchor="middle">river</text>
<text class="s m" x="348" y="252" text-anchor="middle">same token id, different vector</text>
</svg>
<figcaption>A lookup table must spend one vector on both senses; a contextual model computes a fresh one for each sentence.</figcaption>
</figure>

### ELMo (Peters et al., 2018)

Represent a word by the internal states of a 2-layer bidirectional LSTM language model: a character CNN at the bottom (morphology), layer 1 (syntax), layer 2 (semantics). A downstream task learns a weighted mix of the three. The same word in a different sentence gets a different vector. ELMo improved the state of the art on six NLP tasks (https://arxiv.org/abs/1802.05365).

### The Transformer (Vaswani et al., 2017)

Self-attention lets every position mix with every other position in one step. No recurrence means training parallelizes over the sequence, and the path between any two positions is length 1 instead of O(T).

One block: multi-head attention → add & norm → feed-forward → add & norm. Shapes: `(B, T, d)` in, `(B, T, d)` out; attention scores `(B, heads, T, T)`. The same block is an encoder (bidirectional mask), a decoder (causal mask), or both (encoder-decoder), which is why one architecture ended up under everything (https://arxiv.org/abs/1706.03762).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three tokens, the river bank, form a 3 by 3 attention grid. The word bank attends most to river, and every output row is a weighted mix of all three input rows, computed in one step.">
<defs><marker id="t299d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Self-attention: every token sees every token</text>
<rect class="bxa" x="50" y="38" width="56" height="26" rx="4"/><text class="s" x="78" y="55" text-anchor="middle">the</text>
<rect class="bxa" x="114" y="38" width="56" height="26" rx="4"/><text class="s" x="142" y="55" text-anchor="middle">river</text>
<rect class="bxa" x="178" y="38" width="56" height="26" rx="4"/><text class="s" x="206" y="55" text-anchor="middle">bank</text>
<text class="s m" x="142" y="82" text-anchor="middle">input tokens</text>
<text class="s m" x="44" y="104" text-anchor="end">query</text>
<text class="s m" x="78" y="104" text-anchor="middle">the</text>
<text class="s m" x="142" y="104" text-anchor="middle">river</text>
<text class="s m" x="206" y="104" text-anchor="middle">bank</text>
<text class="s m" x="44" y="130" text-anchor="end">the</text>
<rect class="bx" x="50" y="112" width="56" height="24"/><rect class="bx" x="114" y="112" width="56" height="24"/><rect class="bx" x="178" y="112" width="56" height="24"/>
<text class="s m" x="78" y="130" text-anchor="middle">.5</text><text class="s m" x="142" y="130" text-anchor="middle">.3</text><text class="s m" x="206" y="130" text-anchor="middle">.2</text>
<text class="s m" x="44" y="160" text-anchor="end">river</text>
<rect class="bx" x="50" y="142" width="56" height="24"/><rect class="bx" x="114" y="142" width="56" height="24"/><rect class="bx" x="178" y="142" width="56" height="24"/>
<text class="s m" x="78" y="160" text-anchor="middle">.2</text><text class="s m" x="142" y="160" text-anchor="middle">.5</text><text class="s m" x="206" y="160" text-anchor="middle">.3</text>
<text class="s m" x="44" y="190" text-anchor="end">bank</text>
<rect class="bx" x="50" y="172" width="56" height="24"/><rect class="fa" x="114" y="172" width="56" height="24"/><rect class="bx" x="178" y="172" width="56" height="24"/>
<text class="s m" x="78" y="190" text-anchor="middle">.1</text><text class="s" x="142" y="190" text-anchor="middle">.7</text><text class="s m" x="206" y="190" text-anchor="middle">.2</text>
<text class="s m" x="142" y="216" text-anchor="middle">attention weights (T × T), each row sums to 1</text>
<path class="la" d="M240,140 H272" marker-end="url(#t299d4a)"/>
<rect class="bxo" x="276" y="60" width="184" height="42" rx="5"/><text class="s" x="368" y="78" text-anchor="middle">output = weighted mix</text><text class="s m" x="368" y="94" text-anchor="middle">(T × d) rows</text>
<rect class="bxo" x="276" y="122" width="184" height="42" rx="5"/><text class="s" x="368" y="140" text-anchor="middle">all pairs at once</text><text class="s m" x="368" y="156" text-anchor="middle">an RNN needs T steps</text>
<rect class="bxo" x="276" y="184" width="184" height="42" rx="5"/><text class="s" x="368" y="202" text-anchor="middle">same block, any order</text><text class="s m" x="368" y="218" text-anchor="middle">so position must be added</text>
</svg>
<figcaption>Attention is a T by T table of weights: each output row mixes all input rows, and the whole table is computed in parallel.</figcaption>
</figure>

### BERT (Devlin et al., 2018)

A Transformer encoder pre-trained on two self-supervised tasks: **masked language modeling** (mask 15% of tokens; of those, 80% become `[MASK]`, 10% a random token, 10% stay unchanged) and **next sentence prediction**. Then fine-tune one task head. BERT-base is 12 layers, 768 hidden, 12 heads, 512 positions, 30,522 WordPiece tokens; BERT-large is 24 layers and 1,024 hidden. It set new state of the art on eleven NLP tasks (https://arxiv.org/abs/1810.04805).

The important shift: the same pretrained encoder transfers to any token- or sentence-level task, and the embedding is no longer a row of a table but the output of the whole stack.

### Sentence-BERT (Reimers & Gurevych, 2019)

BERT's `[CLS]` vector is not a good sentence embedding out of the box, and comparing sentence pairs means running the pair through BERT for every pair: quadratic cost. SBERT fine-tunes BERT with siamese and triplet structure (shared weights, mean pooling), so one vector per sentence works with cosine. Finding the most similar pair among 10,000 sentences dropped from about 65 hours to about 5 seconds (https://arxiv.org/abs/1908.10084).

### LLM-backbone embedders (2025-26)

Decoder LLMs fine-tuned as embedders now top the MTEB leaderboard: Qwen3-Embedding at 0.6B, 4B and 8B (https://arxiv.org/abs/2506.05176), Gemini Embedding on MMTEB with 100+ tasks and 250+ languages (https://arxiv.org/abs/2503.07891). The output is still one pooled vector compared with cosine; what changed is the backbone and the training recipe (multi-stage contrastive training, hard negatives, instruction conditioning).

MTEB (Muennighoff et al., 2022) is the reason those claims are comparable: 8 embedding task types over 58 datasets and 112 languages in the first version, with no single method winning every task (https://arxiv.org/abs/2210.07316).

## The transformer is the common backbone

What the ladder kept:

- the tokenizer (a fixed vocabulary),
- the embedding table (`V × d`),
- a position signal,
- a head that scores the vocabulary.

What changed:

- the vector is no longer a row lookup; it is the output of L layers that mix the whole sequence,
- self-supervised pretraining replaced training from scratch for each task,
- one block serves encoder (BERT), decoder (GPT) and encoder-decoder (T5) by changing only the mask.

That is why this topic ends at "transformers" rather than at "BERT": the transformer is the shared substrate on which the last three rungs are built.

## The map in one table

| Year | Step | What it adds | What it still cannot do |
|---|---|---|---|
| 2013 | word2vec | dense vectors from prediction, cheap training | one vector per word |
| 2014 | GloVe | global co-occurrence, matrix factorization | one vector per word |
| 2016 | BPE | open vocabulary via subwords | context still ignored |
| 2017 | Transformer | parallel, long-range context mixing | needs position, needs lots of data |
| 2018 | ELMo, BERT | contextual vectors, pretraining | one vector per token; pooling is extra |
| 2019 | SBERT | one vector per sentence, fast cosine | fixed backbone, task-specific tuning |
| 2025 | LLM embedders | general-purpose retrieval at the top of MTEB | bigger, slower, opaque |

## How the sibling topics split this

- **300 Sparse counts**: one-hot, bag of words, n-grams, TF-IDF. The baseline.
- **301 Static dense embeddings**: word2vec, GloVe, fastText, cosine geometry. The first learned vectors.
- **302 Subword vocabularies**: BPE, WordPiece, Unigram, SentencePiece, vocabulary size, positional embeddings.
- **303 Contextual embeddings**: polysemy, ELMo, BERT, Sentence-BERT, LLM embedders.

## What people get wrong

- "word2vec is *the* embedding method." GloVe is a matrix factorization, and Levy & Goldberg showed skip-gram with negative sampling is implicitly factorizing shifted PMI.
- "king − man + woman proves the model understands gender." It shows linear structure in the corpus, including its stereotypes.
- "cosine 0.8 means synonyms." Antonyms also score high, because distributional similarity is similarity of use.
- "Subwords are only for unknown words." They also set sequence length and the size of the embedding table, so they change cost and quality for every token.
- "`[CLS]` is a sentence embedding." Only after something trains it to be one (SBERT).
- "Contextual vectors replaced embeddings." The contextual model still starts with the same embedding table; the table is just no longer the output.
- "Bigger vocabulary is always better." It shortens sequences but grows the table and splits the probability mass.

## Practical map: which representation when

| Job | Use |
|---|---|
| Few labels, small data | TF-IDF + linear model first |
| Semantic search, clustering | sentence embedding (SBERT or an LLM embedder) + cosine |
| Token-level tagging (NER, POS) | fine-tune an encoder |
| Generation | decoder LLM |
| Many languages, rich morphology | byte-level BPE or SentencePiece |
| OOV-heavy domain | fastText or a subword model |

## Sources

Primary papers, in lineage order:

- Harris, *Distributional Structure* (1954); Firth, *A Synopsis of Linguistic Theory* (1957).
- Bengio et al., *A Neural Probabilistic Language Model* (2003).
- Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (2013): https://arxiv.org/abs/1301.3781
- Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013): https://arxiv.org/abs/1310.4546
- Pennington, Socher, Manning, *GloVe* (2014): https://aclanthology.org/D14-1162/
- Levy & Goldberg, *Neural Word Embedding as Implicit Matrix Factorization* (2014): https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization
- Gage, *A New Algorithm for Data Compression* (1994), Dr. Dobb's Journal.
- Sennrich, Haddow, Birch, *Neural Machine Translation of Rare Words with Subword Units* (2016): https://arxiv.org/abs/1508.07909
- Schuster & Nakajima, *Japanese and Korean Voice Search* (2012): https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/37842.pdf
- Bojanowski et al., *Enriching Word Vectors with Subword Information* (2017): https://arxiv.org/abs/1607.04606
- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Kudo, *Subword Regularization* (2018): https://arxiv.org/abs/1804.10959
- Kudo & Richardson, *SentencePiece* (2018): https://arxiv.org/abs/1808.06226
- Peters et al., *Deep contextualized word representations* (ELMo, 2018): https://arxiv.org/abs/1802.05365
- Devlin et al., *BERT* (2018): https://arxiv.org/abs/1810.04805
- Reimers & Gurevych, *Sentence-BERT* (2019): https://arxiv.org/abs/1908.10084
- Su et al., *RoFormer / RoPE* (2021): https://arxiv.org/abs/2104.09864
- Press et al., *Train Short, Test Long / ALiBi* (2021): https://arxiv.org/abs/2108.12409
- Muennighoff et al., *MTEB* (2022): https://arxiv.org/abs/2210.07316
- Bolukbasi et al., *Man is to Computer Programmer as Woman is to Homemaker?* (2016): https://arxiv.org/abs/1607.06520
- Zhang et al., *Qwen3 Embedding* (2025): https://arxiv.org/abs/2506.05176
- Lee et al., *Gemini Embedding* (2025): https://arxiv.org/abs/2503.07891

Reference material:

- HuggingFace, *Tokenization algorithms*: https://huggingface.co/docs/transformers/tokenizer_summary
- GloVe vectors and release notes: https://github.com/stanfordnlp/GloVe
- fastText word representation tutorial: https://fasttext.cc/docs/en/unsupervised-tutorial.html
- HF configs for `bert-base-uncased` and `gpt2` (vocab and hidden sizes): https://huggingface.co/bert-base-uncased and https://huggingface.co/gpt2

