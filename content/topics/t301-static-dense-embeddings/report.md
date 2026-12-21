# 301 — Static dense embeddings

**Part:** 08 NLP & Applications
**Section:** Representation Lineage: How Text Becomes Numbers
**Status:** done
**Prereq:** ↪ 03 Math › Linear Algebra (dot products, cosine)
**Method:** primary papers → cross-check → point notes

## What we are looking at

A **static dense embedding** is one fixed, compact vector per word type: a row in a lookup table, learned from co-occurrence, with 100–300 real numbers instead of a vocabulary-sized sparse vector. The three canonical learners are Word2Vec (predict a neighbor), GloVe (factorize the global count matrix) and fastText (sum character n-grams). They are called *static* because the vector for "bank" is the same in every sentence; contextual encoders (ELMo, BERT) are the next step in the lineage, where the vector depends on the whole sentence.

The prerequisite is linear algebra: a dot product, a norm, and the cosine between two vectors.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A timeline of representation methods: LSA in 1990, neural language models in 2003, Word2Vec in 2013, GloVe in 2014, fastText in 2017 and ELMo or BERT in 2018. The middle three are static dense embeddings.">
<defs><marker id="t301a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The lineage in one column</text>
<rect class="bx" x="20" y="40" width="440" height="34" rx="5"/>
<text class="mono s m" x="32" y="62">1990</text>
<text class="s" x="96" y="62">LSA: SVD of a term–document matrix</text>
<path class="ln" d="M240,74 V82" marker-end="url(#t301a)"/>
<rect class="bx" x="20" y="82" width="440" height="34" rx="5"/>
<text class="mono s m" x="32" y="104">2003</text>
<text class="s" x="96" y="104">neural LM: embeddings learned with the model</text>
<path class="ln" d="M240,116 V124" marker-end="url(#t301a)"/>
<rect class="bxa" x="20" y="124" width="440" height="34" rx="5"/>
<text class="mono s m" x="32" y="146">2013</text>
<text class="s" x="96" y="146">Word2Vec: predict neighbors in a window</text>
<path class="ln" d="M240,158 V166" marker-end="url(#t301a)"/>
<rect class="bxa" x="20" y="166" width="440" height="34" rx="5"/>
<text class="mono s m" x="32" y="188">2014</text>
<text class="s" x="96" y="188">GloVe: factorize global co-occurrence</text>
<path class="ln" d="M240,200 V208" marker-end="url(#t301a)"/>
<rect class="bxa" x="20" y="208" width="440" height="34" rx="5"/>
<text class="mono s m" x="32" y="230">2017</text>
<text class="s" x="96" y="230">fastText: add character n-grams</text>
<path class="ln" d="M240,242 V250" marker-end="url(#t301a)"/>
<rect class="bxo" x="20" y="250" width="440" height="34" rx="5"/>
<text class="mono s m" x="32" y="272">2018</text>
<text class="s" x="96" y="272">ELMo / BERT: contextual, per token</text>
</svg>
<figcaption>The middle three rows are static dense embeddings: one vector per word type. The last row makes the vector depend on context.</figcaption>
</figure>

## 1. Neural representations

### Why one-hot is not a representation

With vocabulary size V, a one-hot vector is V-dimensional with a single 1. Every pair of distinct words has dot product 0, so "love" is exactly as far from "great" as from "boring". It is an ID, not a representation. Sparse count vectors (TF-IDF, PPMI) are better: they share coordinates when words share contexts, but V is still 50k–1M and almost every entry is 0.

### What "dense" changes

A dense vector of d = 100–300 numbers spends every dimension on a mixture of features. That gives three things:

- **Parameter sharing.** A word's vector is reused in every context, so a rare word still gets a gradient from every occurrence.
- **Generalization.** Similar words have similar vectors, so a classifier can transfer evidence from "movie" to "film".
- **A usable geometry.** Dot products, angles and nearest neighbors become meaningful operations.

### The distributional hypothesis is the engine

Harris (1954): "difference of meaning correlates with difference of distribution". Firth (1957): "You shall know a word by the company it keeps." Neither says context *is* meaning; it is an empirical rule that works remarkably well, with known wrinkles (antonyms share contexts but mean opposite things).

### The first dense word matrices

Latent Semantic Analysis (Deerwester et al., 1990) took a term–document count matrix and kept the top-k singular vectors: a dense vector per word and per document. It already had the key move, *compress co-occurrence to a low-rank space*, but it was a linear decomposition of counts, not a prediction model.

Bengio et al. (2003) learned a word-embedding matrix jointly with a neural language model; the embedding was a byproduct of predicting the next word. Collobert and Weston (2008) showed that one set of embeddings could be shared across tagging, chunking, NER and SRL. Word2Vec's contribution was making this cheap enough to train on billions of words in a day.

## 2. Word2Vec: learning embeddings from prediction

Mikolov, Chen, Corrado and Dean (2013) propose two shallow architectures. Both are a lookup table followed by a linear layer and a softmax; they differ in what is input and what is predicted.

### Skip-gram and CBOW

- **Skip-gram:** given a center word w_t, predict each context word w_{t+j} for j in [−c, c], j ≠ 0. One window produces 2c training pairs.
- **CBOW:** average the context vectors and predict the center word. One window produces one training pair.

The objective for skip-gram is

```text
maximize  Σ_t Σ_{j∈window} log P(w_{t+j} | w_t)
```

There are two weight matrices: W (input, V × d) and W′ (output, d × V). W is the embedding table we keep; W′ is the context matrix, usually discarded (some implementations average or tie the two).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="The center word brown becomes a 300-dimension vector. Its dot product with the real context word quick is pushed up, and its dot products with noise words table and zebra are pushed down. Cost is k plus one comparisons, not the whole vocabulary.">
<defs><marker id="t301b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t301b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="t301b3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Skip-gram with negative sampling</text>
<rect class="bxa" x="20" y="44" width="90" height="32" rx="5"/>
<text class="s" x="65" y="64" text-anchor="middle">brown</text>
<path class="la" d="M110,60 H138" marker-end="url(#t301b)"/>
<rect class="bxa" x="140" y="44" width="24" height="32"/>
<rect class="bx" x="164" y="44" width="24" height="32"/>
<rect class="bxa" x="188" y="44" width="24" height="32"/>
<rect class="bx" x="212" y="44" width="24" height="32"/>
<rect class="bxa" x="236" y="44" width="24" height="32"/>
<rect class="bx" x="260" y="44" width="24" height="32"/>
<text class="s m" x="212" y="96" text-anchor="middle">v_brown, 300 dims</text>
<rect class="bxo" x="330" y="30" width="130" height="28" rx="5"/>
<text class="s" x="395" y="48" text-anchor="middle">quick (real)</text>
<path class="lo" d="M284,60 L328,44" marker-end="url(#t301b2)"/>
<rect class="bxw" x="330" y="80" width="130" height="28" rx="5"/>
<text class="s" x="395" y="98" text-anchor="middle">table (noise)</text>
<path class="lw" d="M284,60 L328,94" marker-end="url(#t301b3)"/>
<rect class="bxw" x="330" y="130" width="130" height="28" rx="5"/>
<text class="s" x="395" y="148" text-anchor="middle">zebra (noise)</text>
<path class="lw" d="M284,60 L328,144" marker-end="url(#t301b3)"/>
<text class="s mono" x="20" y="180">maximize log σ(v·u_quick) + Σ_k log σ(−v·u_k)</text>
<text class="s m" x="20" y="204">one real pair, k noise words (usually 5–15)</text>
<text class="s m" x="20" y="226">noise drawn ∝ frequency^0.75</text>
<text class="s m" x="20" y="248">cost per step O(k), not O(V)</text>
<text class="s m" x="20" y="270">frequent words also randomly dropped (subsampling)</text>
</svg>
<figcaption>Negative sampling replaces "score all V words" with "score one real pair and k noise pairs"; the dot product is pushed up for real pairs and down for noise.</figcaption>
</figure>

### The softmax bottleneck and negative sampling

The naive objective needs P(w_{t+j} | w_t) = exp(v·u) / Σ_{w′} exp(v·u_{w′}), a sum over the whole vocabulary for every pair. Two fixes:

- **Hierarchical softmax:** store words at the leaves of a Huffman tree; a word's probability becomes a product of O(log V) binary decisions.
- **Negative sampling:** turn the multiclass problem into binary classification. For each real pair (w, c), draw k noise words and maximize

```text
log σ(u_c · v_w) + Σ_{i=1..k} log σ(−u_{k_i} · v_w)
```

with negatives sampled from the unigram distribution raised to 3/4. The exponent 0.75 was chosen empirically (the authors tried 0, 0.75 and 1): it flattens the distribution so rare words appear as negatives more often than their raw frequency would give.

**Subsampling** of frequent words is the other speed trick: discard word w with probability 1 − sqrt(t / f(w)), t = 1e-5. "the" stops dominating windows, training speeds up, and the remaining pairs carry more signal.

### What comes out

The famous result is vector arithmetic: king − man + woman ≈ queen, and Paris − France + Germany ≈ Berlin (Mikolov et al., 2013c). The model was never given rules about gender or capitals; the offsets emerge from co-occurrence. The released Google News vectors were 300-dimensional, trained on about 100 billion words, and covered about 3 million words and phrases. The analogy benchmark split into 8,869 semantic and 10,675 syntactic questions.

The same geometry mirrors the corpus: Bolukbasi et al. (2016) found a clear gender direction, with "programmer" closer to male names and "homemaker" closer to female ones. Embeddings are not neutral measurements; they are compressed text, bias included.

### Limits of Word2Vec

- **One vector per word (polysemy).** "bank" averages river and money; the dominant sense wins.
- **No subword knowledge.** An unseen word has no vector (`[UNK]`).
- **Window-only statistics.** No explicit global counts; the model can oversample local noise.
- **Opaque and unstable.** Different seeds and hyperparameters give different spaces; the learned dimensions are not interpretable one by one.

## 3. GloVe: the global view

### Counts first

Pennington, Socher and Manning (2014) build the word–word co-occurrence matrix X over a corpus, where X_ij is how often word j appears in the context of word i. It is huge and sparse, but it is the complete summary of the corpus, not a stream of sampled windows.

### Why ratios, not counts

The paper's ice/steam table is the motivating example. With a large corpus:

| | solid | gas | water | fashion |
|---|---:|---:|---:|---:|
| P(k \| ice) | 1.9e-4 | 6.6e-5 | 3.0e-3 | 1.7e-5 |
| P(k \| steam) | 2.2e-5 | 7.8e-4 | 2.2e-3 | 1.8e-5 |
| ratio | 8.9 | 0.085 | 1.36 | 0.96 |

"solid" has a big ratio (ice much more), "gas" a tiny one (steam much more), "water" and "fashion" near 1 (both or neither). The ratio, not the raw probability, is what separates ice from steam. So the model should make the vectors express ratios.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A co-occurrence table for ice and steam against solid, gas, water and fashion. The solid ratio is 8.9, the gas ratio 0.085, the water ratio 1.36 and the fashion ratio 0.96. Big and small ratios separate the two words; ratios near one do not.">
<text class="h" x="20" y="22">Ratios separate words; counts do not</text>
<rect class="bx" x="20" y="40" width="100" height="26"/>
<text class="s mono m" x="70" y="58" text-anchor="middle">P(k | ·)</text>
<rect class="bx" x="120" y="40" width="86" height="26"/>
<text class="s mono" x="163" y="58" text-anchor="middle">solid</text>
<rect class="bx" x="206" y="40" width="86" height="26"/>
<text class="s mono" x="249" y="58" text-anchor="middle">gas</text>
<rect class="bx" x="292" y="40" width="86" height="26"/>
<text class="s mono" x="335" y="58" text-anchor="middle">water</text>
<rect class="bx" x="378" y="40" width="86" height="26"/>
<text class="s mono" x="421" y="58" text-anchor="middle">fashion</text>
<rect class="bx" x="20" y="66" width="100" height="26"/>
<text class="s mono" x="70" y="84" text-anchor="middle">ice</text>
<rect class="bx" x="120" y="66" width="86" height="26"/>
<text class="s mono" x="163" y="84" text-anchor="middle">1.9e-4</text>
<rect class="bx" x="206" y="66" width="86" height="26"/>
<text class="s mono" x="249" y="84" text-anchor="middle">6.6e-5</text>
<rect class="bx" x="292" y="66" width="86" height="26"/>
<text class="s mono" x="335" y="84" text-anchor="middle">3.0e-3</text>
<rect class="bx" x="378" y="66" width="86" height="26"/>
<text class="s mono" x="421" y="84" text-anchor="middle">1.7e-5</text>
<rect class="bx" x="20" y="92" width="100" height="26"/>
<text class="s mono" x="70" y="110" text-anchor="middle">steam</text>
<rect class="bx" x="120" y="92" width="86" height="26"/>
<text class="s mono" x="163" y="110" text-anchor="middle">2.2e-5</text>
<rect class="bx" x="206" y="92" width="86" height="26"/>
<text class="s mono" x="249" y="110" text-anchor="middle">7.8e-4</text>
<rect class="bx" x="292" y="92" width="86" height="26"/>
<text class="s mono" x="335" y="110" text-anchor="middle">2.2e-3</text>
<rect class="bx" x="378" y="92" width="86" height="26"/>
<text class="s mono" x="421" y="110" text-anchor="middle">1.8e-5</text>
<rect class="bx" x="20" y="118" width="100" height="26"/>
<text class="s mono" x="70" y="136" text-anchor="middle">ratio</text>
<rect class="bxo" x="120" y="118" width="86" height="26"/>
<text class="s mono" x="163" y="136" text-anchor="middle">8.9</text>
<rect class="bxo" x="206" y="118" width="86" height="26"/>
<text class="s mono" x="249" y="136" text-anchor="middle">0.085</text>
<rect class="bx" x="292" y="118" width="86" height="26"/>
<text class="s mono" x="335" y="136" text-anchor="middle">1.36</text>
<rect class="bx" x="378" y="118" width="86" height="26"/>
<text class="s mono" x="421" y="136" text-anchor="middle">0.96</text>
<text class="s m" x="20" y="176">ratio far from 1 → this word separates ice from steam</text>
<text class="s m" x="20" y="198">ratio near 1 → water, fashion: both fit equally</text>
<text class="s mono" x="20" y="230">w_i · w̃_j + b_i + b̃_j ≈ log X_ij</text>
<text class="s m" x="20" y="252">f(X) = (X/100)^0.75 for X &lt; 100, else 1</text>
</svg>
<figcaption>The ratio column is the signal: 8.9 and 0.085 point in opposite directions for ice and steam, while 1.36 and 0.96 say nothing.</figcaption>
</figure>

### The objective

Learn two vectors per word, w_i and w̃_j, plus biases, and minimize

```text
J = Σ_{i,j} f(X_ij) (w_i · w̃_j + b_i + b̃_j − log X_ij)²
f(x) = (x / x_max)^α  if x < x_max, else 1        x_max = 100, α = 3/4
```

The log compresses the huge range of counts. The weighting f caps very frequent pairs (so "the the" does not dominate) and reduces the pull of rare pairs (noise). The final word vector is usually w_i + w̃_i. Why the log? Because log X = log(a) + log(b) turns multiplication of probabilities into addition, and a dot product is additive in the same way.

### Scale and results

The released vectors came in 50, 100, 200 and 300 dimensions, trained on 6B tokens (Wikipedia 2014 + Gigaword 5), 42B and 840B (Common Crawl). The paper reports that 300-dimensional vectors carry about 75% of the final performance on the benchmark; the rest of the gains from more dimensions are small. GloVe reached about 75% accuracy on the word-analogy task, competitive with Word2Vec.

### GloVe and Word2Vec are close relatives

Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorizes the shifted PMI matrix M = PMI − log k: SGNS's optimal solution is a low-rank factorization of that matrix. GloVe factorizes log co-occurrence with a weighting. LSA factorizes the count matrix with SVD. Three stories, one family: *compress a co-occurrence statistic into a low-rank space*. Levy, Goldberg and Dagan (2015) then showed that most of the reported gap between "count" and "predict" methods came from hyperparameters (context distribution smoothing, shifted PMI, eigenvalue weighting, subsampling), not from the algorithms: transfer the tricks and the gap mostly disappears (Baroni et al., 2014, argued the opposite earlier).

## 4. FastText: breaking words into pieces

### The problem

Word2Vec and GloVe are atomic: "loving" and "love" are unrelated symbols, and a word not in the vocabulary has no vector at all. In English this hurts for typos and morphology; in Turkish, Finnish or German a single root can generate hundreds of forms, most rare.

### The fix

Bojanowski, Grave, Joulin and Mikolov (2017) keep the skip-gram objective but change how the center vector is built. For a word w, take the set G(w) of character n-grams for n = 3..6, plus the whole word, with boundary marks:

```text
loving  →  <loving>  and  <lo, lov, ovi, vin, ing, ng>, ... (n = 4, 5, 6 too)
vec(loving) = Σ_{g ∈ G(loving)} z_g
```

Each n-gram g has its own vector z_g; the word vector is their sum. Training is the usual negative-sampling skip-gram, only the center vector changes. n-grams are hashed into a fixed number of buckets, so the model grows with the bucket count, not with the number of distinct n-grams.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A known word lovable and an unseen word loveable are both cut into 3-grams. The shared pieces lov, abl and ble are highlighted, so the two words end up with similar vectors even though loveable was never in the training data.">
<defs><marker id="t301d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Why an unseen word still gets a vector</text>
<text class="s m" x="20" y="44">in the vocabulary: lovable</text>
<rect class="bxa" x="20" y="52" width="40" height="26" rx="4"/>
<text class="s mono" x="40" y="70" text-anchor="middle">lov</text>
<rect class="bxa" x="64" y="52" width="40" height="26" rx="4"/>
<text class="s mono" x="84" y="70" text-anchor="middle">ova</text>
<rect class="bxa" x="108" y="52" width="40" height="26" rx="4"/>
<text class="s mono" x="128" y="70" text-anchor="middle">vab</text>
<rect class="bxo" x="152" y="52" width="40" height="26" rx="4"/>
<text class="s mono" x="172" y="70" text-anchor="middle">abl</text>
<rect class="bxo" x="196" y="52" width="40" height="26" rx="4"/>
<text class="s mono" x="216" y="70" text-anchor="middle">ble</text>
<path class="lo" d="M240,65 H300" marker-end="url(#t301d)"/>
<rect class="bxo" x="302" y="49" width="158" height="32" rx="5"/>
<text class="s" x="381" y="69" text-anchor="middle">vec(lovable)</text>
<text class="s m" x="20" y="120">unseen: loveable</text>
<rect class="bxo" x="20" y="128" width="40" height="26" rx="4"/>
<text class="s mono" x="40" y="146" text-anchor="middle">lov</text>
<rect class="bxa" x="64" y="128" width="40" height="26" rx="4"/>
<text class="s mono" x="84" y="146" text-anchor="middle">ove</text>
<rect class="bxa" x="108" y="128" width="40" height="26" rx="4"/>
<text class="s mono" x="128" y="146" text-anchor="middle">vea</text>
<rect class="bxa" x="152" y="128" width="40" height="26" rx="4"/>
<text class="s mono" x="172" y="146" text-anchor="middle">eab</text>
<rect class="bxo" x="196" y="128" width="40" height="26" rx="4"/>
<text class="s mono" x="216" y="146" text-anchor="middle">abl</text>
<rect class="bxo" x="240" y="128" width="40" height="26" rx="4"/>
<text class="s mono" x="260" y="146" text-anchor="middle">ble</text>
<path class="lo" d="M280,141 H300" marker-end="url(#t301d)"/>
<rect class="bxo" x="302" y="125" width="158" height="32" rx="5"/>
<text class="s" x="381" y="145" text-anchor="middle">vec(loveable)</text>
<text class="s m" x="20" y="200">shared n-grams: lov, abl, ble</text>
<text class="s ok" x="20" y="222">→ the misspelling lands near the real word</text>
<text class="s m" x="20" y="252">training is still skip-gram + negative sampling;</text>
<text class="s m" x="20" y="272">only the center vector is a sum</text>
</svg>
<figcaption>Both words are sums over shared n-grams, so an unseen "loveable" inherits the vectors of "lov", "abl" and "ble" from "lovable".</figcaption>
</figure>

### What it buys, what it costs

- **OOV is no longer fatal.** Any word made of known substrings gets a vector.
- **Morphology comes free.** Shared affixes share vectors, which helps agglutinative languages especially. The 2018 release covered 157 languages; the tutorial ships default models for 294.
- **Costs:** more parameters (n-gram vectors as well as word vectors), slower training, and the vector is still static and still one per word, so polysemy is not solved. FastText is a better static embedding, not a contextual one.

## 5. Cosine similarity and embedding geometry

### The formula

For vectors a and b:

```text
a · b = Σ_i a_i b_i            (dot product)
‖a‖ = sqrt(a · a)             (length)
cos(a, b) = a · b / (‖a‖ ‖b‖)  (cosine similarity)
```

It is the cosine of the angle between them: 1 for the same direction, 0 for orthogonal, −1 for opposite. Euclidean distance is linked by ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b, which for unit vectors is 2(1 − cos). So on the unit sphere, cosine ranking and Euclidean ranking agree.

### Why cosine and not distance

Magnitudes in a trained embedding often correlate with word frequency or with how "strong" the vector is; direction carries the semantic signal. Cosine divides the lengths out. In practice libraries normalize the matrix once and then use a plain dot product (exactly what the Code section on page 301 does).

### What the geometry actually looks like

- **Not a uniform ball.** Word vectors are anisotropic: they occupy a narrow cone. The mean vector is far from zero and a few principal directions dominate, so the cosine between two random words is often 0.2–0.5, not 0. Mu, Bhat and Viswanath (2018) showed that removing the mean and the top principal components ("all-but-the-top") improves similarity, categorization and analogy results. Ethayarajh (2019) found the same anisotropy in contextual representations, in every layer of ELMo, BERT and GPT-2.
- **High-dimensional randomness is already orthogonal-ish.** For two random unit vectors in n dimensions, the dot product has mean 0 and variance 1/n; at n = 300 that is sd ≈ 0.058. "Near 0" is the right null, but only after the anisotropy is removed.
- **Similarity is not similarity of meaning.** Antonyms share contexts ("the food was ___"), so "good" and "bad" can be close. Distributional similarity measures substitutability, not sentiment.
- **Polysemy.** One vector per word is a weighted average of senses. Arora et al. (2018) show senses live in linear superposition and can be approximately recovered by sparse coding; that is a nice theory, but the plain lookup still returns one vector.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Left: two vectors a and b on a unit circle with angle theta; cosine is one for the same direction, zero at right angles and minus one for opposite. Right: the parallelogram king to queen and man to woman has the same offset, so queen is approximately king minus man plus woman.">
<defs><marker id="t301e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t301e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Reading the space</text>
<circle class="gr" cx="120" cy="130" r="70"/>
<path class="la" d="M120,130 H190" marker-end="url(#t301e)"/>
<path class="lo" d="M120,130 L169,81" marker-end="url(#t301e2)"/>
<path class="gr" d="M146,130 A26,26 0 0 0 138,112"/>
<text class="s ac" x="196" y="134">a</text>
<text class="s ok" x="174" y="76">b</text>
<text class="s m" x="152" y="120">θ</text>
<text class="s mono" x="20" y="230">cos θ = a·b / (‖a‖‖b‖)</text>
<text class="s m" x="20" y="252">1 same · 0 orthogonal · −1 opposite</text>
<text class="s m" x="20" y="274">length ignored: only direction</text>
<rect class="bx" x="260" y="56" width="70" height="26" rx="4"/>
<text class="s" x="295" y="74" text-anchor="middle">king</text>
<rect class="bx" x="380" y="56" width="70" height="26" rx="4"/>
<text class="s" x="415" y="74" text-anchor="middle">queen</text>
<rect class="bx" x="260" y="136" width="70" height="26" rx="4"/>
<text class="s" x="295" y="154" text-anchor="middle">man</text>
<rect class="bx" x="380" y="136" width="70" height="26" rx="4"/>
<text class="s" x="415" y="154" text-anchor="middle">woman</text>
<path class="la" d="M330,69 H378" marker-end="url(#t301e)"/>
<path class="lo" d="M330,149 H378" marker-end="url(#t301e2)"/>
<text class="s m" x="354" y="48" text-anchor="middle">same offset</text>
<text class="s mono" x="260" y="196">queen ≈ king − man + woman</text>
<text class="s m" x="260" y="218">works often, not always;</text>
<text class="s m" x="260" y="238">it reflects the corpus too</text>
<text class="s m" x="20" y="300">Random pairs are not at 0: vectors crowd in a cone (anisotropy).</text>
</svg>
<figcaption>Cosine measures the angle, and the same angle-offset often maps a relation; but the space is an anisotropic cone, not a uniform sphere.</figcaption>
</figure>

### Analogies: why arithmetic works at all

king − man + woman lands near queen because the offset "male → female" is roughly constant across many pairs. This is not guaranteed by the training objective. Explanations:

- Arora et al. (2016) model text generation as a random walk driven by topic vectors and show that, under their generative assumptions, the PMI matrix has low-rank structure and vector offsets correspond to log-ratios of word probabilities.
- Ethayarajh, Duvenaud and Hirst (2019) prove that for SGNS the parallelogram identity follows from PMI ratios, without strong assumptions on the vector space; adding vectors automatically down-weights the more frequent word.

Practical caveat: analogy accuracy depends heavily on how the benchmark handles source words, vocabulary coverage and normalization. Many reported "analogies" are cherry-picked.

## 6. The matrix view: one family

```text
LSA      : counts  → truncated SVD
GloVe    : log counts → weighted least squares (≈ factorize log X)
SGNS     : shifted PMI → implicit factorization (Levy & Goldberg 2014)
fastText : SGNS on sums of n-gram vectors
```

The practical lesson from Levy et al. (2015): before crediting an algorithm, match the hyperparameters. Context distribution smoothing (raise the unigram distribution to 0.75), shifted PMI (subtract log k), eigenvalue weighting of the SVD, and subsampling are transferable tricks. After that, "count" and "predict" models are mostly local variations, with no global winner.

## 7. Evaluation

- **Intrinsic similarity:** WordSim-353 (Finkelstein et al., 2001), SimLex-999 (Hill et al., 2015), MEN, RG-65. They measure relatedness or similarity, and they disagree with each other; SimLex-999 deliberately penalizes association in favor of similarity.
- **Analogies:** the Google set (8,869 semantic + 10,675 syntactic) and others. Sensitive to vocabulary, source-word exclusion and normalization.
- **Categorization and clustering:** how well neighborhoods align with human labels.
- **Extrinsic:** use the vectors as features in NER, sentiment, classification, and compare downstream scores. Slow and noisy, but closest to the real use.
- **Pitfalls:** one number hides per-word behavior; the benchmark's word list selects the winners; bias in the corpus is measured as accuracy (Bolukbasi et al., 2016); and a similarity dataset can be gamed by training on it.

Schnabel et al. (2015) is a good map of what these benchmarks actually measure.

## 8. What static embeddings are today

They did not disappear. The first layer of every transformer is a static embedding lookup (wordpiece vectors plus position vectors), learned end-to-end instead of pretrained in isolation. Outside the transformer, a 300-dimensional static table is still the cheapest way to get semantic features for retrieval, clustering, classification and low-resource devices: milliseconds, megabytes, no GPU. The lineage continues in this section: 302 covers subword vocabularies, 303 covers contextual embeddings.

## The one idea

An embedding is a low-rank compression of co-occurrence statistics, learned either by predicting neighbors or by factorizing counts; the geometry is useful precisely because it puts words that are used alike near each other, and it is limited because one vector must stand for every sense of a word.

## References

1. Harris, Z. (1954). Distributional Structure. *Word* 10(2–3), 146–162.
2. Firth, J. R. (1957). A Synopsis of Linguistic Theory 1930–1955. In *Studies in Linguistic Analysis*, 1–32.
3. Deerwester, S., Dumais, S., Furnas, G., Landauer, T., Harshman, R. (1990). Indexing by Latent Semantic Analysis. *JASIS* 41(6), 391–407.
4. Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). A Neural Probabilistic Language Model. *JMLR* 3, 1137–1155.
5. Collobert, R., Weston, J. (2008). A Unified Architecture for Natural Language Processing. *ICML*.
6. Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781.
7. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. *NIPS* 26, 3111–3119. arXiv:1310.4546.
8. Mikolov, T., Yih, W., Zweig, G. (2013). Linguistic Regularities in Continuous Space Word Representations. *NAACL-HLT*, 746–751.
9. Goldberg, Y., Levy, O. (2014). word2vec Explained. arXiv:1402.3722.
10. Pennington, J., Socher, R., Manning, C. (2014). GloVe: Global Vectors for Word Representation. *EMNLP*, 1532–1543.
11. Levy, O., Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. *NIPS* 27.
12. Levy, O., Goldberg, Y., Dagan, I. (2015). Improving Distributional Similarity with Lessons Learned from Word Embeddings. *TACL* 3, 211–225.
13. Baroni, M., Dinu, G., Kruszewski, G. (2014). Don't count, predict! *ACL*.
14. Bojanowski, P., Grave, E., Joulin, A., Mikolov, T. (2017). Enriching Word Vectors with Subword Information. *TACL* 5, 135–146. arXiv:1607.04606.
15. Joulin, A., Grave, E., Bojanowski, P., Mikolov, T. (2017). Bag of Tricks for Efficient Text Classification. *EACL*.
16. Grave, E., Bojanowski, P., Gupta, P., Joulin, A., Mikolov, T. (2018). Learning Word Vectors for 157 Languages. *LREC*.
17. Arora, S., Li, Y., Liang, Y., Ma, T., Risteski, A. (2016). A Latent Variable Model Approach to PMI-based Word Embeddings. *TACL* 4, 385–399. arXiv:1502.03520.
18. Arora, S., Li, Y., Liang, Y., Ma, T., Risteski, A. (2018). Linear Algebraic Structure of Word Senses, with Applications to Polysemy. *TACL* 6. arXiv:1601.03764.
19. Bolukbasi, T., Chang, K., Zou, J., Saligrama, V., Kalai, A. (2016). Man is to Computer Programmer as Woman is to Homemaker? *NeurIPS*. arXiv:1607.06520.
20. Mu, J., Bhat, S., Viswanath, P. (2018). All-but-the-Top: Simple and Effective Postprocessing for Word Representations. *ICLR*. arXiv:1702.01417.
21. Ethayarajh, K. (2019). How Contextual are Contextualized Word Representations? *EMNLP*. arXiv:1909.00512.
22. Ethayarajh, K., Duvenaud, D., Hirst, G. (2019). Towards Understanding Linear Word Analogies. *ACL*. arXiv:1810.04882.
23. Schnabel, T., Labutov, I., Mimno, D., Joachims, T. (2015). Evaluation methods for unsupervised word embeddings. *EMNLP*.
24. Finkelstein, L. et al. (2001). Placing Search in Context: The Concept Revisited. *WWW*.
25. Hill, F., Reichart, R., Korhonen, A. (2015). SimLex-999. *Computational Linguistics* 41(4).
26. Peters, M. et al. (2018). Deep Contextualized Word Representations. *NAACL*. (ELMo)
27. Devlin, J., Chang, M., Lee, K., Toutanova, K. (2019). BERT. *NAACL*.

## Source list

Read for this report (marked checked where the fact was confirmed in the source):

1. arXiv:1301.3781 (Word2Vec, Mikolov et al. 2013) — abstract, 1.6B-word training set. [checked]
2. arXiv:1310.4546 (negative sampling, subsampling, phrases) — abstract. [checked]
3. arXiv:1607.04606 (fastText, Bojanowski et al.) — abstract: bag of character n-grams, sum, OOV vectors. [checked]
4. arXiv:1402.3722 (Goldberg & Levy, word2vec explained) — abstract. [checked]
5. arXiv:1502.03520 (Arora et al., latent variable model) — abstract: explains analogy structure. [checked]
6. arXiv:1601.03764 (Arora et al., word senses) — abstract: linear superposition, sparse coding. [checked]
7. arXiv:1702.01417 (Mu et al., all-but-the-top) — abstract: remove mean + top directions. [checked]
8. arXiv:1810.04882 (Ethayarajh et al., linear analogies) — abstract: SGNS ratio theory. [checked]
9. arXiv:1909.00512 (Ethayarajh, contextual geometry) — abstract: anisotropy, <5% variance from static embedding. [checked]
10. arXiv:1607.06520 (Bolukbasi et al., bias) — abstract: gender direction. [checked]
11. ACL Anthology D14-1162 (GloVe) — metadata, abstract, venue. [checked]
12. ACL Anthology Q15-1016 (Levy et al. 2015) — abstract: hyperparameters explain the gains. [checked]
13. fasttext.cc unsupervised tutorial (fastText docs) — 3–6 n-grams, 100 dims default, 294 languages, cosine for neighbors. [checked]
14. Wikipedia: Word2Vec — CBOW/skip-gram, history, analogy set sizes 8,869 + 10,675, parameter ranges. [checked]
15. Wikipedia: GloVe — objective, x_max = 100, α = 3/4, w + w̃. [checked]
16. Wikipedia: fastText — 157-language release, FAIR history. [checked]
17. Wikipedia: Cosine similarity — definition, range, Euclidean relation, null distribution variance 1/n. [checked]
