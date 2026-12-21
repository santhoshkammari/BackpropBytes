# 300 — Sparse counts

**Part:** 08 NLP & Applications

**Section:** Representation Lineage: How Text Becomes Numbers

**Status:** done

**Prereq:** 04 Classical ML › linear models on sparse features

## What we are looking at

The first generation of text representations: vectors whose length is the vocabulary and whose entries are almost all zero. Each step fixes a failure of the step before it.

- **One-hot** gives every word its own coordinate. It is an address, not a meaning: every pair of words is equally far apart.
- **Bag of words** (BoW) lets one vector hold a whole document by counting terms. It keeps multiplicity but throws away order.
- **N-grams** put short stretches of order back ("not good" is not "good not"), at the price of a much larger, much sparser vocabulary.
- **TF-IDF** keeps the sparse shape but changes the weights: a term counts more when it is frequent in this document and rare in the corpus.
- **Sparse storage** (CSR) is what makes the whole family practical: only non-zeros are stored, and a linear model's dot product only visits those.

The thread is from `content/book/ch11/01-text-pipeline-from-raw-text-to-features.md` (the classic pipeline) and `content/book/ch11/02-embeddings-tokenization.md` (one-hot and why it fails). Everything here is still a *sparse count*; dense embeddings start in topic 301.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four steps stacked: one-hot, bag of words, n-grams, TF-IDF. Each step is labelled with the failure it fixes: no similarity, no word order, vocabulary explosion, and still sparse after TF-IDF.">
<defs><marker id="t300ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Sparse-count lineage: each step fixes a failure</text>
<rect class="bxa" x="20" y="40" width="200" height="44" rx="5"/>
<text x="120" y="62" text-anchor="middle">one-hot</text>
<text class="s m" x="120" y="76" text-anchor="middle">|V| dims, 1 nonzero</text>
<text class="s wa" x="240" y="66">no similarity</text>
<path class="ln" d="M120,84 V98" marker-end="url(#t300ra)"/>
<rect class="bx" x="20" y="100" width="200" height="44" rx="5"/>
<text x="120" y="122" text-anchor="middle">bag of words</text>
<text class="s m" x="120" y="138" text-anchor="middle">counts per document</text>
<text class="s wa" x="240" y="126">no word order</text>
<path class="ln" d="M120,144 V158" marker-end="url(#t300ra)"/>
<rect class="bx" x="20" y="160" width="200" height="44" rx="5"/>
<text x="120" y="182" text-anchor="middle">n-grams</text>
<text class="s m" x="120" y="198" text-anchor="middle">runs of n tokens</text>
<text class="s wa" x="240" y="186">vocabulary explodes</text>
<path class="ln" d="M120,204 V218" marker-end="url(#t300ra)"/>
<rect class="bxo" x="20" y="220" width="200" height="44" rx="5"/>
<text x="120" y="242" text-anchor="middle">TF-IDF</text>
<text class="s m" x="120" y="258" text-anchor="middle">count × rarity, L2 norm</text>
<text class="s wa" x="240" y="246">still mostly zeros</text>
<text class="s m" x="20" y="290">Every step is still a sparse vector over a vocabulary; only the weights change.</text>
</svg>
<figcaption>The lineage in one picture: one-hot → counts → n-grams → TF-IDF, each fixing the previous step's weak spot.</figcaption>
</figure>

## 1. One-hot: a word is an address

Give each of the `|V|` words in the vocabulary its own coordinate and set exactly one entry to 1.

```text
#           love  hate  great  movie  boring
# love    = [1,    0,    0,     0,     0   ]
# hate    = [0,    1,    0,     0,     0   ]
# great   = [0,    0,    1,     0,     0   ]
```

What the geometry says:

- `one_hot(i) · one_hot(j) = 0` for `i ≠ j`, so cosine similarity is 0 for every pair.
- `||one_hot(i) − one_hot(j)|| = √2` for every pair. "love" is exactly as far from "great" as from "boring".
- Each vector has one nonzero and `|V| − 1` zeros. A 50,000-word vocabulary means 50,000 floats per token, 49,999 of them zero.
- A word not in the vocabulary has no coordinate: the vector is all zeros (or a shared `<UNK>` slot). There is no way to share information between "cat" and "cats".

So one-hot does carry *identity* perfectly and *similarity* not at all. That is fine when the feature really is categorical (scikit-learn's `DictVectorizer` calls it one-of-K coding and uses it for city names or part-of-speech tags). It fails as a word representation because a model must learn something separate for every word, from scratch, with no help from related words.

The one place one-hot survives in modern models is the input of an embedding layer: `one_hot(w) @ E` is just row `w` of `E`. The embedding table is the dense replacement for the one-hot vector (topic 301).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A four by four one-hot grid with ones only on the diagonal. For cat and dog: dot product 0, cosine 0, distance square root of 2. Every pair behaves the same, so the representation carries identity but no similarity.">
<text class="h" x="20" y="24">One-hot: every pair is equally far</text>
<text class="s m" x="74" y="58" text-anchor="end">cat</text>
<text class="s m" x="74" y="84" text-anchor="end">dog</text>
<text class="s m" x="74" y="110" text-anchor="end">car</text>
<text class="s m" x="74" y="136" text-anchor="end">tree</text>
<rect class="bx" x="80" y="44" width="28" height="24" rx="3"/><text class="s mono" x="94.0" y="61.2" text-anchor="middle">1</text>
<rect class="bx" x="108" y="44" width="28" height="24" rx="3"/><text class="s mono" x="122.0" y="61.2" text-anchor="middle">0</text>
<rect class="bx" x="136" y="44" width="28" height="24" rx="3"/><text class="s mono" x="150.0" y="61.2" text-anchor="middle">0</text>
<rect class="bx" x="164" y="44" width="28" height="24" rx="3"/><text class="s mono" x="178.0" y="61.2" text-anchor="middle">0</text>
<rect class="bx" x="80" y="70" width="28" height="24" rx="3"/><text class="s mono" x="94.0" y="87.2" text-anchor="middle">0</text>
<rect class="bxa" x="108" y="70" width="28" height="24" rx="3"/><text class="s mono" x="122.0" y="87.2" text-anchor="middle">1</text>
<rect class="bx" x="136" y="70" width="28" height="24" rx="3"/><text class="s mono" x="150.0" y="87.2" text-anchor="middle">0</text>
<rect class="bx" x="164" y="70" width="28" height="24" rx="3"/><text class="s mono" x="178.0" y="87.2" text-anchor="middle">0</text>
<rect class="bx" x="80" y="96" width="28" height="24" rx="3"/><text class="s mono" x="94.0" y="113.2" text-anchor="middle">0</text>
<rect class="bx" x="108" y="96" width="28" height="24" rx="3"/><text class="s mono" x="122.0" y="113.2" text-anchor="middle">0</text>
<rect class="bxa" x="136" y="96" width="28" height="24" rx="3"/><text class="s mono" x="150.0" y="113.2" text-anchor="middle">1</text>
<rect class="bx" x="164" y="96" width="28" height="24" rx="3"/><text class="s mono" x="178.0" y="113.2" text-anchor="middle">0</text>
<rect class="bx" x="80" y="122" width="28" height="24" rx="3"/><text class="s mono" x="94.0" y="139.2" text-anchor="middle">0</text>
<rect class="bx" x="108" y="122" width="28" height="24" rx="3"/><text class="s mono" x="122.0" y="139.2" text-anchor="middle">0</text>
<rect class="bx" x="136" y="122" width="28" height="24" rx="3"/><text class="s mono" x="150.0" y="139.2" text-anchor="middle">0</text>
<rect class="bxa" x="164" y="122" width="28" height="24" rx="3"/><text class="s mono" x="178.0" y="139.2" text-anchor="middle">1</text>
<text class="s mono" x="220" y="58">cat  = [1,0,0,0]</text>
<text class="s mono" x="220" y="80">dog  = [0,1,0,0]</text>
<text class="s" x="220" y="106">cat · dog = 0</text>
<text class="s" x="220" y="128">cos = 0</text>
<text class="s" x="220" y="150">‖cat − dog‖ = √2</text>
<text class="s m" x="20" y="190">Every distinct pair: dot 0 and the same distance. Nothing says cat is closer to dog than to car.</text>
<text class="s m" x="20" y="210">50,000 words → 50,000 dims and 49,999 zeros per token.</text>
</svg>
<figcaption>The one-hot grid is an identity matrix: each word hits one coordinate, so all pairs are orthogonal.</figcaption>
</figure>

## 2. Bag of words: counting our way to numbers

A document is a bag of its tokens. Fix a vocabulary of `V` terms from the training corpus, then each document becomes a row of counts: the **document-term matrix** `X` of shape `(D, V)`.

```text
d1: the cat sat      the  cat  sat  dog  and
d2: the dog sat  →  d1 [ 1    1    1    0    0 ]
d3: cat and dog     d2 [ 1    0    1    1    0 ]
                    d3 [ 0    1    0    1    1 ]
```

- **Multiplicity is kept.** "buy buy buy" is not the same row as "buy".
- **Order is gone.** "dog bites man" and "man bites dog" have exactly the same counts. Negation disappears too: "not good" and "good not" are the same bag.
- **Variants:** raw counts, binary presence (`binary=True`), or normalized counts. Binary is often better for short texts where one occurrence is all the signal.
- **Vocabulary choices:** lowercase, strip punctuation, remove stop words, stem or lemmatize, `min_df` / `max_df` to drop hapax and ubiquitous terms. Each choice changes `V` and the row.

Why it works anyway: for classification, the presence of "free", "refund" or "cracked" is often enough. Multinomial Naive Bayes and linear models (logistic regression, linear SVM) on BoW are still strong, cheap baselines. scikit-learn's own docs make the point that the representation is "quite simplistic but surprisingly useful in practice", and note that it pairs well with fast linear models.

The cost is scale and sparsity. In a 10,000-email corpus, `V` can be around 100,000 while each email uses only 100 to 1,000 distinct words, so typically more than 99% of the matrix is zero (scikit-learn docs). That is exactly why the matrix is stored sparse (section 5).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Document-term matrix for two documents and four terms. d1 the cat sat has counts the 1, cat 1, sat 1, dog 0. d2 the dog sat has counts 1, 0, 1, 1. Most entries are zero.">
<text class="h" x="20" y="24">Bag of words: count each term</text>
<text class="s mono" x="20" y="52">d1: the cat sat</text>
<text class="s mono" x="20" y="74">d2: the dog sat</text>
<text class="s m" x="128" y="104" text-anchor="middle">the</text>
<text class="s m" x="184" y="104" text-anchor="middle">cat</text>
<text class="s m" x="240" y="104" text-anchor="middle">sat</text>
<text class="s m" x="296" y="104" text-anchor="middle">dog</text>
<text class="s m" x="94" y="131" text-anchor="end">d1</text>
<rect class="bx" x="100" y="112" width="56" height="26" rx="3"/><text class="mono" x="128.0" y="130.2" text-anchor="middle">1</text>
<rect class="bx" x="156" y="112" width="56" height="26" rx="3"/><text class="mono" x="184.0" y="130.2" text-anchor="middle">1</text>
<rect class="bx" x="212" y="112" width="56" height="26" rx="3"/><text class="mono" x="240.0" y="130.2" text-anchor="middle">1</text>
<rect class="bx" x="268" y="112" width="56" height="26" rx="3"/><text class="mono" x="296.0" y="130.2" text-anchor="middle">0</text>
<text class="s m" x="94" y="159" text-anchor="end">d2</text>
<rect class="bx" x="100" y="140" width="56" height="26" rx="3"/><text class="mono" x="128.0" y="158.2" text-anchor="middle">1</text>
<rect class="bx" x="156" y="140" width="56" height="26" rx="3"/><text class="mono" x="184.0" y="158.2" text-anchor="middle">0</text>
<rect class="bx" x="212" y="140" width="56" height="26" rx="3"/><text class="mono" x="240.0" y="158.2" text-anchor="middle">1</text>
<rect class="bx" x="268" y="140" width="56" height="26" rx="3"/><text class="mono" x="296.0" y="158.2" text-anchor="middle">1</text>
<text class="s m" x="20" y="196">Order is gone: "sat the cat" gives the same row.</text>
<text class="s m" x="20" y="216">Sparse: most of the 50,000 columns are 0.</text>
</svg>
<figcaption>Each document is one row of term counts; the zeros are the majority and are never stored.</figcaption>
</figure>

## 3. N-grams: a partial fix for word order

An **n-gram** is a run of `n` adjacent symbols: a unigram is one token, a bigram two, a trigram three. Vectorize the *runs* instead of the tokens and local order comes back:

```text
"the cat sat"  →  1-grams: the, cat, sat
                  2-grams: the cat, cat sat
                  3-grams: the cat sat
```

`CountVectorizer(ngram_range=(1, 2))` adds the bigrams to the unigrams. Now "not good" and "good not" are different features, and "San Francisco" stops looking like "Francisco San". Character n-grams (`analyzer="char_wb"`) do the same at the letter level and are robust to typos and inflection: "words" and "wprds" share 4 of 8 character 2-grams even though they share no word (scikit-learn's example).

The price is combinatorial. With `V = 50,000` word types, there are `50,000² = 2.5 billion` possible bigrams and `50,000³ = 125 trillion` possible trigrams. Only a tiny fraction are ever observed, and each is a separate column. Every document also gets about `n × tokens` n-gram occurrences instead of `tokens`, so the matrix gets wider *and* denser per row.

That sparsity is the central problem of n-gram **language models**, which estimate `P(w_t | w_1 … w_{t-1})`. The Markov assumption cuts the history to the last `n−1` words, but most contexts are still unseen, giving zero counts and zero probability. Smoothing (add-one, backoff, Kneser-Ney) is how the field patches that. Shannon already used n-gram models of English in 1951; Jurafsky & Martin's chapter 3 is the standard modern treatment.

What n-grams still cannot do: long-range dependencies, sharing statistics between similar words, and generalizing to paraphrases. "The dog that chased the cat ran" vs "the cat that chased the dog ran" differ in meaning but share most 3-grams. That is the gap dense embeddings (301) and contextual models (303) fill.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Two-word phrases not good and good not. Both give the same unigram features not and good. Their bigram features differ: not good versus good not.">
<text class="h" x="20" y="24">N-grams keep a little order</text>
<text class="s m" x="20" y="52">text</text>
<text class="s m" x="180" y="52" text-anchor="middle">1-grams</text>
<text class="s m" x="340" y="52" text-anchor="middle">2-grams</text>
<text class="mono s" x="20" y="90">not good</text>
<rect class="bx" x="150" y="70" width="48" height="26" rx="3"/><text class="s mono" x="174.0" y="88.2" text-anchor="middle">not</text>
<rect class="bx" x="204" y="70" width="48" height="26" rx="3"/><text class="s mono" x="228.0" y="88.2" text-anchor="middle">good</text>
<rect class="bxa" x="304" y="70" width="72" height="26" rx="3"/><text class="s mono" x="340.0" y="88.2" text-anchor="middle">not good</text>
<text class="mono s" x="20" y="132">good not</text>
<rect class="bx" x="150" y="112" width="48" height="26" rx="3"/><text class="s mono" x="174.0" y="130.2" text-anchor="middle">not</text>
<rect class="bx" x="204" y="112" width="48" height="26" rx="3"/><text class="s mono" x="228.0" y="130.2" text-anchor="middle">good</text>
<rect class="bxa" x="304" y="112" width="72" height="26" rx="3"/><text class="s mono" x="340.0" y="130.2" text-anchor="middle">good not</text>
<text class="s m" x="20" y="172">Unigrams are identical; the bigrams are not.</text>
<text class="s m" x="20" y="192">Cost: a feature per n-gram, and most n-grams are never seen.</text>
</svg>
<figcaption>Bigrams tell "not good" from "good not"; unigrams cannot.</figcaption>
</figure>

## 4. TF-IDF: making counts intelligent

Raw counts over-weight words that are everywhere ("the", "is") and under-weight words that are distinctive. **TF-IDF** multiplies two terms:

```text
tf(t, d)  = how often term t occurs in document d   (raw, binary, log(1+tf), ...)
idf(t)    = log(N / df(t))                          N documents, df(t) documents containing t
tfidf(t, d) = tf(t, d) × idf(t)
```

The idea is Karen Spärck Jones's 1972 "term specificity": a term's value is an inverse function of the number of documents it appears in. Gerard Salton's SMART system and the 1988 Salton & Buckley survey turned it into the family of term-weighting schemes still in use. Manning, Raghavan & Schütze's IR chapter 6 is the textbook derivation.

Why `idf` is a log: if a term appears in every document, `N/df = 1`, `log 1 = 0` and the term is switched off entirely. If it appears in one of 1,000 documents, it gets `log 1000 ≈ 3` (natural log) or `3` in log10. Rare terms dominate the vector.

Variants that matter in practice:

- **Sublinear tf** `1 + log(tf)`: the tenth occurrence of a word adds little over the ninth. scikit-learn's `sublinear_tf=True`.
- **Normalized tf** `tf / (sum of tf)`: stops long documents from having larger weights.
- **Smooth idf** `log((1+N)/(1+df)) + 1`: scikit-learn's default; it avoids division by zero for unseen terms and never goes fully to zero.
- **L2 normalization:** divide each row by its norm. Then cosine similarity is just a dot product and document length no longer matters.

Worked example, `N = 3` documents, one term each in `the` (all 3), `cat` (2), `mat` (1), with `idf = log10(N/df)`:

| term | tf in d1 | df | idf | weight in d1 |
| --- | --- | --- | --- | --- |
| the | 2 | 3 | 0.000 | 0.000 |
| cat | 1 | 2 | 0.176 | 0.176 |
| mat | 1 | 1 | 0.477 | 0.477 |

`||v|| = √(0.176² + 0.477²) = 0.509`, so the normalized weights are `cat 0.346` and `mat 0.938`: the rare word ends up doing almost all the work, and the common word does none.

Where it leads:

- **Cosine similarity** between TF-IDF rows is the classic document-similarity measure (and the basis of nearest-neighbour retrieval).
- **BM25** is the probabilistic descendant: it keeps IDF but saturates term frequency and normalizes by document length, with `k1` (saturation, usually 1.2 to 2.0) and `b` (length weight, usually 0.75). It is still the default ranking function in search engines.
- **LSA / NMF** factorize the TF-IDF matrix into a few dense components. That is the bridge from sparse counts to dense vectors (topic 301).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="TF-IDF table with three documents. the has tf 2, df 3, idf 0.000, weight 0.000. cat has tf 1, df 2, idf 0.176, weight 0.176. mat has tf 1, df 1, idf 0.477, weight 0.477. The vector norm is 0.509, so normalized weights are cat 0.346 and mat 0.938.">
<text class="h" x="20" y="24">TF-IDF: weight = tf × idf, then normalize</text>
<text class="s m" x="30" y="52">term</text>
<text class="s m" x="130" y="52" text-anchor="middle">tf</text>
<text class="s m" x="200" y="52" text-anchor="middle">df</text>
<text class="s m" x="280" y="52" text-anchor="middle">idf</text>
<text class="s m" x="380" y="52" text-anchor="middle">weight</text>
<text class="mono" x="30" y="82">the</text>
<text class="mono" x="130" y="82" text-anchor="middle">2</text>
<text class="mono" x="200" y="82" text-anchor="middle">3</text>
<text class="mono" x="280" y="82" text-anchor="middle">0.000</text>
<text class="mono" x="380" y="82" text-anchor="middle">0.000</text>
<text class="mono" x="30" y="110">cat</text>
<text class="mono" x="130" y="110" text-anchor="middle">1</text>
<text class="mono" x="200" y="110" text-anchor="middle">2</text>
<text class="mono" x="280" y="110" text-anchor="middle">0.176</text>
<text class="mono" x="380" y="110" text-anchor="middle">0.176</text>
<text class="mono" x="30" y="138">mat</text>
<text class="mono" x="130" y="138" text-anchor="middle">1</text>
<text class="mono" x="200" y="138" text-anchor="middle">1</text>
<text class="mono" x="280" y="138" text-anchor="middle">0.477</text>
<text class="mono" x="380" y="138" text-anchor="middle">0.477</text>
<path class="gr" d="M20,150 H460"/>
<text class="s m" x="20" y="176">N = 3 documents, idf = log10(N/df)</text>
<text class="s" x="20" y="200">‖v‖ = √(0.176² + 0.477²) = 0.509</text>
<text class="s" x="20" y="224">normalized: cat 0.346, mat 0.938</text>
<text class="s m" x="20" y="252">cosine(a, b) = a · b / (‖a‖ ‖b‖) after L2 normalization</text>
</svg>
<figcaption>The three-document example: a term in every document gets weight zero; the term in one document dominates after normalization.</figcaption>
</figure>

## 5. Sparse storage: the zeros are free

A document-term matrix is `D × V` with only a few non-zeros per row. Storing it dense wastes both memory and arithmetic. **CSR (compressed sparse row)** keeps three arrays:

```text
data    = [1, 1, 1, 1, 1, 1, 1, 1, 1]         the nonzero values, row by row
indices = [0, 1, 2, 0, 2, 3, 1, 3, 4]         which column each value belongs to
indptr  = [0, 3, 6, 9]                         row i is data[indptr[i]:indptr[i+1]]
```

The size is `O(nnz)` instead of `O(D × V)`. Concretely: 100,000 documents × 50,000 words is 5 billion cells, 40 GB as float64. If each document has 200 distinct terms, that is 20 million non-zeros: 160 MB of values (plus 80 MB of int32 column indices). scikit-learn's vectorizers return CSR by default for exactly this reason.

Two operations follow from the layout:

- **Dot product** `w · x` only visits non-zeros, so a linear model over TF-IDF costs `O(nnz)` per document, not `O(V)`. This is why linear models on text are fast and fit in memory.
- **Row slicing** is cheap (a contiguous range), while column access is not; that is why some estimators want CSC instead of CSR.

When the vocabulary itself is the bottleneck, the **hashing trick** removes it: hash each token to one of `2^20` columns instead of keeping a dictionary. `HashingVectorizer` is stateless (no `fit`), so it streams; collisions are the price, and a signed hash makes them cancel in expectation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: a three by five document-term matrix with nine nonzero entries. Bottom: its CSR arrays. data holds nine ones, indices holds the column of each, indptr is 0, 3, 6, 9 so row one is the first three entries.">
<text class="h" x="20" y="24">Document-term matrix → CSR</text>
<text class="s m" x="133" y="48" text-anchor="middle">the</text>
<text class="s m" x="179" y="48" text-anchor="middle">cat</text>
<text class="s m" x="225" y="48" text-anchor="middle">sat</text>
<text class="s m" x="271" y="48" text-anchor="middle">dog</text>
<text class="s m" x="317" y="48" text-anchor="middle">and</text>
<text class="s m" x="104" y="71" text-anchor="end">d1</text>
<text class="mono s" x="133" y="71" text-anchor="middle">1</text>
<text class="mono s" x="179" y="71" text-anchor="middle">1</text>
<text class="mono s" x="225" y="71" text-anchor="middle">1</text>
<text class="mono s" x="271" y="71" text-anchor="middle">0</text>
<text class="mono s" x="317" y="71" text-anchor="middle">0</text>
<text class="s m" x="104" y="95" text-anchor="end">d2</text>
<text class="mono s" x="133" y="95" text-anchor="middle">1</text>
<text class="mono s" x="179" y="95" text-anchor="middle">0</text>
<text class="mono s" x="225" y="95" text-anchor="middle">1</text>
<text class="mono s" x="271" y="95" text-anchor="middle">1</text>
<text class="mono s" x="317" y="95" text-anchor="middle">0</text>
<text class="s m" x="104" y="119" text-anchor="end">d3</text>
<text class="mono s" x="133" y="119" text-anchor="middle">0</text>
<text class="mono s" x="179" y="119" text-anchor="middle">1</text>
<text class="mono s" x="225" y="119" text-anchor="middle">0</text>
<text class="mono s" x="271" y="119" text-anchor="middle">1</text>
<text class="mono s" x="317" y="119" text-anchor="middle">1</text>
<text class="s m" x="20" y="150">15 cells, 9 nonzero (60% zero here; real text is over 99%).</text>
<text class="s" x="20" y="180">CSR: three arrays</text>
<text class="s m" x="90" y="205" text-anchor="end">data</text>
<rect class="bx" x="100" y="192" width="34" height="22" rx="3"/><text class="s mono" x="117.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="138" y="192" width="34" height="22" rx="3"/><text class="s mono" x="155.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="176" y="192" width="34" height="22" rx="3"/><text class="s mono" x="193.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="214" y="192" width="34" height="22" rx="3"/><text class="s mono" x="231.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="252" y="192" width="34" height="22" rx="3"/><text class="s mono" x="269.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="290" y="192" width="34" height="22" rx="3"/><text class="s mono" x="307.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="328" y="192" width="34" height="22" rx="3"/><text class="s mono" x="345.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="366" y="192" width="34" height="22" rx="3"/><text class="s mono" x="383.0" y="208.2" text-anchor="middle">1</text>
<rect class="bx" x="404" y="192" width="34" height="22" rx="3"/><text class="s mono" x="421.0" y="208.2" text-anchor="middle">1</text>
<text class="s m" x="90" y="235" text-anchor="end">indices</text>
<rect class="bx" x="100" y="222" width="34" height="22" rx="3"/><text class="s mono" x="117.0" y="238.2" text-anchor="middle">0</text>
<rect class="bx" x="138" y="222" width="34" height="22" rx="3"/><text class="s mono" x="155.0" y="238.2" text-anchor="middle">1</text>
<rect class="bx" x="176" y="222" width="34" height="22" rx="3"/><text class="s mono" x="193.0" y="238.2" text-anchor="middle">2</text>
<rect class="bx" x="214" y="222" width="34" height="22" rx="3"/><text class="s mono" x="231.0" y="238.2" text-anchor="middle">0</text>
<rect class="bx" x="252" y="222" width="34" height="22" rx="3"/><text class="s mono" x="269.0" y="238.2" text-anchor="middle">2</text>
<rect class="bx" x="290" y="222" width="34" height="22" rx="3"/><text class="s mono" x="307.0" y="238.2" text-anchor="middle">3</text>
<rect class="bx" x="328" y="222" width="34" height="22" rx="3"/><text class="s mono" x="345.0" y="238.2" text-anchor="middle">1</text>
<rect class="bx" x="366" y="222" width="34" height="22" rx="3"/><text class="s mono" x="383.0" y="238.2" text-anchor="middle">3</text>
<rect class="bx" x="404" y="222" width="34" height="22" rx="3"/><text class="s mono" x="421.0" y="238.2" text-anchor="middle">4</text>
<text class="s m" x="90" y="265" text-anchor="end">indptr</text>
<rect class="bxa" x="100" y="252" width="60" height="22" rx="3"/><text class="s mono" x="130.0" y="268.2" text-anchor="middle">0</text>
<rect class="bxa" x="170" y="252" width="60" height="22" rx="3"/><text class="s mono" x="200.0" y="268.2" text-anchor="middle">3</text>
<rect class="bxa" x="240" y="252" width="60" height="22" rx="3"/><text class="s mono" x="270.0" y="268.2" text-anchor="middle">6</text>
<rect class="bxa" x="310" y="252" width="60" height="22" rx="3"/><text class="s mono" x="340.0" y="268.2" text-anchor="middle">9</text>
<text class="s m" x="20" y="292">9 values and 9 indices (plus 4 offsets) instead of 15 cells.</text>
</svg>
<figcaption>CSR stores each nonzero once: its value, its column, and a row pointer. Row 2 is just data[3:6].</figcaption>
</figure>

## Where it sits in the lineage

```text
one-hot ──► bag of words ──► n-grams ──► TF-IDF ──► LSA / NMF ──► Word2Vec, GloVe ──► BERT
 identity      counts        local order   weighting    dense topics    static dense      contextual
```

Every representation up to TF-IDF is a sparse vector over an explicit vocabulary. The next topic (301) replaces the vocabulary axis with learned dense dimensions, where "cat" and "dog" can share coordinates. Everything after that is about making those vectors context-dependent (303).

For the prereq: a linear model on these features is `f(x) = w · x + b`. With sparse `x` the sum only runs over the non-zeros, so the weight of each word is literally how much that word pushes the score. That is why TF-IDF + logistic regression is such an interpretable baseline.

## Common traps

- **Fitting the vocabulary or the IDF on all the data** leaks test information. Fit on train, transform test. Unseen words are dropped (or map to `<UNK>`).
- **Stop-word removal can hurt.** "not" is a stop word in some lists, and it flips sentiment. In phrase search, "the" matters.
- **Raw counts favor long documents.** Normalize (L1 or L2) before comparing.
- **N-gram explosion.** `ngram_range=(1, 3)` on a large corpus can produce millions of columns; use `min_df` and `max_features`.
- **Sublinear tf vs raw tf.** Long documents with repeated words need `sublinear_tf`; short texts usually do not care.
- **Smoothing changes the meaning of idf.** scikit-learn's default `smooth_idf=True` never gives a term zero weight; the textbook `log(N/df)` does.
- **Sparse does not mean small.** A 100k × 50k matrix with 20M non-zeros is still hundreds of megabytes; check `nnz`, not shape.

## Recall

1. What is `dot(one_hot("cat"), one_hot("dog"))`, and what does that imply?
2. What information does bag of words keep that one-hot per token does not, and what does it lose?
3. Why do n-grams make the feature matrix wider and what problem does that create for language models?
4. In TF-IDF, why does a word that appears in every document get weight zero?
5. Why store a document-term matrix in CSR instead of a dense array?

<details><summary>Answers</summary>

1. 0. All distinct one-hot vectors are orthogonal, so the representation says nothing about similarity.
2. It keeps multiplicity (a document can have "buy" three times) and represents a whole document at once. It loses word order and syntax.
3. Each n-gram is a new column: about `V^n` possible. Most n-grams are never observed, so counts are zero and n-gram language models need smoothing.
4. `idf = log(N/df)` and `df = N`, so `log 1 = 0`. The term does not discriminate between documents.
5. Only the non-zeros are stored (`nnz` values plus indices), which is `O(nnz)` instead of `O(D × V)`, and dot products only visit the non-zeros.

</details>

## Sources

- Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, ch. 6 "Scoring, term weighting, and the vector space model" (2008). https://nlp.stanford.edu/IR-book/
- Spärck Jones, K. (1972). "A Statistical Interpretation of Term Specificity and Its Application in Retrieval." *Journal of Documentation* 28(1), 11–21. doi:10.1108/eb026526
- Salton, G. & Buckley, C. (1988). "Term-weighting approaches in automatic text retrieval." *Information Processing & Management* 24(5), 513–523. doi:10.1016/0306-4573(88)90021-0
- scikit-learn, "Feature extraction", §8.2.3 Text feature extraction. https://scikit-learn.org/stable/modules/feature_extraction.html
- Shannon, C. E. (1951). "Prediction and entropy of printed English." *Bell System Technical Journal* 30(1), 50–64.
- Jurafsky, D. & Martin, J. H. *Speech and Language Processing*, 3rd ed., ch. 3 "N-gram Language Models". https://web.stanford.edu/~jurafsky/slp3/
- Harris, Z. (1954). "Distributional Structure." *Word* 10(2–3), 146–162.
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley.
- Robertson, S. & Zaragoza, H. (2009). "The Probabilistic Relevance Framework: BM25 and Beyond." *Foundations and Trends in Information Retrieval* 3(4), 333–389.
- Weinberger, K. et al. (2009). "Feature hashing for large scale multitask learning." ICML.
- Chen, S. F. & Goodman, J. (1999). "An empirical study of smoothing techniques for language modeling." *Computer Speech & Language* 13(4), 359–394.
