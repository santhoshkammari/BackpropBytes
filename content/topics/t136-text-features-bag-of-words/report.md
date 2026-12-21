# 136 — Text features (bag-of-words baseline)

**Part:** 04 Classical Machine Learning > Data Preparation & Feature Engineering > Text features (bag-of-words baseline)
**Status:** done
**Started:** 2026-12-21
**Method:** Read the existing text-pipeline long read → primary docs (scikit-learn, IR book, SLP3) → point notes → grow report

## What we are looking at

Models cannot read strings. Text features turn a corpus of documents into a numeric matrix: one row per document, one column per feature, where a feature is a word, a word pair, a character sequence, or a hand-written regex count. The default is the **bag of words** (BoW): build a vocabulary of tokens seen in the training corpus, then count how often each token occurs in each document. Word order is thrown away; only presence and multiplicity survive.

The BoW matrix feeds a linear classifier (Naive Bayes, logistic regression, linear SVM), a clustering, or a similarity search. It is fast, CPU-only, interpretable, and hard to beat on topical tasks with a few thousand labeled documents. That is why it is the baseline every text project should run before reaching for embeddings. It is also the foundation the rest of NLP builds on: a transformer starts by mapping text to token IDs, and its attention fixes exactly what BoW cannot represent.

## The document-term matrix

The document-term matrix (DTM) is the BoW matrix: rows are documents, columns are terms from the vocabulary, and cell (d, t) is the count of term t in document d. Its shape is `(n_documents, n_vocabulary)`.

|  | cat | dog | ran | sat | the |
|---|---:|---:|---:|---:|---:|
| d1: the cat sat | 1 | 0 | 0 | 1 | 1 |
| d2: the dog sat | 0 | 1 | 0 | 1 | 1 |
| d3: the cat ran | 1 | 0 | 1 | 0 | 1 |

Two properties matter:

- **It is sparse.** A short document uses a tiny slice of the vocabulary. scikit-learn's docs give the scale: 10,000 short emails might have 100,000 distinct words in total while each email uses 100-1,000 of them, so "typically more than 99%" of the cells are zero. Store it as CSR (one row per document), never as a dense array; see topic 29 (SciPy).
- **The columns are learned, not given.** The vocabulary is fitted on the training corpus. A word in the test set that was never seen in training has no column and is silently dropped (or mapped to a special OOV token if you add one). That is why `fit` belongs on train only and `transform` on everything else.

`CountVectorizer` builds this matrix; `binary=True` collapses counts to 0/1 presence, which is the right choice for very short texts and for Bernoulli NB.

## Vocabulary growth

The vocabulary is not fixed: every new document can introduce new terms. Two empirical laws describe how it grows.

- **Heaps' law:** the number of types M grows as a power of the number of tokens T, `M = k·T^b`, with `30 ≤ k ≤ 100` and `b ≈ 0.5` (Manning, Raghavan and Schütze, *Introduction to Information Retrieval*). Square-root-like growth means 10× more text still gives only about 3× more distinct words. The vocabulary never closes.
- **Zipf's law:** the frequency of the word at rank i is roughly proportional to `1/i` (Zipf, *Human Behavior and the Principle of Least Effort*, 1949; modern review: Piantadosi 2014). A few words dominate the token stream; the vast majority of types are rare.

Together they mean a long tail of **hapax legomena** (words seen once). A term seen once in training cannot be told apart from noise, and a term seen once per document carries little information. This is why every practical pipeline prunes the vocabulary:

- `min_df` drops terms that appear in fewer than k documents (or fewer than a fraction of documents).
- `max_df` drops terms that appear in more than k documents (or more than a fraction) - this is how you remove corpus-specific stop words.
- `max_features` keeps only the k most frequent terms.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A curve of vocabulary size against corpus size: 1 million tokens give about 100 thousand word types, 10 million give about 316 thousand, 100 million give about 1 million. The curve keeps rising but flattens.">
<text class="h" x="20" y="22">Vocabulary growth (Heaps' law)</text>
<path class="ln" d="M60,210 H430"/>
<path class="ln" d="M60,210 V50"/>
<text class="s m" x="56" y="214" text-anchor="end">0</text>
<text class="s m" x="56" y="170" text-anchor="end">250k</text>
<text class="s m" x="56" y="130" text-anchor="end">500k</text>
<text class="s m" x="56" y="90" text-anchor="end">750k</text>
<text class="s m" x="56" y="54" text-anchor="end">1M</text>
<text class="s m" x="60" y="228" text-anchor="middle">0</text>
<text class="s m" x="152" y="228" text-anchor="middle">25M</text>
<text class="s m" x="245" y="228" text-anchor="middle">50M</text>
<text class="s m" x="338" y="228" text-anchor="middle">75M</text>
<text class="s m" x="430" y="228" text-anchor="middle">100M</text>
<text class="s m" x="245" y="248" text-anchor="middle">tokens in the corpus (millions)</text>
<polyline class="la" points="60,210 75,178 93,162 119,146 152,130 193,114 241,98 297,82 360,66 430,50"/>
<circle class="fa" cx="60" cy="210" r="3"/>
<circle class="fa" cx="152" cy="130" r="3"/>
<circle class="fa" cx="430" cy="50" r="3"/>
<text class="s" x="160" y="116">10M tokens → ~316k types</text>
<text class="s" x="424" y="38" text-anchor="end">100M → ~1M types</text>
<text class="s m" x="70" y="60">types grow like T^0.5</text>
</svg>
<figcaption>Doubling the corpus does not double the vocabulary: it grows like a square root, so the tail of rare words never ends.</figcaption>
</figure>

## Term counts are a rough first draft

Raw counts have well-known problems:

1. **Length bias.** A 1,000-word document has larger counts than a 20-word one everywhere. Without normalization, long documents dominate distances and margins.
2. **Common words dominate.** "the" is the most frequent token and carries almost no class information. Raw counts spend most of the vector's length on it.
3. **No word order.** "dog bites man" and "man bites dog" are the same vector. "not good" contains "good". Negation and phrases are invisible.
4. **No semantics.** "car" and "automobile" are different columns; "bank" (river) and "bank" (money) share one. Synonymy and polysemy are both mishandled.
5. **Extreme dimensionality.** Vocabularies in the 10^5-10^6 range give wide, sparse rows; models need regularization, and memory is a real constraint.
6. **Rare-term noise.** Many columns are singletons that only memorize one document.

The fixes, in order: normalize (or use tf-idf), prune, add n-grams and character features, and finally move to embeddings when semantics are the bottleneck.

## TF-IDF

TF-IDF is the standard weighting: term frequency times inverse document frequency.

```
tfidf(t, d) = tf(t, d) × idf(t)
idf(t) = log(N / df(t))          # N documents, df(t) = documents containing t
```

The tf part rewards repetition; the idf part punishes terms that are everywhere. A word in every document gets idf 0 and vanishes from the representation; a word in one document out of a million gets a large weight. The intuition: a term's value comes from how much it narrows down which document you are looking at.

**Why document frequency, not collection frequency?** The IR book's argument: it is document discrimination we care about, and collection frequency can be skewed by one document repeating a term a thousand times. df counts each document once, so it measures how widespread a term is, not how verbose one author is. Karen Spärck Jones formalized this as term specificity (Spärck Jones 1972, *A statistical interpretation of term specificity and its application in retrieval*, Journal of Documentation 28(1)); Salton and Buckley surveyed the weighting family (1988, *Term-weighting approaches in automatic text retrieval*, Information Processing and Management 24(5)).

**Variants** (SMART notation `ddd.qqq`: tf letter, df letter, normalization letter):

| tf | meaning | df | meaning |
|---|---|---|---|
| n | raw count | n | none |
| l | `1 + log(tf)` (sublinear) | t | idf |
| a | `0.5 + 0.5·tf/max(tf)` | p | probabilistic idf |
| b | binary | | |

Normalization is usually cosine (`l2`): divide each vector by its Euclidean norm, so document length stops mattering and the dot product becomes cosine similarity.

**scikit-learn's default is not the textbook formula.** With `smooth_idf=True` (the default):

```
idf(t) = log((1 + n) / (1 + df(t))) + 1
```

The smoothing avoids a division by zero for unseen terms, and the final +1 keeps terms with idf 0 from being ignored entirely (scikit-learn docs). Then `TfidfVectorizer` l2-normalizes by default. With `smooth_idf=False` the formula is `log(n / df) + 1`. Set `sublinear_tf=True` to use `1 + log(tf)` instead of raw tf; it usually helps on long documents.

Worked example on the 3-document table, N = 3: `the` has df 3 → log(3/3) = 0; `cat` and `sat` have df 2 → log(3/2) ≈ 0.41; `dog` and `ran` have df 1 → log(3) ≈ 1.10. "the" disappears, the discriminating words keep weight.

**Leakage warning:** `idf_` and `vocabulary_` are learned state. Fit on train, transform dev/test. Fitting the vectorizer on all documents leaks test-set statistics into training and inflates scores.

BM25 is the IR evolution of the same idea: it saturates tf and normalizes by document length, and it is still the standard lexical retriever.

## N-grams

A word n-gram is a sequence of n consecutive tokens. Bigrams ("not good", "new york") restore local order that unigrams lose; trigrams add a little more context. scikit-learn's `ngram_range=(1, 2)` keeps unigrams and bigrams together, which is the usual default.

- A document of L tokens has `L - n + 1` n-grams of size n (before deduplication).
- The possible vocabulary is `V^n`, so bigrams explode and most occur once. Prune hard (`min_df=2` or 3) or the matrix becomes mostly singleton columns.
- n-grams also have a language-modeling meaning: an n-gram model predicts the next token from the previous n-1 (Shannon 1948 approximated English with n-gram tables; Markov chains give the formal frame). As features, the same counts are just extra columns.
- Cost: more memory, slower fit, less sharing across documents. Benefit: phrase-level signals unigrams cannot express.

## Character features

Character n-grams slice the text into overlapping character sequences: "cat" with n=3 gives "cat" (and with boundaries, " ca", "at "). They are the robust branch of the family:

- They survive typos, OCR errors, inflection, and stemming decisions: "connect", "connected", "connection" share pieces.
- They work for hashtags, URLs, short texts, and languages without spaces.
- They handle morphology and unknown words, which word tokens cannot.
- The cost is many more distinct features, and they are less interpretable.

scikit-learn offers `analyzer="char"` (n-grams across spaces) and `analyzer="char_wb"` (n-grams inside word boundaries only, padding each word with spaces). `char_wb` is usually the better default for text classification: it does not create n-grams that straddle two words. Its docs make the case: for documents `["words", "wprds"]`, word BoW sees two completely different documents, while character 2-grams match 4 out of 8 features. Cavnar and Trenkle used character n-grams for text categorization and language identification, reporting 99.8% accuracy on Usenet articles written in different languages (1994, *N-Gram-Based Text Categorization*).

Typical range: `(3, 5)` with `min_df=2`, combined with word features via `FeatureUnion` or `ColumnTransformer`.

## Regex extraction

Not every feature is a token. Regexes turn text into small dense signals BoW cannot see: counts of URLs, emails, digits, uppercase words, exclamation marks, hashtags, mentions, money amounts, dates. They are cheap, interpretable, and useful when labeled data is tiny.

```python
import re
URL = re.compile(r"https?://\S+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
def dense(text):
    words = text.split()
    return [len(text), len(words),
            len(URL.findall(text)), len(EMAIL.findall(text)),
            sum(c.isdigit() for c in text),
            text.count("!"),
            sum(w.isupper() for w in words)]
```

Notes:
- Compile patterns once; use raw strings (`r"..."`), `\b`, `\d`, `\w`, and character classes (Python `re` docs: https://docs.python.org/3/library/re.html).
- `findall` returns strings (or tuples when there are groups); `finditer` gives match objects with `.group()` and spans.
- Regex is a per-character cost on every document; avoid nested quantifiers that can backtrack catastrophically on long strings.
- Stack these columns beside the sparse BoW matrix (`hstack` / `FeatureUnion`) and scale them; they are dense and on a different scale.

This is also how you extract structure for log parsing, spam filtering (URLs, ALL CAPS, "free"), and lightweight entity features without a model.

## CountVectorizer and TfidfVectorizer

`CountVectorizer` is the reference implementation of "tokenize, lowercase, build vocabulary, count". Its important defaults:

| parameter | default | effect |
|---|---|---|
| `lowercase` | True | case folding before tokenizing |
| `analyzer` | `"word"` | or `"char"`, `"char_wb"`, callable |
| `ngram_range` | `(1, 1)` | set `(1, 2)` for bigrams |
| `stop_words` | None | `"english"` uses its built-in list (prefer `max_df` for corpus-specific stops) |
| `min_df` / `max_df` | 1 / 1.0 | prune rare / too common terms (int = count, float = fraction) |
| `max_features` | None | keep top-k by frequency |
| `binary` | False | presence instead of counts |
| `dtype` | int64 | float32 saves memory |

`token_pattern` defaults to `r"(?u)\b\w\w+\b"`: tokens of two or more word characters, so single letters and pure punctuation are dropped.

The output is a scipy CSR matrix. `vectorizer.vocabulary_` maps term → column, and `get_feature_names_out()` maps back.

`TfidfVectorizer` = `CountVectorizer` + `TfidfTransformer`, with `norm="l2"`, `use_idf=True`, `smooth_idf=True`, `sublinear_tf=False`. Put it in a `Pipeline` so the vocabulary never sees the test data:

```python
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                   max_df=0.9, sublinear_tf=True),
                    LinearSVC())
clf.fit(train_text, y_train)
```

## HashingVectorizer

Hashing replaces the vocabulary dictionary with a hash function: `column = h(token) % n_features`. No term list is stored, so the vectorizer is stateless.

- Default `n_features = 2**20` (about 1M columns), signed hashing on (`alternate_sign=True`), l2 norm.
- Pros (from the docs): very low memory, fast to pickle, usable in streaming/`partial_fit` and parallel pipelines because there is no learned state.
- Cons: distinct tokens can collide in the same column, and you cannot invert a column back to a word - no `vocabulary_`, no `get_feature_names_out`.
- Signed hashing (the "hashing trick", Weinberger et al. 2009, *Feature hashing for large scale multitask learning*, ICML) makes colliding counts cancel rather than always add, which keeps the dot product unbiased.
- It applies no idf. Chain it with `TfidfTransformer` if you want tf-idf weights.
- The hash is deterministic (murmurhash3), unlike Python's salted `hash()`.

Use it when the corpus is too large or too stream-like for an in-memory vocabulary; otherwise `TfidfVectorizer` is easier to inspect.

## TruncatedSVD and LSA

Latent Semantic Analysis (LSA, also called LSI in IR) compresses the DTM to a small dense space with the truncated SVD:

```
X (docs × terms) ≈ U_k Σ_k V_kᵀ      k << min(docs, terms)
doc vector = row of U_k Σ_k         term vector = row of V_k
```

The k largest singular values keep the directions with most variance/co-occurrence. Documents that share no exact word can still be close if they use words that co-occur across the corpus - the classic example is "car" and "automobile" ending up near each other. Deerwester et al. introduced it for indexing (1990, *Indexing by latent semantic analysis*, JASIS 41(6)); the IR book covers it as LSI (chapter 18).

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A wide sparse tf-idf matrix with documents as rows and 50,000 terms as columns is compressed by SVD into a narrow dense matrix with documents as rows and 100 to 300 components as columns.">
<text class="h" x="20" y="22">LSA: compress with SVD</text>
<text class="s m" x="122" y="46" text-anchor="middle">tf-idf X</text>
<rect class="bx" x="24" y="56" width="196" height="110"/>
<rect class="fa" x="40" y="70" width="12" height="12"/>
<rect class="fa" x="80" y="92" width="12" height="12"/>
<rect class="fa" x="112" y="72" width="12" height="12"/>
<rect class="fa" x="150" y="100" width="12" height="12"/>
<rect class="fa" x="62" y="128" width="12" height="12"/>
<rect class="fa" x="100" y="140" width="12" height="12"/>
<rect class="fa" x="170" y="120" width="12" height="12"/>
<rect class="fa" x="190" y="80" width="12" height="12"/>
<rect class="fa" x="130" y="110" width="12" height="12"/>
<rect class="fa" x="46" y="150" width="12" height="12"/>
<text class="s m" x="122" y="186" text-anchor="middle">documents × 50,000 terms</text>
<text class="s m" x="122" y="204" text-anchor="middle">sparse, mostly zeros</text>
<defs><marker id="p136la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="la" d="M232,111 H286" marker-end="url(#p136la)"/>
<text class="s m" x="259" y="100" text-anchor="middle">SVD</text>
<text class="s m" x="344" y="46" text-anchor="middle">k components</text>
<rect class="bxa" x="300" y="66" width="30" height="18"/>
<rect class="bxa" x="330" y="66" width="30" height="18"/>
<rect class="bxa" x="360" y="66" width="30" height="18"/>
<rect class="bxa" x="300" y="84" width="30" height="18"/>
<rect class="bxa" x="330" y="84" width="30" height="18"/>
<rect class="bxa" x="360" y="84" width="30" height="18"/>
<rect class="bxa" x="300" y="102" width="30" height="18"/>
<rect class="bxa" x="330" y="102" width="30" height="18"/>
<rect class="bxa" x="360" y="102" width="30" height="18"/>
<rect class="bxa" x="300" y="120" width="30" height="18"/>
<rect class="bxa" x="330" y="120" width="30" height="18"/>
<rect class="bxa" x="360" y="120" width="30" height="18"/>
<rect class="bxa" x="300" y="138" width="30" height="18"/>
<rect class="bxa" x="330" y="138" width="30" height="18"/>
<rect class="bxa" x="360" y="138" width="30" height="18"/>
<text class="s m" x="344" y="186" text-anchor="middle">documents × k</text>
<text class="s m" x="344" y="204" text-anchor="middle">dense, k = 100–300</text>
</svg>
<figcaption>The term-document matrix keeps only the k strongest singular directions, turning 50,000 sparse columns into a few hundred dense ones.</figcaption>
</figure>

Practical points:
- Feed it l2-normalized tf-idf, not raw counts.
- k is typically in the low hundreds (100-300) for text collections; it is a hyperparameter tuned by downstream score, not by explained variance alone.
- scikit-learn's `TruncatedSVD` does not center the data (unlike PCA), so it accepts sparse input directly.
- LSA is not a topic model: components are linear combinations with mixed signs, not clean topics; NMF or LDA give non-negative/probabilistic topics.
- It can help similarity, clustering, and visualization; for classification, raw tf-idf with a linear model often wins - always compare.
- For documents, `TruncatedSVD(n_components=100).fit_transform(X_tfidf)` is the usual one-liner.

## The text baseline recipe

Order matters, and the baseline should be reproducible in a few minutes:

1. **Split first** (train/dev/test or CV folds). Never fit anything text-related before this.
2. **Measure the dumb baseline** (majority class / class prior). If the model cannot beat it, stop.
3. **Start with tf-idf words**: `TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, strip_accents="unicode")`.
4. **Add a linear model**: `LinearSVC` or `LogisticRegression` (multinomial NB is the classic fast baseline; Complement NB often beats it on imbalanced text).
5. **Cross-validate** on train with macro-F1 (or the metric the task cares about), tuning only a couple of knobs (C, min_df, ngram_range).
6. **Add character n-grams** `char_wb (3,5)` via `FeatureUnion` if the text has typos, morphology, or short strings.
7. **Error analysis**: read misclassified documents and the top positive/negative coefficients (`coef_` dotted with idf). That tells you whether the next gain is more data, better labels, regex features, or a semantic model.
8. **Only then** try embeddings/transformers, and compare on the same split. If the baseline is 0.92 macro-F1 and the embedding gets 0.90, the baseline wins.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Six ordered steps: split the data, fit the vectorizer on train, transform every split, fit a linear classifier, cross-validate macro-F1, then do error analysis.">
<text class="h" x="20" y="22">The text baseline, in order</text>
<rect class="bx" x="30" y="40" width="230" height="30" rx="4"/>
<text class="s mono" x="145" y="60" text-anchor="middle">1. split train / dev / test</text>
<text class="s m" x="275" y="60">first, always</text>
<rect class="bx" x="30" y="84" width="230" height="30" rx="4"/>
<text class="s mono" x="145" y="104" text-anchor="middle">2. fit TfidfVectorizer on train</text>
<text class="s m" x="275" y="104">ngram_range=(1,2), min_df=2</text>
<rect class="bx" x="30" y="128" width="230" height="30" rx="4"/>
<text class="s mono" x="145" y="148" text-anchor="middle">3. transform every split</text>
<text class="s m" x="275" y="148">same vocabulary everywhere</text>
<rect class="bx" x="30" y="172" width="230" height="30" rx="4"/>
<text class="s mono" x="145" y="192" text-anchor="middle">4. fit LinearSVC</text>
<text class="s m" x="275" y="192">class_weight if imbalanced</text>
<rect class="bx" x="30" y="216" width="230" height="30" rx="4"/>
<text class="s mono" x="145" y="236" text-anchor="middle">5. cross-validate macro-F1</text>
<text class="s m" x="275" y="236">tune C, try ComplementNB</text>
<rect class="bx" x="30" y="260" width="230" height="30" rx="4"/>
<text class="s mono" x="145" y="280" text-anchor="middle">6. error analysis</text>
<text class="s m" x="275" y="280">then chars or embeddings</text>
<path class="ln" d="M145,70 V84"/>
<path class="ln" d="M145,114 V128"/>
<path class="ln" d="M145,158 V172"/>
<path class="ln" d="M145,202 V216"/>
<path class="ln" d="M145,246 V260"/>
</svg>
<figcaption>The vectorizer is fitted once, on train, and reused; every later step is measured on the same split.</figcaption>
</figure>

Two rules keep this honest: the vectorizer lives inside the pipeline (no leakage), and the same split and metric are used for every model you compare.

## Relationship to the lane

- Previous: 135 categorical encoding - the same idea (map categories to columns) for a handful of values instead of a whole vocabulary.
- Next: 137 creating features - ratios, interactions, and the general feature-engineering mindset; 139 preprocessing pipelines puts the vectorizer in a `ColumnTransformer`.
- Long read: `content/book/ch11/01-text-pipeline-from-raw-text-to-features.md` covers the practical preprocessing chain (normalize, tokenize, stop words, stem, BoW, tf-idf) with a spam example.
- Where it stops: semantics. "The film was not good" and "the film was good" share most tokens. That gap is exactly what embeddings and attention close (topic 10, NLP).

## Sources

- scikit-learn, *Feature extraction* (text): https://scikit-learn.org/stable/modules/feature_extraction.html
- scikit-learn, `CountVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html
- scikit-learn, `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- scikit-learn, `HashingVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.HashingVectorizer.html
- scikit-learn, `TruncatedSVD`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- Manning, Raghavan and Schütze, *Introduction to Information Retrieval* (2008): https://nlp.stanford.edu/IR-book/
- Jurafsky and Martin, *Speech and Language Processing*, 3rd ed. draft: https://web.stanford.edu/~jurafsky/slp3/
- Spärck Jones (1972), *A statistical interpretation of term specificity and its application in retrieval*: https://www.emerald.com/jd/article/28/1/11/196227/
- Salton and Buckley (1988), *Term-weighting approaches in automatic text retrieval*: https://doi.org/10.1016/0306-4573(88)90021-0
- Piantadosi (2014), *Zipf's word frequency law in natural language: a critical review and future directions*: https://link.springer.com/article/10.3758/s13423-014-0585-6
- Shannon (1948), *A Mathematical Theory of Communication*: https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf
- Deerwester et al. (1990), *Indexing by latent semantic analysis*: https://doi.org/10.1002/asi.4630410607
- Weinberger et al. (2009), *Feature hashing for large scale multitask learning*: https://doi.org/10.1145/1553374.1553516
- Cavnar and Trenkle (1994), *N-Gram-Based Text Categorization*: https://dsacl3-2019.github.io/materials/CavnarTrenkle.pdf
- Python `re` documentation: https://docs.python.org/3/library/re.html
