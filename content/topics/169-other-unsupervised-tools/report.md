# 169 — Other unsupervised tools

**Part:** 04 Classical Machine Learning > Unsupervised & Representation Learning > Other unsupervised tools
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## What this topic covers

Four tools that sit outside the clustering / dimensionality-reduction / anomaly-detection lines but keep showing up in interviews, old codebases and meetings:

- **Association rules** — find "if X then Y" patterns in basket data.
- **Topic modeling** — discover themes in a text corpus with no labels.
- **Semi-supervised learning** — use a mountain of unlabeled data with a handful of labels.
- A cross-reference to the NLP treatment of topic modeling: `↪ 10 NLP › Topic Modeling`.

Each one has a clean central idea and an honest set of failure modes. The failure modes are usually the interesting part.

## 1. Association rules

### The setup

Market-basket data: `n` transactions, each a set of items. An **itemset** is a set of items. A **rule** is `X → Y`, where X (antecedent) and Y (consequent) are disjoint non-empty itemsets. The game is to find rules that hold often and hold *more often than chance*.

The classic algorithm family comes from Agrawal & Srikant's Apriori paper (VLDB 1994: https://www.vldb.org/conf/1994/P487.PDF), which framed the problem as finding all rules above a minimum support and minimum confidence.

### The metrics (this is where interviews live)

For a rule `X → Y`:

| metric | formula | reads as |
|---|---|---|
| support | `s(X∪Y) = count(X∪Y) / n` | how common is the pattern |
| confidence | `c = s(X∪Y) / s(X) = P(Y \| X)` | how often Y follows X |
| lift | `c / s(Y) = s(XY) / (s(X)s(Y))` | how much more than chance |
| leverage | `s(XY) − s(X)s(Y)` | excess co-occurrence, in probability units |
| conviction | `(1 − s(Y)) / (1 − c)` | how much rarer mistakes are than under independence |

What each one is for:

- **Support** filters out trivia. A rule with 100% confidence on three baskets is still useless for the business. It also controls the runtime: lower support → many more itemsets.
- **Confidence** is the number everyone quotes, and it is the one that misleads. It ignores the base rate of Y.
- **Lift** is the fix: `lift = 1` means X and Y are independent, `> 1` means positive association, `< 1` means they avoid each other. It is a ratio, not a difference.
- **Leverage** is the absolute version: how many probability points of co-occurrence above independence. It is symmetric and small for rare items.
- **Conviction** goes to infinity for a perfect rule (confidence 1). At 1 the rule makes no difference over independence.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Ten baskets: 3 hold diapers and beer, 1 diapers only, 2 beer only, 4 neither. Diapers appear in 4 baskets and beer in 5. Support is 0.30, confidence is 3 of 4 = 0.75, lift is 0.75 divided by 0.50 = 1.5, and leverage is 0.30 minus 0.20 = 0.10.">
<text class="h" x="20" y="24">Rule: diapers → beer, 10 baskets</text>
<text class="s m" x="20" y="48">basket</text>
<text class="s m" x="190" y="48" text-anchor="end">count</text>
<line class="gr" x1="20" y1="58" x2="200" y2="58"/>
<text class="s" x="20" y="80">diapers + beer</text>
<text class="s mono" x="190" y="80" text-anchor="end">3</text>
<line class="gr" x1="20" y1="90" x2="200" y2="90"/>
<text class="s" x="20" y="112">diapers only</text>
<text class="s mono" x="190" y="112" text-anchor="end">1</text>
<line class="gr" x1="20" y1="122" x2="200" y2="122"/>
<text class="s" x="20" y="144">beer only</text>
<text class="s mono" x="190" y="144" text-anchor="end">2</text>
<line class="gr" x1="20" y1="154" x2="200" y2="154"/>
<text class="s" x="20" y="176">neither</text>
<text class="s mono" x="190" y="176" text-anchor="end">4</text>
<line class="gr" x1="20" y1="186" x2="200" y2="186"/>
<text class="s m" x="20" y="208">diapers = 4, beer = 5</text>
<rect class="bx" x="230" y="34" width="250" height="40"/>
<text class="s mono" x="244" y="59">support = P(D∩B) = 0.30</text>
<rect class="bx" x="230" y="82" width="250" height="40"/>
<text class="s mono" x="244" y="107">confidence = P(B|D) = 0.75</text>
<rect class="bx" x="230" y="130" width="250" height="40"/>
<text class="s mono" x="244" y="155">lift = conf / P(B) = 1.5</text>
<rect class="bx" x="230" y="178" width="250" height="40"/>
<text class="s mono" x="244" y="203">leverage = 0.30 − 0.20 = 0.10</text>
<text class="s wa" x="20" y="252">75% confidence sounds strong, but beer is in half the baskets.</text>
<text class="s ok" x="20" y="274">lift 1.5: only 1.5× better than guessing beer at random.</text>
<text class="s m" x="20" y="296">lift = 1 means independent; lift &lt; 1 means they avoid each other.</text>
</svg>
<figcaption>Confidence ignores how common the consequent is; lift divides it out.</figcaption>
</figure>

### Finding frequent itemsets

Counting every itemset is hopeless: `m` items give `2^m` itemsets. The escape is the **downward-closure** (anti-monotonicity) property:

> If an itemset is frequent, every subset is frequent. Equivalently: if a set is infrequent, every superset is infrequent.

So you can grow sets level by level and throw away the descendants of anything that failed.

- **Apriori** (Agrawal & Srikant 1994): count 1-itemsets, keep frequent ones, join them into candidate pairs, prune pairs with an infrequent subset, count by scanning the database, repeat for triples, etc. Simple and exact, but it needs one database pass per level and the candidate set can explode on dense data.
- **Eclat** (Zaki et al., 1997; Zaki et al., IEEE TKDE 2000: https://cs.rpi.edu/~zaki/PaperDir/SPAA97.pdf): flip the data to vertical form, item → transaction ids. Support is just the size of a tid-list intersection, and depth-first search over equivalence classes avoids repeated scans.
- **FP-Growth** (Han, Pei & Yin, SIGMOD 2000: https://doi.org/10.1145/342009.335372): two passes over the data build an **FP-tree** (transactions share prefixes, header table links equal items). Then mine recursively: for each item, take its conditional pattern base and build a conditional FP-tree. No candidate generation at all, usually much faster than Apriori. The price is memory: the tree has to fit, or it is split.

<figure class="dg">
<svg viewBox="0 0 500 310" role="img" aria-label="Level 1 counts are A 6, B 5, C 2, D 1 with minimum support 2, so D is dropped. Pair candidates are AB, AC, AD, BC, BD, CD, but AD, BD and CD are never counted because D is infrequent. Counting the rest keeps AB 4, AC 2 and BC 2, and then ABC 2.">
<defs><marker id="t169d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Apriori: a rare item prunes its whole subtree</text>
<text class="s m" x="20" y="48">count 1-itemsets</text>
<rect class="bx" x="20" y="58" width="110" height="28"/>
<text class="s mono" x="32" y="77">A</text>
<text class="s mono" x="118" y="77" text-anchor="end">6</text>
<rect class="bx" x="20" y="94" width="110" height="28"/>
<text class="s mono" x="32" y="113">B</text>
<text class="s mono" x="118" y="113" text-anchor="end">5</text>
<rect class="bx" x="20" y="130" width="110" height="28"/>
<text class="s mono" x="32" y="149">C</text>
<text class="s mono" x="118" y="149" text-anchor="end">2</text>
<rect class="bxw" x="20" y="166" width="110" height="28"/>
<text class="s mono" x="32" y="185">D</text>
<text class="s mono" x="118" y="185" text-anchor="end">1</text>
<line class="la" x1="134" y1="124" x2="170" y2="124" marker-end="url(#t169d2a)"/>
<text class="s m" x="152" y="114" text-anchor="middle">join</text>
<text class="s m" x="180" y="48">pair candidates</text>
<rect class="bx" x="180" y="58" width="120" height="28"/>
<text class="s mono" x="192" y="77">AB</text>
<rect class="bx" x="180" y="94" width="120" height="28"/>
<text class="s mono" x="192" y="113">AC</text>
<rect class="bxw dash" x="180" y="130" width="120" height="28"/>
<text class="s mono m" x="192" y="149">AD</text>
<text class="s wa" x="288" y="149" text-anchor="end">skip</text>
<rect class="bx" x="180" y="166" width="120" height="28"/>
<text class="s mono" x="192" y="185">BC</text>
<rect class="bxw dash" x="180" y="202" width="120" height="28"/>
<text class="s mono m" x="192" y="221">BD</text>
<text class="s wa" x="288" y="221" text-anchor="end">skip</text>
<rect class="bxw dash" x="180" y="238" width="120" height="28"/>
<text class="s mono m" x="192" y="257">CD</text>
<text class="s wa" x="288" y="257" text-anchor="end">skip</text>
<line class="la" x1="304" y1="148" x2="340" y2="148" marker-end="url(#t169d2a)"/>
<text class="s m" x="322" y="138" text-anchor="middle">count</text>
<text class="s m" x="350" y="48">frequent itemsets</text>
<rect class="bxo" x="350" y="58" width="120" height="28"/>
<text class="s mono" x="362" y="77">AB</text>
<text class="s mono" x="458" y="77" text-anchor="end">4</text>
<rect class="bxo" x="350" y="94" width="120" height="28"/>
<text class="s mono" x="362" y="113">AC</text>
<text class="s mono" x="458" y="113" text-anchor="end">2</text>
<rect class="bxo" x="350" y="130" width="120" height="28"/>
<text class="s mono" x="362" y="149">BC</text>
<text class="s mono" x="458" y="149" text-anchor="end">2</text>
<text class="s m" x="350" y="180">join all three ↓</text>
<rect class="bxo" x="350" y="192" width="120" height="28"/>
<text class="s mono" x="362" y="211">ABC</text>
<text class="s mono" x="458" y="211" text-anchor="end">2</text>
<text class="s m" x="350" y="244">no new candidates</text>
<text class="s m" x="350" y="262">→ stop</text>
<text class="s" x="20" y="292">min_support = 2 of 10 baskets. Every superset of D is infrequent too.</text>
</svg>
<figcaption>Downward closure: D has count 1, so AD, BD, CD and every larger set holding D is never counted.</figcaption>
</figure>

### From itemsets to rules

For every frequent itemset `Z` of size `k`, each non-empty proper subset `X ⊂ Z` gives a rule `X → Z \ X`. That is `2^k − 2` rules per itemset, so a 10-item set alone yields 1022 rules. Keep the ones above minimum confidence (and usually above minimum lift), otherwise you drown.

Two useful reductions on the itemset side:

- **Closed** frequent itemsets: no superset has the same support. They keep all the support information.
- **Maximal** frequent itemsets: no frequent superset at all. Much smaller, but they lose the support of the subsets.

### "Beer and diapers"

The legend: Walmart found men buying diapers also bought beer, so it moved the beer next to the diapers, and sales exploded.

What is actually documented:

- The analysis was real, and it happened in **1992** at **Osco Drug** in the Chicago area, by the retail consulting group of **NCR** led by Thomas Blischok. It predated commercial association-rule software; his team wrote SQL queries for affinities they suspected (Tom Fawcett's forwarded account: https://www.kdnuggets.com/news/2000/n13/23i.html).
- Beer and diapers did show up as a pair, and the finding was that they were bought together in the early evening.
- The shelves were **not** moved, and Walmart was not the store. That part is folklore (The Register: https://www.theregister.com/2006/08/15/beer_diapers; DSS Resources: https://www.dssresources.com/newsletters/66.php).

Why the story survives: it is memorable, and it is a perfect illustration of lift. Beer is bought by lots of people anyway; the interesting number is not the confidence of `diapers → beer` but the lift.

### Practical notes

- Rules grow quadratically in the number of frequent items; always filter by support first, then confidence/lift.
- Rare items produce spectacular confidence on almost no support. Read both numbers, always.
- Continuous features must be discretized first; association rules want items.
- Modern recommenders use matrix factorization, embeddings and two-tower models. Association rules still earn their keep in retail affinity analysis, cross-sell, fraud pattern screens, and interview questions.

## 2. Topic modeling

### The problem

A corpus of documents, no labels. Find `K` topics, where a topic is a distribution over words, and describe each document as a mixture of topics. It is unsupervised, but the output is meant to be read by a human, which makes evaluation unusually awkward.

### pLSA

Hofmann's probabilistic LSI (SIGIR 1999: https://arxiv.org/abs/1301.6705) models `P(w | d) = Σ_z P(w | z) P(z | d)`. Documents are mixtures of topics, each word is drawn from a topic.

Two weaknesses: `P(z | d)` is a parameter per document, so the parameter count grows with the corpus and the model does not generalize to unseen documents; and without priors it overfits the training documents.

### LDA

Latent Dirichlet Allocation (Blei, Ng & Jordan, JMLR 2003: https://jmlr.org/papers/v3/blei03a/blei03a.pdf) adds Dirichlet priors to both levels:

- For each document `d`: `θ_d ~ Dir(α)`.
- For each of the `N_d` words: `z ~ Cat(θ_d)`, then `w ~ Cat(φ_z)`.
- Each topic's word distribution: `φ_k ~ Dir(β)`.

The generative story is short: a document picks a topic mix, and each word picks a topic from that mix and then a word from that topic. Fitting runs the story backward from the observed words. The original paper used variational inference plus an EM algorithm for the hyperparameters; collapsed Gibbs sampling (Griffiths & Steyvers, PNAS 2004) made it the practical workhorse for years.

<figure class="dg">
<svg viewBox="0 0 500 310" role="img" aria-label="A document has a topic mix of 40 percent billing and 60 percent shipping. Each word first picks a topic from that mix, then a word from that topic's distribution: invoice from billing with probability .06, delayed from shipping with .07, refund from billing with .05. We observe only the words.">
<defs><marker id="t169d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">LDA: how one document is generated</text>
<text class="s m" x="20" y="50">θ_d: topic mix for document d</text>
<rect class="bxa" x="20" y="58" width="120" height="26"/>
<text class="s" x="80" y="75" text-anchor="middle">billing 40%</text>
<rect class="bxo" x="140" y="58" width="180" height="26"/>
<text class="s" x="230" y="75" text-anchor="middle">shipping 60%</text>
<text class="s m" x="340" y="76">θ ~ Dir(α)</text>
<line class="la" x1="170" y1="84" x2="170" y2="112" marker-end="url(#t169d3a)"/>
<text class="s m" x="182" y="104">for each word: pick z, then w</text>
<text class="s m" x="20" y="126">word</text>
<text class="s m" x="150" y="126">topic z</text>
<text class="s m" x="300" y="126" text-anchor="end">p(w | z)</text>
<line class="gr" x1="20" y1="134" x2="300" y2="134"/>
<text class="s" x="20" y="156">invoice</text>
<text class="s ac" x="150" y="156">billing</text>
<text class="s mono" x="300" y="156" text-anchor="end">.06</text>
<line class="gr" x1="20" y1="164" x2="300" y2="164"/>
<text class="s" x="20" y="186">delayed</text>
<text class="s ok" x="150" y="186">shipping</text>
<text class="s mono" x="300" y="186" text-anchor="end">.07</text>
<line class="gr" x1="20" y1="194" x2="300" y2="194"/>
<text class="s" x="20" y="216">refund</text>
<text class="s ac" x="150" y="216">billing</text>
<text class="s mono" x="300" y="216" text-anchor="end">.05</text>
<line class="gr" x1="20" y1="224" x2="300" y2="224"/>
<text class="s m" x="20" y="252">We see only the words. Hidden: z, θ, φ.</text>
<text class="s m" x="20" y="274">Fitting reverses the arrows: Gibbs sampling or variational EM.</text>
<text class="s wa" x="20" y="296">Bag of words: word order is thrown away.</text>
</svg>
<figcaption>Each word picks a topic from the document mix, then a word from that topic; inference goes backward.</figcaption>
</figure>

Honest limitations:

- **Bag of words.** "The dog bit the man" and "the man bit the dog" are the same document to LDA.
- **Preprocessing sensitivity.** Stop words, lemmatization, minimum document frequency and bigrams all change the topics. Results always carry an asterisk: reasonable *given these choices*.
- **K is a choice, not a discovery.** Too few topics blends themes, too many splits one theme into near-duplicates.
- **Stochastic output.** Different seeds give different topics.

### Evaluating topic models

- **Perplexity** on held-out documents: `exp(−(1/N) Σ log p(w_i))`. Lower is better, and it measures predictive fit, not readability.
- **Coherence**: how often the top words of a topic co-occur in the corpus (UMass, Mimno et al. 2011) or how much mutual information they share (NPMI, Newman et al., NAACL 2010: https://aclanthology.org/N10-1012.pdf).
- **Human reading** is the real test, and it disagrees with the automatic metrics often enough to matter. Chang et al. (NeurIPS 2009, "Reading Tea Leaves") showed that models with better held-out likelihood can produce topics people find *less* interpretable. Perplexity and coherence are signals, not an oracle.
- **Diversity**: how much the topics share words. A model can be coherent and still repeat the same five words in every topic.
- **Stability**: refit under different seeds and preprocessing; topics that survive are the ones worth reporting.

### NMF

Non-negative Matrix Factorization (Lee & Seung, Nature 1999: https://doi.org/10.1038/44565) factorizes a non-negative matrix:

```
V ≈ W H        V: (documents × words), W: (documents × k), H: (k × words)
H ← H ⊙ (WᵀV) / (WᵀWH)
W ← W ⊙ (VHᵀ) / (WHHᵀ)
```

Both factors are constrained to be non-negative. That constraint is the whole point: the components can only be *added*, never subtracted. PCA on face images gives eigenfaces with positive and negative pixels, ghostly full-face patterns. NMF gives parts: an eyebrow, a nose, a mouth. Each component is recognizable, and the reconstruction is a sum of parts.

For text, `H` rows are topics (non-negative word weights) and `W` rows are document mixtures. It is often faster than LDA and gives comparable-looking topics. It also shows up in audio source separation (spectrograms into instruments), recommender systems (user-item matrices), and hyperspectral imaging. In scikit-learn: `NMF(n_components=k)` (https://scikit-learn.org/stable/modules/decomposition.html).

Caveats: the solution is not unique (different initializations give different factorizations), and it has no probabilistic interpretation unless you add one.

### BERTopic and the modern pipeline

BERTopic (Grootendorst, arXiv: https://arxiv.org/abs/2203.05794) treats topic modeling as clustering in embedding space:

1. **Embed** each document with a sentence transformer → one dense vector per document.
2. **UMAP** reduces the vectors to a few dimensions (this is for clustering, not for a pretty 2-D plot).
3. **HDBSCAN** finds density-based clusters; outlier documents get label `−1`.
4. **c-TF-IDF** names each cluster: treat all documents of a cluster as one big document, then score words by term frequency in the cluster times inverse frequency across clusters.

Why it is popular: synonyms land together because the embedding is semantic, short texts (tweets, tickets, chat) work where LDA starves for word co-occurrence, and there is no `K` to pick by hand. Why it is not magic: it inherits the embedding model's biases, UMAP and HDBSCAN have their own hyperparameters, noise documents are simply dropped, and the labels are bag-of-words descriptions of a semantic cluster.

Top2Vec (Angelov, arXiv: https://arxiv.org/abs/2008.09470) is the close cousin: jointly embed documents and words, cluster the document vectors, and take each cluster centroid as a topic vector; the nearest words name the topic and documents assign to the nearest centroid.

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="BERTopic pipeline: documents become sentence-transformer embeddings, UMAP reduces them, HDBSCAN clusters them with noise marked minus one, and c-TF-IDF picks the top words of each cluster as its label. A scatter on the right shows two dense groups and a few noise points.">
<defs><marker id="t169d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="260" height="44" rx="5"/>
<text class="s" x="150" y="33" text-anchor="middle">documents</text>
<text class="s m" x="150" y="49" text-anchor="middle">n texts</text>
<rect class="bxa" x="20" y="76" width="260" height="44" rx="5"/>
<text class="s" x="150" y="95" text-anchor="middle">embed: sentence-transformer</text>
<text class="s m" x="150" y="111" text-anchor="middle">(n, d)</text>
<rect class="bxa" x="20" y="138" width="260" height="44" rx="5"/>
<text class="s" x="150" y="157" text-anchor="middle">UMAP: reduce</text>
<text class="s m" x="150" y="173" text-anchor="middle">(n, k)</text>
<rect class="bxa" x="20" y="200" width="260" height="44" rx="5"/>
<text class="s" x="150" y="219" text-anchor="middle">HDBSCAN: cluster</text>
<text class="s m" x="150" y="235" text-anchor="middle">labels, −1 = noise</text>
<rect class="bxo" x="20" y="262" width="260" height="44" rx="5"/>
<text class="s" x="150" y="281" text-anchor="middle">c-TF-IDF: top words</text>
<text class="s m" x="150" y="297" text-anchor="middle">one label per topic</text>
<line class="la" x1="150" y1="58" x2="150" y2="74" marker-end="url(#t169d4a)"/>
<line class="la" x1="150" y1="120" x2="150" y2="136" marker-end="url(#t169d4a)"/>
<line class="la" x1="150" y1="182" x2="150" y2="198" marker-end="url(#t169d4a)"/>
<line class="la" x1="150" y1="244" x2="150" y2="260" marker-end="url(#t169d4a)"/>
<rect class="bx" x="300" y="76" width="180" height="134"/>
<circle class="fa" cx="330" cy="104" r="4"/>
<circle class="fa" cx="344" cy="112" r="4"/>
<circle class="fa" cx="336" cy="124" r="4"/>
<circle class="fa" cx="352" cy="100" r="4"/>
<circle class="fa" cx="348" cy="128" r="4"/>
<circle class="fo" cx="410" cy="150" r="4"/>
<circle class="fo" cx="424" cy="158" r="4"/>
<circle class="fo" cx="414" cy="170" r="4"/>
<circle class="fo" cx="430" cy="146" r="4"/>
<circle class="fo" cx="402" cy="166" r="4"/>
<circle class="fm" cx="368" cy="190" r="4"/>
<circle class="fm" cx="382" cy="184" r="4"/>
<circle class="fm" cx="360" cy="178" r="4"/>
<text class="s ac" x="300" y="232">topic 1</text>
<text class="s ok" x="370" y="232">topic 2</text>
<text class="s m" x="440" y="232">noise</text>
<text class="s m" x="300" y="258">no K: HDBSCAN decides</text>
<text class="s m" x="300" y="278">noise stays out</text>
<text class="s" x="20" y="326">Embeddings group synonyms; c-TF-IDF names each group.</text>
</svg>
<figcaption>Cluster meaning first (embed, UMAP, HDBSCAN), then name each cluster with its top c-TF-IDF words.</figcaption>
</figure>

The `↪ 10 NLP › Topic Modeling` cross-reference covers the same family from the NLP side.

### Gotchas

- "Topics" are a factorization, not ground truth. Two reasonable models give two reasonable answers.
- The **LDA name collision**: in dimensionality reduction LDA is Linear Discriminant Analysis (Fisher, 1936); in NLP it is Latent Dirichlet Allocation (Blei, 2003). Same acronym, unrelated algorithms.
- Short documents (tweets, search queries) starve count-based models. Embedding-based pipelines do better.
- Stop words dominate raw counts; remove them before blaming the model.
- Topic proportions are useful features for a downstream classifier even when the topics themselves are mediocre.

## 3. Semi-supervised learning

### The setup

A small labeled set `L`, a large unlabeled set `U`, `|L| ≪ |U|`. This is the normal production situation: data is cheap, labels cost money. Strictly it is not unsupervised, but it lives on the boundary and the unsupervised toolbox is its prerequisite.

### The assumptions (nothing works without one)

Semi-supervised learning can only help if the unlabeled data tells you something about the shape of the problem (Chapelle, Schölkopf & Zien, *Semi-Supervised Learning*, MIT Press, 2006):

- **Smoothness**: if two points are close, their labels are likely the same.
- **Cluster**: points in the same cluster likely share a label.
- **Manifold**: the data lies on a low-dimensional manifold, and distance should be measured along it, not through the ambient space.

If none holds, unlabeled data can *hurt*: the extra structure points the model in the wrong direction. This is the first thing to check when semi-supervised results disappoint.

<figure class="dg">
<svg viewBox="0 0 500 230" role="img" aria-label="Three assumptions. Smoothness: points along a line share a label. Cluster: one labeled point fills a whole blob. Manifold: a horseshoe where the two ends are close in space but far along the curve.">
<text class="h" x="15" y="26">smoothness</text>
<text class="h" x="175" y="26">cluster</text>
<text class="h" x="335" y="26">manifold</text>
<line class="ln" x1="25" y1="160" x2="150" y2="80"/>
<circle class="fo" cx="40" cy="150" r="5"/>
<circle class="fo" cx="65" cy="134" r="5"/>
<circle class="fm" cx="90" cy="118" r="5"/>
<circle class="fm" cx="115" cy="102" r="5"/>
<circle class="fm" cx="140" cy="86" r="5"/>
<ellipse class="gr" cx="235" cy="115" rx="36" ry="28"/>
<ellipse class="gr" cx="300" cy="168" rx="30" ry="26"/>
<circle class="fm" cx="223" cy="108" r="4"/>
<circle class="fm" cx="237" cy="104" r="4"/>
<circle class="fm" cx="225" cy="124" r="4"/>
<circle class="fm" cx="245" cy="118" r="4"/>
<circle class="fm" cx="241" cy="130" r="4"/>
<circle class="fm" cx="217" cy="118" r="4"/>
<circle class="bxa" cx="233" cy="116" r="6"/>
<circle class="fm" cx="287" cy="158" r="4"/>
<circle class="fm" cx="305" cy="160" r="4"/>
<circle class="fm" cx="295" cy="175" r="4"/>
<circle class="fm" cx="313" cy="172" r="4"/>
<circle class="fm" cx="285" cy="172" r="4"/>
<circle class="bxo" cx="302" cy="168" r="6"/>
<path class="ln" d="M350,150 L350,95 C350,68 440,68 440,95 L440,150"/>
<circle class="fm" cx="350" cy="140" r="4"/>
<circle class="fm" cx="350" cy="115" r="4"/>
<circle class="fm" cx="358" cy="84" r="4"/>
<circle class="fm" cx="395" cy="76" r="4"/>
<circle class="fm" cx="432" cy="84" r="4"/>
<circle class="fm" cx="440" cy="115" r="4"/>
<circle class="fm" cx="440" cy="140" r="4"/>
<line class="lw dash" x1="350" y1="160" x2="440" y2="160"/>
<text class="s m" x="395" y="176" text-anchor="middle">short gap</text>
<text class="s m" x="15" y="204">near points,</text>
<text class="s m" x="15" y="220">same label</text>
<text class="s m" x="175" y="204">one label fills</text>
<text class="s m" x="175" y="220">the whole blob</text>
<text class="s m" x="335" y="204">follow the curve,</text>
<text class="s m" x="335" y="220">not the gap</text>
</svg>
<figcaption>The three assumptions that make unlabeled data useful; if none holds, it can hurt.</figcaption>
</figure>

### Classical methods

- **Self-training** (Yarowsky 1995 for word-sense disambiguation: https://doi.org/10.3115/981658.981684; `SelfTrainingClassifier` in scikit-learn). Train on L, predict U, add the confident predictions as pseudo-labels, retrain, repeat. Its simplicity is the strength and the danger: a confident mistake is added as truth, the model retrains on it, and the error compounds. This is **confirmation bias**, the fundamental failure mode. Mitigations: a high confidence threshold, `k_best` per class instead of a threshold, per-class balancing, a validation set of real labels to decide when to stop.
- **Co-training** (Blum & Mitchell, COLT 1998). Two views of the data, each sufficient to classify and roughly independent given the class. Train one classifier per view, let each label the other's unlabeled pool, keep agreements. It works when the views really are independent; with correlated views it adds nothing.
- **Transductive SVM**. Maximize the margin over labeled *and* unlabeled points, pushing the boundary through low-density regions. Non-convex, slow, and historically finicky; it is not in scikit-learn.
- **Graph methods**: build a similarity graph over all points and let labels diffuse.
  - Label propagation (Zhu & Ghahramani, CMU TR 2002): `F ← S F`, then clamp labeled rows back to their labels each step.
  - Label spreading (Zhou et al., NeurIPS 2004): use the normalized graph Laplacian `S = D^{-1/2} W D^{-1/2}` and relax the clamp: `F ← α S F + (1−α) Y₀`.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="A graph with a plus seed on the left, a minus seed on the right, and five unknown nodes between them. Edges are drawn inside each side and across a bridge. The right column shows the iteration Y equals alpha S Y plus one minus alpha Y zero, with the normalized similarity S, and notes that alpha zero clamps hard while alpha above zero softens the seeds.">
<line class="gr" x1="48" y1="66" x2="108" y2="40"/>
<line class="gr" x1="48" y1="66" x2="108" y2="100"/>
<line class="gr" x1="108" y1="40" x2="108" y2="100"/>
<line class="gr" x1="108" y1="40" x2="176" y2="70"/>
<line class="gr" x1="108" y1="100" x2="176" y2="70"/>
<line class="gr" x1="176" y1="70" x2="244" y2="40"/>
<line class="gr" x1="176" y1="70" x2="244" y2="100"/>
<line class="gr" x1="244" y1="40" x2="244" y2="100"/>
<line class="gr" x1="244" y1="40" x2="296" y2="70"/>
<line class="gr" x1="244" y1="100" x2="296" y2="70"/>
<circle class="bxo" cx="48" cy="66" r="17"/>
<text class="s" x="48" y="71" text-anchor="middle">+</text>
<circle class="bx" cx="108" cy="40" r="17"/>
<text class="s" x="108" y="45" text-anchor="middle">?</text>
<circle class="bx" cx="108" cy="100" r="17"/>
<text class="s" x="108" y="105" text-anchor="middle">?</text>
<circle class="bx" cx="176" cy="70" r="17"/>
<text class="s" x="176" y="75" text-anchor="middle">?</text>
<circle class="bx" cx="244" cy="40" r="17"/>
<text class="s" x="244" y="45" text-anchor="middle">?</text>
<circle class="bx" cx="244" cy="100" r="17"/>
<text class="s" x="244" y="105" text-anchor="middle">?</text>
<circle class="bxa" cx="296" cy="70" r="17"/>
<text class="s" x="296" y="75" text-anchor="middle">−</text>
<text class="h" x="340" y="36">label spreading</text>
<text class="s mono" x="340" y="72">Y ← α S Y</text>
<text class="s mono" x="340" y="94">  + (1 − α) Y₀</text>
<text class="s mono" x="340" y="126">S = D^-1/2 W D^-1/2</text>
<text class="s" x="340" y="160">α = 0: hard clamp</text>
<text class="s" x="340" y="180">α &gt; 0: seeds soften</text>
<text class="s m" x="340" y="214">scores diffuse along</text>
<text class="s m" x="340" y="232">edges; the graph shape</text>
<text class="s m" x="340" y="250">decides, not distance</text>
<text class="s" x="20" y="282">Each unknown node converges to a weighted average of its neighbors.</text>
</svg>
<figcaption>Labels diffuse over a similarity graph: the two seeds pull their sides, and the bridge settles in between.</figcaption>
</figure>

scikit-learn has all three main entry points (https://scikit-learn.org/stable/modules/semi_supervised.html):

```python
from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading

y_unlabeled = y.copy()
y_unlabeled[20:] = -1                      # -1 marks unlabeled points

prop = LabelSpreading(kernel="knn", n_neighbors=7).fit(X, y_unlabeled)
auto = SelfTrainingClassifier(model, criterion="threshold", threshold=0.9).fit(X, y_unlabeled)
```

Things the docs stress: `-1` is the unlabeled marker (for string labels the dtype must be object), self-training needs a classifier with `predict_proba`, and **calibration matters** because a threshold is applied to the probabilities. For graph methods, the RBF kernel builds a dense `n × n` matrix (fine for a few thousand points, hopeless beyond that); the kNN kernel is sparse and scales better.

### Deep semi-supervised learning

The modern recipe is **pseudo-labeling plus consistency regularization**:

- **Mean Teacher** (Tarvainen & Valpola, arXiv: https://arxiv.org/abs/1703.01780): the teacher is an exponential moving average of the student's weights; the student must agree with the teacher on differently perturbed inputs. 4.35% test error on SVHN with only 250 labels.
- **MixMatch** (Berthelot et al., arXiv: https://arxiv.org/abs/1905.02249): guesses low-entropy labels for augmented unlabeled data, sharpens them, mixes labeled and unlabeled with mixup, then trains. CIFAR-10 with 250 labels: about 11% error against about 38% for the supervised baseline.
- **FixMatch** (Sohn et al., arXiv: https://arxiv.org/abs/2001.07685): generate a pseudo-label from a weakly augmented image, keep it only if the model is confident, then train the model to predict that label under strong augmentation. 94.93% on CIFAR-10 with 250 labels and 88.61% with 40 labels.

The pattern: a weak view proposes the label, a strong view must reproduce it. Augmentation is doing the regularizing, so the choice of augmentation is a modeling decision, not a detail.

### When it fails

- **Assumption mismatch**: unlabeled data from a different distribution than labeled data.
- **Confirmation bias**: pseudo-labels reinforce early errors; imbalance makes it worse (the confident majority class swallows the rest).
- **Bad calibration**: softmax scores are overconfident, so a threshold selects exactly the wrong points.
- **Evaluation leakage**: you still need a labeled held-out set. Never evaluate against pseudo-labels, and deduplicate the unlabeled pool against the labeled set.
- **Not beating the baseline**: always compare against plain supervised training on L. On many tabular problems it wins.

### Interview framing

"You have 100 labeled examples and 100,000 unlabeled. What do you do?" A strong answer: start with the supervised baseline; check whether the assumptions hold; try cheap graph methods (label spreading) or self-training with a threshold; if this is images/text with good augmentations, go to FixMatch-style consistency; keep a real labeled validation set; watch for confirmation bias and class imbalance; consider active learning, which spends the label budget where it matters instead of guessing.

## Cross-reference

- `↪ 10 NLP › Topic Modeling` (the NLP-side treatment of the topic-modeling family).

## Where each tool shows up

| tool | typical use | main trap |
|---|---|---|
| association rules | retail baskets, cross-sell, fraud patterns | confidence without lift or support |
| topic modeling | exploring tickets, papers, reviews; text features | treating K topics as ground truth |
| semi-supervised learning | any task where labels are expensive | wrong assumptions and confirmation bias |

## Recall

1. A rule has 90% confidence. Why might it still be worthless, and which number shows it?
2. Why can Apriori skip counting `AD` when `D` is infrequent?
3. What are the four steps of BERTopic, and why does it handle short texts better than LDA?
4. Why are NMF components more interpretable as "parts" than PCA components?
5. What do smoothness, cluster and manifold mean, and what happens if none holds?
6. What is the main failure mode of self-training?

<details><summary>Answers</summary>

1. Because the consequent may already be common. If Y appears in 80% of baskets, 90% confidence is barely above the base rate. Lift = confidence / support(Y) = 0.9 / 0.8 = 1.125 shows it, close to independence (lift 1).
2. Downward closure: if D is infrequent, every superset of D is infrequent too, so its count cannot matter. Apriori never generates or counts those candidates.
3. Embed with a sentence transformer, reduce with UMAP, cluster with HDBSCAN, label clusters with c-TF-IDF. Embeddings group synonyms, so short texts with little word-overlap signal still cluster by meaning.
4. NMF forbids negative values, so each component can only add parts; PCA components have mixed signs and subtract from each other, producing cancellations rather than recognizable parts.
5. Smoothness: nearby points share labels. Cluster: points in one cluster share a label. Manifold: data lies on a lower-dimensional surface and distance should follow it. If none holds, unlabeled data can hurt rather than help.
6. Confirmation bias: confident-but-wrong pseudo-labels enter the training set as truth and errors compound over rounds.

</details>

## Sources

- Agrawal & Srikant, *Fast Algorithms for Mining Association Rules*, VLDB 1994: https://www.vldb.org/conf/1994/P487.PDF
- Han, Pei & Yin, *Mining Frequent Patterns Without Candidate Generation*, SIGMOD 2000: https://doi.org/10.1145/342009.335372
- Zaki et al., *New Algorithms for Fast Discovery of Association Rules* / Eclat: https://cs.rpi.edu/~zaki/PaperDir/SPAA97.pdf
- Fawcett (forwarding Dyer), *Origin of "diapers and beer"*, KDnuggets 2000: https://www.kdnuggets.com/news/2000/n13/23i.html
- The Register, *The beer and nappies myth*: https://www.theregister.com/2006/08/15/beer_diapers
- DSS Resources, *The "Beer and Diapers" Story*: https://www.dssresources.com/newsletters/66.php
- Hofmann, *Probabilistic Latent Semantic Analysis*: https://arxiv.org/abs/1301.6705
- Blei, Ng & Jordan, *Latent Dirichlet Allocation*, JMLR 2003: https://jmlr.org/papers/v3/blei03a/blei03a.pdf
- Lee & Seung, *Learning the Parts of Objects by Non-negative Matrix Factorization*, Nature 1999: https://doi.org/10.1038/44565
- Grootendorst, *BERTopic*, 2022: https://arxiv.org/abs/2203.05794
- Angelov, *Top2Vec*, 2020: https://arxiv.org/abs/2008.09470
- Newman et al., *Automatic Evaluation of Topic Coherence*, NAACL 2010: https://aclanthology.org/N10-1012.pdf
- scikit-learn, *Semi-supervised learning*: https://scikit-learn.org/stable/modules/semi_supervised.html
- Yarowsky, *Unsupervised Word Sense Disambiguation Rivaling Supervised Methods*, ACL 1995: https://doi.org/10.3115/981658.981684
- Tarvainen & Valpola, *Mean teachers are better role models*: https://arxiv.org/abs/1703.01780
- Berthelot et al., *MixMatch*: https://arxiv.org/abs/1905.02249
- Sohn et al., *FixMatch*: https://arxiv.org/abs/2001.07685

## Related on BackpropBytes

- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [Nice to know: Unsupervised Learning](../notes/unsupervised-learning-nice-to-know-unsupervised-learning.html)
- [08 NLP & Applications](../parts/08-nlp-applications.html)
