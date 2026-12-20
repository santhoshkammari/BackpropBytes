# 413 — Recommender lineage: CF → MF → deep/two-tower → sequential → generative

**Part:** Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every recommender answers the same question: rank a catalog for one user. What changed over thirty years is where the score comes from. Collaborative filtering counted neighbours in a user-item matrix. Matrix factorization learned two short vectors per user and item, and their dot product replaced the count. Deep models learned the features that feed those vectors. Two-tower models split the score in half so the item half can be precomputed and searched with an approximate nearest-neighbour index. Sequential models made the user half read an ordered history. Generative models turned the item itself into tokens and made the whole thing next-token prediction.

The lineage is cumulative, not a set of replacements. Item-item CF is a full item-item similarity matrix. MF is that matrix at low rank. A two-tower model is MF with learned encoders on each side. SASRec is a two-tower whose user encoder is a causal Transformer. TIGER is SASRec over semantic-ID tokens. Each era keeps the previous score and changes one piece of it.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Six eras of the match function: collaborative filtering sums neighbour ratings, matrix factorization uses a dot product of learned factors, deep CTR models use an MLP over feature embeddings, two-tower splits the score into a user encoder and an item encoder for ANN retrieval, sequential models encode the ordered history with a Transformer, and generative models predict the next item as a sequence of semantic-ID tokens.">
<text class="h" x="20" y="22">One score, six eras</text>
<text class="s mono" x="90" y="66" text-anchor="end">1992–2005</text>
<rect class="bx" x="100" y="44" width="400" height="38" rx="4"/>
<text x="110" y="60">CF: r̂(u,i) = Σ sim(i,j) · r(u,j)</text>
<text class="s m" x="110" y="75">neighbours from co-occurrence; no training</text>
<text class="s mono" x="90" y="110" text-anchor="end">2006–2015</text>
<rect class="bx" x="100" y="88" width="400" height="38" rx="4"/>
<text x="110" y="104">MF: r̂ = μ + b_u + b_i + p_u · q_i</text>
<text class="s m" x="110" y="119">low rank; SGD or ALS; BPR for implicit feedback</text>
<text class="s mono" x="90" y="154" text-anchor="end">2016–2017</text>
<rect class="bx" x="100" y="132" width="400" height="38" rx="4"/>
<text x="110" y="148">deep: ŷ = MLP(emb(fields))</text>
<text class="s m" x="110" y="163">Wide &amp; Deep, DeepFM, DLRM, NCF</text>
<text class="s mono" x="90" y="198" text-anchor="end">2016–2019</text>
<rect class="bx" x="100" y="176" width="400" height="38" rx="4"/>
<text x="110" y="192">two-tower: score = f(u) · g(i)</text>
<text class="s m" x="110" y="207">item vectors precomputed; ANN search at serve time</text>
<text class="s mono" x="90" y="242" text-anchor="end">2018–2021</text>
<rect class="bx" x="100" y="220" width="400" height="38" rx="4"/>
<text x="110" y="236">sequential: h_t = Transformer(i1..it)</text>
<text class="s m" x="110" y="251">GRU4Rec first; SASRec causal; BERT4Rec masked</text>
<text class="s mono" x="90" y="286" text-anchor="end">2022–now</text>
<rect class="bx" x="100" y="264" width="400" height="38" rx="4"/>
<text x="110" y="280">generative: p(next SID | history)</text>
<text class="s m" x="110" y="295">semantic IDs (RQ-VAE); P5, TIGER, HSTU</text>
</svg>
<figcaption>Each era keeps the previous score and replaces one piece: the model, the features, the serving split, the order, the item representation.</figcaption>
</figure>

## 1. Collaborative filtering: count the neighbours (1992–2005)

The first recommenders had no model at all. They had a user-item rating matrix and a similarity function.

**User-based CF** (Tapestry, 1992; GroupLens for Usenet, 1994) finds the k users most similar to you, by cosine or Pearson correlation over co-rated items, and averages their ratings. It needs the whole user base at prediction time and degrades as the matrix gets sparse.

**Item-based CF** (Sarwar et al., WWW 2001; Amazon's item-to-item, IEEE Internet Computing 2003) flips the matrix. Find items similar to the ones you already rated, then score:

```
r̂(u,i) = Σ_{j ∈ N(i;u)} sim(i,j) · r(u,j) / Σ_{j ∈ N(i;u)} |sim(i,j)|
```

Adjusted cosine, which subtracts each user's mean before comparing items, handles the fact that some users rate everything high.

Item-item won in production for three reasons. The item-item similarity matrix is smaller than the user-user one whenever the catalog is smaller than the user base, and it changes slowly, so it can be precomputed. Scoring one user costs O(items they touched × neighbours), not O(all users). And it is explainable: "because you bought X".

What it cannot do: cold start (a new item shares no users), sparsity (most pairs never co-occur), and popularity bias (head items dominate every neighbourhood). Content features and hybrid designs (Burke's taxonomy: weighted, switching, mixed, feature combination, cascade, feature augmentation, meta-level) patch cold start, but not the core limit. The score is a count, not a learned representation.

## 2. Matrix factorization: learn the count as a dot product (2006–2015)

MF replaces the full item-item similarity matrix with a low-rank one. Each user gets a vector p_u ∈ R^d, each item q_i ∈ R^d, and

```
r̂(u,i) = μ + b_u + b_i + p_u · q_i
```

The Netflix Prize (2006–2009, $1M, about 100M ratings from 480k users on 18k movies) made this the standard. Koren, Bell and Volinsky ("Matrix Factorization Techniques for Recommender Systems", IEEE Computer, 2009) added the pieces that mattered: global mean and user/item biases, temporal drift, and implicit feedback (SVD++ also represents a user by the items they rated, whether or not the rating is known). The winning entry, BellKor's Pragmatic Chaos, improved RMSE by 10.06% over Cinematch, and it was a large ensemble: the last few percent came from blending hundreds of models, not from one clever factorization.

Two training styles:

- **Explicit feedback:** SGD or alternating least squares on the observed ratings, with L2 regularization.
- **Implicit feedback** (clicks and purchases, no negatives): Hu, Koren and Volinsky (2008) treat every missing entry as zero with low confidence and solve with ALS. BPR (Rendle et al., 2009) instead learns a ranking directly from triples (u, i, j), where i is observed and j is sampled:

```
loss = −log σ(x̂(u,i) − x̂(u,j))
```

That pairwise form is the hinge of the field: do not predict the rating, predict the order. It survives today as the training objective inside sequential and two-tower models.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="A 4 by 5 rating matrix with 11 observed cells is factored into a 4 by 2 user matrix P and a 2 by 5 item matrix Q. Each predicted rating is the dot product of one user row and one item column. With d = 2, p_u = (0.8, minus 0.2) and q_i = (0.6, 0.2) gives 0.44.">
<defs><marker id="r413mf" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">MF: a sparse matrix becomes two thin ones</text>
<text class="s m" x="20" y="44">R: 4 users × 5 items</text>
<rect class="bx" x="20" y="52" width="21" height="21"/><rect class="bx" x="42" y="52" width="21" height="21"/><rect class="bx" x="64" y="52" width="21" height="21"/><rect class="bx" x="86" y="52" width="21" height="21"/><rect class="bx" x="108" y="52" width="21" height="21"/>
<text class="s" x="30" y="67" text-anchor="middle">5</text><text class="s" x="52" y="67" text-anchor="middle">3</text><text class="s m" x="74" y="67" text-anchor="middle">·</text><text class="s" x="96" y="67" text-anchor="middle">1</text><text class="s m" x="118" y="67" text-anchor="middle">·</text>
<rect class="bx" x="20" y="74" width="21" height="21"/><rect class="bx" x="42" y="74" width="21" height="21"/><rect class="bx" x="64" y="74" width="21" height="21"/><rect class="bx" x="86" y="74" width="21" height="21"/><rect class="bx" x="108" y="74" width="21" height="21"/>
<text class="s" x="30" y="89" text-anchor="middle">4</text><text class="s m" x="52" y="89" text-anchor="middle">·</text><text class="s m" x="74" y="89" text-anchor="middle">·</text><text class="s" x="96" y="89" text-anchor="middle">1</text><text class="s" x="118" y="89" text-anchor="middle">5</text>
<rect class="bx" x="20" y="96" width="21" height="21"/><rect class="bx" x="42" y="96" width="21" height="21"/><rect class="bx" x="64" y="96" width="21" height="21"/><rect class="bx" x="86" y="96" width="21" height="21"/><rect class="bx" x="108" y="96" width="21" height="21"/>
<text class="s m" x="30" y="111" text-anchor="middle">·</text><text class="s" x="52" y="111" text-anchor="middle">2</text><text class="s" x="74" y="111" text-anchor="middle">4</text><text class="s m" x="96" y="111" text-anchor="middle">·</text><text class="s" x="118" y="111" text-anchor="middle">3</text>
<rect class="bx" x="20" y="118" width="21" height="21"/><rect class="bx" x="42" y="118" width="21" height="21"/><rect class="bx" x="64" y="118" width="21" height="21"/><rect class="bx" x="86" y="118" width="21" height="21"/><rect class="bx" x="108" y="118" width="21" height="21"/>
<text class="s" x="30" y="133" text-anchor="middle">5</text><text class="s m" x="52" y="133" text-anchor="middle">·</text><text class="s" x="74" y="133" text-anchor="middle">2</text><text class="s m" x="96" y="133" text-anchor="middle">·</text><text class="s m" x="118" y="133" text-anchor="middle">·</text>
<path class="ln" d="M132,96 H164" marker-end="url(#r413mf)"/>
<text class="s m" x="194" y="44" text-anchor="middle">P: 4 × 2</text>
<rect class="bxa" x="168" y="52" width="26" height="22"/><rect class="bxa" x="194" y="52" width="26" height="22"/>
<text class="s" x="181" y="67" text-anchor="middle">0.8</text><text class="s" x="207" y="67" text-anchor="middle">−0.2</text>
<rect class="bxa" x="168" y="74" width="26" height="22"/><rect class="bxa" x="194" y="74" width="26" height="22"/>
<text class="s" x="181" y="89" text-anchor="middle">0.5</text><text class="s" x="207" y="89" text-anchor="middle">0.3</text>
<rect class="bxa" x="168" y="96" width="26" height="22"/><rect class="bxa" x="194" y="96" width="26" height="22"/>
<text class="s" x="181" y="111" text-anchor="middle">−0.4</text><text class="s" x="207" y="111" text-anchor="middle">0.7</text>
<rect class="bxa" x="168" y="118" width="26" height="22"/><rect class="bxa" x="194" y="118" width="26" height="22"/>
<text class="s" x="181" y="133" text-anchor="middle">0.9</text><text class="s" x="207" y="133" text-anchor="middle">0.1</text>
<text class="l" x="232" y="104">×</text>
<text class="s m" x="315" y="66" text-anchor="middle">Q: 2 × 5</text>
<rect class="bxo" x="250" y="74" width="26" height="22"/><rect class="bxo" x="276" y="74" width="26" height="22"/><rect class="bxo" x="302" y="74" width="26" height="22"/><rect class="bxo" x="328" y="74" width="26" height="22"/><rect class="bxo" x="354" y="74" width="26" height="22"/>
<text class="s" x="263" y="89" text-anchor="middle">0.6</text><text class="s" x="289" y="89" text-anchor="middle">−0.1</text><text class="s" x="315" y="89" text-anchor="middle">0.4</text><text class="s" x="341" y="89" text-anchor="middle">0.2</text><text class="s" x="367" y="89" text-anchor="middle">−0.5</text>
<rect class="bxo" x="250" y="96" width="26" height="22"/><rect class="bxo" x="276" y="96" width="26" height="22"/><rect class="bxo" x="302" y="96" width="26" height="22"/><rect class="bxo" x="328" y="96" width="26" height="22"/><rect class="bxo" x="354" y="96" width="26" height="22"/>
<text class="s" x="263" y="111" text-anchor="middle">0.2</text><text class="s" x="289" y="111" text-anchor="middle">0.7</text><text class="s" x="315" y="111" text-anchor="middle">−0.3</text><text class="s" x="341" y="111" text-anchor="middle">0.5</text><text class="s" x="367" y="111" text-anchor="middle">0.8</text>
<text x="20" y="170">r̂(u,i) = μ + b_u + b_i + p_u · q_i</text>
<text class="s m" x="20" y="192">example: p_u = (0.8, −0.2), q_i = (0.6, 0.2) → 0.44</text>
<text class="s m" x="20" y="214">d = 2 here; real systems use 20–200. Learn P, Q on observed cells only.</text>
<text class="s m" x="20" y="236">Item-item CF is the full matrix Q·Qᵀ; MF keeps it rank-d.</text>
</svg>
<figcaption>The score is a dot product in a learned space; the item-item similarity that CF counted is now Q·Qᵀ at rank d.</figcaption>
</figure>

Why the dot product is enough: p_u · q_i = Σ_k p_uk q_ik, and q_i · q_j is exactly the item-item similarity CF computed by counting. MF is CF with the similarity matrix constrained to rank d. That is also its limit: linear, no side features, cold start unchanged.

## 3. Deep recommenders and two-tower retrieval (2016–2019)

The deep era split into two problems that are often confused.

**CTR ranking** scores a user-item pair with rich features. Wide & Deep (Google Play, 2016) trains a wide linear part with cross-product features (memorization) and a deep part with embeddings plus an MLP (generalization) jointly. DeepFM (2017) replaces the hand-made wide part with a factorization machine and shares the embeddings between the FM and the MLP. DLRM (Facebook, 2019) makes the pattern explicit: embedding tables for sparse features, an MLP for dense features, pairwise dot products between all embedding pairs, then a top MLP; the paper is as much about the systems split, data-parallel dense compute next to model-parallel embedding tables, as about accuracy.

**Neural CF:** NCF (He et al., WWW 2017) replaces the dot product with an MLP over concatenated user and item embeddings, with GMF (element-wise product) and NeuMF (both) as variants, trained with binary cross-entropy on implicit data. The idea was hugely influential and the result was later walked back. Rendle et al. (2020) showed that MF with a cross-entropy loss and a correct negative-sampling protocol matches NCF. Dacrema et al. (2019) could reproduce only 7 of 18 neural recommendation methods, and most of the reproduced ones did not beat well-tuned non-neural baselines.

**Two-tower retrieval** is the deep idea that actually reshaped industry. YouTube's DNN (Covington et al., RecSys 2016) is the canonical description: candidate generation is trained as extreme multiclass classification (softmax over the catalog with sampled negatives), ranking is a separate model trained with weighted logistic regression on watch time, and features such as watch history, search history and "example age" matter more than the depth of the network. The two halves are separate because serving has two stages: cheap retrieval over millions, then expensive ranking over hundreds.

The item tower runs offline: every item vector is computed once per catalog refresh and loaded into an ANN index. The user tower runs online, one forward pass per request, and the dot product is just a query. Yi et al. (RecSys 2019) added the fix that makes this work in practice: training samples items by frequency, but serving scores the true distribution, so the logits are corrected by the log odds of the sampling probability, kept fresh with a streaming frequency estimate.

## 4. Sequential recommendation: the user is an ordered history (2018–2021)

CF and MF treat a user as a bag of items. Sessions and behaviour histories are ordered, and the order carries the signal.

- **Markov:** FPMC (Rendle et al., WWW 2010) factorizes personalized Markov chains for next-basket recommendation: MF per user plus a transition matrix between items.
- **RNN:** GRU4Rec (Hidasi et al., 2015) runs a GRU over a session and trains with a pairwise ranking loss, plus the "mini-batch trick" of adding negatives from other sessions in the batch.
- **CNN:** Caser (2018) embeds the last items as an image and convolves over it.
- **Transformer:** SASRec (Kang & McAuley, ICDM 2018) stacks self-attention with a causal mask and predicts the next item with binary cross-entropy over positive and sampled negative items; input and output embeddings are tied ("adaptive embedding"). BERT4Rec (Sun et al., CIKM 2019) goes the other way: bidirectional attention and the Cloze objective (randomly mask items, predict them from both sides), appending a mask token at inference to produce the next item. BST (Alibaba, 2019) applies the same Transformer to behaviour sequences in CTR ranking, with the candidate item participating in the attention.
- **Self-supervised:** S³-Rec (2020) pre-trains on masked items, masked attributes and segment prediction with mutual-information objectives.

The shift is conceptual: from "user = set of items" to "user = function of a sequence". The encoder changes; the final score is still a dot product with item embeddings.

## 5. Generative recommendation: the item becomes a token (2022–now)

The last era removes the item embedding table.

**Language interface:** P5 (2022) casts every recommendation task as text-to-text with personalized prompts on a T5 backbone: rating prediction, sequential recommendation, explanation and review generation all share one model and one loss.

**Generative retrieval:** TIGER (Rajput et al., NeurIPS 2023) gives each item a **semantic ID**. An RQ-VAE (residual quantized VAE) encodes item content (text, image) and quantizes it into a short tuple of codewords, for example ⟨17, 4, 92⟩, from coarse to fine. Recommendation becomes next-token prediction over those tuples with a seq2seq Transformer. There is no N × d item table, and a new item gets an ID from its content, which is the cold-start fix MF never had.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="An item's content is encoded into a vector and quantized in three residual steps: level 1 picks code 17, level 2 picks code 4 for the residual, level 3 picks code 92. The semantic ID is the tuple 17, 4, 92, which a seq2seq model predicts token by token from the user's history.">
<defs><marker id="r413sid" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Semantic IDs: item → tokens</text>
<rect class="bx" x="20" y="44" width="220" height="34" rx="4"/>
<text class="s" x="130" y="65" text-anchor="middle">item content: text, image, price</text>
<path class="ln" d="M130,78 V96" marker-end="url(#r413sid)"/>
<rect class="bxa" x="20" y="98" width="220" height="34" rx="4"/>
<text class="s" x="130" y="119" text-anchor="middle">encoder z (64-d)</text>
<path class="ln" d="M130,132 V150" marker-end="url(#r413sid)"/>
<rect class="bx" x="20" y="152" width="220" height="30" rx="4"/>
<text class="s" x="130" y="171" text-anchor="middle">level 1: nearest code → 17</text>
<path class="ln" d="M130,182 V194" marker-end="url(#r413sid)"/>
<text class="s m" x="138" y="192">r1 = z − q1</text>
<rect class="bx" x="20" y="196" width="220" height="30" rx="4"/>
<text class="s" x="130" y="215" text-anchor="middle">level 2: nearest code → 4</text>
<path class="ln" d="M130,226 V238" marker-end="url(#r413sid)"/>
<text class="s m" x="138" y="236">r2 = r1 − q2</text>
<rect class="bx" x="20" y="240" width="220" height="30" rx="4"/>
<text class="s" x="130" y="259" text-anchor="middle">level 3: nearest code → 92</text>
<text class="s m" x="20" y="290">A shared prefix groups similar items; a new item gets an ID from content.</text>
<rect class="bxo" x="280" y="44" width="230" height="34" rx="4"/>
<text class="s" x="395" y="65" text-anchor="middle">semantic ID: ⟨17, 4, 92⟩</text>
<path class="ln" d="M395,78 V96" marker-end="url(#r413sid)"/>
<rect class="bx" x="280" y="98" width="230" height="34" rx="4"/>
<text class="s" x="395" y="119" text-anchor="middle">history: SIDs of past items</text>
<path class="ln" d="M395,132 V150" marker-end="url(#r413sid)"/>
<rect class="bxa" x="280" y="152" width="230" height="34" rx="4"/>
<text class="s" x="395" y="173" text-anchor="middle">seq2seq Transformer</text>
<path class="ln" d="M395,186 V204" marker-end="url(#r413sid)"/>
<rect class="bx" x="280" y="206" width="230" height="34" rx="4"/>
<text class="s" x="395" y="227" text-anchor="middle">predict 17 → 4 → 92, one token at a time</text>
<text class="s m" x="280" y="262">A trie over valid SIDs keeps the output</text>
<text class="s m" x="280" y="280">to real items.</text>
</svg>
<figcaption>Residual quantization turns content into a short token tuple; the recommender then predicts tokens instead of scoring an embedding table.</figcaption>
</figure>

**Scaling:** HSTU (Zhai et al., 2024) argues that recommendation should be trained as sequential transduction, not as DLRM-style feature interaction, and introduces a pointwise attention unit with relative attention bias that scales to the trillion-parameter regime at Meta.

The throughline is complete. CF counted co-occurrence, MF compressed it into vectors, deep models learned features, two-tower split it for serving, sequential models read order, and generative models replaced the vector with a token sequence. The interface is the same at every step: a scoring function and a retrieval step.

## What held up

Three lessons cut across the hype:

1. **Serving shape decides architecture.** Two-tower survived because it makes retrieval cheap, not because its MLP is better.
2. **Evaluation protocol beats model novelty.** NCF's win disappeared against a fair MF baseline; many neural gains were tuning and sampling artefacts.
3. **Each era reuses the last one.** SASRec is attention over the same embeddings; TIGER is SASRec over tokens.

## The single fact

**Every recommender is a scoring function plus a retrieval step; the lineage is the story of where the score comes from and how cheaply it can be computed over a catalog.**

## Source list

1. BPR: Bayesian Personalized Ranking from Implicit Feedback (Rendle et al., 2009) — https://arxiv.org/abs/1205.2618
2. Neural Collaborative Filtering (He et al., WWW 2017) — https://arxiv.org/abs/1708.05031
3. Neural Collaborative Filtering vs. Matrix Factorization Revisited (Rendle et al., 2020) — https://arxiv.org/abs/2005.09683
4. Are We Really Making Much Progress? (Dacrema et al., RecSys 2019) — https://arxiv.org/abs/1907.06902
5. Self-Attentive Sequential Recommendation (SASRec, Kang & McAuley, ICDM 2018) — https://arxiv.org/abs/1808.09781
6. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer (Sun et al., CIKM 2019) — https://arxiv.org/abs/1904.06690
7. Session-based Recommendations with Recurrent Neural Networks (GRU4Rec, Hidasi et al., 2015) — https://arxiv.org/abs/1511.06939
8. Behavior Sequence Transformer for E-commerce Recommendation in Alibaba (BST, 2019) — https://arxiv.org/abs/1905.06874
9. S³-Rec: Self-Supervised Learning for Sequential Recommendation with Mutual Information Maximization (2020) — https://arxiv.org/abs/2008.07873
10. Wide & Deep Learning for Recommender Systems (Cheng et al., 2016) — https://arxiv.org/abs/1606.07792
11. DeepFM: A Factorization-Machine based Neural Network for CTR Prediction (Guo et al., 2017) — https://arxiv.org/abs/1703.04247
12. Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM, Naumov et al., 2019) — https://arxiv.org/abs/1906.00091
13. Neural Graph Collaborative Filtering (NGCF, Wang et al., SIGIR 2019) — https://arxiv.org/abs/1905.08108
14. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation (He et al., SIGIR 2020) — https://arxiv.org/abs/2002.02126
15. Deep Neural Networks for YouTube Recommendations (Covington et al., RecSys 2016) — https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/
16. Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations (Yi et al., RecSys 2019) — https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/
17. Recommendation as Language Processing (P5, Geng et al., 2022) — https://arxiv.org/abs/2203.13366
18. Recommender Systems with Generative Retrieval (TIGER, Rajput et al., NeurIPS 2023) — https://arxiv.org/abs/2305.05065
19. Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU, Zhai et al., 2024) — https://arxiv.org/abs/2402.17152
20. Deep Learning based Recommender System: A Survey and New Perspectives (Zhang et al., 2017) — https://arxiv.org/abs/1707.07435
21. Collaborative filtering, background and history — https://en.wikipedia.org/wiki/Collaborative_filtering
22. Matrix factorization for recommender systems, background — https://en.wikipedia.org/wiki/Matrix_factorization_(recommender_systems)
23. Item-item collaborative filtering, background — https://en.wikipedia.org/wiki/Item-item_collaborative_filtering
24. Netflix Prize, background and history — https://en.wikipedia.org/wiki/Netflix_Prize
