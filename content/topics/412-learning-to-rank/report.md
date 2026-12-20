# 412 — Learning to rank

**Part:** 11 Retrieval, Search & Generative Models > Ranking & Recommender Systems
**Status:** done
**Started:** 2026-12-20
**Method:** Read the section's long reads and primary papers -> notes -> report

## What we are looking at

**Learning to rank (LTR)**, or machine-learned ranking (MLR), is the use of machine learning to build a ranking model: a function that takes a query and a set of items and returns them in the order a user would want them. The training data is a collection of lists, each with a partial order over its items, given as a numeric or ordinal score, a relevance grade, or a binary judgment. The goal is to rank unseen lists the same way (Wikipedia: https://en.wikipedia.org/wiki/Learning_to_rank; Tie-Yan Liu, *Learning to Rank for Information Retrieval*, Springer 2011, https://doi.org/10.1007/978-3-642-14267-3).

This is the supervised-learning view of a problem that information retrieval (IR) had for decades solved with hand-tuned scoring functions such as BM25. The shift is the same one that happened in vision and speech: instead of writing the ranking formula, you show the system examples of good orderings and let it fit the formula (Chapelle et al., Yahoo! LTR Challenge overview, JMLR W&CP 14, 2011, https://proceedings.mlr.press/v14/chapelle11a.html).

The data has a shape that ordinary classification and regression do not have. Each **query** is a group; each group has a variable number of **documents**, each with a **feature vector** and a **relevance label**. Rows are not independent across a group, and the thing being predicted is not a label per row but an *ordering* of the rows. That single fact is the source of everything interesting in LTR.

## Retrieval vs. ranking: two stages, two jobs

A search engine never scores the whole corpus with its best model. Users expect an answer in a few hundred milliseconds at most (Wikipedia LTR: https://en.wikipedia.org/wiki/Learning_to_rank), so systems split the job in two:

- **Retrieval (candidate generation).** A cheap, recall-oriented first stage finds a few hundred or thousand plausible documents from millions. It typically uses an inverted index (BM25, Boolean, weighted AND) and/or a dense vector index over precomputed embeddings. Document representations can be precomputed offline because the document does not depend on the query at query time.
- **Ranking (scoring and re-ranking).** A more expensive, precision-oriented model orders those survivors using rich query-document features: BM25 and language-model scores, click features, freshness, PageRank-style static quality, semantic similarity, and the output of neural interactions. This is the stage LTR usually trains.

The funnel is the whole system design in one picture: retrieval is judged by **recall** (did the right document survive?), ranking by **precision at the top** (is the best document first?), usually measured with NDCG@k, MAP, ERR or MRR.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A three-stage funnel: retrieval uses BM25 and dense ANN to cut millions of documents to about 1,000; the learning-to-rank model uses query-document features to cut 1,000 to about 100; a cross-encoder or LLM re-ranks 100 to the top 10 shown. Each stage is narrower and more expensive per candidate.">
<text class="h" x="20" y="22">The funnel: cheap and broad, then expensive and narrow</text>
<rect class="bxa" x="20" y="40" width="440" height="54" rx="6"/>
<text x="240" y="62" text-anchor="middle">retrieval: BM25 + dense ANN</text>
<text class="s m" x="240" y="82" text-anchor="middle">millions of docs → ~1,000 · recall · precomputed doc vectors</text>
<rect class="bxa" x="70" y="120" width="340" height="54" rx="6"/>
<text x="240" y="142" text-anchor="middle">ranking: LTR model f(q, d)</text>
<text class="s m" x="240" y="162" text-anchor="middle">1,000 → ~100 · NDCG · 100+ query-doc features</text>
<rect class="bxa" x="130" y="200" width="220" height="54" rx="6"/>
<text x="240" y="222" text-anchor="middle">re-ranking: cross-encoder or LLM</text>
<text class="s m" x="240" y="242" text-anchor="middle">100 → 10 shown · most expensive per doc</text>
<path class="ln" d="M240,94 V120" marker-end="url(#r412d1)"/>
<path class="ln" d="M240,174 V200" marker-end="url(#r412d1)"/>
<text class="s m" x="20" y="274">latency budget for web search: a few hundred milliseconds</text>
<defs><marker id="r412d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Each stage keeps fewer items but can spend more compute on each one; retrieval optimizes recall, ranking optimizes the order at the top.</figcaption>
</figure>

The same split appears outside web search. In a recommender, **candidate generation** pulls hundreds of items from an ANN index over a two-tower model, then a **ranking** model scores them with user-item cross features, then a **re-ranking** layer applies diversity, business rules and context (Santhosh's RAG long read, `content/book/ch12/05-rag-semantic-search.md`, describes the same retrieve-then-rerank pattern for RAG). In ads, retrieval gets eligible ads, ranking predicts CTR and bid, and re-ranking handles allocation and pacing.

Two clarifications:

- **LTR is not only the second stage.** A dense retriever trained with a pairwise or listwise loss is also LTR, just applied to the retrieval stage. The same losses (RankNet, BPR, softmax) train embedding models.
- **The funnel changes the loss.** At the ranking stage the negatives are the survivors of retrieval, not random documents. A ranker trained on random negatives sees an easier distribution than it faces in production (this is the "candidate set bias" problem in recommender systems).

## Why you cannot just classify

Given a query with n documents, a ranking model outputs a permutation. If each document had an independent label and the loss were a sum over documents, you could use ordinary classification or regression. But the metrics that matter depend on the *sorted position* of each document:

- NDCG@k sums gain divided by log(rank + 1), so a document's contribution depends on which other documents are above it.
- MAP and MRR depend on where the first relevant document lands.
- ERR models a user who stops at the first satisfying result.

Viewed as a function of the model scores, these measures are "everywhere either discontinuous or flat", because they depend on the scores only through their sorted order (Burges, *From RankNet to LambdaRank to LambdaMART*, MSR-TR-2010-82, https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/; Burges, Ragno & Le, LambdaRank, NIPS 2006). The gradient is zero almost everywhere, and undefined at ties. So the central question of LTR is: *what differentiable surrogate do we minimize so that the resulting order is good under the real metric?*

The standard taxonomy, from Liu's monograph, groups answers into three families by their input, output, hypothesis and loss:

- **Pointwise:** input is one document, output is its score/grade, loss is regression or classification on that score.
- **Pairwise:** input is a pair of documents, output is a preference, loss is over the pair.
- **Listwise:** input is the whole list, output is a permutation (or a distribution over permutations), loss is over the list.

"Many experiments show that the listwise approach can usually achieve better performance than the pairwise and pointwise approaches, and the pairwise approach can usually achieve better performance than the pointwise approach" is the usual summary (Wikipedia LTR, citing Liu 2011). The ranking is not a theorem; it is an empirical pattern with important exceptions, especially with strong features and a well-tuned pointwise GBM.

## What we measure: ranking metrics

Let a query's result list have relevance grades `l_1 ... l_n` in the order presented.

**DCG@T and NDCG@T.** The form used by Burges et al. and by most LTR papers:

```
DCG@T = sum_{i=1..T} (2^{l_i} - 1) / log2(1 + i)
NDCG@T = DCG@T / maxDCG@T
```

where `maxDCG@T` is the DCG of the ideal ordering for that query, so NDCG@T is in [0, 1] and comparable across queries with different numbers of relevant documents (Burges 2010 TR, Eq. 5; Järvelin & Kekäläinen, SIGIR 2000, https://doi.org/10.1145/345508.345545). The original Järvelin-Kekäläinen formulation uses the graded relevance value as gain; the `2^l - 1` gain is the widely used variant that makes high grades dominate. Both share the log discount.

**MAP.** Mean Average Precision: for each query, average precision at every relevant document, then average over queries. It needs binary labels.

**MRR.** Mean reciprocal rank of the first relevant result; the right metric when there is one answer (QA, navigational queries) (Wikipedia MRR: https://en.wikipedia.org/wiki/Mean_reciprocal_rank).

**ERR.** Expected Reciprocal Rank replaces the binary "is it relevant" with a probability that the user is satisfied, `R_i = (2^{l_i} - 1) / 2^{l_max}`, and computes

```
ERR = sum_r (1/r) R_r prod_{i<r} (1 - R_i)
```

which models a user who reads down until satisfied (Chapelle, Metzler, Zhang & Grinspan, CIKM 2009, https://doi.org/10.1145/1645953.1646033; the formula is in Burges 2010 TR).

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Worked NDCG@4 example. Ranked grades 2, 0, 3, 1 give DCG 6.931; the ideal order 3, 2, 1, 0 gives 9.393; NDCG is 0.738. Moving the grade-3 document from position 3 to position 1 gives DCG 9.323 and NDCG 0.993, a change of about 0.255.">
<text class="h" x="20" y="22">NDCG@4 on one query</text>
<text class="s m" x="80" y="46" text-anchor="middle">ranked</text>
<text class="s m" x="250" y="46" text-anchor="middle">gain / discount</text>
<text class="s m" x="380" y="46" text-anchor="middle">ideal</text>
<rect class="bx" x="30" y="56" width="34" height="26"/><text class="mono" x="47" y="74" text-anchor="middle">2</text>
<text class="s mono" x="250" y="74" text-anchor="middle">3 / log2(2) = 3.000</text>
<rect class="bxo" x="380" y="56" width="34" height="26"/><text class="mono" x="397" y="74" text-anchor="middle">3</text>
<rect class="bx" x="30" y="88" width="34" height="26"/><text class="mono" x="47" y="106" text-anchor="middle">0</text>
<text class="s mono" x="250" y="106" text-anchor="middle">0 / log2(3) = 0</text>
<rect class="bxo" x="380" y="88" width="34" height="26"/><text class="mono" x="397" y="106" text-anchor="middle">2</text>
<rect class="bx" x="30" y="120" width="34" height="26"/><text class="mono" x="47" y="138" text-anchor="middle">3</text>
<text class="s mono" x="250" y="138" text-anchor="middle">7 / log2(4) = 3.500</text>
<rect class="bxo" x="380" y="120" width="34" height="26"/><text class="mono" x="397" y="138" text-anchor="middle">1</text>
<rect class="bx" x="30" y="152" width="34" height="26"/><text class="mono" x="47" y="170" text-anchor="middle">1</text>
<text class="s mono" x="250" y="170" text-anchor="middle">1 / log2(5) = 0.431</text>
<rect class="bxo" x="380" y="152" width="34" height="26"/><text class="mono" x="397" y="170" text-anchor="middle">0</text>
<path class="gr" d="M20,190 H300"/>
<text class="s mono" x="250" y="210" text-anchor="middle">DCG = 6.931</text>
<text class="s mono" x="250" y="230" text-anchor="middle">IDCG = 9.393</text>
<text class="s mono ok" x="250" y="250" text-anchor="middle">NDCG = 6.931 / 9.393 = 0.738</text>
<text class="s" x="20" y="278">Move the grade-3 doc from rank 3 to rank 1: NDCG 0.738 → 0.993 (Δ ≈ 0.255).</text>
</svg>
<figcaption>NDCG normalizes by the best achievable order, so the same DCG means different quality on queries with different grade profiles; the large Δ from one swap is exactly what LambdaRank turns into a weight.</figcaption>
</figure>

Every number above is checkable: `gain(2)=3`, `gain(3)=7`, `log2(2)=1`, `log2(4)=2`, and the ideal list is the grades sorted descending. The last line is the key intuition for LambdaRank: a swap near the top changes NDCG far more than a swap near the bottom.

## Training data and labels

An LTR row is `(query id, features, label)`, grouped by query. The label is a *relevance grade for this document to this query*, not a property of the document. The same URL can be perfect for one query and irrelevant for another, which is why the query group is the unit of both training and evaluation.

### Editorial judgments

Human assessors grade documents against a rubric. The Yahoo! challenge data used five grades, `{perfect, excellent, good, fair, bad}`, mapped to integers 4..0, judged by professional editors with written guidelines to reduce disagreement (Yahoo overview, §4.1). The TREC-style method for choosing *which* documents to judge is **pooling**: take the top k (Yahoo used top 5) from each participating system, merge them, and judge only that pool (Yahoo overview, Algorithm 1; TREC: https://trec.nist.gov/). Pooling makes labeling affordable but introduces **pool bias**: an unjudged document is usually treated as irrelevant, even if a new system would have retrieved it.

The standard benchmark sets show how the scale changed:

| Collection | Queries | Documents | Relevance levels | Features |
|---|---:|---:|---:|---:|
| LETOR 3.0 - Ohsumed | 106 | 16k | 3 | 45 |
| LETOR 3.0 - Gov | 575 | 568k | 2 | 64 |
| LETOR 4.0 | 2,476 | 85k | 3 | 46 |
| Yandex | 20,267 | 213k | 5 | 245 |
| Yahoo! | 36,251 | 883k | 5 | 700 |
| Microsoft (MSLR) | 31,531 | 3,771k | 5 | 136 |

(numbers from Table 1 of the Yahoo overview: https://proceedings.mlr.press/v14/chapelle11a.html; MSLR: https://www.microsoft.com/en-us/research/project/mslr/; LETOR: https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/)

### Click logs and biased feedback

Clicks are free, timely and reflect the real user, but they are not relevance judgments. Users click what they see, and they see what the ranker put on top. Treating click/no-click as a label reproduces the current ranker's position bias (Joachims, Swaminathan & Schnabel, *Unbiased Learning-to-Rank with Biased Feedback*, WSDM 2017, https://arxiv.org/abs/1608.04468; the IJCAI 2018 version is https://doi.org/10.24963/ijcai.2018/738).

The click models make the assumption explicit. In the cascade model, a user examines results from the top, and clicks on a document with some probability if it is relevant; after a click she may continue or stop (Craswell et al., *An experimental comparison of click position-bias models*, WSDM 2008, https://doi.org/10.1145/1341531.1341545). The simplest form is the **examination hypothesis**: `P(click | rank, doc) = P(examined | rank) * P(relevant | doc)`. The rank-only factor is the **propensity**.

Inverse propensity scoring (IPS) corrects the bias: weight each observed click by `1 / propensity` so that in expectation it counts like an unbiased judgment. Joachims et al. derive a propensity-weighted risk estimator, show it is unbiased when propensities are positive for relevant items, and plug it into Ranking SVM to get **Propensity SVM-Rank**. Propensities can be estimated from a small randomized pilot (swap documents to the top) rather than randomizing all production traffic. Follow-ups estimate propensities without intrusive randomization by using swaps or regression (Wang et al., *Learning to Rank with Selection Bias in Personal Search*, SIGIR 2016, https://doi.org/10.1145/2911451.2911537; Wang et al., *Position Bias Estimation for Unbiased Learning to Rank in Personal Search*, WSDM 2018, https://doi.org/10.1145/3159652.3159732; Ai et al., *Unbiased Learning to Rank with Unbiased Propensity Estimation*, SIGIR 2018, https://doi.org/10.1145/3209978.3209986). XGBoost now ships this idea as its experimental `lambdarank_unbiased` option (https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html).

### Other label sources

- **Pairwise preferences.** Clicked-vs-skipped documents, side-by-side judgments, or "A is better than B" from editors. RankNet and Ranking SVM consume pairs directly.
- **Query chains.** If a user reformulates after clicking nothing, the later query's results may be better; this yields implicit preferences between queries (Radlinski & Joachims, *Query chains*, KDD 2005, https://doi.org/10.1145/1081870.1081899).
- **Distillation.** A big teacher ranker (BERT, an LLM) labels unlabeled documents; a small student trains on the scores. This is now the main way LLM ranking quality reaches production latency (see Neural ranking).
- **LLM judgments.** Prompted relevance labels, used for evaluation and for cheap training data, with the caveats of cost, prompt sensitivity and contamination.

### Splitting and leakage

Always split **by query**, never by row. Documents from the same query in train and test leak the query's topic and inflate NDCG. Standard LTR datasets provide query-level folds for exactly this reason.

## The three approaches

<figure class="dg">
<svg viewBox="0 0 480 344" role="img" aria-label="One query with four documents graded 3, 0, 2, 1 viewed three ways. Pointwise treats each document as an example and regresses its grade. Pairwise compares documents, giving n(n-1)/2 pairs. Listwise treats the whole ordering as one example, a permutation. Instance counts per query are n, n(n-1)/2 and 1.">
<text class="h" x="20" y="22">Same query, three learning problems</text>
<text class="s m" x="20" y="58">pointwise</text>
<text class="s m" x="20" y="158">pairwise</text>
<text class="s m" x="20" y="258">listwise</text>
<rect class="bx" x="100" y="42" width="44" height="28"/><text class="mono" x="122" y="61" text-anchor="middle">3</text>
<rect class="bx" x="150" y="42" width="44" height="28"/><text class="mono" x="172" y="61" text-anchor="middle">0</text>
<rect class="bx" x="200" y="42" width="44" height="28"/><text class="mono" x="222" y="61" text-anchor="middle">2</text>
<rect class="bx" x="250" y="42" width="44" height="28"/><text class="mono" x="272" y="61" text-anchor="middle">1</text>
<text class="s m" x="320" y="61">regress each grade</text>
<rect class="bx" x="100" y="142" width="44" height="28"/><text class="mono" x="122" y="161" text-anchor="middle">3</text>
<rect class="bx" x="150" y="142" width="44" height="28"/><text class="mono" x="172" y="161" text-anchor="middle">0</text>
<rect class="bx" x="200" y="142" width="44" height="28"/><text class="mono" x="222" y="161" text-anchor="middle">2</text>
<rect class="bx" x="250" y="142" width="44" height="28"/><text class="mono" x="272" y="161" text-anchor="middle">1</text>
<path class="la" d="M122,138 Q147,112 172,138" marker-end="url(#r412d3)"/>
<path class="la" d="M122,138 Q197,102 272,138" marker-end="url(#r412d3)"/>
<path class="la" d="M222,138 Q247,112 272,138" marker-end="url(#r412d3)"/>
<text class="s m" x="320" y="161">order each pair</text>
<rect class="bx" x="100" y="242" width="44" height="28"/><text class="mono" x="122" y="261" text-anchor="middle">3</text>
<rect class="bx" x="150" y="242" width="44" height="28"/><text class="mono" x="172" y="261" text-anchor="middle">2</text>
<rect class="bx" x="200" y="242" width="44" height="28"/><text class="mono" x="222" y="261" text-anchor="middle">1</text>
<rect class="bx" x="250" y="242" width="44" height="28"/><text class="mono" x="272" y="261" text-anchor="middle">0</text>
<path class="la" d="M98,238 H298" marker-end="url(#r412d3)"/>
<text class="s m" x="320" y="261">one permutation</text>
<text class="s m" x="20" y="318">instances per query: n · n(n−1)/2 · 1</text>
<defs><marker id="r412d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The same four graded documents become four regression rows, six preference pairs, or one permutation; the choice changes both the loss and the cost.</figcaption>
</figure>

## Pointwise ranking

The pointwise view drops the group: each `(query, document)` pair is an independent example, and you predict its grade with regression, classification or ordinal regression (Liu 2011; Wikipedia LTR). Sub-flavours:

- **Regression.** Minimize `(f(x) - y)^2` with any regressor (linear, GBM, neural net). This is the classic "relevance score" model and still a strong baseline when features are good.
- **Classification.** Treat each grade as a class (binary relevant/not, or multiclass 0..4) and minimize cross-entropy. This is what monoBERT does: a BERT cross-encoder with a sigmoid on `[CLS]` and binary cross-entropy (Nogueira & Cho, *Passage Re-ranking with BERT*, https://arxiv.org/abs/1901.04085).
- **Ordinal regression.** Grades are ordered, so model thresholds: `P(y > r | x)` for r = 0..K-1. PRank is the perceptron version (Crammer & Singer 2002); **McRank** combines multiple classification with gradient boosting and takes the expected grade `E[y] = sum_k k * P(y=k)` (Li, Burges & Wu, NIPS 2007).

The loss is `sum_{q,d} l(f(x_{q,d}), y_{q,d})`. The model never sees another document from the same query, so it cannot learn that a grade-3 document matters more when a grade-2 document is above it. It also inherits whatever the grade scale is: a regression on 0..4 implicitly assumes equal spacing between grades.

Where pointwise wins: it is simple, it parallelizes, it reuses every tabular and neural model, and it gives calibrated per-document scores that downstream systems (ads, blends) can combine. Where it loses: it optimizes a per-document loss, not the order, so its NDCG is usually below a pairwise or listwise model with the same features (Liu 2011; ListNet reports better MAP/NDCG for listwise than pointwise-style pairwise baselines).

## Pairwise ranking

Pairwise methods turn ranking into classification over pairs. For two documents i and j with `y_i > y_j`, the pair `(x_i - x_j)` gets a positive label; the model learns `h(x_i, x_j) > 0`. The loss is `sum_{q} sum_{i,j: y_i > y_j} l(f(x_i) - f(x_j))` (Yahoo overview, §2).

- **Ranking SVM (RankSVM).** Minimize `½ ||w||² + C sum ξ_{i,j}` subject to `w·Φ(q, d_i) > w·Φ(q, d_j) + 1 - ξ_{i,j}` for every observed preference. It is the hinge loss on pairs with a margin, a convex QP, and it maximizes Kendall's τ between the predicted and observed order. Joachims applied it to clickthrough data (preferences from clicked vs skipped links) and reported that after a couple hundred training queries it beat Google on the meta-search experiment (Joachims, *Optimizing Search Engines using Clickthrough Data*, KDD 2002, https://doi.org/10.1145/775047.775067).
- **RankBoost.** Boosts over pairs with an exponential loss (Freund et al., JMLR 2003).
- **RankNet.** A neural net with a probabilistic pairwise cost. For a pair with `i` more relevant than `j`, `P_ij = 1 / (1 + exp(-σ(s_i - s_j)))` and the cost is binary cross-entropy against the target `P̄_ij = ½(1 + S_ij)`. The gradient with respect to the two scores can be written as a single pair force `λ_ij` (Burges et al., *Learning to rank using gradient descent*, ICML 2005, https://doi.org/10.1145/1102351.1102363):

```
C = -P̄_ij log P_ij - (1 - P̄_ij) log(1 - P_ij)
λ_ij = ∂C/∂s_i = -σ / (1 + exp(σ(s_i - s_j)))      when i is more relevant
λ_i = sum_{j: i>j} λ_ij - sum_{j: j>i} λ_ji
```

- **FRank.** RankNet with a fidelity loss instead of cross-entropy (Tsai et al., SIGIR 2007, https://doi.org/10.1145/1277741.1277808).
- **GBRank.** Pairwise hinge/quadratic loss trained with gradient boosting (Zheng et al., SIGIR 2007).
- **BPR.** The recommender version for implicit feedback: `p(i >_u j | Θ) = σ(x̂_uij)`, maximize the likelihood of observed user-item pairs over unobserved ones, which is equivalent to AUC optimization (Rendle et al., *BPR*, UAI 2009, https://arxiv.org/abs/1205.2618).

Pairwise advantages: it uses relative judgments (easier and more consistent than absolute grades), it learns only score *differences* (so arbitrary score offsets do not matter), and it matches the AUC/ordering goal directly. RankNet's factorization also cut training from roughly quadratic in documents per query to roughly linear, a 5.1x speedup for a one-layer net and 8.0x for a two-layer net in the LambdaRank paper's experiments (Burges, Ragno & Le, NIPS 2006; Burges 2010 TR, §2.1).

Pairwise disadvantages: O(n²) pairs per query, pairs are not independent, and every pair is weighted equally. A swap at the top and a swap at the bottom have the same loss, even though the top swap changes NDCG much more. That observation is the bridge to LambdaRank.

## Listwise ranking

Listwise methods take the entire list as the instance and define a loss over the predicted list, often directly on a ranking metric or a probabilistic model of permutations.

- **ListNet.** Define a *permutation probability* using an increasing positive function φ:

```
P_s(π) = prod_{j=1..n} φ(s_{π(j)}) / sum_{k=j..n} φ(s_{π(k)})
```

This is the Plackett-Luce model of the permutation. It is expensive to compute over n! permutations, so ListNet uses the **top-one probability** `P_s(j) = φ(s_j) / sum_k φ(s_k)`, which has a closed form (Theorem 6 in the paper), and minimizes the cross-entropy between the top-one distributions of the true grades and the predicted scores:

```
L(y, z) = - sum_j P_y(j) log P_z(j)
```

With φ = exp this is softmax cross-entropy over documents. The paper shows that for n = 2 it reduces to the RankNet pairwise loss, and that its per-query cost is O(n) rather than RankNet's O(n²) (Cao, Qin, Liu, Tsai & Li, ICML 2007, https://doi.org/10.1145/1273496.1273513).
- **ListMLE.** Maximum likelihood over the ground-truth permutation under the same Plackett-Luce model: `L = -sum_j log [ exp(s_{π*(j)}) / sum_{k>=j} exp(s_{π*(k)}) ]`. It is ListNet with the full permutation likelihood instead of top-one, and it is consistent (Xia, Liu, Wang, Zhang & Li, *Listwise approach to learning to rank*, ICML 2008, https://doi.org/10.1145/1390156.1390306).
- **SoftRank.** Propagates a Gaussian distribution over scores to a smooth distribution over ranks, then computes a smooth NDCG (Taylor et al., WSDM 2008, https://doi.org/10.1145/1341531.1341544).
- **AdaRank.** Boosts with the IR measure itself as the reward (Xu & Li, SIGIR 2007, https://doi.org/10.1145/1277741.1277809).
- **ApproxNDCG.** Replaces the discontinuous rank in NDCG with a differentiable approximation based on `1/(1 + exp(-s))` pairs, so NDCG can be gradient-optimized directly (Qin, Liu & Li, SIGIR 2010).
- **LambdaLoss.** A probabilistic framework that treats NDCG as a latent variable and derives a family of losses; it shows that LambdaRank-style gradients correspond to optimizing a bound on NDCG, and proposes metric-specific losses such as NDCG-Loss2 (Wang, Li, Golbandi, Bendersky & Najork, *The LambdaLoss Framework for Ranking Metric Optimization*, CIKM 2018, https://doi.org/10.1145/3269206.3271784).

Listwise advantages: the loss matches the evaluation object, it accounts for interactions between documents, and with deep models it usually gives the best NDCG. Disadvantages: the permutation distribution is expensive (n! or O(n²) pairwise terms), the loss is usually non-convex, and implementation is subtler than pointwise or pairwise. In practice "listwise" spans a spectrum: ListNet's top-one cross-entropy is cheap and almost pairwise in cost; LambdaLoss and ApproxNDCG are metric-driven but approximate.

## LambdaMART

### Prerequisite: gradient boosting (04 Classical ML › Gradient Boosting)

Gradient boosting builds an additive model `F_N(x) = sum_i α_i f_i(x)` where each `f_i` is a weak learner (usually a regression tree). At round m, compute the negative gradient (pseudo-residual) `-∂L/∂F_{m-1}(x_i)` for each example, fit a tree to those residuals, choose a leaf value γ per leaf (line search or a Newton step), and add it with a shrinkage factor η: `F_m = F_{m-1} + η γ`. Small η (0.01-0.05) plus early stopping on validation is the standard recipe; more trees never hurt a random forest, but they do overfit a booster (Friedman, *Greedy function approximation*, Annals of Statistics 2001, https://doi.org/10.1214/aos/1013203451; Santhosh's long read `content/book/ch05/04-ensemble-methods.md`).

MART is the version for trees. Its key property for LTR is that it only needs the gradient of the loss with respect to the model score, `∂C/∂F`, not a differentiable loss in the parameters. That is exactly what LambdaRank provides.

### LambdaRank: the gradient is the algorithm

LambdaRank starts from RankNet's pair force and multiplies it by the change in the target metric caused by swapping the two documents:

```
λ_ij = -σ / (1 + exp(σ(s_i - s_j))) * |ΔZ_ij|
```

where Z is NDCG (or ERR, MAP, MRR...). The λ's are accumulated per document, `λ_i = sum_j λ_ij - sum_j λ_ji`, and the model is updated along those forces. The trick is that the documents are sorted by score first, so the metric change is computed on the actual ranked list, and the gradient is defined at that ordering even though the metric is non-differentiable. The paper gives necessary and sufficient conditions (Poincaré lemma) for the λ's to be the gradient of some implicit cost, and shows empirically that this procedure maximizes NDCG (Burges, Ragno & Le, NIPS 2006; Burges 2010 TR, §4).

The intuition: λ_ij is "how much I want i above j" times "how much it matters for the metric". A pair of documents near the top with very different grades gets a large force; a pair near the bottom gets almost none.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="RankNet pair pipeline. Feature vectors x_i and x_j go through the same scoring function f to scores s_i and s_j. Their difference goes through a sigmoid to P_ij, then cross-entropy C. The pair force lambda_ij flows back equally and oppositely to the two documents.">
<text class="h" x="20" y="22">One pair, forward and backward</text>
<rect class="bx" x="20" y="50" width="56" height="28"/><text class="s mono" x="48" y="69" text-anchor="middle">x_i</text>
<rect class="bx" x="20" y="130" width="56" height="28"/><text class="s mono" x="48" y="149" text-anchor="middle">x_j</text>
<rect class="bxa" x="104" y="50" width="46" height="28"/><text class="s mono" x="127" y="69" text-anchor="middle">f</text>
<rect class="bxa" x="104" y="130" width="46" height="28"/><text class="s mono" x="127" y="149" text-anchor="middle">f</text>
<rect class="bx" x="178" y="50" width="56" height="28"/><text class="s mono" x="206" y="69" text-anchor="middle">s_i</text>
<rect class="bx" x="178" y="130" width="56" height="28"/><text class="s mono" x="206" y="149" text-anchor="middle">s_j</text>
<path class="ln" d="M76,64 H104" marker-end="url(#r412d4)"/>
<path class="ln" d="M76,144 H104" marker-end="url(#r412d4)"/>
<path class="ln" d="M150,64 H178" marker-end="url(#r412d4)"/>
<path class="ln" d="M150,144 H178" marker-end="url(#r412d4)"/>
<circle class="bx" cx="270" cy="104" r="16"/><text x="270" y="109" text-anchor="middle">−</text>
<path class="ln" d="M234,64 L258,94" marker-end="url(#r412d4)"/>
<path class="ln" d="M234,144 L258,114" marker-end="url(#r412d4)"/>
<rect class="bxa" x="304" y="88" width="58" height="32" rx="4"/><text class="s mono" x="333" y="109" text-anchor="middle">sigmoid</text>
<path class="ln" d="M286,104 H304" marker-end="url(#r412d4)"/>
<rect class="bxo" x="382" y="88" width="76" height="32" rx="4"/><text class="s mono" x="420" y="109" text-anchor="middle">P_ij</text>
<path class="ln" d="M362,104 H382" marker-end="url(#r412d4)"/>
<path class="lw" d="M420,120 V220 H206 V164" marker-end="url(#r412d4w)"/>
<path class="lw" d="M206,220 V164" marker-end="url(#r412d4w)" opacity="0"/>
<text class="s wa" x="430" y="180" text-anchor="end">λ_ij back to both docs</text>
<text class="s mono" x="20" y="268">λ_ij = −σ/(1+e^{σ(s_i−s_j)}) · |ΔNDCG_ij|</text>
<text class="s m" x="20" y="290">the pair pushes i up and j down by the same amount</text>
<defs>
<marker id="r412d4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="r412d4w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
</defs>
</svg>
<figcaption>Forward: two feature vectors, one shared scorer, a score difference, a sigmoid and a cross-entropy. Backward: the pair force λ_ij, scaled in LambdaRank by |ΔNDCG|.</figcaption>
</figure>

### LambdaMART: MART on lambda gradients

LambdaMART is LambdaRank implemented with boosted regression trees (Burges 2010 TR, §7; Wu, Burges, Svore & Gao, *Adapting boosting for information retrieval measures*, Information Retrieval 13, 2010, https://doi.org/10.1007/s10791-009-9112-1). Each tree fits the per-document λ's, using least-squares splits; each leaf then gets a Newton step

```
γ_leaf = sum_{i in leaf} λ_i / sum_{i in leaf} h_i
h_i = sum_j |ΔZ_ij| σ ρ_ij (1 - ρ_ij),  ρ_ij = 1/(1+exp(σ(s_i - s_j)))
```

and the model updates `F_m = F_{m-1} + η γ`. The Newton value is the ratio of the summed gradient to the summed curvature, so leaves with large forces but saturated probabilities do not move too far. The algorithm in the TR is, in full:

1. Initialize `F_0` (zero or a base model).
2. For each tree m: for every query, sort by the current scores, compute every pair's λ_ij with its |ΔZ|, accumulate λ_i and h_i.
3. Fit a regression tree to the λ_i (least squares).
4. Set each leaf to the Newton ratio above.
5. Add the tree scaled by the learning rate.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The LambdaMART training loop. Current scores are sorted per query; lambdas and curvatures are computed from pairs weighted by delta NDCG; a regression tree is fit to the lambdas; leaf values are Newton steps; the tree is added with a learning rate; repeat.">
<text class="h" x="20" y="22">LambdaMART: one round</text>
<rect class="bxa" x="20" y="44" width="170" height="50" rx="5"/>
<text class="s" x="105" y="64" text-anchor="middle">current scores</text>
<text class="s mono m" x="105" y="82" text-anchor="middle">F_{m−1}(x)</text>
<rect class="bxa" x="290" y="44" width="170" height="50" rx="5"/>
<text class="s" x="375" y="64" text-anchor="middle">sort each query</text>
<text class="s mono m" x="375" y="82" text-anchor="middle">rank 1..n</text>
<rect class="bxa" x="20" y="134" width="170" height="50" rx="5"/>
<text class="s" x="105" y="154" text-anchor="middle">per-pair λ and curvature</text>
<text class="s mono m" x="105" y="172" text-anchor="middle">λ_ij = −σ ρ (1−ρ) |ΔZ|</text>
<rect class="bxa" x="290" y="134" width="170" height="50" rx="5"/>
<text class="s" x="375" y="154" text-anchor="middle">sum per document</text>
<text class="s mono m" x="375" y="172" text-anchor="middle">λ_i, h_i</text>
<rect class="bxa" x="20" y="224" width="170" height="50" rx="5"/>
<text class="s" x="105" y="244" text-anchor="middle">fit regression tree</text>
<text class="s mono m" x="105" y="262" text-anchor="middle">splits on λ</text>
<rect class="bxo" x="290" y="224" width="170" height="50" rx="5"/>
<text class="s" x="375" y="244" text-anchor="middle">Newton leaf values</text>
<text class="s mono m" x="375" y="262" text-anchor="middle">γ = Σλ / Σh</text>
<path class="ln" d="M190,72 H290" marker-end="url(#r412d5)"/>
<path class="ln" d="M375,94 V134" marker-end="url(#r412d5)"/>
<path class="ln" d="M290,162 H190" marker-end="url(#r412d5)"/>
<path class="ln" d="M105,184 V224" marker-end="url(#r412d5)"/>
<path class="ln" d="M190,248 H290" marker-end="url(#r412d5)"/>
<path class="lo" d="M375,224 V110 H190 V94" marker-end="url(#r412d5o)"/>
<text class="s ok" x="380" y="290" text-anchor="middle">F_m = F_{m−1} + η γ</text>
<defs>
<marker id="r412d5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="r412d5o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
</defs>
</svg>
<figcaption>Each round turns scores into lambdas, lambdas into a tree, and the tree into a small update; the loop is plain MART with a metric-aware gradient.</figcaption>
</figure>

### Why it became the default

- **It optimizes the metric you care about** without needing a differentiable metric.
- **It is fast enough for large datasets**: trees, histogram splits and the O(n log n) sort per query.
- **It won the 2010 Yahoo! Learning to Rank Challenge (Track 1)**: an ensemble of 12 models, 8 of them LambdaMART, 2 LambdaRank neural nets and 2 logistic regressions, won with an ensemble. Four LambdaMARTs were trained on ERR, four on NDCG (Yahoo overview, §6.2; the TR abstract).
- **Every major library has it**: LightGBM's `lambdarank`, XGBoost's `rank:ndcg`, `rank:map`, `rank:pairwise`, CatBoost's `LambdaMart`, `YetiRank`, `PairLogit`, `StochasticRank`.

Library details that matter:

- **LightGBM.** `objective=lambdarank`; `label_gain` defaults to `0,1,3,7,...,2^30-1` (gain of label i is `2^i - 1`); `lambdarank_truncation_level=30` controls how many top results get pairs, and should be slightly above the NDCG cutoff k (e.g. k+3); `lambdarank_norm=true` normalizes lambdas across queries; `ndcg_eval_at` defaults to 1,2,3,4,5 (https://lightgbm.readthedocs.io/en/latest/Parameters.html).
- **XGBoost.** `objective=rank:ndcg` is the default LTR objective and implements LambdaMART; `rank:pairwise` is the RankNet loss with `|ΔZ| = 1`; groups are passed with `qid`; pair construction is `mean` or `topk`; `lambdarank_unbiased` implements Unbiased LambdaMART (https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html).
- **CatBoost.** Ranking losses include `PairLogit`, `YetiRank`, `YetiRankPairwise`, `LambdaMart`, `StochasticRank`, `QuerySoftMax`, `QueryCrossEntropy`, plus metrics `NDCG`, `ERR`, `MAP`, `MRR`, `PFound` (https://catboost.ai/docs/en/concepts/loss-functions-ranking).

### Hyperparameters and gotchas

- `num_leaves` / `max_depth`: shallow trees (depth 3-8) are the norm; LambdaMART is not a place for huge trees.
- `learning_rate` 0.01-0.1 with early stopping on validation NDCG.
- `min_data_in_leaf`: large enough to keep leaf Newton ratios stable.
- `lambdarank_truncation_level`: if k is the metric cutoff, set it slightly higher than k. Pairs beyond it are wasted compute and can dilute the metric signal.
- `label_gain`: must reflect your grade semantics; default `2^i - 1` is a strong exponential prior. If your grades are already meaningful utilities, set custom gains.
- Data must be sorted by query id for most implementations, and validation must contain whole groups.
- NDCG@k with k smaller than the list length is the usual target; evaluating with a different k than you train on is a classic silent mismatch.

## Neural ranking

The features in classical LTR were hand-built (BM25, TF-IDF, PageRank, click counts). Neural rankers learn the representation and the interaction end to end. Three architectures cover most of the design space:

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three neural ranking architectures. Bi-encoder: separate query and document encoders produce vectors compared by dot product, so document vectors are precomputed. Cross-encoder: query and document are concatenated and run through one transformer, giving a score but no precomputation. Late interaction: separate encoders produce token vectors, then a MaxSim matrix compares them cheaply.">
<text class="h" x="20" y="22">Three ways to spend the neural budget</text>
<text class="s m" x="20" y="52">bi-encoder</text>
<rect class="bxa" x="110" y="38" width="80" height="28"/><text class="s" x="150" y="57" text-anchor="middle">query enc</text>
<rect class="bxa" x="110" y="76" width="80" height="28"/><text class="s" x="150" y="95" text-anchor="middle">doc enc</text>
<rect class="bx" x="230" y="38" width="56" height="28"/><text class="s mono" x="258" y="57" text-anchor="middle">v_q</text>
<rect class="bx" x="230" y="76" width="56" height="28"/><text class="s mono" x="258" y="95" text-anchor="middle">v_d</text>
<circle class="bx" cx="330" cy="71" r="14"/><text x="330" y="76" text-anchor="middle">·</text>
<text class="s ok" x="360" y="66">precompute v_d</text>
<text class="s m" x="360" y="84">→ ANN index</text>
<path class="ln" d="M190,52 H230" marker-end="url(#r412d6)"/>
<path class="ln" d="M190,90 H230" marker-end="url(#r412d6)"/>
<path class="ln" d="M286,52 L318,64" marker-end="url(#r412d6)"/>
<path class="ln" d="M286,90 L318,78" marker-end="url(#r412d6)"/>
<path class="gr" d="M20,120 H460"/>
<text class="s m" x="20" y="146">cross-encoder</text>
<rect class="bx" x="110" y="130" width="130" height="26"/><text class="s" x="175" y="148" text-anchor="middle">[CLS] q [SEP] d</text>
<rect class="bxa" x="270" y="130" width="100" height="26"/><text class="s" x="320" y="148" text-anchor="middle">transformer</text>
<rect class="bxo" x="400" y="130" width="60" height="26"/><text class="s mono" x="430" y="148" text-anchor="middle">score</text>
<path class="ln" d="M240,143 H270" marker-end="url(#r412d6)"/>
<path class="ln" d="M370,143 H400" marker-end="url(#r412d6)"/>
<text class="s wa" x="320" y="176" text-anchor="middle">no precompute: one forward pass per pair</text>
<path class="gr" d="M20,196 H460"/>
<text class="s m" x="20" y="222">late interaction</text>
<rect class="bxa" x="130" y="208" width="80" height="26"/><text class="s" x="170" y="226" text-anchor="middle">query enc</text>
<rect class="bxa" x="130" y="244" width="80" height="26"/><text class="s" x="170" y="262" text-anchor="middle">doc enc</text>
<rect class="bx" x="240" y="208" width="80" height="26"/><text class="s mono" x="280" y="226" text-anchor="middle">Q: 32×128</text>
<rect class="bx" x="240" y="244" width="80" height="26"/><text class="s mono" x="280" y="262" text-anchor="middle">D: 200×128</text>
<rect class="bxo" x="350" y="226" width="90" height="28"/><text class="s" x="395" y="245" text-anchor="middle">MaxSim → s</text>
<path class="ln" d="M210,221 H240" marker-end="url(#r412d6)"/>
<path class="ln" d="M210,257 H240" marker-end="url(#r412d6)"/>
<path class="ln" d="M320,221 L350,235" marker-end="url(#r412d6)"/>
<path class="ln" d="M320,257 L350,245" marker-end="url(#r412d6)"/>
<text class="s ok" x="395" y="278" text-anchor="middle">precompute D tokens</text>
<text class="s m" x="20" y="312">more interaction → better score, higher cost per candidate</text>
<defs><marker id="r412d6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The bi-encoder can index documents offline but loses token-level interaction; the cross-encoder sees both texts together but cannot cache; late interaction keeps token vectors and does the expensive part cheaply.</figcaption>
</figure>

- **Representation-based / bi-encoder.** Encode query and document separately into vectors, score with cosine or dot product. Document vectors are precomputed, so retrieval is an ANN lookup. **DSSM** was the early deep version: two towers (query and document) trained on clickthrough data with a softmax over the clicked document and random negatives, cosine similarity as the relevance score (Huang et al., CIKM 2013, https://doi.org/10.1145/2505515.2505665). Two-tower recommenders are the same idea for user/item.
- **Interaction-based / cross-encoder.** Concatenate query and document and run one transformer; the output is a relevance score. **monoBERT** does exactly this with BERT-base and a `[CLS]` classification head, trained with binary cross-entropy on MS MARCO; it reached the top of the MS MARCO passage leaderboard and improved MRR@10 by 27% relative over the previous state of the art on that setup (Nogueira & Cho 2019, https://arxiv.org/abs/1901.04085). The cost is one full forward pass per candidate, so it only runs on the top 50-100 survivors. **duoBERT** adds a pairwise second stage: score pairs of candidates, aggregate the pairwise logits, and re-order.
- **Late interaction.** Encode separately, but keep all token vectors, and score with `MaxSim`: for each query token, find its max cosine with any document token and sum. **ColBERT** does this and reports competitive effectiveness with BERT-based rankers while running two orders of magnitude faster with four orders of magnitude fewer FLOPs per query (Khattab & Zaharia, SIGIR 2020, https://arxiv.org/abs/2004.12832). The document token matrix is precomputable, so it sits between the two extremes.
- **LLM rerankers.** Treat the top-k passages as a prompt and ask the model to output an ordering. **RankGPT** uses a sliding window of permutations, handles lists larger than the context by re-ranking windows and merging, and shows that a distilled 440M model can outperform a 3B supervised model on BEIR (Sun et al., EMNLP 2023, https://arxiv.org/abs/2304.09542). The cost is many LLM calls, so this is the last stage, and distillation is the way to production.

Losses carry over from classical LTR: pointwise BCE, pairwise RankNet, listwise softmax (ListNet), ApproxNDCG, LambdaLoss. The main differences are that features are learned rather than given, and that the same model family can be used as a retriever, a ranker or a reranker depending on where you put the interaction.

## The practical stack

A working search or recommender system looks like this:

1. **Query understanding.** Spell correction, tokenization, intent classification, query rewriting/expansion, filters (price, location), and embedding the query. The output is a normalized query plus structured constraints.
2. **Candidate generation.** BM25 over an inverted index, dense ANN over embeddings, and often both fused with Reciprocal Rank Fusion. Keep it recall-oriented and cheap.
3. **Ranking.** The LTR model scores each candidate with query, document and interaction features. This is where LambdaMART or a neural ranker lives.
4. **Re-ranking.** Cross-encoder or LLM over the top 50-100, then diversity (MMR), deduplication, business rules, ads allocation, personalization.
5. **Evaluation.** Offline NDCG/MAP/ERR on query-held-out data; online A/B on CTR, satisfaction, and revenue; counterfactual or interleaving tests when traffic is scarce.

In e-commerce the ranking features are different but the architecture is identical: query-product relevance, category match, price, availability, margin, seller quality, personalization, and position-bias-corrected click features. The LTR model usually predicts multiple objectives (click, add-to-cart, purchase) and the final order blends them with business weights.

## Code

A minimal NDCG and a RankNet pair force, enough to implement the core of LambdaMART's gradient by hand:

```python
import numpy as np

def ndcg(grades, k=None):
    g = np.asarray(grades, dtype=float)[:k]
    disc = 1.0 / np.log2(np.arange(2, len(g) + 2))
    dcg = ((2 ** g - 1) * disc).sum()
    ideal = np.sort(g)[::-1]
    idcg = ((2 ** ideal - 1) * disc).sum()
    return dcg / idcg if idcg > 0 else 0.0

def ranknet_lambdas(scores, grades, sigma=1.0):
    """Return dC/ds for every doc, pairwise logistic loss, no metric weighting."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(grades, dtype=float)
    lam = np.zeros_like(s)
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if y[i] == y[j]:
                continue
            hi, lo = (i, j) if y[i] > y[j] else (j, i)
            rho = 1.0 / (1.0 + np.exp(sigma * (s[hi] - s[lo])))
            g = -sigma * rho * (1.0 - rho)          # magnitude of dC/d(s_hi-s_lo)
            lam[hi] += g
            lam[lo] -= g
    return lam
```

To turn this into LambdaRank, multiply each pair's `g` by `abs(ndcg_after_swap - ndcg_before)`. To turn it into LambdaMART, fit a regression tree to `lam`, set leaf values to `sum(lam)/sum(h)` with `h` the second derivative `sigma**2 * rho * (1-rho) * abs(delta)`, and add the tree.

## Pitfalls

- **Splitting by row instead of by query.** The most common LTR bug; it leaks the query and inflates NDCG.
- **Training on a different k than you evaluate.** `lambdarank_truncation_level` and `ndcg_eval_at` should match the product cutoff.
- **Label gain mismatch.** Default `2^i - 1` implies an exponential value of grades; a custom gain changes what the model optimizes.
- **Treating clicks as labels.** Use propensity weighting or a click model, or you train the current ranker's bias.
- **Unjudged documents.** Pool bias makes new systems look worse; use multiple pools or treat unjudged as uncertain.
- **Pair explosion.** O(n²) per query is fine for n=100, painful for n=10,000; sample pairs or truncate.
- **No baseline.** Always report pointwise regression and BM25 baselines; a LambdaMART that beats only itself has shown nothing.
- **Offline-online gap.** NDCG on editorial labels does not always move the business metric; keep an online test.

## Recall

1. What do pointwise methods ignore that pairwise methods use?
2. Write NDCG@k and explain what the denominator does.
3. In LambdaRank, why is the pair force multiplied by |ΔNDCG|?
4. What does LambdaMART's leaf value `Σλ / Σh` do that a plain average of λ would not?
5. Why is ListNet's top-one probability cheaper than its permutation probability?
6. Why does a bi-encoder allow an ANN index while a cross-encoder does not?
7. Why is a click not a relevance label?

<details><summary>Answers</summary>

1. The relative order of documents within a query. Pointwise sees one document at a time; pairwise sees pairs and learns only score differences.
2. `NDCG@k = DCG@k / IDCG@k` with `DCG@k = Σ_{i≤k}(2^{l_i}-1)/log2(1+i)`. The denominator is the DCG of the ideal ordering, which makes scores comparable across queries with different grade profiles.
3. The RankNet force alone treats every pair as equally important; |ΔNDCG| weights a pair by how much the actual metric changes if the two documents swap, so top-of-list pairs dominate.
4. It is a Newton step: dividing by the summed curvature (the Hessian) takes a smaller step where the sigmoid is saturated, which is more stable than averaging gradients.
5. The permutation probability sums over n! permutations; the top-one probability collapses to a softmax over n scores (Theorem 6).
6. A bi-encoder maps each document to a vector independently of the query, so document vectors can be computed offline and indexed; a cross-encoder's representation depends on the query-document pair, so nothing can be cached.
7. Clicks depend on position and presentation, not only relevance; a top result gets clicked because it was seen. Propensity weighting or a click model is needed to recover relevance.

</details>

## References

- Tie-Yan Liu. *Learning to Rank for Information Retrieval.* Springer, 2011. https://doi.org/10.1007/978-3-642-14267-3
- Wikipedia. *Learning to rank.* https://en.wikipedia.org/wiki/Learning_to_rank
- O. Chapelle, Y. Chang, T.-Y. Liu. *Yahoo! Learning to Rank Challenge Overview.* JMLR W&CP 14, 2011. https://proceedings.mlr.press/v14/chapelle11a.html
- C. Burges. *From RankNet to LambdaRank to LambdaMART: An Overview.* MSR-TR-2010-82. https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/
- C. Burges, T. Shaked, E. Renshaw, A. Lazier, M. Deeds, N. Hamilton, G. Hullender. *Learning to rank using gradient descent.* ICML 2005. https://doi.org/10.1145/1102351.1102363
- C. Burges, R. Ragno, Q. V. Le. *Learning to Rank with Nonsmooth Cost Functions.* NIPS 2006. https://doi.org/10.7551/mitpress/7503.003.0029
- Q. Wu, C. Burges, K. Svore, J. Gao. *Adapting boosting for information retrieval measures.* Information Retrieval 13, 2010. https://doi.org/10.1007/s10791-009-9112-1
- Z. Cao, T. Qin, T.-Y. Liu, M.-F. Tsai, H. Li. *Learning to rank: from pairwise approach to listwise approach.* ICML 2007. https://doi.org/10.1145/1273496.1273513
- F. Xia, T.-Y. Liu, J. Wang, H. Zhang, H. Li. *Listwise approach to learning to rank: theory and algorithm.* ICML 2008. https://doi.org/10.1145/1390156.1390306
- T. Joachims. *Optimizing search engines using clickthrough data.* KDD 2002. https://doi.org/10.1145/775047.775067
- K. Järvelin, J. Kekäläinen. *IR evaluation methods for retrieving highly relevant documents.* SIGIR 2000. https://doi.org/10.1145/345508.345545
- O. Chapelle, D. Metzler, Y. Zhang, P. Grinspan. *Expected reciprocal rank for graded relevance.* CIKM 2009. https://doi.org/10.1145/1645953.1646033
- X. Wang, C. Li, N. Golbandi, M. Bendersky, M. Najork. *The LambdaLoss Framework for Ranking Metric Optimization.* CIKM 2018. https://doi.org/10.1145/3269206.3271784
- T. Joachims, A. Swaminathan, T. Schnabel. *Unbiased Learning-to-Rank with Biased Feedback.* WSDM 2017. https://arxiv.org/abs/1608.04468
- N. Craswell, O. Zoeter, M. Taylor, B. Ramsey. *An experimental comparison of click position-bias models.* WSDM 2008. https://doi.org/10.1145/1341531.1341545
- X. Wang, M. Bendersky, D. Metzler, M. Najork. *Learning to Rank with Selection Bias in Personal Search.* SIGIR 2016. https://doi.org/10.1145/2911451.2911537
- S. Rendle, C. Freudenthaler, Z. Gantner, L. Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009. https://arxiv.org/abs/1205.2618
- P.-S. Huang, X. He, J. Gao, L. Deng, A. Acero, L. Heck. *Learning deep structured semantic models for web search using clickthrough data.* CIKM 2013. https://doi.org/10.1145/2505515.2505665
- R. Nogueira, K. Cho. *Passage Re-ranking with BERT.* 2019. https://arxiv.org/abs/1901.04085
- O. Khattab, M. Zaharia. *ColBERT.* SIGIR 2020. https://arxiv.org/abs/2004.12832
- W. Sun et al. *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents.* EMNLP 2023. https://arxiv.org/abs/2304.09542
- J. H. Friedman. *Greedy function approximation: a gradient boosting machine.* Annals of Statistics 2001. https://doi.org/10.1214/aos/1013203451
- T. Chen, C. Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD 2016. https://doi.org/10.1145/2939672.2939785
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- LightGBM docs. https://lightgbm.readthedocs.io/en/latest/Parameters.html
- XGBoost docs. *Learning to Rank.* https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html
- CatBoost docs. *Ranking: objectives and metrics.* https://catboost.ai/docs/en/concepts/loss-functions-ranking
- M. Taylor, J. Guiver, S. Robertson, T. Minka. *SoftRank: optimizing non-smooth rank metrics.* WSDM 2008. https://doi.org/10.1145/1341531.1341544
- J. Xu, H. Li. *AdaRank: a boosting algorithm for information retrieval.* SIGIR 2007. https://doi.org/10.1145/1277741.1277809
- M.-F. Tsai, T.-Y. Liu, J. Qin, H. Li. *FRank: a ranking method with fidelity loss.* SIGIR 2007. https://doi.org/10.1145/1277741.1277808
- R. Qin, T.-Y. Liu, H. Li. *A new loss function for learning to rank.* SIGIR 2010 (ApproxNDCG).
- T. Qin, T.-Y. Liu, J. Xu, H. Li. *LETOR: A benchmark collection for research on learning to rank for information retrieval.* Information Retrieval 13, 2010.
- Microsoft. *MSLR-WEB30K / LETOR.* https://www.microsoft.com/en-us/research/project/mslr/
- TREC. https://trec.nist.gov/
