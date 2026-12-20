# 414 — Production recommender stack

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Ranking & Recommender Systems
**Status:** done
**Started:** 2026-12-20
**Method:** read the primary papers and production docs → cross-check each claim → keep notes that survive the check

## What we are looking at

A recommender in a notebook is a model. A recommender in production is a **system that turns logged behaviour into a ranked list in under a few hundred milliseconds, then measures what that list did and feeds the result back into training.**

The model is the small part. The rest is:

- an event log that records every impression, click, watch, skip and purchase, with the policy that produced it;
- a data pipeline that joins those events into labels and point-in-time-correct features;
- a feature store that serves the same definitions to training and serving;
- a retrieval layer that goes from millions of items to hundreds;
- a ranker that scores those hundreds with an expensive model;
- a re-ranker and blending layer that applies diversity, freshness, business rules and exploration;
- a serving layer with a latency budget, a model registry, canaries and fallbacks;
- an experimentation platform that decides whether any of it helped;
- and a monitoring layer that notices when the world moved and the model did not.

Sculley et al. call the last part *hidden technical debt*: in a real ML system the model code is a tiny fraction of the whole, and the data dependencies, configuration and feedback loops are where systems rot ([Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf)). The production recommender stack is mostly that surrounding system.

---

## 1. The funnel: candidate generation → ranking → re-ranking

Every large recommender is a **funnel**, because scoring every item with the big model is impossible.

The Google recommendation course states the shape plainly:

- **Candidate generation** starts from a huge corpus and produces a much smaller subset. Its example: YouTube reduces *billions of videos down to hundreds or thousands*.
- **Scoring** ranks those candidates to select the items to display, *on the order of 10*.
- **Re-ranking** applies the constraints the model should not learn: remove disliked items, boost fresh content, enforce diversity, freshness and fairness.

Source: [Recommendation systems overview](https://developers.google.com/machine-learning/recommendation/overview/types).

The reason is arithmetic. If a request has a 200 ms budget and you can spend 50 µs per item on the heavy model, you can afford 4,000 items, not 40 million. So each stage uses a model that is orders of magnitude cheaper per item, on orders of magnitude fewer items:

| Stage | Items in | Items out | Model cost per item | What it can use |
|---|---|---|---|---|
| Candidate generation | millions to billions | hundreds to thousands | very low (dot product + ANN) | user embedding, item embedding, cheap context |
| Ranking | hundreds to thousands | hundreds | medium (deep CTR model) | hundreds of features, history, cross features |
| Re-ranking / blending | hundreds | ~10 | high (rules, diversity, business, auction) | list-level objectives, policy, ads, constraints |

Covington, Adams and Sargin describe exactly this two-stage split for YouTube: a deep **candidate generation** model followed by a separate deep **ranking** model, plus practical lessons from operating it at enormous scale ([Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/), RecSys 2016).

Two consequences that matter later:

1. **Each stage has its own objective and its own bias.** The retrieval model is trained to get the clicked item into the candidate set; the ranker is trained to order what retrieval gave it. A ranker can never recover an item retrieval never showed it.
2. **The funnel is also a latency and cost budget.** Move work up the funnel and you pay for it on every request; move it down and you run it on fewer items but with less information.

---

## 2. Candidate generation

Candidate generation is a **search problem**: find a few hundred items out of millions that the ranker might like. There are four recurring families.

### 2.1 Learned embeddings + ANN (the two-tower pattern)

Train a user encoder and an item encoder into one embedding space, score with a dot product (or cosine), then index the item vectors and do approximate nearest-neighbour search at request time.

- The user tower runs online, once per request.
- The item tower runs offline, and its output is pushed into the index.
- Training uses a softmax over the batch (in-batch negatives), sampled negatives, or a pairwise loss such as BPR ([BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618), UAI 2009).

Google's course notes a subtlety that bites in production: **dot product is norm-sensitive**. Frequently seen items tend to grow large embedding norms, so they can dominate recommendations. Cosine removes the norm, and a scaled variant `||q||^α ||x||^α cos(q,x)` with `α` in `(0,1)` interpolates between the two ([candidate generation overview](https://developers.google.com/machine-learning/recommendation/overview/candidate-generation)).

### 2.2 Graph and co-visitation sources

Not every candidate has to come from a learned vector. Item-item graphs and random walks capture "people who watched this also watched that", and they are cheap to serve.

- **PinSage** (Pinterest) combines random walks and graph convolutions to embed items. It was trained on **7.5 billion examples** over a graph of **3 billion nodes** and **18 billion edges**, and improved offline metrics, user studies and A/B tests ([Graph Convolutional Neural Networks for Web-Scale Recommender Systems](https://arxiv.org/abs/1806.01973), KDD 2018).
- **Pixie** (Pinterest) does a real-time random walk over a graph of **3 billion nodes and 17 billion edges**. A single server handles **1,200 recommendation requests per second at 60 ms latency**, and graph pruning added **58%** to recommendation quality. The paper reports up to **50% higher user engagement** than the previous Hadoop-based system, and says Pixie-backed systems contributed to **more than 80% of all user engagement** on Pinterest ([Pixie](https://arxiv.org/abs/1711.07601), WWW 2018).

That last number is the real lesson: at scale, a large share of the winning candidates can come from cheap graph sources, not from the expensive model.

### 2.3 Multiple sources, then a light ranker

Production candidate generation is rarely one model. Twitter's TwERC paper describes a heterogeneous candidate-generation stage that combines a real-time light ranker with sourcing strategies. A graph-similarity source gave **4.08% revenue** gain and a source that cached previous ranking scores gave **1.38%** ([TwERC](https://arxiv.org/abs/2302.13915), 2023).

The reason to ensemble: different sources have different biases and cover different parts of the catalogue. Popularity covers the head, co-visitation covers the near neighbourhood, ANN covers the embedding-similar, rules cover the business-critical, and exploration covers the rest.

### 2.4 The index

The ANN index is a real system with real trade-offs:

- **FAISS** implements inverted-file (IVF) search from text retrieval, product quantization (PQ) from Jégou et al., and HNSW, with GPU kernels for k-selection ([Faiss wiki](https://github.com/facebookresearch/faiss/wiki), [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734)).
- **HNSW** builds a hierarchy of proximity graphs and searches from the top layer down, giving logarithmic complexity scaling ([Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)).
- **ScaNN** changes the quantization objective: instead of minimizing reconstruction error, it minimizes an *anisotropic* loss that penalizes error more in the direction that changes inner products. That is what makes it fast at high recall for maximum inner product search ([Accelerating Large-Scale Inference with Anisotropic Vector Quantization](https://arxiv.org/abs/1908.10396), ICML 2020).

The index trade-off is always the same triangle: **recall, latency, memory**. On a phone-sized budget you measure recall@100 against exact search, then pick the operating point.

### 2.5 Beyond ANN: learning the index

Two lines of work skip the vector-index step:

- **TDM** learns a tree over items and searches it top-down ([Learning Tree-based Deep Model for Recommender Systems](https://arxiv.org/abs/1801.02294), KDD 2018).
- **Deep Retrieval** learns a discrete latent structure over items jointly with the model, then does beam search over it. It is deployed at the scale of **hundreds of millions of items** and "significantly outperforms a well-tuned ANN baseline" in engagement in a live system ([Deep Retrieval](https://arxiv.org/abs/2007.07203), RecSys 2020).

Generative retrieval is the newer version of this idea: instead of a vector index, a sequence model decodes the identifier of the next item. **TIGER** builds a semantic ID (a tuple of codewords) per item and trains a sequence-to-sequence model to predict the Semantic ID of the next item, which also improves retrieval for items with no prior interaction history ([Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065), NeurIPS 2023).

### 2.6 Negative sampling

The retrieval model never sees all items, so the negatives it trains on decide what it learns.

- **Uniform negatives** are easy but mostly irrelevant (random items are obviously wrong).
- **In-batch negatives** reuse other users' positives in the batch, which is cheap and strong, but biases the model toward popularity unless corrected. Yi et al. derive the correction for batch-sampled softmax ([Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996), RecSys 2019).
- **Mixed negatives** combine in-batch with a fixed pool of hard negatives ([Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations](https://doi.org/10.1145/3366424.3386195), WWW 2020).
- **False negatives** (an "unclicked" item the user would have liked) teach the model the wrong thing. Skipped items high in the list are safer negatives than items never shown.

---

## 3. Ranking and scoring

The ranker sees hundreds of items and can afford a rich feature set: user history, item content, context, cross features, and the retrieval scores themselves.

### 3.1 Pointwise, pairwise, listwise

- **Pointwise**: treat each (user, item) as an independent classification or regression. Logistic regression on CTR, or a deep model with log loss. Simple, calibrated, but blind to the list.
- **Pairwise**: learn from ordered pairs. RankNet, BPR, RankSVM. The loss cares about "A above B", which is closer to what the product cares about.
- **Listwise**: optimise a whole ranked list, often a differentiable surrogate of NDCG. LambdaMART (LambdaRank + MART) is the canonical example; it won the Yahoo Learning to Rank Challenge in 2010 with an ensemble of LambdaMART models ([Learning to rank](https://en.wikipedia.org/wiki/Learning_to_rank); [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf)).

Ranking metrics differ from rating metrics. RMSE asks "how close was the predicted star?" while NDCG@k, MAP, MRR and Recall@k ask "are the good items near the top?" For a recommender that shows ten items, the second question is the product question.

### 3.2 Feature interaction models

Sparse categorical features dominate recommenders, and the value is in how they interact.

- **Wide & Deep** jointly trains a wide linear model (memorisation of crosses) with a deep embedding MLP (generalisation). It was productionised on Google Play, with over **one billion active users** and over **one million apps** ([Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792), 2016).
- **DeepFM** removes Wide & Deep's feature-engineering step by sharing the raw embedding input between an FM component (low-order interactions) and a deep component (high-order) ([DeepFM](https://arxiv.org/abs/1703.04247), IJCAI 2017).
- **DCN** adds an explicit cross network that learns bounded-degree feature interactions at each layer ([Deep & Cross Network](https://arxiv.org/abs/1708.05123), ADKDD 2017).
- **xDeepFM** adds a compressed interaction network that learns explicit vector-wise interactions, alongside a plain DNN for implicit ones ([xDeepFM](https://arxiv.org/abs/1803.05170), KDD 2018).
- **DIN** attacks the fixed-length user vector: a local activation unit weights the user's historical behaviours *with respect to the candidate ad*, so the user representation changes per candidate. It was trained on **over 2 billion samples** and deployed in Alibaba's display advertising system ([Deep Interest Network](https://arxiv.org/abs/1706.06978), KDD 2018).
- **DLRM** is the architectural abstraction of the modern ranker: embedding tables for categorical features, a bottom MLP for dense features, explicit feature interactions, and a top MLP. Its systems contribution is the parallelisation: model parallelism on the huge embedding tables, data parallelism on the fully-connected layers ([Deep Learning Recommendation Model for Personalization and Recommendation Systems](https://arxiv.org/abs/1906.00091), 2019).

The lineage matters: the model family changes, but the ranker is always **embeddings + interactions + MLP**, and the expensive part is the embedding table memory, not the FLOPs.

### 3.3 Calibration

A ranker is usually trained with log loss, which optimises the probability, not just the order. If the predicted CTR is 0.10 but the observed rate is 0.04, the model is miscalibrated, and that matters whenever the score is used as a number:

- an ad auction multiplies CTR by bid;
- blending multiple sources needs comparable scores;
- a bandit's reward estimates assume the probabilities mean something;
- thresholding ("show only if p > 0.2") needs a real p.

Calibration curves and reliability diagrams are part of evaluation, not just AUC. Google's Rules of ML makes the point in Rule #14: with linear/logistic models, average prediction equals average label on subsets, which makes debugging much easier ([Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)).

### 3.4 Multi-task ranking

Real systems rank for several outcomes at once: click, watch time, like, purchase, report. The usual pattern is a shared bottom with several heads, then a weighted combination. The weights are a product decision, not a modelling decision, and they need to be evaluated online because offline weights cannot capture substitution between outcomes.

---

## 4. Real-time personalization

Real-time personalization means the features and embeddings used at scoring time reflect what happened seconds or minutes ago, not yesterday.

### 4.1 Feature freshness tiers

| Tier | Latency | Examples | Storage |
|---|---|---|---|
| Static | days | item genre, text embedding, release date | batch table / index |
| Slow-changing | hours | user long-term profile, item popularity | batch → online store |
| Session / real-time | seconds | last N interactions, cart, current query, recent clicks | stream processor → online store |

Uber's Michelangelo platform is a clear production description. It has an **offline** path (HDFS → Spark → feature tables) and an **online** path. Online features are either **batch-precomputed** into Cassandra (e.g. "restaurant average meal prep time over 7 days") or **near-real-time** computed from Kafka through Samza (e.g. "average meal prep time over 1 hour") and written to Cassandra and back to HDFS for training. The feature store held about **10,000 features** shared across teams. Online serving P95 was **under 5 ms** without feature-store reads and **under 10 ms** with them; the busiest models served more than **250,000 predictions per second** ([Meet Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/)).

### 4.2 The feature store is an interface, not a database

Feast's documentation states the contract: one definition serves an **offline store** for training and an **online store** for inference, with **point-in-time correct** feature retrieval to avoid leakage, and a feature server with REST/gRPC access ([Feast docs](https://docs.feast.dev/)). The point-in-time part is the one that silently ruins models: a join that uses the user's latest profile for a training row from last month leaks the future.

The other half is operational: a feature definition has an owner, a version, a freshness SLA and a lineage. Without those, two teams compute "user_ctr_7d" slightly differently and nobody can explain why offline and online disagree.

### 4.3 Session and sequential models

Short sessions are the hardest case: a new visitor, no history, only the last few clicks. Session-based models encode the sequence itself:

- **GRU4Rec** applies RNNs to session data with a ranking loss ([Session-based Recommendations with Recurrent Neural Networks](https://arxiv.org/abs/1511.06939), ICLR 2016).
- **SASRec** uses self-attention so predictions can depend on a few relevant past actions while still capturing long-term semantics, and it is an order of magnitude more efficient than comparable CNN/RNN models ([Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781), ICDM 2018).
- **BERT4Rec** trains a bidirectional transformer with a Cloze (masked item) objective ([BERT4Rec](https://arxiv.org/abs/1904.06690), CIKM 2019).

In production, a session encoder is often used as a *feature source* for the ranker (the sequence embedding is one more input) as well as a retrieval source.

### 4.4 Embedding freshness

Large-scale graph embeddings are expensive to recompute, so production systems separate **training** from **inference** and refresh asynchronously. PinSage, for example, uses a MapReduce inference algorithm to generate embeddings from a trained model ([PinSage](https://arxiv.org/abs/1806.01973)). The freshness lag becomes a product question: how stale can an item embedding be before recommendations hurt? Rules of ML #8 says to know the freshness requirement of your system, because it decides whether you need continuous monitoring or a weekly job ([Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)).

---

## 5. Contextual bandits

A recommender is not a prediction problem in isolation; it is a **decision** problem. You choose what to show, the user responds, and you only ever see the reward of what you chose.

### 5.1 The formal object

At each round:

1. observe context `x` (user, time, device, candidate set),
2. choose an action `a` (an item, or a slate of items),
3. observe reward `r` (click, watch, rating).

The problem is that the counterfactual rewards (what would have happened for the other items) are missing. That is exactly the contextual bandit setting.

### 5.2 LinUCB

LinUCB assumes the reward is linear in the context plus noise: `E[r | x, a] = xᵀθ_a`. For each arm it keeps `A_a = D_aᵀD_a + I` and `b_a = D_aᵀr_a`, estimates `θ_a = A_a⁻¹ b_a`, and picks

```
a* = argmax_a  xᵀθ_a  +  α · sqrt(xᵀ A_a⁻¹ x)
```

The first term exploits, the second explores: it is the width of the confidence ellipsoid, so uncertain arms get a bonus. Li, Chu, Langford and Schapire report **12.5% click lift** over a context-free bandit on the Yahoo! Front Page Today Module dataset with **over 33 million events** ([A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146), WWW 2010).

### 5.3 Thompson sampling

Thompson sampling keeps a posterior over each arm's parameters, samples one parameter vector per arm, and picks the arm that looks best under the sample. It explores in proportion to the probability that an arm is optimal, which is usually more efficient than a fixed bonus. Chapelle and Li evaluated it empirically on display advertising data and found it competitive with or better than UCB variants ([An Empirical Evaluation of Thompson Sampling](https://papers.nips.cc/paper/4321-an-empirical-evaluation-of-thompson-sampling.pdf), NIPS 2011).

At neural scale, the practical problem is the posterior. **ENR** uses an epistemic neural network to make Thompson sampling cheap enough for production and reports at least **9% higher CTR** and **6% higher user ratings** than state-of-the-art neural bandits, with equivalent performance using at least **29% fewer user interactions** ([Scalable Neural Contextual Bandit for Recommender Systems](https://arxiv.org/abs/2306.14834), CIKM 2023).

### 5.4 Slates, not just items

Real recommenders choose an ordered set. Slate recommendation has combinatorially many actions, so naive OPE is hopeless. Swaminathan et al. introduce a practical estimator based on a pseudo-item trick from combinatorial bandits, and prove it needs exponentially less data than a general unbiased estimator ([Off-policy evaluation for slate recommendation](https://arxiv.org/abs/1605.04812), NeurIPS 2017).

### 5.5 What bandits do in a real stack

- **Cold start**: exploration gives new items a real chance instead of a permanent zero.
- **Warm-up and budget**: exploration is often capped (an "explore bucket") so it cannot destroy the experience.
- **Serving**: the policy must be stochastic and must log the propensity `π(a|x)` for every decision, or the data cannot be used for OPE later.
- **Guardrails**: explore within the set that passes safety and business filters, not outside it.

The hard part is organisational, not algorithmic: someone has to own the exploration budget and defend it when a metric dips.

---

## 6. Offline and online evaluation

No single evaluation answers "is this better?". Each one answers a narrower question, with different cost and bias.

### 6.1 Offline metrics

For top-k recommendation:

- **Recall@k**: fraction of relevant items retrieved in the top k. The right metric for candidate generation.
- **NDCG@k**: graded relevance with a log discount for position. The standard ranking metric ([Learning to rank](https://en.wikipedia.org/wiki/Learning_to_rank)).
- **MAP / MRR**: binary relevance, order-sensitive.
- **AUC / log loss / calibration error**: for CTR models.
- **RMSE / MAE**: for rating prediction, a different product question.

Two rules that prevent self-deception:

1. **Split by time, not at random.** Rules of ML #33: if you train on data until January 5, test on January 6 and after ([Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)).
2. **Compare against a strong, tuned baseline.** Dacrema, Cremonesi and Jannach analysed 18 neural top-n algorithms from top conferences: only **7** could be reproduced with reasonable effort, **6 of those 7** were often beaten by simple nearest-neighbour or graph heuristics, and the remaining one did not consistently beat a well-tuned non-neural linear ranking method ([Are We Really Making Much Progress?](https://arxiv.org/abs/1907.06902), RecSys 2019).

### 6.2 Off-policy evaluation (OPE)

OPE estimates the reward of a new policy from logs produced by the old one.

- **Replay** (Li et al.): replay the logged stream and only accept the recommendation if the logged policy would have taken it; unbiased when the logging policy is random enough, but throws away most data ([Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms](https://arxiv.org/abs/1003.5956), WSDM 2011).
- **IPS**: weight each logged reward by `π_new(a|x) / π_log(a|x)`. Unbiased with full support, but high variance and brutal when the policies are far apart.
- **SNIPS**: normalise the weights by their sum, trading a little bias for much lower variance.
- **Doubly robust**: combine a reward model with the importance weights; accurate if *either* the reward model or the logging policy model is good ([Doubly Robust Policy Evaluation and Learning](https://arxiv.org/abs/1103.4601), ICML 2011).

The precondition for all of them is logged propensities. If the production system always showed the top item, `π_log = 1` for that item and `0` for everything else, and OPE is impossible. That is why bandit systems log the probability of what they served.

Bottou et al. frame this as causal inference for learning systems and demonstrate it on Bing's ad placement system ([Counterfactual Reasoning and Learning Systems](https://arxiv.org/abs/1209.2355), 2013).

### 6.3 Position bias and other logging biases

A click is not a relevance label. It is the product of examination and relevance: users click the top result more because they look there. Rules of ML #36 warns about exactly this feedback loop and suggests positional features as one remedy ([Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)).

Agarwal et al. estimate examination propensities without manual judgements or disruptive interventions, by harvesting intervention data from logs of multiple ranking functions, and evaluate on arXiv Full-text Search and Google Drive Search ([Estimating Position Bias without Intrusive Interventions](https://arxiv.org/abs/1812.05161), WSDM 2019).

Other biases in the log: **selection bias** (only shown items have labels), **conformity bias** (users like what the system shows), **exposure bias** (the item pool changes over time), and **delayed feedback** (a conversion arrives days later, so recent rows look negative). All of them mean the training distribution is the system's own past behaviour.

### 6.4 Online experiments

The A/B test is the gold standard because it measures the product, not a proxy.

The discipline around it matters more than the test itself:

- **Randomise the unit correctly** (user, not request, when effects persist).
- **Check the sample ratio** before trusting a result; a 50/50 split that arrives 48/52 is a bug, not a finding.
- **Pre-register the primary metric and guardrails** (latency, crash rate, unsubscribe, revenue). A win on clicks that costs retention is not a win.
- **Reduce variance** with CUPED (controlled experiments using pre-experiment covariates), which can cut the required sample size substantially ([Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf), WSDM 2013).
- **Do not peek and stop** without a sequential procedure; that inflates false positives.
- **Hold out a long-term bucket** for effects the two-week test cannot see.

Interleaving is a cheaper alternative for ranking changes: mix the two systems' results and see which one the user prefers ([Optimizing Search Engines using Clickthrough Data](https://www.cs.cornell.edu/people/tj/publications/joachims_02c.pdf), KDD 2002). It is more sensitive than A/B for ranking quality, but it does not measure long-run effects.

### 6.5 The offline-online gap

The gap is normal and should be expected:

- offline evaluation optimises a proxy (NDCG) on logged data from the old policy;
- online measures engagement, retention and revenue under the new policy;
- the new policy changes the data it will see tomorrow.

The practical answer is a ladder: offline metrics to reject bad ideas, OPE to compare policies on logged data, an A/B test to decide, and a long-term holdout to check you did not sell the future for a click.

---

## 7. Production pipeline design

### 7.1 Two planes

```
REQUEST PLANE (per request, ~100-300 ms)
  request → context/user features → candidate generation (N sources) → merge/dedupe
          → ranking → re-ranking → blending/exploration/ads → response

DATA PLANE (continuous)
  impressions/clicks/rewards → event stream → raw logs
      → label join (point-in-time) → offline feature store → training → evaluation
      → model registry → canary/A-B → deployment
      → (back to serving)
```

The two planes meet at **two contracts**: the feature contract (same definitions online and offline) and the logging contract (what was shown, with what score and propensity, so it can be joined to outcomes). Most production bugs live in one of those two contracts.

### 7.2 Latency budget

A worked example for a 200 ms budget, as an illustration of the shape rather than a measured system:

| Step | Budget | Why |
|---|---|---|
| network + gateway | 20 ms | TLS, load balancer, auth |
| user/context features | 20 ms | online store lookups |
| candidate generation | 30 ms | several ANN indexes in parallel |
| ranking (500 items) | 60 ms | one deep model, batched |
| re-ranking + blending | 20 ms | rules, diversity, auction |
| response serialisation | 10 ms | JSON, images URLs |
| headroom | 40 ms | tail latency, GC, retries |

The P95, not the mean, is the contract. Michelangelo's P95 numbers (<5 ms without feature-store reads, <10 ms with) show what a mature feature-serving layer is expected to deliver ([Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/)).

### 7.3 Training-serving skew

Rules of ML #29 is the strongest single piece of advice: save the features used at serving time, and pipe those exact values into training. #31 adds that joining a changing table at training time and serving time can silently change the model's input. #32 says reuse code between the two pipelines ([Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)).

Common causes:

- different SQL for the offline feature and the online lookup;
- a column that means one thing in the warehouse and another in the service;
- timezone or unit mismatch;
- a model trained on the output of an upstream model that has since been retrained;
- a default value at serving that never appears in training.

### 7.4 Cold start

- **User cold start**: fall back to popularity, context (geo, device, time), and content-based retrieval; learn fast from the session.
- **Item cold start**: content embeddings (text, image, genre, tag genome) put a new item in the same space as known items; TIGER's semantic IDs explicitly improve retrieval for items with no interaction history ([TIGER](https://arxiv.org/abs/2305.05065)).
- **System cold start**: launch with heuristics and a small model, then earn complexity. Rules of ML #1 and #4.

### 7.5 Feedback loops and bias

The model trains on data the model produced. Effects:

- **Popularity bias**: the rich get richer.
- **Filter bubbles**: less diverse exposure over time.
- **Position bias**: the ranker learns "top is good" instead of "good is good".
- **Degenerate self-fulfilling exploration**: the item never shown can never prove itself.

Mitigations: exploration, randomised traffic slices, position features or IPS during training, diversity constraints, and holdout evaluation that does not depend on the policy's own choices.

### 7.6 Monitoring

What to watch, in order of how early it fires:

1. **Data health**: null rate, schema, volume, freshness per feature.
2. **Serving health**: QPS, P50/P95/P99 latency, error rate, fallback rate, index size.
3. **Prediction health**: score distribution, calibration, fraction of unseen categories.
4. **Outcome health** (delayed): CTR, watch time, conversion, retention, against the holdout.
5. **Business health**: revenue, diversity, complaints, fairness slices.

Michelangelo's monitoring pattern is reusable: log a sample of predictions, hold them back, join them later to observed outcomes, and publish live accuracy metrics (R-squared, RMSE, MAE) to the monitoring system ([Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/)).

### 7.7 Deployment and rollout

The standard sequence:

1. **Offline**: reproduce the baseline, compare on a temporal split.
2. **Shadow**: serve the new model in parallel, log its scores, do not show them. Compare score distributions and latency.
3. **Canary**: small traffic slice, watch guardrails.
4. **A/B**: the real test, with a pre-registered metric.
5. **Ramp**: gradually, with a kill switch.
6. **Holdback**: keep 1-5% on the old policy to measure long-term effect.

Model registries, immutable artefacts and pinned feature versions make a rollout reproducible and reversible.

### 7.8 Scale

Two different bottlenecks:

- **Training**: embedding tables can be terabytes, so they are sharded (model parallel) while dense layers are data parallel (DLRM).
- **Serving**: the user tower is small, the item index is huge but read-mostly, and the ranker runs on a batch of hundreds per request. That is why retrieval is often CPU/ANN and ranking is often GPU/accelerator.

The cost curve is dominated by the item index and the ranker's embedding lookups, not by FLOPs. This is the defining difference between recommender systems and vision/language models.

### 7.9 Technical debt checklist

From Sculley et al. and Rules of ML:

- **Entanglement**: changing one feature changes everything (the CACE principle: Changing Anything Changes Everything).
- **Undeclared consumers**: another team reads your prediction table and depends on it.
- **Hidden feedback loops**: you cannot A/B test a system the system influences.
- **Pipeline jungles**: glue scripts nobody owns.
- **Configuration debt**: the config is the model.
- **Data dependencies**: an upstream table changes and the model quietly degrades.
- **Dead experimental code paths**: the old ranker still runs on 2% of traffic.

---

## 8. Movie Recommender (worked example)

A movie recommender is the smallest complete instance of the stack: you can run every stage on a laptop and still hit every production problem (sparse feedback, popularity bias, cold start, offline-online gap).

### 8.1 The data

MovieLens is the standard dataset, from GroupLens at the University of Minnesota.

- **MovieLens 25M**: **25,000,095 ratings** and **1,093,360 tag applications** across **62,423 movies**, made by **162,541 users** between January 1995 and November 2019. Ratings are 0.5 to 5 stars in half-star steps; timestamps are UTC seconds; files are UTF-8 CSV. It also ships a tag genome (1,129 tags).
- **MovieLens 32M** is the current stable benchmark: 32 million ratings, 87,585 movies, 200,948 users.
- **MovieLens 100K** (100,000 ratings, 1,000 users, 1,700 movies) is the education-sized version.

Sources: [MovieLens datasets](https://grouplens.org/datasets/movielens/), [ml-25m README](https://files.grouplens.org/datasets/movielens/ml-25m-README.html), [Harper & Konstan, The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).

The Netflix Prize (2006-2009) is the historical reason this dataset family matters: a $1M prize for a 10% RMSE improvement over Cinematch made matrix factorization the default recommender baseline ([Netflix Prize](https://en.wikipedia.org/wiki/Netflix_Prize)).

### 8.2 Baseline ladder

Always climb the ladder; never jump to a transformer.

1. **Global mean**: predict 3.5 for everyone. RMSE is the variance of the ratings.
2. **Bias baseline**: `μ + b_u + b_i` (regularised user and item offsets). This is shockingly strong.
3. **Item-item collaborative filtering**: cosine or adjusted cosine over the user-item matrix ([Item-Based Collaborative Filtering Recommendation Algorithms](https://dl.acm.org/doi/10.1145/371920.372071), WWW 2001).
4. **Matrix factorization / SVD**: `r̂_ui = μ + b_u + b_i + p_uᵀq_i`, trained with SGD. Surprise's SVD on MovieLens-100K gives **RMSE ≈ 0.934** in 5-fold cross-validation ([Surprise docs](https://surprise.readthedocs.io/en/stable/getting_started.html)).
5. **BPR / implicit-feedback ranking**: optimise "user prefers i over j" instead of rating error ([BPR](https://arxiv.org/abs/1205.2618)).
6. **Neural CF**: MLP over user/item embeddings ([NCF](https://arxiv.org/abs/1708.05031), WWW 2017).
7. **Sequential**: GRU4Rec / SASRec / BERT4Rec on the timestamp-ordered history.
8. **Two-tower retrieval + ranker + re-ranker**: the production shape.

### 8.3 A small production-shaped design

```
OFFLINE
  ratings.csv ──► temporal split (train: before T, test: after T)
                 │
                 ├─► item features: genres, year, tag genome, title embedding
                 ├─► user features: history, activity, mean rating
                 │
                 ├─► retrieval: two-tower (user, item) → FAISS index (HNSW/IVF-PQ)
                 ├─► ranker: LightGBM LambdaRank on [dot embedding,
                 │           genre overlap, item popularity, year, user activity]
                 └─► evaluation: Recall@100 (retrieval), NDCG@10 (ranking),
                                 popularity baseline, temporal split

ONLINE
  request ─► user features (Redis) ─► FAISS top 200 ─► ranker ─► re-rank
            (diversity/dedupe/freshness) ─► ε-greedy exploration ─► response
  log impression + score + propensity ─► training table ─► nightly retrain
```

Why two towers for retrieval: the item tower is computed for every movie once per refresh, and the user tower once per request. The index is small (62k movies in MovieLens 25M), so a laptop can serve it, but the shape is the production shape.

Why a separate ranker: it can use features that are too expensive to compute for every item (genre overlap with the user's top genres, item age, user's recent activity, the retrieval score itself).

Why re-ranking: remove already-watched movies, cap one genre per list, mix in something new.

### 8.4 Evaluation that does not lie

- **Temporal split**: train on ratings before a cutoff, test after. A random split lets the model see the future.
- **Leave-one-out** is the common academic protocol for top-n, but it is optimistic with popularity.
- **Popularity baseline** is mandatory. On MovieLens, "most popular" is a strong retrieval baseline; if a neural model does not beat it, the neural model is not working.
- **Recall@k for retrieval, NDCG@k for ranking**, plus diversity and coverage.
- **RMSE only for the rating task**, not for the top-n task.
- **Guard against the Dacrema result**: tune the baseline as hard as you tune the fancy model ([Are We Really Making Much Progress?](https://arxiv.org/abs/1907.06902)).

### 8.5 From notebook to production

The movie recommender exposes every production problem in miniature:

| Problem | Movie example | Production answer |
|---|---|---|
| Popularity bias | everyone gets *Shawshank* | exploration, calibrated popularity features |
| Cold start | new movie, new user | content features, tag genome, popularity fallback |
| Position bias | user watches the first poster | position features or IPS in training |
| Delayed reward | user finishes a movie an hour later | delayed label join, watch-time window |
| Offline-online gap | NDCG up, watch time down | A/B with guardrails |
| Feedback loop | recommender only shows superhero movies | holdout, diversity, explicit signals |
| Freshness | new releases missing from the index | hourly item embedding refresh |
| Cost | ranking 62k movies per request | two-stage funnel |

That is the whole topic: the movie recommender is not a toy; it is the same stack with smaller numbers.

---

## 9. The one-page picture

```
                         ┌────────────────────────────────────────────┐
                         │            EXPERIMENT PLATFORM             │
                         │   A/B · holdout · bandit · guardrails      │
                         └───────────────▲────────────────────────────┘
                                         │ decisions
 ┌─────────┐   ┌──────────┐   ┌───────────┴──────────┐   ┌──────────────┐
 │  LOGS   │──►│ FEATURES │──►│       TRAINING        │──►│    SERVING   │
 │ impres- │   │ offline  │   │ retrieval · ranker ·  │   │ ANN · ranker │
 │ sions,  │   │ store +  │   │ re-ranker · calibration│  │ · re-rank    │
 │ clicks, │   │ online   │   │ eval · registry       │   │ · blend      │
 │ rewards │   │ store    │   └───────────────────────┘   └──────┬───────┘
 └────▲────┘   └──────────┘                                      │
      │                                                           │
      └──────────────────────  RESPONSE  ◄────────────────────────┘
```

The loop is the system. A model is one box in it.

---

## 10. Ten things worth remembering

1. The funnel exists for latency: billions → hundreds or thousands → ~10.
2. Retrieval decides what the ranker is allowed to see; the ranker cannot fix a miss.
3. Two-tower + ANN is the default retrieval pattern; graph and co-visitation sources still win a lot of engagement.
4. Dot product is norm-sensitive; cosine or a scaled variant controls popularity domination.
5. Calibrate CTR scores if anything downstream multiplies or thresholds them.
6. A feature store is a contract for offline/online parity and point-in-time correctness, not a database.
7. Log propensities; without them, off-policy evaluation is impossible.
8. Clicks are biased by position; treat them as observations, not labels.
9. Offline metrics reject bad ideas, A/B tests accept good ones, holdouts catch long-term harm.
10. The surrounding pipeline, not the model, is where production recommenders succeed or fail.

---

## Sources

- Google, [Recommendation systems overview](https://developers.google.com/machine-learning/recommendation/overview/types), [candidate generation](https://developers.google.com/machine-learning/recommendation/overview/candidate-generation), [collaborative filtering](https://developers.google.com/machine-learning/recommendation/collaborative/basics)
- Covington, Adams, Sargin, [Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/), RecSys 2016
- Cheng et al., [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792), 2016
- Guo et al., [DeepFM](https://arxiv.org/abs/1703.04247), IJCAI 2017
- Wang et al., [Deep & Cross Network](https://arxiv.org/abs/1708.05123), ADKDD 2017
- Lian et al., [xDeepFM](https://arxiv.org/abs/1803.05170), KDD 2018
- Zhou et al., [Deep Interest Network](https://arxiv.org/abs/1706.06978), KDD 2018
- Naumov et al., [DLRM](https://arxiv.org/abs/1906.00091), 2019
- Rendle et al., [BPR](https://arxiv.org/abs/1205.2618), UAI 2009
- He et al., [Neural Collaborative Filtering](https://arxiv.org/abs/1708.05031), WWW 2017
- Hidasi et al., [Session-based Recommendations with RNNs](https://arxiv.org/abs/1511.06939), ICLR 2016
- Kang & McAuley, [SASRec](https://arxiv.org/abs/1808.09781), ICDM 2018
- Sun et al., [BERT4Rec](https://arxiv.org/abs/1904.06690), CIKM 2019
- Ying et al., [PinSage](https://arxiv.org/abs/1806.01973), KDD 2018
- Eksombatchai et al., [Pixie](https://arxiv.org/abs/1711.07601), WWW 2018
- Johnson et al., [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734) (Faiss)
- Malkov & Yashunin, [HNSW](https://arxiv.org/abs/1603.09320)
- Guo et al., [ScaNN](https://arxiv.org/abs/1908.10396), ICML 2020
- Zhu et al., [TDM](https://arxiv.org/abs/1801.02294), KDD 2018
- Gao et al., [Deep Retrieval](https://arxiv.org/abs/2007.07203), RecSys 2020
- Rajput et al., [TIGER](https://arxiv.org/abs/2305.05065), NeurIPS 2023
- Zhai et al., [HSTU / Generative Recommenders](https://arxiv.org/abs/2402.17152), 2024
- Cai et al., [TwERC](https://arxiv.org/abs/2302.13915), 2023
- Kang & McAuley, [CIGAR](https://arxiv.org/abs/1909.05475), CIKM 2019
- Li et al., [LinUCB](https://arxiv.org/abs/1003.0146), WWW 2010
- Li et al., [Unbiased offline evaluation / replay](https://arxiv.org/abs/1003.5956), WSDM 2011
- Dudík et al., [Doubly Robust Policy Evaluation](https://arxiv.org/abs/1103.4601), ICML 2011
- Swaminathan et al., [Off-policy evaluation for slate recommendation](https://arxiv.org/abs/1605.04812), NeurIPS 2017
- Agarwal et al., [Estimating Position Bias](https://arxiv.org/abs/1812.05161), WSDM 2019
- Bottou et al., [Counterfactual Reasoning and Learning Systems](https://arxiv.org/abs/1209.2355), 2013
- Chapelle & Li, [An Empirical Evaluation of Thompson Sampling](https://papers.nips.cc/paper/4321-an-empirical-evaluation-of-thompson-sampling.pdf), NIPS 2011
- Zhu & Van Roy, [Scalable Neural Contextual Bandit](https://arxiv.org/abs/2306.14834), CIKM 2023
- Dacrema et al., [Are We Really Making Much Progress?](https://arxiv.org/abs/1907.06902), RecSys 2019
- Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf), NeurIPS 2015
- Hermann & Del Balso, [Meet Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/), 2017
- Feast, [documentation](https://docs.feast.dev/)
- Harper & Konstan, [The MovieLens Datasets](https://doi.org/10.1145/2827872), TiiS 2015; [MovieLens datasets](https://grouplens.org/datasets/movielens/); [ml-25m README](https://files.grouplens.org/datasets/movielens/ml-25m-README.html)
- Sarwar et al., [Item-Based Collaborative Filtering](https://dl.acm.org/doi/10.1145/371920.372071), WWW 2001
- Surprise, [Getting started](https://surprise.readthedocs.io/en/stable/getting_started.html)
- [Learning to rank](https://en.wikipedia.org/wiki/Learning_to_rank), [Netflix Prize](https://en.wikipedia.org/wiki/Netflix_Prize)
- Burges, [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf), MSR-TR-2010-82
- Deng et al., [CUPED](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf), WSDM 2013
- Joachims, [Optimizing Search Engines using Clickthrough Data](https://www.cs.cornell.edu/people/tj/publications/joachims_02c.pdf), KDD 2002
- Kohavi et al., [Online Controlled Experiments at Large Scale](https://www.exp-platform.com/Documents/2013-02-online-controlled-experiments.pdf), KDD 2013
