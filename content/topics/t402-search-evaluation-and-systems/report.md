# 402 — Search evaluation & systems

**Part:** 11 Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A search system is two artifacts at once: a **ranking function** and a **distributed service**. Evaluation has to judge both, and it does so on three levels that answer three different questions:

1. **Metric** — given one ranked list and some relevance labels, how good is this list? (nDCG@10, MAP, MRR, recall@k)
2. **Test collection** — given many queries, documents and judgments, is system A really better than system B? (TREC qrels, BEIR, MS MARCO, significance tests)
3. **End-to-end system** — given real users, queries and a latency budget, does the whole pipeline (understand → retrieve → fuse → rerank → answer) help? (online A/B tests, click metrics, p99 latency, RAG faithfulness)

The three levels disagree all the time. A ranker can win on nDCG and lose in an A/B test, or win the A/B test while the tail latency doubles. This note builds each level from primary sources, then joins them into one evaluation loop.

---

## Deep reads

### Source 1: NIST TREC overview
**URL:** https://trec.nist.gov/overview.html

- TREC (Text REtrieval Conference) started in 1992 as part of the TIPSTER programme, co-sponsored by NIST and the US Department of Defense.
- Evaluation is built on **test collections**: NIST gives documents and topics (queries); participants run their own systems and return ranked lists.
- NIST **pools** the individual results, judges the pooled documents for correctness, and evaluates the runs.
- Retrieval effectiveness approximately doubled in TREC's first six years.
- TREC also drove early large-scale non-English, spoken, cross-language and video retrieval evaluation.
- The collection plus evaluation software are shared, so a lab can evaluate its own system any time.

### Source 2: Evaluation measures (information retrieval), Wikipedia
**URL:** https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)

- History: Cyril Cleverdon at Cranfield ran the first systematic IR comparisons; the **Cranfield paradigm** = test collection + queries + pre-determined relevant items, from which precision and recall follow. The blueprint became TREC.
- Two settings: **offline** (static collection + judgments) and **online** (users interacting with the system, usually log-based and used to judge A/B tests).
- Offline basics: precision = relevant retrieved / retrieved; recall = relevant retrieved / relevant; fallout = non-relevant retrieved / non-relevant; Fβ = weighted harmonic mean.
- **Average precision** is the area under the precision-recall curve; the finite sum is Σ P(k)·Δr(k), equivalently Σ P(k)·rel(k) / number of relevant documents. MAP is its mean over queries.
- **P@k**: modern web search made recall meaningless (thousands of relevant docs), so precision in the top k is used; it ignores order within the top k and is capped at <1 when there are fewer than k relevant documents.
- **R-precision** = P@R = recall@R, where R is the number of relevant documents. Often highly correlated with MAP.
- **DCG** = Σ rel_i / log2(i+1); nDCG = DCG / ideal DCG. Graded relevance, position-discounted, comparable across queries because of the ideal normalization.
- Other measures listed: bpref, GMAP, hit rate, diversity measures.
- **Online metrics** listed: session abandonment rate, click-through rate, session success rate (dwell time and follow-on interactions), zero-result rate.
- **Queries per time** is a non-relevance metric: it measures load and explains latency spikes.

### Source 3: ir_measures documentation (measures catalogue)
**URL:** https://ir-measur.es/en/latest/measures.html

- One API over several backends: pytrec_eval (= trec_eval), trectools, ranx, gdeval, pyndeval, cwl_eval, msmarco, judged, compat, accuracy.
- **AP/MAP**: mean of precision at every relevant item; standard for ad-hoc ranking.
- **nDCG**: graded labels; parameters include `cutoff`, `dcg` formulation (`log2` or `exp-log2`), gain mapping, `judged_only`.
- **RR/MRR**: reciprocal of the rank of the first relevant document.
- **RBP**: rank-biased precision; persistence `p` models a patient user.
- **Bpref**: relative ranks of judged relevant vs judged non-relevant; unjudged documents ignored.
- **P@k, R@k, Rprec, Success@k, ERR, alpha-nDCG, NRBP, infAP** are all in the catalogue.
- Important naming trap: here **Recall@k** is the fraction of known relevant documents retrieved in the top k (TREC convention). Some papers call "did any relevant item appear in the top k" Recall@k; this library calls that **Success@k**.
- `judged_only` decides whether unjudged documents are dropped or counted as non-relevant. That single flag can change a score a lot on pooled data.

### Source 4: ranx metrics reference
**URL:** https://amenra.github.io/ranx/metrics/

- Aliases table: hits, hit rate, precision, recall, F1, r-precision, bpref, RBP, MRR, MAP, DCG, NDCG; most accept `@k`.
- Precision = r/n; recall = r/R; F1 = harmonic mean; R-precision = precision at R.
- Bpref = (1/R) Σ_r [1 − |n ranked above r| / R], with n from the first R judged non-relevant documents. Designed for incomplete judgments.
- RBP = (1 − p) Σ r_i p^(i−1); p is the persistence (probability the user goes one rank deeper).
- MRR = mean of 1/rank of first relevant; MAP = mean of AP = mean of Σ_r P@r / R.
- Two DCG flavours: Järvelin's linear gain rel_i / log2(i+1), and Burges' exponential gain (2^rel_i − 1) / log2(i+1). nDCG divides by the ideal DCG. The gain choice changes what "graded" means.

### Source 5: trec_eval README (NIST)
**URL:** https://github.com/usnistgov/trec_eval

- The standard tool for ad-hoc runs: qrels + run file in, measure per query with `-q` and averaged otherwise.
- Official TREC usage example: `trec_eval -q -c -M1000 official_qrels submitted_results` (`-c` handles runs that miss queries, `-M1000` caps at 1000 documents per query).
- `-m measure[.params]` selects one measure, e.g. `-m ndcg_cut.10`.
- Version 9 (2008) rewrote every measure as its own module; nDCG and success were added then.
- Queries with no relevance information are ignored, not scored as zero.

### Source 6: BEIR (Thakur et al., NeurIPS 2021)
**URL:** https://arxiv.org/abs/2104.08663

- Heterogeneous zero-shot IR benchmark: **18 datasets, 9 task types** (QA, fact checking, citation, duplicate questions, argument retrieval, news, tweets, bio-medical, entity retrieval...).
- Evaluated 10 systems across lexical, sparse, dense, late-interaction and re-ranking families.
- Metric: **nDCG@10**, computed with the official TREC evaluation tool.
- Findings: **BM25 is a strong, robust baseline**; re-ranking and late interaction give the best zero-shot average but cost the most compute; dense and sparse retrievers are cheaper but often underperform.
- Annotation matters: many datasets were built around lexical models, giving a lexical bias. When queries are re-generated in a more neutral way, non-lexical systems improve significantly.
- Datasets vary wildly in judgments per query (<2 to ~500 in TREC-COVID), and only 8 of 19 have training data.

### Source 7: MTEB (Muennighoff et al., 2023)
**URL:** https://arxiv.org/abs/2210.07316

- Embedding benchmark spanning **8 task types** (bitext mining, classification, clustering, pair classification, reranking, retrieval, STS, summarization), **58 datasets, 112 languages**.
- Benchmarked **33 models**; no single method dominates all tasks.
- Retrieval computes nDCG@k, MRR@k, MAP@k, P@k and recall@k for several k; **nDCG@10 is the main metric**.
- Lesson for evaluation design: a leaderboard average can hide that a model is best only on one task family; report per-task scores.

### Source 8: MS MARCO (Bajaj et al., 2016) and its passage-ranking task
**URLs:** https://arxiv.org/abs/1611.09268 · https://microsoft.github.io/MSMARCO-Passage-Ranking/

- Dataset: **1,010,916** anonymized real Bing queries, **8,841,823** passages from **3,563,535** web documents, **182,669** human-rewritten answers.
- Passage ranking task: given a query and the 1000 passages retrieved by BM25, reorder them so the most relevant is as high as possible.
- Official measure: **MRR** (reported as MRR@10 on the leaderboard and in papers such as ColBERT).
- The labels are `is_selected`: a positive is a true positive, **but a negative may not be a true negative** — not all 1000 passages were judged, and relevant passages may carry `is_selected=0`.
- That is a textbook case of pooled, incomplete judgments, and it is why the task statement leans on ranking metrics rather than recall.

### Source 9: Parapar et al., score distributions and significance tests (JASIST 2019)
**URL:** https://arxiv.org/abs/1901.10696

- Compares the t-test, Wilcoxon signed-rank, sign test, permutation test and bootstrap test for paired IR results.
- Earlier literature disagrees: some studies prefer the t-test, others the Wilcoxon/sign tests; Smucker et al. found t-test and permutation close to each other, with bootstrap and Wilcoxon/sign diverging.
- This paper simulates runs from fitted score distributions, so it knows the null hypothesis exactly.
- Finding: **sign test and Wilcoxon have more statistical power** than permutation and t-test, with good type-I error behaviour; **bootstrap has fewer type-I errors but less power**.
- Practical reading: the p-value depends on the test, so report the test (and ideally a confidence interval), not just "p < 0.05".

### Source 10: Joachims et al., clicks as implicit feedback (SIGIR 2005)
**URL:** https://www.cs.cornell.edu/people/tj/publications/joachims_etal_05a.pdf

- Eye-tracking study over 29 recorded subjects plus explicit relevance judgments.
- Users scan from the top, read abstracts before clicking, and clicks broadly reflect relevance.
- But clicks are biased: **trust bias** (more clicks on links ranked highly, even when the abstract is less relevant) and **quality bias** (a click also depends on the other abstracts in the ranking).
- Inter-judge agreement on abstracts was **82.5%**; when judges had a strict preference, the direction agreed **89.5%** of the time.

### Source 11: Joachims et al., unbiased learning-to-rank (WSDM 2017)
**URL:** https://arxiv.org/abs/1608.04468

- Position bias means clicks are not relevance labels: an item is clicked only if examined *and* relevant.
- Framework: observation propensities + inverse-propensity scoring (IPS). With the propensity model correct, the IPS risk estimate is **unbiased**, despite biased feedback.
- Derives Propensity SVM-Rank from this ERM formulation; the click model only assigns propensities to observed clicks, so queries do not need to repeat.
- Also notes that assuming unjudged documents are non-relevant introduces **pooling bias** in evaluation.

### Source 12: Dean & Barroso, The Tail at Scale (CACM 2013)
**URL:** https://research.google/pubs/pub40801/

- Responses within **100 ms** feel fluid; beyond that, interaction feels slower.
- At warehouse scale, a request fans out to thousands of machines; a few slow components dominate the whole response.
- Temporary high-latency episodes that are irrelevant at small scale dominate large systems, so the goal is a *predictably responsive whole* from less predictable parts ("tail tolerance").
- Techniques discussed include hedged requests to reduce the tail while keeping utilization high.

### Source 13: ANN-Benchmarks
**URL:** https://ann-benchmarks.com/

- A benchmarking environment for approximate nearest-neighbour algorithms.
- Results plot **recall (fraction of true nearest neighbours found) against queries per second**, per distance measure and dataset.
- Interactive plots also expose **index size and build time**; default k = 10.
- Lesson: ANN quality is a *frontier*, not one number. A vector index is only good relative to a recall target and a latency/throughput budget.

### Source 14: HNSW (Malkov & Yashunin)
**URL:** https://arxiv.org/abs/1603.09320

- Multi-layer proximity graph: greedy routing from a sparse top layer down to a dense bottom layer, then local search.
- Layer assignment is random, which gives the skip-list-like hierarchy and **logarithmic complexity scaling**.
- A heuristic for neighbour selection significantly improves performance at high recall and on clustered data.
- Recall is tunable at query time (search width / efSearch), so the same index trades quality for QPS.

### Source 15: Elastic hybrid search documentation
**URL:** https://www.elastic.co/docs/solutions/search/hybrid-search

- Hybrid search runs full-text (BM25) and vector search in one request and returns one ranked list.
- Elastic recommends combining the two rankings with **reciprocal rank fusion (RRF)**.

### Source 16: Cormack, Clarke & Büttcher, Reciprocal Rank Fusion (SIGIR 2009)
**URL:** https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

- RRF score for a document d: Σ over input rankings r of 1/(k + rank_r(d)), with **k = 60** fixed during a pilot and not changed afterwards.
- Rationale: rank position is all you trust across systems with incomparable scores; the constant k dampens the influence of a single outlier ranking while keeping every list's opinion.
- RRF beat Condorcet Fuse, CombMNZ and every individual input system on the TREC experiments and the LETOR 3 dataset they tested.

### Source 17: DPR (Karpukhin et al., EMNLP 2020)
**URL:** https://arxiv.org/abs/2004.04906

- Dense dual-encoder retrieval: one BERT encoder for questions, one for passages; relevance is a dot product; trained with in-batch negatives and hard negatives.
- Beats a strong Lucene-BM25 system by **9–19% absolute** in top-20 passage retrieval accuracy across open-domain QA datasets.
- On WebQuestions, top-5 accuracy was **65.2% vs 42.9%** for BM25.
- The retriever's top-k feeds a reader; the quality of the candidate set bounds the end-to-end result.

### Source 18: ColBERT (Khattab & Zaharia, SIGIR 2020)
**URL:** https://arxiv.org/abs/2004.12832

- Late interaction: encode query and document separately with BERT, then compute a cheap MaxSim over token embeddings. Document representations can be precomputed offline.
- Effectiveness competitive with BERT rankers, while being **two orders of magnitude faster** and requiring **four orders of magnitude fewer FLOPs per query**.
- Pruning-friendly interaction allows end-to-end retrieval with vector indexes, not only reranking. That is the retrieve-then-rerank cost argument in one paper.

### Source 19: RAGAS (Es et al., 2023)
**URL:** https://arxiv.org/abs/2309.15217

- Reference-free RAG evaluation with three dimensions:
  - **Faithfulness** — are the claims in the answer supported by the retrieved context?
  - **Answer relevance** — does the answer address the question?
  - **Context relevance** — is the retrieved context focused on the question?
- All three are estimated by prompting an LLM, not by comparing to gold answers.
- In their human study, two annotators agreed in about **95%** of cases for faithfulness and context relevance.
- Follow-up frameworks (RAGAS v2 and others) split context relevance into context precision and context recall, and add answer correctness.

### Source 20: ARES (Saad-Falcon et al., 2023)
**URL:** https://arxiv.org/abs/2311.09476

- Judges three dimensions: context relevance, answer faithfulness, answer relevance.
- Pipeline: generate synthetic queries and answers from the corpus → fine-tune lightweight judge models (DeBERTa-v3-Large) with contrastive positives/negatives → score the RAG system on samples → apply **prediction-powered inference (PPI)** with a small human-labelled validation set to get confidence intervals.
- Across **8 knowledge-intensive tasks**, ARES improved evaluation accuracy over RAGAS by **59.3 points** (context relevance) and **14.4 points** (answer relevance) on average.
- Key idea for systems: LLM judging is cheap but noisy; anchor it with a little human data and report uncertainty.

### Source 21: RGB (Chen et al., 2023)
**URL:** https://arxiv.org/abs/2309.01431

- RAG benchmark in English and Chinese with four testbeds:
  - **Noise robustness** — useful facts buried in noisy documents.
  - **Negative rejection** — no document contains the answer, so the system should decline.
  - **Information integration** — the answer needs several documents.
  - **Counterfactual robustness** — documents contain known factual errors; the model should trust its own knowledge over them.
- Existing LLMs still struggle on negative rejection, integration and false information even when noise robustness is decent.

### Source 22: Zheng et al., LLM-as-a-judge (MT-Bench / Chatbot Arena, 2023)
**URL:** https://arxiv.org/abs/2306.05685

- GPT-4 as a judge agrees with human preferences **over 80%** of the time, the same level as agreement between humans; on MT-bench non-tie setup it reached **85%**, above the **81%** human-human agreement.
- Known biases: **position bias** (favours the first answer), **verbosity bias**, **self-enhancement bias**; limited reasoning on math.
- Mitigations: swap the two answers and only count a win when both orders agree (otherwise a tie), randomize positions, few-shot examples.

### Source 23: SQuAD (Rajpurkar et al., 2016)
**URL:** https://arxiv.org/abs/1606.05250

- Two metrics for extractive QA:
  - **Exact Match (EM)** — percentage of predictions that match any ground-truth answer exactly.
  - **Macro-averaged F1** — treat prediction and answer as token bags, take the max F1 over the ground-truth answers, average over questions.
- Human test performance: **77.0 EM, 86.8 F1**; the ceiling is not 100 because annotators disagree on non-essential phrases.
- These two metrics are still the default for short-answer QA, and they punish a correct answer in different words (EM especially).

### Source 24: Lost in the Middle (Liu et al., 2023)
**URL:** https://arxiv.org/abs/2307.03172

- Multi-document QA and key-value retrieval show a **U-shaped** curve as the relevant passage moves through the context: best at the beginning (primacy) or the end (recency), worst in the middle.
- Degradation persists even when the model is explicitly designed for long contexts.
- Consequence for RAG: retrieval order and context packing are part of the system's quality, not a cosmetic detail.

### Source 25: Verifiability in generative search engines (Liu, Zhang & Liang, 2023)
**URL:** https://arxiv.org/abs/2304.09848

- Defines **citation recall** (all statements are supported by their citations) and **citation precision** (each citation supports its statement).
- On average, only **51.5%** of generated sentences were fully supported by citations, and only **74.5%** of citations supported their associated statement across the systems studied.
- Users cannot easily spot unsupported statements, so the citation metric has to be automatic and part of the harness.

### Source 26: RAGChecker (Ru et al., 2024)
**URL:** https://arxiv.org/abs/2408.08067

- Diagnoses RAG at three levels: overall, retriever, generator, with claim-level entailment.
- Metrics: overall **claim precision** (fraction of response claims that are correct), **claim recall** (fraction of ground-truth claims covered), their F1, plus retriever **context precision** and per-chunk analysis, and a hallucination/self-knowledge split for the generator.
- Claim-level scoring is more diagnostic than a single end-to-end score: it says whether the retriever or the generator lost the answer.

### Source 27: Evaluating retrieval quality in RAG (Salemi & Zamani, SIGIR 2024)
**URL:** https://arxiv.org/abs/2404.13781

- Traditional retriever metrics like recall@k and MRR depend on annotated chunks and a rigid notion of relevance.
- The downstream RAG performance for each document can serve as its relevance label; ranking the retrieved documents by the metrics against that label measures the retriever's real value to the system.
- Across tasks (KILT-style), the proposed evaluation had the highest correlation with downstream RAG performance; Kendall's τ improvements were in the range **0.168–0.494** over baselines.
- Takeaway: optimizing recall@k does not guarantee a better answer; validate the retrieval metric against the end-to-end metric.

### Source 28: KILT (Petroni et al., 2020)
**URL:** https://arxiv.org/abs/2005.13301

- One benchmark for knowledge-intensive tasks with **5 task families and 11 datasets**, all grounded in the same Wikipedia snapshot.
- Provides **provenance** (which passage supports the answer), so retrieval and generation can be scored separately: retrieval recall, answer EM/F1, and provenance quality.
- The design idea is more important than the numbers: to evaluate a pipeline, share one corpus and measure each stage against the same evidence.

### Source 29: Lewis et al., RAG (NeurIPS 2020)
**URL:** https://arxiv.org/abs/2005.11401

- RAG = parametric memory (a seq2seq generator) + non-parametric memory (a dense retriever over a document index).
- The retriever is trained jointly with the generator using the answer likelihood as the reward signal.
- It establishes the evaluation vocabulary that later frameworks split up: retrieval quality, generation quality, and the joint end-to-end result.

### Source 30: BackpropBytes long read 12/05, RAG & Semantic Search
**URL:** content/book/ch12/05-rag-semantic-search.md

- Hybrid retrieval runs BM25 and dense search in parallel; **RRF** sums 1/(k + rank), k typically 60.
- **Retrieve-then-rerank**: a fast first stage keeps 20–50 candidates, a cross-encoder re-sorts them and keeps the top 5 for the LLM. Cross-encoders are accurate because they read query and document together, and slow because nothing can be precomputed.
- RAGAS metrics: faithfulness, answer relevance, context precision, context recall. A low score points at a component (e.g. high faithfulness + low context recall means retrieval is missing documents).
- Beyond RAGAS: recall@K and MRR are cheaper retrieval-only metrics for fast iteration.
- Production lessons: cite sources, track user feedback, debug retrieval before generation ("80% of bad answers are retrieval").

### Source 31: BackpropBytes long read 04/04, Evaluation metrics
**URL:** content/book/ch04/04-evaluation-metrics.md

- One-line comparison: MRR asks "did you find *the* answer?", MAP asks "did you find all answers and rank them first?", NDCG asks "did you rank best answers highest?"
- MRR ignores everything after the first hit; MAP is binary-only; NDCG handles graded relevance but needs labels and is cutoff-sensitive.
- Goodhart's law in production: when a measure becomes the target it stops being a good measure.
- Defences: offline metric as a filter, A/B tests for real outcomes, guardrail metrics beside the primary one. When offline and online disagree, trust online.

### Source 32: BackpropBytes long reads 15/01, 15/04, 15/06 (ML system design, deployment, monitoring)
**URLs:** content/book/ch15/01-ml-system-design.md · 15/04-deployment-serving.md · 15/06-monitoring-observability.md

- Three metric layers: **offline** (NDCG, precision@k), **online** (CTR, watch-through), **business** (retention, revenue). Each link in the chain must be checked with an A/B test.
- Canary deployment asks "is it safe?" (no crash, latency sane); A/B testing asks "is it better?" (business metric improves).
- Split **users**, not requests, so the same user always sees the same version; otherwise the experiment is contaminated.
- Define the hypothesis and minimum detectable effect first, compute the sample size, and run the planned duration. Peeking and stopping when results look good inflates the false-positive rate.

### Source 33: Query understanding (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Query_understanding

- The process of inferring user intent from the query, before retrieval and ranking.
- Components: **segmentation** (for unspaced languages, and phrase boundaries), **query rewriting** (expansion adds synonyms/terms to raise recall; relaxation removes terms to raise recall), **spelling correction**.

### Source 34: Learning to rank (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Learning_to_rank

- Training data = queries, documents and relevance degrees; human assessment is limited, so **pooling** judges only the top results of participating systems.
- Because a complex ranker cannot score the whole corpus within the latency budget, a **two-phase** scheme is used: cheap retrieval first, expensive ranking on the shortlist.
- Evaluation measures listed: MAP, DCG/NDCG, P@n, NDCG@n. NDCG is preferred with multiple relevance levels; MAP/MRR/P are defined for binary judgments.

### Source 35: Latency (engineering) (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Latency_(engineering)

- Average and median latency can mislead; architects look at the **99th percentile**.
- **Tail latency** is measured at p95, p99 or p99.9, not the mean. A few slow requests can dominate user experience in distributed systems.
- Mitigations mentioned: request hedging, replication, load balancing, adaptive timeouts; SLOs define the acceptable tail.

### Source 36: Shard (database architecture) (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Shard_(database_architecture)

- A shard is a horizontal partition of a database or search index; each shard can live on its own server instance.
- Sharding reduces index size per node (better search performance), spreads load, and allows independent scaling.
- Replication across servers makes the data available when a shard fails; cross-shard access is the cost to minimize.

### Source 37: Vector database (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Vector_database

- Stores vectors and supports similarity search; HNSW graphs are one of the index families, and HNSW-based implementations have been among the best performers in recent benchmarks.
- Supports **metadata filtering**, hybrid retrieval with lexical/sparse signals, graph retrieval and multimodal retrieval.

### Source 38: A/B testing (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/A/B_testing

- Sensitivity depends on variance: a smaller standard error needs a larger sample, so experiments need a power calculation before launch.
- Multiple comparisons inflate false positives; correction or pre-registration is needed.
- Segmentation/targeting, novelty effects and guardrail metrics are standard parts of a trustworthy experiment.

---

## The three levels, drawn

The metric layer is a number, the collection layer is a referee, the online layer is reality.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three stacked layers of search evaluation: online experiment with real users at the top, test collection with qrels in the middle, and a single ranking metric at the bottom. An arrow on the left says each layer answers a different question; an arrow on the right says a winner must survive each layer.">
<text class="h" x="20" y="24">Three layers of search evaluation</text>
<rect class="bxa" x="40" y="40" width="400" height="62" rx="6"/>
<text class="h" x="60" y="66">3 · Online system</text>
<text class="s" x="60" y="86">real users, A/B test, CTR, abandonment, p99 latency</text>
<rect class="bx" x="40" y="118" width="400" height="62" rx="6"/>
<text class="h" x="60" y="144">2 · Test collection</text>
<text class="s" x="60" y="164">queries + documents + qrels, significance test</text>
<rect class="bxo" x="40" y="196" width="400" height="62" rx="6"/>
<text class="h" x="60" y="222">1 · Metric</text>
<text class="s" x="60" y="242">one ranked list: nDCG@10, MAP, MRR, recall@k</text>
<path class="ln" d="M28,264 V62" marker-end="url(#d402a)"/>
<text class="s m" x="16" y="160" text-anchor="middle" transform="rotate(-90 16 160)">from a number to a decision</text>
<path class="la" d="M448,264 V62" marker-end="url(#d402b)"/>
<text class="s ac" x="466" y="160" text-anchor="middle" transform="rotate(90 466 160)">a winner must survive each layer</text>
<defs><marker id="d402a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d402b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Each layer answers a different question: is the list good, is the system better, does it help users.</figcaption>
</figure>

---

## Search evaluation metrics

### The two families

Every IR metric is a choice along three axes:

1. **What counts as relevant** — binary (relevant / not) or graded (0–3).
2. **How much position matters** — none (precision, recall), a cutoff (P@k, recall@k), a discount (nDCG, ERR, RBP), or only the first hit (MRR).
3. **What the user is assumed to do** — read everything (MAP), stop after one answer (MRR), stop early with patience p (RBP), or cascade down the list until satisfied (ERR).

| Metric | Labels | Position | User model | Rewards | Watch out |
|---|---|---|---|---|---|
| Precision@k | binary | cutoff k | sees k | clean top-k | ignores order inside k |
| Recall@k | binary | cutoff k | needs all | finding every relevant doc | 1.0 by returning everything |
| MAP | binary | full list | reads all | all relevant docs ranked high | needs complete judgments |
| MRR | binary | first hit | stops at first | one answer near the top | ignores the rest |
| nDCG@k | graded | log discount | reads top k | best docs highest | gain choice, cutoff |
| ERR | graded | cascade | stops when satisfied | satisfaction probability | needs a gain mapping |
| RBP | binary/graded | geometric | continues with prob. p | patience-weighted | p is a choice |
| Bpref | binary | relative | reads R items | robustness to missing judgments | ignores unjudged |
| Success@k | binary | cutoff k | needs any | easy to explain | saturates |

The naming trap deserves a second mention: **Recall@k** in trec_eval/ir_measures means "fraction of all known relevant docs in the top k", while many ML papers use it for "at least one relevant in the top k" (Success@k here). When you compare papers, check which definition they used.

### Why cutoff and gain change the winner

nDCG@10 rewards a good top 10; MAP rewards the whole list; recall@100 rewards candidate generation. The same system can look best or worst depending on the cutoff. This is not a bug: they answer different questions. A two-stage system should report **recall@k for the first stage** (did we put the answer in the candidate set?) and **nDCG@10 or MRR@10 for the final ranker** (did we order it well?). Reporting only one number hides the stage that failed.

Gain choice is another silent fork. Järvelin's DCG uses the label itself, rel_i / log2(i+1). Burges' version uses (2^rel_i − 1) / log2(i+1), which makes a grade-3 document worth 7 times a grade-1 instead of 3 times. Both are "nDCG"; they rank systems differently when labels are graded. Say which one you used.

### The worked example

Take a query with three relevant documents. System A returns, at ranks 1–5, the graded labels `2, 0, 3, 1, 0`. System B returns `3, 2, 0, 0, 0`.

Järvelin DCG@5:
- A: 2/1 + 0 + 3/log2(4) + 1/log2(5) + 0 = 2 + 1.5 + 0.4307 = **3.9307**
- B: 3/1 + 2/log2(3) + 0 + 0 + 0 = **4.2619**
- Ideal for these labels {3,2,1}: 3 + 1.2619 + 0.5 = 4.7619
- nDCG@5: A = 0.8255, B = 0.8950 → **B wins**

MRR: first relevant is rank 1 for both → **1.0 each**, no signal.

Recall@3: A has 2 of 3 relevant in the top 3; B has 2 of 3 → **tie**. Recall@5: both have all 3 → **tie**.

The example is the whole lesson: nDCG saw the difference, MRR and recall did not, because the difference was *ordering*, not presence.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A ranked list with labels 2, 0, 3, 1, 0. For each rank the gain is divided by log base 2 of rank plus 1, giving terms 2, 0, 1.5 and 0.43, for a DCG of 3.93. The ideal order 3, 2, 1, 0 gives 4.76, so nDCG is 0.83. MRR is 1 because rank 1 is relevant, and recall is 1 because all three relevant documents are in the top 5.">
<text class="h" x="20" y="24">One ranked list, three metrics</text>
<text class="s m" x="20" y="46">labels (graded):</text>
<rect class="bxa" x="132" y="58" width="56" height="30"/>
<text class="mono" x="160" y="78" text-anchor="middle">2</text>
<rect class="bx" x="192" y="58" width="56" height="30"/>
<text class="mono" x="220" y="78" text-anchor="middle">0</text>
<rect class="bxo" x="252" y="58" width="56" height="30"/>
<text class="mono" x="280" y="78" text-anchor="middle">3</text>
<rect class="bx" x="312" y="58" width="56" height="30"/>
<text class="mono" x="340" y="78" text-anchor="middle">1</text>
<rect class="bx" x="372" y="58" width="56" height="30"/>
<text class="mono" x="400" y="78" text-anchor="middle">0</text>
<text class="s m" x="160" y="106" text-anchor="middle">rank 1</text>
<text class="s m" x="220" y="106" text-anchor="middle">rank 2</text>
<text class="s m" x="280" y="106" text-anchor="middle">rank 3</text>
<text class="s m" x="340" y="106" text-anchor="middle">rank 4</text>
<text class="s m" x="400" y="106" text-anchor="middle">rank 5</text>
<text class="h" x="20" y="140">DCG@5 = 2 + 0 + 3/log2(4) + 1/log2(5) + 0</text>
<text class="mono ac" x="20" y="162">      = 2 + 0 + 1.5 + 0.431 = 3.931</text>
<text class="h" x="20" y="194">ideal order 3, 2, 1, 0 → IDCG@5 = 4.762</text>
<text class="h" x="20" y="226">nDCG@5 = 3.931 / 4.762 = 0.83</text>
<text class="s ok" x="20" y="252">MRR = 1 (rank 1 is relevant) · recall@5 = 1 (3 of 3 found)</text>
<text class="s wa" x="20" y="274">MRR and recall cannot see the order inside the list; nDCG can.</text>
</svg>
<figcaption>The same list scores high on MRR and recall but only 0.83 on nDCG, because the best document sits at rank 3.</figcaption>
</figure>

### Metrics for a whole system, not a list

Beyond ranking quality, the online metric list from the evaluation survey is what a product team actually watches:

- **Session abandonment rate** — fraction of sessions with no click. Rising means results look useless.
- **Click-through rate (CTR)** — clicks per view. Easy to game with clickbait.
- **Session success rate** — fraction of sessions with a success, often dwell time plus a follow-on signal (copying the URL, copying the snippet).
- **Zero-result rate** — fraction of result pages with no results; points at recall or at an index that lacks the content.
- **Queries per time** and **latency percentiles** — capacity and responsiveness.

CTR alone is a trap: it rewards clickbait and punishes a perfect answer that needs no click. Pair it with a success or satisfaction signal and a guardrail on abandonment.

---

## Ranking metrics, more precisely

### Binary metrics

**Precision@k** = relevant in top k / k. **Recall@k** = relevant in top k / all relevant. **F1** trades them off. **R-precision** = precision at the rank equal to the number of relevant documents, which is also recall at that rank; it is a single-number summary that needs no arbitrary cutoff.

**Average precision** averages the precision at every relevant hit, so it rewards both finding all relevant documents and putting them early. MAP averages AP across queries. It needs complete judgments: an unjudged relevant document counts as a miss. On pooled collections that is exactly the failure mode Bpref was invented to survive.

**MRR** only looks at the first relevant hit. It is the right metric for navigational and question-answering search where one answer is expected, and the wrong metric when many results matter.

**Success@k** is binary per query: did any relevant document appear in the top k. It saturates fast and is best for small k or for filtering tasks.

### Graded metrics

**nDCG** normalizes by the ideal ordering, so it is comparable across queries with different numbers of relevant documents. The log discount encodes "the tenth result matters much less than the first". Its weaknesses: it needs graded judgments, it is cutoff-sensitive, and unjudged documents are a judgment call (`judged_only`).

**ERR** models a cascade: the user examines results in order and stops when satisfied, with satisfaction probability derived from the grade. It focuses on early satisfaction.

**RBP** models a user who continues with fixed probability p at each rank. RBP = (1 − p) Σ r_i p^(i−1). With p = 0.8 the user is patient; with p = 0.5 the metric cares almost only about the top few. The explicit user model is the point: you can argue about whether p matches your users instead of arguing about a discount formula.

The C/W/L framework generalizes these: a metric is a **cost** for continuing, a **weight** for each rank, and a **limit** on what the user will read. RBP and ERR are special cases; naming the user model makes the metric choice an explicit product assumption.

### Statistical significance

A difference of 0.01 nDCG across 50 queries may be noise. The standard practice is a **paired** test across queries (same query set, two systems), with α = 0.05:

- t-test: parametric, assumes roughly normal paired differences; historically robust in IR experiments.
- Wilcoxon signed-rank and sign test: non-parametric, rank-based.
- permutation test: shuffle system labels per query, recompute the mean difference, count how often it exceeds the observed one.
- bootstrap test: resample queries with replacement, estimate the distribution of the difference.

The evidence is mixed: Parapar et al. found sign and Wilcoxon more powerful than permutation and t-test, with bootstrap conservative. Older studies preferred the t-test. The robust engineering choice is to report the effect size, a confidence interval, and the test name, and to treat borderline p-values as borderline. With many metrics or many systems, correct for multiple comparisons or pre-register one primary metric.

---

## End-to-end system

### Anatomy

A modern search/RAG request goes through:

1. **Query understanding** — normalize, spell-correct, segment, classify intent, expand or relax.
2. **Candidate generation** — BM25 over an inverted index, dense ANN over embeddings, learned sparse (SPLADE), often all in parallel.
3. **Fusion** — RRF (k = 60) or score normalization.
4. **Reranking** — a cross-encoder or late-interaction model over the top 100–1000, cut down to 10–50.
5. **Answer generation** (RAG) — LLM reads the top passages, writes an answer with citations.
6. **Post-processing** — citation check, guardrails, UI.

Each stage has a different cost profile. BM25 is cheap and wide; dense ANN is a recall/QPS frontier; a cross-encoder is expensive and narrow; the LLM is the most expensive and the least deterministic. That is why the architecture is a funnel and why each stage needs its own metric.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="A vertical serving path from query to user. Query understanding feeds two candidate generators, BM25 and dense ANN, which are fused with reciprocal rank fusion at k 60, reranked by a cross-encoder from 100 to 10, then answered by an LLM with citations. Labels on the right say which metric measures each stage: recall at 100 for candidates, nDCG at 10 or MRR at 10 for the ranker, faithfulness and citation precision for the answer, and p99 latency for the whole path.">
<text class="h" x="20" y="24">The funnel and what to measure at each stage</text>
<rect class="bx" x="20" y="40" width="250" height="38" rx="5"/>
<text x="145" y="64" text-anchor="middle">query</text>
<path class="ln" d="M145,78 V96" marker-end="url(#d402c)"/>
<rect class="bxa" x="20" y="98" width="250" height="38" rx="5"/>
<text class="s" x="145" y="122" text-anchor="middle">understand: spell, segment, expand</text>
<path class="ln" d="M145,136 V154" marker-end="url(#d402c)"/>
<rect class="bx" x="20" y="156" width="120" height="38" rx="5"/>
<text class="s" x="80" y="180" text-anchor="middle">BM25</text>
<rect class="bx" x="150" y="156" width="120" height="38" rx="5"/>
<text class="s" x="210" y="180" text-anchor="middle">dense ANN</text>
<path class="ln" d="M80,194 V212 H145" marker-end="url(#d402c)"/>
<path class="ln" d="M210,194 V212 H145" marker-end="url(#d402c)"/>
<rect class="bx" x="20" y="214" width="250" height="38" rx="5"/>
<text class="s" x="145" y="238" text-anchor="middle">fuse: RRF, k = 60</text>
<path class="ln" d="M145,252 V270" marker-end="url(#d402c)"/>
<rect class="bxo" x="20" y="272" width="250" height="38" rx="5"/>
<text class="s" x="145" y="296" text-anchor="middle">rerank: cross-encoder, 100 → 10</text>
<path class="ln" d="M145,310 V328" marker-end="url(#d402c)"/>
<rect class="bxa" x="20" y="330" width="250" height="38" rx="5"/>
<text class="s" x="145" y="354" text-anchor="middle">generate: answer + citations</text>
<path class="ln" d="M145,368 V386" marker-end="url(#d402c)"/>
<rect class="bx" x="20" y="388" width="250" height="26" rx="5"/>
<text class="s" x="145" y="406" text-anchor="middle">user</text>
<text class="s ok" x="290" y="180">recall@100</text>
<text class="s ok" x="290" y="240">fusion gain</text>
<text class="s ok" x="290" y="296">nDCG@10, MRR@10</text>
<text class="s ok" x="290" y="354">faithfulness, citation P</text>
<text class="s wa" x="290" y="406">p99, not mean</text>
<defs><marker id="d402c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Each funnel stage is cheaper to change than the next, and each has its own metric; the whole path is judged on the tail latency.</figcaption>
</figure>

### Two-stage retrieval is a latency decision

A cross-encoder scores every query-document pair with full attention: accurate, but O(candidates) forward passes. ColBERT made the trade explicit: precompute document token embeddings, keep a cheap late-interaction score, get two orders of magnitude speedup and four orders fewer FLOPs while staying competitive with BERT rankers. DPR made the same move for candidate generation with a dual encoder, beating BM25 by 9–19 points top-20 accuracy. Both papers are really evaluation papers: they show that most of the end-to-end gain comes from a better candidate set, and that the expensive stage only needs to see a short list.

The practical corollary: measure the first stage with **recall@k** (is the answer even in the list?) and the second stage with a **ranking metric** (is it ordered well?). If recall@100 is 0.7, no reranker can fix the missing 30%.

### The ANN frontier

A vector index is never "accurate"; it is a point on a curve. ANN-Benchmarks plots recall against queries per second, with index size and build time as extra axes. HNSW exposes the knob at query time: wider search gives higher recall and lower QPS. The systems questions follow:

- What recall do you need? For candidate generation, recall@100 of 0.95 may be enough because the reranker sees 100; for a filter, maybe not.
- What is the latency budget? p99, not p50.
- What is the memory budget? Graph indexes keep vectors plus links in RAM; quantization or disk-based indexes trade recall for memory.
- Is the index fresh? A stale index returns yesterday's answer confidently.

### Latency and the tail

The number that matters is the tail. 100 ms is the threshold where interaction feels instant; a request that fans out to many shards waits for the slowest shard, so the p99 of the request inherits the max of the shard tails. Hedging (send a duplicate request to another replica after a delay, take the first answer) trades a little extra load for a much shorter tail. Replication helps both availability and tail: with two replicas the chance that both are slow is much smaller.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="One query fans out to five shards with latencies 30, 40, 35, 45 and 900 milliseconds. The response waits for all five, so its latency is the maximum 900, not the mean 210. Replicating the slow shard lowers the tail.">
<text class="h" x="20" y="24">The slowest shard sets the latency</text>
<rect class="bxa" x="20" y="120" width="90" height="40" rx="5"/>
<text class="s" x="65" y="144" text-anchor="middle">query</text>
<path class="ln" d="M110,140 H150"/>
<path class="ln" d="M150,140 V48 H180" marker-end="url(#d402d)"/>
<path class="ln" d="M150,140 V92 H180" marker-end="url(#d402d)"/>
<path class="ln" d="M150,140 H180" marker-end="url(#d402d)"/>
<path class="ln" d="M150,140 V188 H180" marker-end="url(#d402d)"/>
<path class="lw" d="M150,140 V236 H180" marker-end="url(#d402e)"/>
<rect class="bx" x="180" y="30" width="130" height="34" rx="4"/>
<text class="s mono" x="245" y="52" text-anchor="middle">shard 1: 30 ms</text>
<rect class="bx" x="180" y="76" width="130" height="34" rx="4"/>
<text class="s mono" x="245" y="98" text-anchor="middle">shard 2: 40 ms</text>
<rect class="bx" x="180" y="122" width="130" height="34" rx="4"/>
<text class="s mono" x="245" y="144" text-anchor="middle">shard 3: 35 ms</text>
<rect class="bx" x="180" y="168" width="130" height="34" rx="4"/>
<text class="s mono" x="245" y="190" text-anchor="middle">shard 4: 45 ms</text>
<rect class="bxw" x="180" y="216" width="130" height="34" rx="4"/>
<text class="s mono wa" x="245" y="238" text-anchor="middle">shard 5: 900 ms</text>
<rect class="bxo" x="350" y="110" width="110" height="60" rx="5"/>
<text class="s" x="405" y="132" text-anchor="middle">response</text>
<text class="s mono ok" x="405" y="150" text-anchor="middle">900 ms</text>
<text class="s" x="405" y="166" text-anchor="middle">= max, not mean</text>
<text class="s m" x="20" y="206">mean of the five = (30+40+35+45+900)/5</text>
<text class="s m" x="20" y="224">= 210 ms, which no user experiences</text>
<text class="s wa" x="20" y="262">a hedged request to a replica of shard 5 would cut the tail</text>
<defs><marker id="d402d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d402e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Fan-out makes the request latency the maximum of the shard latencies: optimizing the average does nothing for the user who waits on the slowest shard.</figcaption>
</figure>

### Sharding, replication and caching

A large index is split horizontally into shards; each shard holds a subset of documents and can live on its own machine. Sharding reduces per-node index size and spreads query load; replication keeps a shard available and spreads reads when one copy is slow or down. The request then fans out to one replica of every shard and merges the results.

Caching sits in front of the expensive stages. Query-result caches help for repeated head queries; embedding caches help for repeated documents; a cache for the reranker is usually the highest hit-rate per byte because the candidate set repeats across similar queries. Cache hit rate and stale-cache rate are first-class metrics, not implementation details.

### Monitoring

What to alert on, in order of usefulness:

1. **Latency percentiles** per stage (p50, p95, p99) and error rate.
2. **Zero-result rate** and query-level recall proxies.
3. **CTR / abandonment / success** with guardrails.
4. **Index freshness lag** and shard imbalance.
5. **Score distribution drift** (a sudden shift usually means a broken feature or embedder).
6. **Offline metric on a frozen eval set**, rerun nightly, so a model or index change cannot silently regress.

---

## Evaluating the answer, not just the list

RAG adds a generation stage, and with it three new questions: did we retrieve the evidence, did the model use it, and is the answer correct?

**Component metrics**

- Retrieval: recall@k, MRR, nDCG, context precision.
- Generation: faithfulness (every claim supported by context), answer relevance.
- End to end: EM/F1 for short answers, claim-level precision/recall/F1, citation recall/precision, LLM-judge win rate.

**Reference-free vs reference-based.** RAGAS estimates faithfulness, answer relevance and context relevance with an LLM, no gold answers needed. ARES fine-tunes small judges and calibrates them with a little human data via PPI. RAGChecker uses claim-level entailment against gold answers. SQuAD-style EM/F1 needs gold answers and is exact but brittle. LLM-as-judge is flexible and correlates with humans at about the human-human level (85% vs 81% on MT-bench), but inherits position, verbosity and self-enhancement bias, so swap order and fix the prompt.

**The three failure signatures**

| Symptom | Likely cause | Metric that shows it |
|---|---|---|
| Answer contradicts context | generator hallucination | faithfulness low, context recall high |
| Answer honest but incomplete | retriever missed documents | context recall low, faithfulness high |
| Answer off-topic | prompt/relevance problem | answer relevance low |
| Citations wrong | post-processing or prompt | citation precision low |
| Right docs, wrong order | ranker | nDCG@10, MRR@10 |
| Answer buried in context | context packing | lost-in-the-middle probe |

**A worked RAG evaluation loop**

1. Build a frozen set of 100–500 questions with gold answers and gold passages.
2. Score retrieval alone (recall@k, nDCG@10). Fix retrieval before touching the prompt.
3. Score generation with faithfulness and answer relevance. Inspect 20 failures by hand.
4. Score end to end with EM/F1 or claim-level F1, plus citation precision.
5. Run an LLM judge only after spot-checking it against 50 human labels.
6. Re-run on every change and keep the per-query scores, not only the mean, so regressions on a slice are visible.

---

## Online evaluation

Offline metrics are a filter; the A/B test is the decision.

**Click signals are biased.** Joachims et al. showed trust bias (users click higher-ranked results even when the snippet is worse) and quality bias (the click depends on the other results shown). Position-based click models estimate an examination propensity per rank, and IPS reweights clicks by 1/propensity to recover an unbiased estimate of relevance. ULTR shows that this works even with non-repeating queries if a click model supplies the propensities.

**A/B tests.** Randomize users (not requests), define one primary metric and guardrails before launch, compute the required sample size, and don't peek. In search, primary metrics are often CTR, success rate, abandonment, or time to success; guardrails are latency, zero-result rate and long-term retention. A canary release answers "is it safe"; an A/B test answers "is it better".

**Interleaving** is the search-specific alternative: mix the two rankers' results into one list and attribute clicks to the ranker that contributed the clicked result. It typically reaches a decision with far fewer queries than a CTR A/B test, because each query is a paired comparison. It requires careful credit assignment and a click model, which is why the interleaving literature is mostly about experiment design.

**What to do when offline and online disagree:** trust the online result, then investigate. The usual causes are distribution shift between the judged set and live traffic, a metric that does not capture the user goal, or a feedback loop (the system changes the behavior it is measured on).

---

## Putting it together: one evaluation loop

1. **Define the user task** and one success metric (find the answer? complete a purchase? verify a citation?).
2. **Build a test collection** that looks like live traffic: queries sampled from logs, documents from the real index, judgments pooled and graded. Keep a frozen slice.
3. **Measure the metric** (nDCG@10 for ranking, recall@100 for candidates, faithfulness/citation for answers).
4. **Check significance** with a paired test and report an interval; correct for multiple comparisons.
5. **Diagnose the stage** that failed (retrieval, fusion, rerank, generation) before changing anything.
6. **Validate the metric** against downstream RAG quality and, eventually, against online outcomes.
7. **Run the online experiment** with a guardrail on latency and abandonment.
8. **Monitor forever**: percentiles, drift, zero results, and the nightly frozen-set score.

The meta-lesson: an evaluation is a *system*, too. It has an architecture (metric → collection → online), failure modes (pool bias, judge bias, click bias, tail latency) and its own cost/latency budget. Treat it like the product: version it, test it, and distrust any single number.

---

## Recall

1. Why is nDCG normalized by the ideal DCG, and what breaks without it?
2. A system has the best MRR but the worst recall@100. Which stage is it, and what do you fix?
3. Why can a pooled collection overestimate a system that returns many unjudged documents?
4. What does a click mean in a position-based click model, and how does IPS correct it?
5. Why is p99 the right latency metric for a sharded search request?
6. Cite one reason a good recall@k can still produce a bad RAG answer.

<details><summary>Answers</summary>

1. Queries have different numbers of relevant documents and different best-possible gains; dividing by IDCG puts every query on a 0–1 scale so averaging is meaningful. Without it, queries with many relevant documents dominate the mean.
2. Candidate generation: the answer exists but is not in the top 100, so the ranker never sees it. Fix the first stage (BM25/ANN recall, k, filters), not the reranker.
3. Pooling judges only documents returned by participating systems. A system that returns many new documents gets them judged as non-relevant by default, even if they are relevant, so its score is biased downward (and a system that returns only documents already in the pool looks better).
4. A click means the result was examined *and* judged relevant; the click model separates the examination propensity from the relevance probability. IPS weights each click by 1/propensity, so clicks on low-propensity positions count more, recovering the unbiased estimate.
5. A request fans out to every shard and waits for the slowest; the response time is the maximum of the shard latencies, so the tail of the request is the tail of the slowest shard. The average hides exactly the users who wait.
6. Retrieval can find the right passage but the generator can ignore it, mis-order the context (lost in the middle), or the passage can be at the wrong chunk granularity. That is why retrieval recall and answer faithfulness are separate metrics.

</details>

---

## References

- NIST TREC overview — https://trec.nist.gov/overview.html
- Evaluation measures (information retrieval), Wikipedia — https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)
- ir_measures measures catalogue — https://ir-measur.es/en/latest/measures.html
- ranx metrics reference — https://amenra.github.io/ranx/metrics/
- trec_eval, NIST — https://github.com/usnistgov/trec_eval
- Thakur et al., BEIR (NeurIPS 2021) — https://arxiv.org/abs/2104.08663
- Muennighoff et al., MTEB (2023) — https://arxiv.org/abs/2210.07316
- Bajaj et al., MS MARCO (2016) — https://arxiv.org/abs/1611.09268
- MS MARCO passage ranking task — https://microsoft.github.io/MSMARCO-Passage-Ranking/
- Parapar et al., score distributions and significance tests (JASIST 2019) — https://arxiv.org/abs/1901.10696
- Joachims et al., clicks as implicit feedback (SIGIR 2005) — https://www.cs.cornell.edu/people/tj/publications/joachims_etal_05a.pdf
- Joachims et al., unbiased learning-to-rank (WSDM 2017) — https://arxiv.org/abs/1608.04468
- Dean & Barroso, The Tail at Scale (CACM 2013) — https://research.google/pubs/pub40801/
- ANN-Benchmarks — https://ann-benchmarks.com/
- Malkov & Yashunin, HNSW (2018) — https://arxiv.org/abs/1603.09320
- Elastic hybrid search docs — https://www.elastic.co/docs/solutions/search/hybrid-search
- Cormack, Clarke & Büttcher, Reciprocal Rank Fusion (SIGIR 2009) — https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- Karpukhin et al., DPR (EMNLP 2020) — https://arxiv.org/abs/2004.04906
- Khattab & Zaharia, ColBERT (SIGIR 2020) — https://arxiv.org/abs/2004.12832
- Es et al., RAGAS (2023) — https://arxiv.org/abs/2309.15217
- Saad-Falcon et al., ARES (2023) — https://arxiv.org/abs/2311.09476
- Chen et al., RGB (2023) — https://arxiv.org/abs/2309.01431
- Zheng et al., LLM-as-a-judge (2023) — https://arxiv.org/abs/2306.05685
- Rajpurkar et al., SQuAD (2016) — https://arxiv.org/abs/1606.05250
- Liu et al., Lost in the Middle (2023) — https://arxiv.org/abs/2307.03172
- Liu, Zhang & Liang, verifiability in generative search engines (2023) — https://arxiv.org/abs/2304.09848
- Ru et al., RAGChecker (2024) — https://arxiv.org/abs/2408.08067
- Salemi & Zamani, evaluating retrieval quality in RAG (SIGIR 2024) — https://arxiv.org/abs/2404.13781
- Petroni et al., KILT (2020) — https://arxiv.org/abs/2005.13301
- Lewis et al., Retrieval-Augmented Generation (NeurIPS 2020) — https://arxiv.org/abs/2005.11401
- BackpropBytes long read 12/05, RAG & Semantic Search — content/book/ch12/05-rag-semantic-search.md
- BackpropBytes long read 04/04, Evaluation metrics — content/book/ch04/04-evaluation-metrics.md
- BackpropBytes long reads 15/01, 15/04, 15/06 (ML system design, deployment, monitoring)
- Query understanding, Wikipedia — https://en.wikipedia.org/wiki/Query_understanding
- Learning to rank, Wikipedia — https://en.wikipedia.org/wiki/Learning_to_rank
- Latency (engineering), Wikipedia — https://en.wikipedia.org/wiki/Latency_(engineering)
- Shard (database architecture), Wikipedia — https://en.wikipedia.org/wiki/Shard_(database_architecture)
- Vector database, Wikipedia — https://en.wikipedia.org/wiki/Vector_database
- A/B testing, Wikipedia — https://en.wikipedia.org/wiki/A/B_testing
