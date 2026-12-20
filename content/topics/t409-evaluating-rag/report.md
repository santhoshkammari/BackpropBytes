# 409 — Evaluating RAG

**Part:** 11 Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A RAG system has two jobs: find the right context, and answer from it. Evaluation is how you learn how often it does each job, on which queries, and whether your last change helped or hurt. The demo trap is simple: run one question, read the answer, nod. That proves the pipeline runs. It says nothing about the other hundred queries, the ranking inside top-k, the hallucination rate, or the regression a prompt tweak just introduced. Evaluation replaces "looks good" with a number on a fixed test set, plus the error analysis that says which component to fix.

This note covers eight things in order: demo vs. evaluation, Recall@k, MRR, NDCG, generation metrics, RAGAS, end-to-end evaluation, and synthetic test set generation. The last sections add the parts a real loop needs: component-wise debugging, failure analysis, A/B testing, monitoring, and a practical checklist.

## 1. Demo vs. evaluation

A demo answers *can it?* Evaluation answers *how well, how often, for whom, and did it get worse?* These are different questions, and only the second one survives contact with users.

| | Demo | Evaluation |
|---|---|---|
| Sample | one query, often chosen by the builder | a fixed set of queries, sampled or stratified |
| Judge | the builder's eye | a metric, plus humans on a sample |
| Output | an answer | a score with uncertainty, per slice |
| Question | "is this possible?" | "is this reliable, and better than before?" |
| Fails when | the query is unrepresentative | the test set or metric is unrepresentative |

Evaluation has three levels, and skipping a level is a common mistake ([Hamel Husain](https://hamel.dev/blog/posts/evals/)):

1. **Unit tests / assertions.** Cheap, fast checks that run on every change: the answer is valid JSON, cites at least one source, refuses when the context is empty, contains no UUIDs. They catch format and contract breaks in seconds.
2. **Model and human evaluation.** A labelled set of queries scored by metrics and by humans on a sample. This is where quality lives.
3. **Production monitoring.** Real traffic, online metrics, feedback, drift. This is where you learn whether the offline score meant anything.

Two more axes matter:

- **Offline vs. online.** Offline: run the pipeline on a saved dataset. Online: A/B test or monitor real users. Offline is fast and repeatable; online is the ground truth.
- **Reference-based vs. reference-free.** Reference-based metrics compare the answer to a gold answer (exact match, F1, answer correctness). Reference-free metrics judge the answer from the question and retrieved context alone (faithfulness, answer relevance). Reference-free metrics are cheaper to build but are proxies judged by another model; reference-based metrics need labels but are easier to trust.

A workable scorecard for a RAG product:

- **Retrieval:** Recall@k, MRR, NDCG@k.
- **Generation:** faithfulness, answer relevance, answer correctness, completeness.
- **End-to-end:** task success or pass rate on a labelled set.
- **Operations:** latency p50/p95, cost per query, refusal rate.
- **Online:** acceptance, thumbs, escalation, citation clicks, task completion.

The rest of this note is about making each of those numbers mean something.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two panels. Demo: one query, one answer, eyeballed as good, n equals one, no baseline. Evaluation: 200 labelled queries run through the pipeline, per-stage metrics with confidence intervals and slices, and a regression gate.">
<defs><marker id="r409aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="119" y="24" text-anchor="middle">Demo</text>
<rect class="bxa" x="14" y="38" width="210" height="36" rx="5"/><text x="119" y="61" text-anchor="middle">one query</text>
<path class="ln" d="M119,74 V94" marker-end="url(#r409aa)"/>
<rect class="bx" x="14" y="98" width="210" height="36" rx="5"/><text x="119" y="121" text-anchor="middle">one answer</text>
<path class="ln" d="M119,134 V154" marker-end="url(#r409aa)"/>
<text class="s ok" x="119" y="172" text-anchor="middle">"looks good"</text>
<text class="s m" x="119" y="194" text-anchor="middle">n = 1, no baseline</text>
<text class="s wa" x="119" y="216" text-anchor="middle">cannot catch a regression</text>
<path class="gr" d="M240,20 V236"/>
<text class="h" x="361" y="24" text-anchor="middle">Evaluation</text>
<rect class="bxa" x="256" y="38" width="210" height="36" rx="5"/><text x="361" y="61" text-anchor="middle">200 queries + labels</text>
<path class="ln" d="M361,74 V94" marker-end="url(#r409aa)"/>
<rect class="bx" x="256" y="98" width="210" height="36" rx="5"/><text x="361" y="121" text-anchor="middle">run the pipeline</text>
<path class="ln" d="M361,134 V154" marker-end="url(#r409aa)"/>
<rect class="bxo" x="256" y="158" width="210" height="36" rx="5"/><text x="361" y="181" text-anchor="middle">per-stage metrics</text>
<text class="s m" x="361" y="212" text-anchor="middle">mean ± CI, per slice</text>
<text class="s ok" x="361" y="234" text-anchor="middle">gate: no regression</text>
</svg>
<figcaption>A demo reads one answer; evaluation scores a fixed, labelled set, reports uncertainty and slices, and gates the next change.</figcaption>
</figure>

## 2. The frame: every metric is dataset + score + aggregation

A metric is not a number, it is a procedure:

```
score(system) = aggregate over queries q in D of metric( answer(q), contexts(q), reference(q) )
```

Change any of the three parts and the number changes:

- **Dataset.** Which queries? Sampled from logs, written by hand, or generated? Stratified by query type, document type, language, length? Twenty easy queries will make any system look good.
- **Score.** Recall@5 with binary labels is a different measurement from NDCG@5 with grades 0-3, even on the same rankings.
- **Aggregation.** Mean, median, pass rate, worst-decile? A mean hides the tail; a pass rate hides how badly the failures fail.

So always report the triple: *NDCG@10 on the 200 multi-hop questions, mean over queries*. A bare "0.82" is not reproducible.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="The RAG pipeline drawn vertically: question to retriever to context to generator to answer, with ground truth below. Retrieval metrics Recall@k, MRR and NDCG judge the retriever to context edge; faithfulness judges context to answer; answer relevance judges answer to question; context recall compares context with ground truth; answer correctness compares answer with ground truth.">
<defs><marker id="r409ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r409bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="16" width="160" height="34" rx="5"/><text x="230" y="38" text-anchor="middle">question</text>
<path class="ln" d="M230,50 V76" marker-end="url(#r409ba)"/>
<rect class="bx" x="150" y="80" width="160" height="34" rx="5"/><text x="230" y="102" text-anchor="middle">retriever, top-k</text>
<path class="la" d="M230,114 V140" marker-end="url(#r409bb)"/>
<text class="s ac" x="322" y="118">Recall@k</text>
<text class="s ac" x="322" y="134">MRR · NDCG</text>
<text class="s m" x="322" y="150">retrieval</text>
<rect class="bxa" x="150" y="144" width="160" height="34" rx="5"/><text x="230" y="166" text-anchor="middle">context chunks</text>
<path class="lo" d="M230,178 V204" marker-end="url(#r409ba)"/>
<text class="s ok" x="322" y="182">Faithfulness</text>
<text class="s m" x="322" y="198">is it grounded?</text>
<rect class="bx" x="150" y="208" width="160" height="34" rx="5"/><text x="230" y="230" text-anchor="middle">generator</text>
<path class="lo" d="M230,242 V268" marker-end="url(#r409ba)"/>
<text class="s ok" x="322" y="246">Answer relevance</text>
<text class="s m" x="322" y="262">does it answer?</text>
<rect class="bx" x="150" y="272" width="160" height="34" rx="5"/><text x="230" y="294" text-anchor="middle">answer</text>
<rect class="bx" x="150" y="356" width="160" height="34" rx="5"/><text x="230" y="378" text-anchor="middle">ground truth</text>
<path class="ln dash" d="M150,373 H56 V161 H146" marker-end="url(#r409ba)"/>
<text class="s" x="64" y="258">context recall</text>
<text class="s m" x="64" y="274">did we retrieve</text>
<text class="s m" x="64" y="290">the needed facts?</text>
<path class="ln dash" d="M310,289 H400 V373 H314" marker-end="url(#r409ba)"/>
<text class="s" x="404" y="324">answer</text>
<text class="s" x="404" y="340">correctness</text>
<text class="s m" x="404" y="356">vs reference</text>
</svg>
<figcaption>Each metric watches one edge of the pipeline: retrieval metrics the retriever, faithfulness the context-to-answer step, relevance the answer-to-question step, and reference metrics the two bottom comparisons.</figcaption>
</figure>

## 3. Retrieval metrics

Setup: for query `q` the retriever returns a ranked list `d1, d2, …, dn` (chunks, passages or documents). Relevance labels say which results are relevant, either binary (`1/0`) or graded (`3 = contains the answer, 2 = useful, 1 = on topic, 0 = not relevant`). Let `R(q)` be the set of relevant results.

### Recall@k

```
Recall@k(q) = |{ d in top-k(q) } ∩ R(q)| / |R(q)|
```

It is the fraction of all relevant results that made it into the top k. Average over queries. When there is exactly one relevant result, Recall@k is also called **hit rate**: it is 1 if the result is in the top k and 0 otherwise.

Why it matters in RAG: retrieval recall is a *ceiling* on what the generator can be faithful to. If the chunk with the answer never reaches the prompt, the model can only answer from parametric memory or guess. High recall does not imply a good answer, but low recall almost guarantees a bad one.

Watch out:

- It ignores order inside the top k: a relevant chunk at rank 1 and at rank k score the same.
- It saturates. With one relevant chunk, Recall@10 is 1 as soon as you find it; there is no headroom left to compare systems.
- It depends on `|R(q)|`. If forty chunks are "relevant", recall is easy; if one is, it is harsh. Decide whether you need *any* relevant chunk (hit rate) or *all* of them (recall).
- It is non-decreasing in k, so always state k, and state whether k is the retriever's k or the k after reranking and truncation.

### MRR

**Mean Reciprocal Rank** asks: how high is the *first* relevant result?

```
MRR = (1/|Q|) * Σ_q 1 / rank_q        (0 if no relevant result is returned)
```

Example (from the classic plural-translation task): ranks 3, 2, 1 give `(1/3 + 1/2 + 1)/3 = 11/18 ≈ 0.61`.

MRR is the right metric when the user needs exactly one thing and sees the first hit: navigational search, "find the form", single-answer QA. It is the wrong metric when several chunks matter, because everything after the first hit is ignored. A system that returns one perfect result and nine irrelevant ones has MRR 1.0.

### NDCG

**Normalized Discounted Cumulative Gain** handles *graded* relevance and *order* at the same time. It starts from two ideas: a highly relevant result is worth more than a marginal one, and a result is worth more when it appears earlier.

```
DCG@p = Σ_{i=1..p} rel_i / log2(i + 1)

IDCG@p = DCG@p of the ideal ranking (relevance sorted descending)

NDCG@p = DCG@p / IDCG@p          ∈ [0, 1]
```

Some fields use the exponential-gain variant `(2^rel_i - 1) / log2(i+1)`; the two agree for binary relevance. Say which one you use, because NDCG values are not comparable across formulations.

The discount is the whole point. At rank 1 it is 1; rank 2 is `1/log2(3) ≈ 0.63`; rank 3 is 0.5; rank 10 is `1/log2(11) ≈ 0.29`. Moving the answer from rank 1 to rank 3 halves its gain. NDCG is 1 when the ranking is ideal and 0 when nothing relevant is returned.

Worked example. A query has three relevant chunks; the retriever returns grades `[0, 2, 0, 3, 1]` at ranks 1-5.

```
DCG@5  = 0 + 2/1.585 + 0 + 3/2.322 + 1/2.585 = 2.94
IDCG@5 = 3/1 + 2/1.585 + 1/2 = 4.76
NDCG@5 = 2.94 / 4.76 = 0.62
```

The same ranking gives Recall@5 = 1.0 (all three relevant chunks are present), MRR = 0.5 (first hit at rank 2), and NDCG@5 = 0.62 (the best chunk sits at rank 4). Three metrics, three different stories about one list; that is why you report more than one.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One ranked list with five results and relevance grades 0, 2, 0, 3, 1. Discounts by rank are 1.00, 0.63, 0.50, 0.43, 0.39 and the gains are 0, 1.26, 0, 1.29, 0.39. Recall@5 is 3 of 3, 1.00. MRR is 1 over 2, 0.50. NDCG@5 is 2.94 over 4.76, 0.62.">
<text class="s m" x="26" y="24">rank</text>
<text class="s m" x="52" y="24">relevance</text>
<text class="s m" x="230" y="24">grade</text>
<text class="s m" x="300" y="24">discount</text>
<text class="s m" x="380" y="24">gain</text>
<text class="s mono" x="26" y="52">1</text><path class="gr" d="M52,46 H64"/><text class="s" x="230" y="52">0</text><text class="s" x="300" y="52">1.00</text><text class="s" x="380" y="52">0.00</text>
<text class="s mono" x="26" y="84">2</text><rect class="bxo" x="52" y="72" width="64" height="14"/><text class="s" x="230" y="84">2</text><text class="s" x="300" y="84">0.63</text><text class="s ok" x="380" y="84">1.26</text>
<text class="s mono" x="26" y="116">3</text><path class="gr" d="M52,110 H64"/><text class="s" x="230" y="116">0</text><text class="s" x="300" y="116">0.50</text><text class="s" x="380" y="116">0.00</text>
<text class="s mono" x="26" y="148">4</text><rect class="bxo" x="52" y="136" width="96" height="14"/><text class="s" x="230" y="148">3</text><text class="s" x="300" y="148">0.43</text><text class="s ok" x="380" y="148">1.29</text>
<text class="s mono" x="26" y="180">5</text><rect class="bxo" x="52" y="168" width="32" height="14"/><text class="s" x="230" y="180">1</text><text class="s" x="300" y="180">0.39</text><text class="s ok" x="380" y="180">0.39</text>
<path class="gr" d="M14,196 H466"/>
<text class="s ok" x="14" y="222">Recall@5 = 3/3 = 1.00</text><text class="s m" x="260" y="222">all relevant chunks found</text>
<text class="s ac" x="14" y="246">MRR = 1/2 = 0.50</text><text class="s m" x="260" y="246">first hit at rank 2</text>
<text class="s wa" x="14" y="270">NDCG@5 = 2.94 / 4.76 = 0.62</text><text class="s m" x="300" y="270">best chunk at rank 4</text>
</svg>
<figcaption>The same five results score perfectly on recall, half on MRR, and 0.62 on NDCG: each metric watches a different part of the ranking.</figcaption>
</figure>

Caveats: NDCG needs graded labels, is cutoff-sensitive, and does not penalize bad documents placed low in the list (a known limitation). It is also only comparable across systems that use the same qrels and the same gain formulation.

### MAP and precision@k

- **Precision@k** = relevant results in top k / k. Sensitive to k and to the total number of relevant items.
- **MAP (Mean Average Precision)** = mean over queries of average precision: walk the ranked list, and each time you hit a relevant item record precision@that rank, then average. Binary relevance only. It rewards finding *all* relevant items early, which MRR does not.

Rule of thumb: Recall@k for "is it in the context", MRR for "did the one answer come first", NDCG for "is the best stuff ordered best", MAP for "all of it, ordered".

### Labels, meta-evaluation, and the uncomfortable correlation

All of these need relevance labels, which are the expensive part. Options: human qrels (gold, slow), pooled judgements from TREC-style evaluation, or LLM-labelled relevance (fast, noisy, needs calibration). Measure agreement before trusting a label set; inter-annotator agreement on relevance is often modest.

And a warning that changes how you weight these metrics: **standard retrieval metrics correlate only weakly with downstream RAG quality**. Salemi and Zamani evaluated retrieval inside RAG and found that query-document relevance metrics such as Precision, Recall, MAP, MRR and NDCG show a minor correlation with the end-to-end performance of the RAG system; their eRAG method, which scores a retriever by the downstream utility of its documents, improved Kendall's tau correlation by 0.168 to 0.494 absolute across datasets ([arXiv:2404.13781](https://arxiv.org/abs/2404.13781)). Use retrieval metrics to debug retrieval; do not use them as your product metric.

## 4. Generation metrics

Retrieval metrics stop at the prompt. Generation metrics judge the answer, and they split into two families: those that check the answer against the *context*, and those that check it against the *question or reference*.

### Faithfulness (groundedness, adherence)

Is every claim in the answer supported by the retrieved context? RAGAS measures it as:

```
Faithfulness = number of claims in the answer supported by the context / total claims in the answer
```

The procedure is an LLM pipeline: split the answer into atomic claims, ask the model for a verdict on each claim against the context, then count. It ranges 0-1 and catches the classic RAG hallucination: the model says "20 weeks" when the context says "16".

What it does *not* check: whether the context is correct, complete, or relevant. A faithful answer from bad context is still a bad answer. Faithfulness is a *grounding* metric, not a correctness metric.

### Answer relevance (response relevancy)

Does the answer address the question? RAGAS generates `N` candidate questions from the answer, embeds them and the original question, and averages cosine similarity:

```
Answer Relevancy = (1/N) * Σ_i cos(E_generated_i, E_original)
```

It penalizes incomplete answers and answers stuffed with irrelevant detail, and it ignores factuality: a confidently wrong but on-topic answer can score high. Pair it with faithfulness.

### Correctness and completeness

- **Answer correctness** compares the answer to a reference answer. RAGAS combines semantic similarity (embedding cosine) with factual overlap (claim-level TP/FP/FN and F1) in a weighted average; the default weights are 0.75 factuality and 0.25 semantic similarity ([source](https://github.com/explodinggradients/ragas/blob/main/src/ragas/metrics/_answer_correctness.py)).
- **Completeness** asks whether the answer contains all the useful information the context offered. RAGBench defines it as the fraction of relevant spans that the answer actually uses ([arXiv:2407.11005](https://arxiv.org/abs/2407.11005)).
- **Exact match / token F1** (SQuAD style) are cheap and strict; fine for short extractive answers, brittle for paraphrase.
- **BLEU / ROUGE / chrF** measure n-gram overlap with a reference. They are fast and reproducible, but correlate poorly with human judgement on open-ended generation, which is why LLM judges took over ([G-Eval, arXiv:2303.16634](https://arxiv.org/abs/2303.16634)). Keep them as regression smoke tests, not as the quality bar.
- **BERTScore** matches tokens by embedding similarity instead of exact n-grams; more forgiving to paraphrase, still reference-bound.

### LLM-as-judge: the standard, with known bugs

Almost every modern RAG metric is an LLM judge under the hood. It scales: human evaluation can cost dollars per sample, a judge costs a fraction of a cent and runs in seconds.

The evidence that it can work: in MT-Bench, a strong GPT-4 judge reached over 80% agreement with both expert and crowdsourced human preferences, the same level of agreement humans reach with each other ([arXiv:2306.05685](https://arxiv.org/abs/2306.05685)). The evidence that it is not free:

- **Position bias.** In pairwise judging, the judge favors a particular slot. Fix: run every pair twice with the order swapped, and check consistency.
- **Verbosity bias.** Longer answers score higher even when the extra text is padding. Fix: rubric that rewards concision, and length-controlled analysis.
- **Self-enhancement bias.** A model rates its own family higher. Fix: judge with a different model family than the one under test.
- **Prompt sensitivity and score compression.** Small wording changes move scores; absolute scores are hard to calibrate. Prefer *relative* comparisons between system versions, and keep a human-labelled calibration set.

G-Eval added chain-of-thought evaluation steps and a form-filling output format, reaching a Spearman correlation of 0.514 with human judgements on summarization with GPT-4 ([arXiv:2303.16634](https://arxiv.org/abs/2303.16634)). That is the realistic bar: a judge is a useful proxy, not an oracle.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="An answer is split into three claims. Two claims are supported by the retrieved context and one is not. Faithfulness is 2 supported claims out of 3, 0.67.">
<defs><marker id="r409da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="14" y="14" width="452" height="52" rx="5"/>
<text class="s" x="24" y="36">Answer: "New parents get 16 weeks of paid leave, and it can be</text>
<text class="s" x="24" y="54">split into two blocks, plus 8 weeks remote."</text>
<rect class="bx" x="14" y="96" width="290" height="42" rx="5"/><text class="s" x="24" y="121">claim 1: 16 weeks paid leave</text>
<path class="ln" d="M304,117 H326" marker-end="url(#r409da)"/>
<rect class="bxo" x="330" y="96" width="136" height="42" rx="5"/><text class="s ok" x="398" y="121" text-anchor="middle">supported</text>
<rect class="bx" x="14" y="156" width="290" height="42" rx="5"/><text class="s" x="24" y="181">claim 2: split into two blocks</text>
<path class="ln" d="M304,177 H326" marker-end="url(#r409da)"/>
<rect class="bxo" x="330" y="156" width="136" height="42" rx="5"/><text class="s ok" x="398" y="181" text-anchor="middle">supported</text>
<rect class="bx" x="14" y="216" width="290" height="42" rx="5"/><text class="s" x="24" y="241">claim 3: plus 8 weeks remote</text>
<path class="ln" d="M304,237 H326" marker-end="url(#r409da)"/>
<rect class="bxw" x="330" y="216" width="136" height="42" rx="5"/><text class="s wa" x="398" y="241" text-anchor="middle">not in context</text>
<text class="s ok" x="14" y="286">faithfulness = 2 supported / 3 claims = 0.67</text>
</svg>
<figcaption>Faithfulness counts supported claims, not correct answers: the third claim is plausible but absent from the context.</figcaption>
</figure>

## 5. RAGAS

RAGAS (Retrieval Augmented Generation Assessment) is the framework that made reference-free RAG evaluation popular. The 2023 paper by Es, James, Espinosa-Anke and Schockaert ([arXiv:2309.15217](https://arxiv.org/abs/2309.15217)) proposed three metrics that do not need human annotations:

- **Faithfulness** — are the answer's claims inferable from the context?
- **Answer relevance** — does the answer address the question?
- **Context relevance** — does the context contain only what is needed? (extracted useful sentences / total sentences)

They validated on **WikiEval**: 50 Wikipedia pages edited after 2022, questions generated from each intro, two annotators. Annotator agreement was about 95% for faithfulness and context relevance and about 90% for answer relevance. Agreement between the metric's preference and human preference (accuracy on pairwise comparisons):

| Metric | RAGAS | GPT Score | GPT Ranking |
|---|---|---|---|
| Faithfulness | 0.95 | 0.72 | 0.54 |
| Answer relevance | 0.78 | 0.52 | 0.40 |
| Context relevance | 0.70 | 0.63 | 0.52 |

The current library has grown well past those three ([docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)). The ones you will use most:

| Metric | What it checks | Needs reference? |
|---|---|---|
| Faithfulness | answer claims supported by context | no |
| Response relevancy | answer addresses the question | no |
| Context precision | relevant chunks ranked above irrelevant ones | no (reference optional) |
| Context recall | reference claims attributable to context | yes |
| Context entities recall | reference entities present in context | yes |
| Noise sensitivity | errors caused by relevant or irrelevant retrieved docs | yes |
| Answer correctness | answer vs reference (semantic + factual) | yes |
| Factual correctness | claim-level precision/recall/F1 vs reference | yes |
| Semantic similarity | embedding similarity answer vs reference | yes |

Two formulas worth knowing exactly, because they are easy to misremember:

```
Context Precision@K = Σ_{k=1..K} ( Precision@k × v_k ) / (number of relevant items in top K)

Precision@k = true positives@k / (true positives@k + false positives@k)

Context Recall = reference claims supported by retrieved context / total reference claims in the reference
```

Context precision is an average-precision-style metric: it rewards relevant chunks for being *early*. The docs make the position sensitivity concrete: an irrelevant chunk in the second position leaves the score unchanged, but the same chunk in the first position lowers it ([docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/)).

The real value of RAGAS is diagnostic, not the aggregate score. Read the four numbers together:

| Pattern | Likely cause | Where to fix |
|---|---|---|
| context recall low | retriever misses relevant chunks | chunking, embedding model, hybrid search, k |
| context precision low | too much noise in the prompt | reranker, smaller k, metadata filters |
| faithfulness low, recall high | generator hallucinates beyond context | prompt, model, citation requirement |
| answer relevancy low | answer dodges the question | prompt, question rewriting |
| everything low | wrong chunking or wrong model | go back to the data, print contexts |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Four RAGAS symptom patterns with likely causes and fixes. Low context recall means the retriever missed chunks, fix chunking, k or hybrid search. Low context precision means noise, fix with a reranker or smaller k. Low faithfulness means hallucination, tighten the prompt. Low answer relevancy means an off-topic answer, rewrite the question.">
<defs><marker id="r409ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="14" y="24">symptom</text>
<text class="s m" x="160" y="24">likely cause</text>
<text class="s m" x="320" y="24">fix</text>
<text class="s wa" x="14" y="70">recall low</text><path class="la" d="M140,66 H154" marker-end="url(#r409ga)"/><text class="s" x="160" y="70">retriever missed</text><path class="la" d="M290,66 H314" marker-end="url(#r409ga)"/><text class="s ok" x="320" y="70">chunk / k / hybrid</text>
<text class="s wa" x="14" y="110">precision low</text><path class="la" d="M140,106 H154" marker-end="url(#r409ga)"/><text class="s" x="160" y="110">too much noise</text><path class="la" d="M290,106 H314" marker-end="url(#r409ga)"/><text class="s ok" x="320" y="110">rerank, smaller k</text>
<text class="s wa" x="14" y="150">faithfulness low</text><path class="la" d="M140,146 H154" marker-end="url(#r409ga)"/><text class="s" x="160" y="150">hallucinating</text><path class="la" d="M290,146 H314" marker-end="url(#r409ga)"/><text class="s ok" x="320" y="150">tighten prompt</text>
<text class="s wa" x="14" y="190">relevancy low</text><path class="la" d="M140,186 H154" marker-end="url(#r409ga)"/><text class="s" x="160" y="190">off-topic answer</text><path class="la" d="M290,186 H314" marker-end="url(#r409ga)"/><text class="s ok" x="320" y="190">rewrite question</text>
<path class="gr" d="M14,210 H466"/>
<text class="s m" x="14" y="234">read the four scores together, not one at a time</text>
</svg>
<figcaption>Each RAGAS score points at a different part of the pipeline, so a pattern of scores is more useful than any single number.</figcaption>
</figure>

Limits: all LLM-based metrics inherit judge noise and cost; the scores are proxies, not truth; they can be gamed by optimizing the prompt to please the judge. Calibrate against a human-labelled sample, and treat a change in judge model as a change in metric.

## 6. End-to-end evaluation

Component metrics tell you *where* it broke. End-to-end evaluation tells you *whether the product works*. You run the whole pipeline on a test set and score the final answer, while logging every intermediate step.

Four systems worth knowing, plus one warning:

**ARES** (Saad-Falcon, Khattab, Potts, Zaharia; [arXiv:2311.09476](https://arxiv.org/abs/2311.09476), NAACL 2024) evaluates context relevance, answer faithfulness and answer relevance with three lightweight fine-tuned LM judges. It generates its own synthetic training data from in-domain passages, then uses **prediction-powered inference (PPI)** with a human preference validation set of roughly 150+ annotated points to put confidence intervals around the scores. Across eight knowledge-intensive tasks in KILT, SuperGLUE and AIS it tracked RAG quality with only a few hundred human labels, and stayed effective under domain shift.

**RAGChecker** (Ru et al.; [arXiv:2408.08067](https://arxiv.org/abs/2408.08067)) does claim-level entailment with a strong LLM and reports both an overall score and modular diagnostics. Overall: precision, recall and F1 of response claims against ground-truth claims. Retriever: **claim recall** and **context precision**. Generator: **context utilization**, **noise sensitivity** (relevant and irrelevant), **hallucination**, **self-knowledge** and **faithfulness**. This is the closest thing to a debugger: it separates "did not retrieve" from "retrieved but ignored" from "invented".

**RAGBench** (Friel et al.; [arXiv:2407.11005](https://arxiv.org/abs/2407.11005)) is a 100k-example benchmark across five industry domains with the **TRACe** metric suite: context **R**elevance, **A**dherence (faithfulness), **C**ompleteness and context **U**tilization. Two findings are worth remembering: a fine-tuned 400M DeBERTa judge beat few-shot LLM judges across domains, and span-level labels make the metrics explainable (which characters of the context were relevant, which were used).

**RGB** (Chen et al.; [arXiv:2309.01431](https://arxiv.org/abs/2309.01431), AAAI 2024) tests four abilities of a RAG system: **noise robustness** (answer despite irrelevant documents), **negative rejection** (say "insufficient information" when nothing relevant is retrieved), **information integration** (combine evidence across documents), and **counterfactual robustness** (spot factual errors in retrieved documents). It has 600 base questions plus 200 for integration and 200 for counterfactual, half English and half Chinese. Accuracy, rejection rate and error-detection rate are the metrics.

The warning, again from eRAG: retrieval scores do not automatically become answer quality. If you can only afford one end-to-end number, measure correctness on a labelled set and check its correlation with human preference before you trust it.

### Statistical rigor

An eval of 50 questions with a 0.05 difference is usually noise. Treat a metric like an estimate:

- **Report uncertainty.** A bootstrap confidence interval over queries is a few lines of code and changes the conversation from "0.82" to "0.82 ± 0.05".
- **Pair your comparisons.** Both systems answer the same queries; use a paired test (paired bootstrap, Wilcoxon, or a paired t-test on per-query scores) instead of comparing two marginal means.
- **Correct for multiple comparisons.** Sweep 20 configs and the best one will look good by luck. Bonferroni or Holm, or pre-register one primary metric.
- **Check the meta-evaluation.** Does your metric rank systems the way humans do? Report Kendall tau or Spearman on a human-labelled set.
- **Slice.** Per query type (single-hop, multi-hop, unanswerable), document type, language, length. The mean hides the failure that matters.

## 7. Synthetic test set generation

Golden sets are expensive, small, private and stale. Synthetic generation fixes the economics: use an LLM to manufacture questions from your own corpus, with reference answers and controlled difficulty. It is now the default way to bootstrap a RAG eval.

**RAGAS test set generation** ([docs](https://docs.ragas.io/en/stable/concepts/test_data_generation/rag/)) is knowledge-graph based:

1. Split the documents into nodes.
2. Run extractors over each node: entities, keyphrases, summaries, embeddings.
3. Build relationships between nodes (shared entities, Jaccard overlap, embedding similarity).
4. Sample **scenarios**: query type (single-hop or multi-hop) × specificity (specific or abstract) × persona × style (formal/informal) × length (short/long).
5. Ask an LLM to write the query *and* the reference answer from the sampled nodes.
6. Control the mix with a distribution over query types, so you get the test set you need instead of the one the generator likes.

**ARES** takes a lighter path: few-shot prompt the LLM with in-domain examples to write question-answer pairs from passages, filter out questions that cannot retrieve their own source passage, and generate weak negatives (random passages) and strong negatives (same-document or BM25-similar passages) to train its judges ([arXiv:2311.09476](https://arxiv.org/abs/2311.09476)).

**Evol-Instruct** is the general recipe for making synthetic items *harder* instead of just *more*: start from seed instructions and evolve them in depth (add constraints, deepen, concretize, add reasoning steps, complicate the input) or in breadth (new topics), then filter out invalid or trivial ones ([arXiv:2304.12244](https://arxiv.org/abs/2304.12244)). Applied to test generation, it turns "what is the leave policy?" into "does the leave policy apply to a contractor in London who started in March?".

<figure class="dg">
<svg viewBox="0 0 480 460" role="img" aria-label="Synthetic test set generation: documents are split into nodes, a knowledge graph is built from entities and relationships, scenarios are sampled by query type, persona, style and length, an LLM writes the question and reference answer, filters drop bad items, and a tagged test set comes out.">
<defs><marker id="r409ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="14" width="240" height="32" rx="5"/><text x="240" y="35" text-anchor="middle">your documents</text>
<path class="ln" d="M240,46 V72" marker-end="url(#r409ea)"/>
<rect class="bx" x="120" y="76" width="240" height="32" rx="5"/><text x="240" y="97" text-anchor="middle">split into nodes</text>
<path class="ln" d="M240,108 V134" marker-end="url(#r409ea)"/>
<rect class="bxa" x="120" y="138" width="240" height="56" rx="5"/><text x="240" y="160" text-anchor="middle">knowledge graph</text><text class="s m" x="240" y="180" text-anchor="middle">nodes + entities + relationships</text>
<path class="ln" d="M240,194 V220" marker-end="url(#r409ea)"/>
<rect class="bx" x="120" y="224" width="240" height="32" rx="5"/><text x="240" y="245" text-anchor="middle">sample a scenario</text>
<path class="ln" d="M240,256 V282" marker-end="url(#r409ea)"/>
<rect class="bx" x="120" y="286" width="240" height="32" rx="5"/><text x="240" y="307" text-anchor="middle">LLM writes question + reference</text>
<path class="ln" d="M240,318 V344" marker-end="url(#r409ea)"/>
<rect class="bx" x="120" y="348" width="240" height="32" rx="5"/><text x="240" y="369" text-anchor="middle">filter bad items</text>
<path class="ln" d="M240,380 V406" marker-end="url(#r409ea)"/>
<rect class="bxo" x="120" y="410" width="240" height="36" rx="5"/><text x="240" y="433" text-anchor="middle">test set, tagged by type</text>
<text class="s m" x="368" y="168">extract, then</text>
<text class="s m" x="368" y="184">link by overlap</text>
<text class="s m" x="368" y="240">type × persona</text>
<text class="s m" x="368" y="256">× style × length</text>
<text class="s m" x="368" y="364">answerable,</text>
<text class="s m" x="368" y="380">unique, non-trivial</text>
</svg>
<figcaption>The generator turns a corpus into a knowledge graph, samples the kind of query it wants, writes question and reference answer, filters, and tags the survivors so results can be sliced.</figcaption>
</figure>

What separates a useful synthetic set from a useless one:

- **Answerability.** Every question must be answerable from the corpus, and the reference answer must be checkable. Round-trip filter: can a retriever find the source passage from the question? If not, drop it.
- **Coverage, not volume.** Stratify by query type, document, persona and difficulty. A thousand near-identical single-hop questions measure one thing a thousand times.
- **Negatives.** Include unanswerable questions and questions whose evidence is noisy or contradictory. RGB's negative rejection and counterfactual tests exist because real retrievers return junk.
- **Difficulty control.** Mix easy, multi-hop, and conditional questions; tag each generated item with its type so you can slice later.
- **Quality filtering.** Deduplicate, drop questions the reference answer does not actually answer, drop questions that leak the answer in the question, drop trivial ones.
- **Human-verified holdout.** Label 50-100 generated items by hand. That slice calibrates the generator and catches "all questions look the same".
- **Contamination control.** Keep a private held-out set; do not put eval questions in few-shot prompts or training data; refresh when the corpus changes.
- **Freshness.** Regenerate when documents change, and keep old versions to compare.

The honest failure mode: synthetic questions are often cleaner and more literal than real user questions. Mix in real queries from logs as soon as you have them, and weight the synthetic set by the query types you actually see.

## 8. Component-wise debugging and failure analysis

An end-to-end score tells you *that* it failed. Failure analysis tells you *why*. The most useful empirical catalogue comes from Barnett et al.'s seven failure points, drawn from three real RAG case studies ([arXiv:2401.05856](https://arxiv.org/abs/2401.05856)):

| # | Failure point | What happens |
|---|---|---|
| FP1 | Missing content | the question cannot be answered from the corpus; the system answers anyway |
| FP2 | Missed the top ranked documents | the answer exists but ranks below the cutoff |
| FP3 | Not in context — consolidation | retrieved, but dropped by the consolidation/truncation step before the prompt |
| FP4 | Not extracted | the answer is in the context but the LLM fails to extract it |
| FP5 | Wrong format | the model ignores a table/list/format instruction |
| FP6 | Incorrect specificity | the answer is too vague or too detailed for the user |
| FP7 | Incomplete | part of the answer is missing even though the context had it |

The debugging rule that saves the most time: **debug retrieval before generation**. Print the retrieved chunks and ask "could I answer this question from these chunks alone?". If not, the generator never had a chance. Most bad RAG answers are retrieval bugs wearing a generation costume.

A practical trace for each failure: query, rewritten query, retrieved ids with scores, reranked ids with scores, the exact prompt sent, the answer, latency and cost. Then bucket failures by FP1-FP7 and fix the largest bucket first. Add each real failure to the test set so it cannot come back.

## 9. A/B testing

Offline metrics are proxies; users are the outcome. An A/B test is a randomized controlled experiment: split traffic into variants, measure a pre-registered primary metric, and keep guardrail metrics.

RAG-specific online metrics: task success or resolution, thumbs up/down, answer acceptance, follow-up rate, escalation to a human, citation clicks, refusal rate, latency p95, cost per query.

The traps are the standard ones: peeking early and stopping on a lucky fluctuation; underpowered tests; novelty effects; multiple metrics without correction; a metric that moves while the product gets worse (Goodhart). Decide the metric and the sample size before the test, run it long enough, and trust online over offline when they disagree.

## 10. Continuous monitoring

After launch, the distribution moves under you: new document types, new user intents, a retriever or model upgrade, a corpus refresh. Monitor:

- **Traffic and quality:** query volume, refusal rate, answer acceptance, thumbs, escalations.
- **Drift:** query distribution, retrieval score distribution, answer length, grounding rate.
- **Systems:** latency, error rate, cost, token usage, index freshness.
- **Versions:** log retriever, embedding model, LLM, prompt version and index version with every request. Without that, a regression is unattributable.
- **Feedback:** every thumbs-down is a candidate test case. The flywheel is failure → test → fix → re-eval.

Canary or shadow deployments catch disasters before all traffic sees them. Alert on a drop in the online metric, not only on 5xx errors.

## 11. The practical evaluation loop

A checklist that works from prototype to production:

1. **Define the product question.** What does "good" mean for this user: correct answer, correct citation, refusal when unsure, speed?
2. **Collect 20-50 real queries.** Label answers by hand, binary good/bad first. Binary labels are easier to keep consistent than 1-10 scores.
3. **Pick one metric per stage.** Retrieval: Recall@k or NDCG. Generation: faithfulness + answer relevance. End-to-end: correctness or task success.
4. **Build or generate the test set.** Add synthetic queries for coverage, keep a human-verified slice, tag every item with its type.
5. **Build the harness.** Version the dataset, prompts, model ids, code commit and seeds. Log all traces. One command runs the whole thing.
6. **Establish a baseline and a noise floor.** Run the baseline twice. The difference between runs is your noise; do not celebrate improvements smaller than it.
7. **Report with uncertainty and slices.** Mean ± bootstrap CI, plus per-type breakdowns.
8. **Do error analysis before optimizing.** Read failures, group them, count them. Fix the biggest group.
9. **Gate.** Fail the PR if the primary metric drops beyond noise, or if a guardrail (safety, refusal, latency) breaks.
10. **Ship, A/B, monitor, feed back.** Online results and real failures become tomorrow's test set.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="An offline loop: test set to run pipeline to metrics with confidence intervals to error analysis to fix the biggest bucket, and back. From metrics a gate leads to ship, then A and B testing and monitoring, whose real failures feed back into the test set.">
<defs><marker id="r409fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r409fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="24" y="24" width="160" height="42" rx="5"/><text x="104" y="50" text-anchor="middle">test set</text>
<rect class="bx" x="296" y="24" width="160" height="42" rx="5"/><text x="376" y="50" text-anchor="middle">run pipeline</text>
<rect class="bx" x="296" y="110" width="160" height="42" rx="5"/><text x="376" y="136" text-anchor="middle">metrics + CI</text>
<rect class="bx" x="24" y="110" width="160" height="42" rx="5"/><text x="104" y="136" text-anchor="middle">error analysis</text>
<rect class="bxo" x="296" y="196" width="160" height="42" rx="5"/><text x="376" y="222" text-anchor="middle">ship</text>
<rect class="bx" x="24" y="196" width="160" height="42" rx="5"/><text x="104" y="222" text-anchor="middle">A/B + monitor</text>
<path class="la" d="M184,45 H292" marker-end="url(#r409fa)"/>
<path class="la" d="M376,66 V106" marker-end="url(#r409fa)"/>
<path class="la" d="M292,131 H188" marker-end="url(#r409fa)"/>
<path class="la" d="M104,106 V70" marker-end="url(#r409fa)"/>
<path class="la" d="M376,152 V192" marker-end="url(#r409fa)"/>
<text class="s m" x="384" y="176">gate</text>
<path class="la" d="M292,217 H188" marker-end="url(#r409fa)"/>
<path class="ln dash" d="M24,217 H8 V45 H20" marker-end="url(#r409fb)"/>
<text class="s m" x="18" y="150">real failures</text>
<text class="s m" x="112" y="92">fix biggest bucket</text>
</svg>
<figcaption>The offline loop turns failures into fixes; the online loop turns real usage into the next test cases.</figcaption>
</figure>

The one-sentence version: a demo shows one answer, evaluation measures the distribution, and only the loop keeps it from regressing.

## Recall

1. Why can Recall@5 be 1.0 while the final answer is still wrong?
2. What does MRR ignore, and when is that acceptable?
3. What does NDCG measure that Recall@k and MRR do not?
4. Which RAGAS metrics point at retrieval, and which at generation?
5. Why does eRAG suggest you should not optimize NDCG as your product metric?
6. What is the role of the human-labelled validation set in ARES?
7. Name three ways a synthetic test set can be useless even if it is large.
8. What do you check first when a RAG answer is wrong?

<details><summary>Answers</summary>

1. Recall only says the relevant chunks reached the prompt. The generator can still ignore them, extract the wrong span, or hallucinate. Recall is a ceiling, not the answer.
2. Everything after the first relevant hit. That is fine for single-answer/navigational queries and wrong when several chunks matter.
3. Graded relevance and position: NDCG discounts each result by rank and normalizes by the ideal ordering, so burying the best chunk lowers the score even if it is still in the top k.
4. Context precision, context recall, context entities recall (and retrieval-side noise). Faithfulness, response relevancy, answer correctness and factual correctness point at generation.
5. Because standard retrieval metrics correlate only weakly with downstream RAG quality; eRAG, which scores retrieval by downstream utility, correlates better. Optimize what the user experiences.
6. It is used with prediction-powered inference to correct the judges' predictions and produce tighter confidence intervals; ~150+ labelled points are enough.
7. Unanswerable questions, no diversity (all single-hop from one document), contaminated or leaked questions, trivial difficulty, or no human-verified slice.
8. The retrieved context. Print it and ask whether you could answer from it alone; most failures are retrieval, not generation.

</details>

## Sources

- Es, James, Espinosa-Anke, Schockaert. *Ragas: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217. https://arxiv.org/abs/2309.15217
- RAGAS documentation, metrics. https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- RAGAS documentation, test set generation. https://docs.ragas.io/en/stable/concepts/test_data_generation/rag/
- Saad-Falcon, Khattab, Potts, Zaharia. *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems.* arXiv:2311.09476. https://arxiv.org/abs/2311.09476
- Ru et al. *RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation.* arXiv:2408.08067. https://arxiv.org/abs/2408.08067
- Friel et al. *RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems.* arXiv:2407.11005. https://arxiv.org/abs/2407.11005
- Chen et al. *Benchmarking Large Language Models in Retrieval-Augmented Generation* (RGB). arXiv:2309.01431. https://arxiv.org/abs/2309.01431
- Yu et al. *Evaluation of Retrieval-Augmented Generation: A Survey.* arXiv:2405.07437. https://arxiv.org/abs/2405.07437
- Salemi, Zamani. *Evaluating Retrieval Quality in Retrieval-Augmented Generation.* arXiv:2404.13781. https://arxiv.org/abs/2404.13781
- Barnett et al. *Seven Failure Points When Engineering a Retrieval Augmented Generation System.* arXiv:2401.05856. https://arxiv.org/abs/2401.05856
- Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685. https://arxiv.org/abs/2306.05685
- Liu et al. *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment.* arXiv:2303.16634. https://arxiv.org/abs/2303.16634
- Liu et al. *Lost in the Middle: How Language Models Use Long Contexts.* arXiv:2307.03172. https://arxiv.org/abs/2307.03172
- Järvelin, Kekäläinen. *Cumulated gain-based evaluation of IR techniques.* ACM TOIS 20(4), 2002. https://dl.acm.org/doi/10.1145/582415.582418
- Voorhees. *The TREC-8 Question Answering Track Report.* 1999. https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication500-246.pdf
- Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* arXiv:2104.08663. https://arxiv.org/abs/2104.08663
- Muennighoff et al. *MTEB: Massive Text Embedding Benchmark.* arXiv:2210.07316. https://arxiv.org/abs/2210.07316
- Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* arXiv:2005.11401. https://arxiv.org/abs/2005.11401
- Xu et al. *WizardLM: Empowering Large Pre-Trained Language Models to Follow Complex Instructions.* arXiv:2304.12244. https://arxiv.org/abs/2304.12244
- TruLens. *The RAG Triad.* https://www.trulens.org/getting_started/core_concepts/rag_triad/
- LangSmith. *Evaluate a RAG application.* https://docs.langchain.com/langsmith/evaluate-rag-tutorial
- DeepEval. *RAG metrics.* https://docs.confident-ai.com/docs/metrics-rag
- Hamel Husain. *Your AI Product Needs Evals.* https://hamel.dev/blog/posts/evals/
- Eugene Yan. *Evaluating LLM evaluators.* https://eugeneyan.com/writing/llm-evaluators/
- Wikipedia. *Discounted cumulative gain.* https://en.wikipedia.org/wiki/Discounted_cumulative_gain
- Wikipedia. *Mean reciprocal rank.* https://en.wikipedia.org/wiki/Mean_reciprocal_rank
- Wikipedia. *Evaluation measures (information retrieval).* https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)

## Related on BackpropBytes

- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [RAG & Semantic Search](../notes/rag-semantic-search.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
