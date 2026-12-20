# 409 — Evaluating RAG

**Part:** 11 Retrieval, Search & Generative Models > Question Answering & RAG > Evaluating RAG
**Status:** done
**Started:** 2026-12-20
**Method:** Read primary docs and papers → worked example by hand → report

## Why a demo is not an evaluation

A RAG demo shows one good answer. Evaluation asks a different question: over many questions, how often is the system good, and when it is bad, which part failed? Three things make RAG harder to evaluate than a plain chatbot (RAG survey: https://arxiv.org/abs/2405.07437):

- **Two stages can fail.** The retriever can miss the right document, or the generator can ignore a document that was right there.
- **The right answer needs a source.** A fluent answer with no support is a hallucination, even if it sounds correct.
- **The reference is expensive.** Writing a gold answer and the gold passages for every question by hand does not scale, so much of the field relies on LLM judges.

The useful mental model: one example is a tuple `(question, retrieved contexts, answer, reference)`, and each metric reads a different part of that tuple. Metrics that only read `(answer, contexts)` need no reference. Metrics that read `reference` are stricter but need labelled data.

<figure class="dg">
<svg viewBox="0 0 480 375" role="img" aria-label="A RAG pipeline on the left, running from query to retriever to retrieved documents to generator to answer. Two scoreboards sit on the right: retrieval metrics (Recall@k, Precision@k and MAP, MRR, nDCG@k) pointing at the retriever, and generation metrics (faithfulness, answer relevancy, factual correctness) pointing at the generator.">
<defs><marker id="p409a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One pipeline, two scoreboards</text>
<rect class="bxa" x="20" y="40" width="120" height="30" rx="5"/>
<text x="80" y="60" text-anchor="middle">Query</text>
<path class="ln" d="M80,70 V100" marker-end="url(#p409a)"/>
<rect class="bxa" x="20" y="100" width="120" height="30" rx="5"/>
<text x="80" y="120" text-anchor="middle">Retriever</text>
<path class="ln" d="M80,130 V160" marker-end="url(#p409a)"/>
<rect class="bx" x="20" y="160" width="120" height="18"/>
<text class="s mono" x="80" y="173" text-anchor="middle">doc 1</text>
<rect class="bx" x="20" y="180" width="120" height="18"/>
<text class="s mono" x="80" y="193" text-anchor="middle">doc 2</text>
<rect class="bx" x="20" y="200" width="120" height="18"/>
<text class="s mono" x="80" y="213" text-anchor="middle">doc 3</text>
<text class="s m" x="80" y="232" text-anchor="middle">contexts</text>
<path class="ln" d="M80,238 V262" marker-end="url(#p409a)"/>
<rect class="bxa" x="20" y="262" width="120" height="30" rx="5"/>
<text x="80" y="282" text-anchor="middle">Generator</text>
<path class="ln" d="M80,292 V320" marker-end="url(#p409a)"/>
<rect class="bxo" x="20" y="320" width="120" height="30" rx="5"/>
<text x="80" y="340" text-anchor="middle">Answer</text>
<path class="la dash" d="M140,115 H258"/>
<text class="h ac" x="270" y="107">Retrieval metrics</text>
<text class="s" x="270" y="127">Recall@k</text>
<text class="s" x="270" y="145">Precision@k, MAP</text>
<text class="s" x="270" y="163">MRR</text>
<text class="s" x="270" y="181">nDCG@k</text>
<text class="s m" x="270" y="199">scores the ranking</text>
<path class="lo dash" d="M140,277 H258"/>
<text class="h ok" x="270" y="269">Generation metrics</text>
<text class="s" x="270" y="289">Faithfulness</text>
<text class="s" x="270" y="307">Answer relevancy</text>
<text class="s" x="270" y="325">Factual correctness</text>
<text class="s m" x="270" y="343">scores the answer</text>
</svg>
<figcaption>Each stage has its own scoreboard. A single end-to-end score cannot tell you which one lost the points.</figcaption>
</figure>

## Layer 1: retrieval metrics

Retrieval is a ranking problem, so it is scored like one: for each query you have a ranked list of chunk ids and a set (or graded labels) of relevant ids (IR evaluation measures: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)).

### Recall@k

`Recall@k = (# relevant docs in the top k) / (# relevant docs that exist)`

It answers "did the right document make the cut?" It ignores position inside the top k, and it is the metric closest to what the generator actually needs: if the supporting passage is not in the context window, the answer cannot be right. Recall@k needs a labelled set of relevant documents (or, in RAGAS style, a reference answer whose claims can be traced to the context).

### Precision@k and MAP

`Precision@k = (# relevant docs in the top k) / k`

Every irrelevant chunk in the context is wasted tokens and a chance to distract the model (Lost in the Middle: https://arxiv.org/abs/2307.03172). Average precision (AP) averages precision at every rank where a relevant doc appears, and MAP averages AP over queries.

### MRR

`MRR = mean over queries of 1 / rank of the first relevant result` (Mean reciprocal rank: https://en.wikipedia.org/wiki/Mean_reciprocal_rank)

MRR only cares about the first hit: rank 1 gives 1.0, rank 2 gives 0.5, rank 10 gives 0.1. It fits systems that show one answer, and it is blind to everything after the first relevant hit.

### nDCG@k

Graded relevance, position-discounted:

```
DCG@k  = sum over ranks i of rel_i / log2(i + 1)
IDCG@k = DCG of the ideal ordering
nDCG@k = DCG@k / IDCG@k
```

(Discounted cumulative gain: https://en.wikipedia.org/wiki/Discounted_cumulative_gain)

A hit at rank 1 counts 1.0, rank 2 counts 0.63, rank 3 counts 0.5, rank 10 counts 0.29. nDCG is the headline metric of BEIR because it handles graded labels ("this doc partly answers") and punishes burying a relevant doc (BEIR: https://arxiv.org/abs/2104.08663).

### Worked example

Corpus has 3 relevant docs: `d2`, `d4`, `d9`. Ranking: `d1, d2, d3, d4, d5`.

| metric | computation | value |
|---|---|---|
| Recall@1 | 0 / 3 | 0.00 |
| Recall@3 | 1 / 3 | 0.33 |
| Recall@5 | 2 / 3 | 0.67 |
| MRR | 1 / 2 | 0.50 |
| DCG@5 | 1/1.585 + 1/2.322 | 1.062 |
| IDCG@5 | 1 + 1/1.585 + 1/2 | 2.131 |
| nDCG@5 | 1.062 / 2.131 | 0.50 |

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="A ranked list of five documents where d2 at rank 2 and d4 at rank 4 are relevant, out of three relevant documents in total. Below: Recall@1 is 0, Recall@3 is 0.33, Recall@5 is 0.67, MRR is 0.50, DCG@5 is 1.062, IDCG@5 is 2.131 and nDCG@5 is 0.50.">
<text class="h" x="20" y="22">One ranking, five numbers</text>
<text class="s m" x="20" y="42">3 relevant docs exist: d2, d4, d9</text>
<rect class="bx" x="40" y="56" width="64" height="44" rx="4"/>
<text class="s m" x="72" y="72" text-anchor="middle">rank 1</text>
<text class="mono" x="72" y="90" text-anchor="middle">d1</text>
<rect class="bxo" x="112" y="56" width="64" height="44" rx="4"/>
<text class="s m" x="144" y="72" text-anchor="middle">rank 2</text>
<text class="mono" x="144" y="90" text-anchor="middle">d2</text>
<text class="s ok" x="164" y="72">✓</text>
<rect class="bx" x="184" y="56" width="64" height="44" rx="4"/>
<text class="s m" x="216" y="72" text-anchor="middle">rank 3</text>
<text class="mono" x="216" y="90" text-anchor="middle">d3</text>
<rect class="bxo" x="256" y="56" width="64" height="44" rx="4"/>
<text class="s m" x="288" y="72" text-anchor="middle">rank 4</text>
<text class="mono" x="288" y="90" text-anchor="middle">d4</text>
<text class="s ok" x="308" y="72">✓</text>
<rect class="bx" x="328" y="56" width="64" height="44" rx="4"/>
<text class="s m" x="360" y="72" text-anchor="middle">rank 5</text>
<text class="mono" x="360" y="90" text-anchor="middle">d5</text>
<text class="mono" x="40" y="140">Recall@1 = 0/3 = 0.00</text>
<text class="mono" x="40" y="164">Recall@3 = 1/3 = 0.33</text>
<text class="mono" x="40" y="188">Recall@5 = 2/3 = 0.67</text>
<text class="mono" x="40" y="212">MRR      = 1/2 = 0.50</text>
<path class="gr" d="M40,230 H440"/>
<text class="s mono" x="40" y="254">DCG@5  = 1/1.585 + 1/2.322 = 1.062</text>
<text class="s mono" x="40" y="276">IDCG@5 = 1 + 1/1.585 + 1/2   = 2.131</text>
<text class="s mono ok" x="40" y="298">nDCG@5 = 1.062 / 2.131     = 0.50</text>
</svg>
<figcaption>Recall counts hits, MRR only looks at the first hit, nDCG also weighs where each hit sits.</figcaption>
</figure>

### What the IR field actually reports

BEIR is the standard zero-shot retrieval benchmark: 18 datasets across 9 task types (fact checking, QA, entity retrieval, news, tweets, ...), a single heterogeneous setup, and nDCG@10 as the headline number (BEIR: https://arxiv.org/abs/2104.08663). Its reference implementation calls `pytrec_eval` with `k_values = [1, 3, 5, 10, 100, 1000]` and reports recall, precision, MAP, nDCG and MRR at each cut (BEIR code: https://github.com/beir-cellar/beir). The paper's other lesson matters for RAG: raw BM25 is a very strong zero-shot baseline, so any dense retriever must be compared against it on the same corpus.

## Layer 2: generation metrics

The generator sees `(question, contexts)` and writes an answer. There are two different questions to ask about it, and they are easy to confuse:

- **Is the answer supported by the context?** (faithfulness, groundedness)
- **Is the answer actually correct?** (correctness against a reference)

An answer can be perfectly faithful and wrong, because the retrieved context was wrong. It can also be correct but unfaithful, if the model answered from memory and the context did not support it.

### Faithfulness / groundedness

RAGAS: split the answer into atomic claims, check each claim against the retrieved context, then

```
faithfulness = (# claims supported by the context) / (# claims in the answer)
```

(Ragas faithfulness: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/; RAGAS paper: https://arxiv.org/abs/2309.15217)

The check is an LLM (or an NLI model) per claim. TruLens calls the same idea "groundedness" in its RAG triad (context relevance, groundedness, answer relevance) (TruLens RAG triad: https://www.trulens.org/getting_started/core_concepts/rag_triad/). DeepEval computes faithfulness the same way, with a written reason per verdict (DeepEval: https://deepeval.com/docs/metrics-faithfulness).

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="An answer is split into four claims. Three are supported by the retrieved context and one is not, so faithfulness is 3 divided by 4, which is 0.75.">
<defs><marker id="p409c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Faithfulness = supported claims / all claims</text>
<text class="s m" x="40" y="38">answer</text>
<rect class="bxa" x="40" y="44" width="400" height="54" rx="5"/>
<text class="s" x="52" y="66">GTE embeds text. Milvus stores vectors.</text>
<text class="s" x="52" y="84">nDCG ignores order. Recall@k needs labels.</text>
<path class="ln" d="M100,98 V124" marker-end="url(#p409c)"/>
<text class="s m" x="112" y="116">split into claims</text>
<text class="s m" x="52" y="140">claim</text>
<text class="s m" x="404" y="140" text-anchor="middle">supported?</text>
<rect class="bx" x="40" y="148" width="400" height="30" rx="4"/>
<text class="s" x="52" y="168">GTE embeds text</text>
<text class="s ok" x="404" y="168" text-anchor="middle">✓</text>
<rect class="bx" x="40" y="188" width="400" height="30" rx="4"/>
<text class="s" x="52" y="208">Milvus stores vectors</text>
<text class="s ok" x="404" y="208" text-anchor="middle">✓</text>
<rect class="bxw" x="40" y="228" width="400" height="30" rx="4"/>
<text class="s" x="52" y="248">nDCG ignores order</text>
<text class="s wa" x="404" y="248" text-anchor="middle">✗</text>
<rect class="bx" x="40" y="268" width="400" height="30" rx="4"/>
<text class="s" x="52" y="288">Recall@k needs labels</text>
<text class="s ok" x="404" y="288" text-anchor="middle">✓</text>
<text class="s mono ok" x="40" y="322">faithfulness = 3 / 4 = 0.75</text>
<text class="s m" x="40" y="342">the judge is an LLM, so it can be wrong too</text>
</svg>
<figcaption>Faithfulness never looks at the truth, only at the retrieved context: a wrong context gives a confidently wrong but "faithful" answer.</figcaption>
</figure>

### Answer relevancy

RAGAS generates N artificial questions from the answer (N = 3 by default), embeds them and the original question, and averages the cosine similarity:

```
answer_relevancy = (1/N) * sum_i cos(E(question), E(generated_i))
```

(Ragas answer relevancy: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/)

It penalizes evasive or padded answers, and it says nothing about truth.

### Factual correctness / answer correctness

Compare the answer with a reference: split both into claims, use an NLI model to decide which reference claims the answer contains and which answer claims the reference supports, then report precision, recall and F1 over that overlap (Ragas factual correctness: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/). This is the metric that catches "faithful to a bad context".

### Context precision and context recall: the bridge

These two use the LLM to grade retrieval without requiring labelled passage ids:

```
context_precision@K = sum_k (precision@k * v_k) / (# relevant items in top K)
   v_k = 1 if the chunk at rank k is relevant
context_recall     = (# reference claims attributable to context) / (# reference claims)
```

(Ragas context precision: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/; context recall: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/)

Context precision is rank-aware (relevant chunks early score better), context recall is the reference-based version of Recall@k. Both cost LLM calls per chunk, so they are slow and noisy compared with plain Recall@k on labelled ids.

### Noise sensitivity

Does irrelevant context hurt the answer? For every incorrect claim, check whether it can be attributed to the relevant context or to the noisy context:

```
noise_sensitivity = (# incorrect claims) / (# claims)     lower is better
```

(Ragas noise sensitivity: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/noise_sensitivity/)

It is a direct measurement of the "distractor" failure mode, and a good reason to test the same question with the correct chunk at the top and buried at position 10.

## Reference-free vs reference-based

The metric you can use depends on what you have labelled, and it helps to see it as a 2×2 (RAG survey: https://arxiv.org/abs/2405.07437).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A two by two grid. Without a reference answer or labelled passages you get reference-free metrics: faithfulness, answer relevancy and context relevance. With a reference answer only you get factual correctness, answer correctness and semantic similarity. With labelled passages only you get Recall@k, MRR, nDCG@k and context precision. With both you can attribute an end-to-end loss to retrieval or generation.">
<text class="s m" x="170" y="26" text-anchor="middle">no reference</text>
<text class="s m" x="350" y="26" text-anchor="middle">reference answer</text>
<text class="s m" x="0" y="0" transform="translate(26,180) rotate(-90)" text-anchor="middle">labelled relevant passages</text>
<rect class="bx" x="90" y="44" width="160" height="120" rx="4"/>
<text class="s" x="102" y="66">Recall@k</text>
<text class="s" x="102" y="84">MRR</text>
<text class="s" x="102" y="102">nDCG@k</text>
<text class="s" x="102" y="120">context precision</text>
<text class="s m" x="102" y="148">retrieval alone</text>
<rect class="bx" x="270" y="44" width="160" height="120" rx="4"/>
<text class="s" x="282" y="66">all of the above</text>
<text class="s" x="282" y="84">plus end-to-end</text>
<text class="s" x="282" y="102">attribute the loss:</text>
<text class="s" x="282" y="120">retrieval or model?</text>
<rect class="bx" x="90" y="184" width="160" height="120" rx="4"/>
<text class="s" x="102" y="206">faithfulness</text>
<text class="s" x="102" y="224">answer relevancy</text>
<text class="s" x="102" y="242">context relevance</text>
<text class="s m" x="102" y="270">no labels needed</text>
<rect class="bx" x="270" y="184" width="160" height="120" rx="4"/>
<text class="s" x="282" y="206">factual correctness</text>
<text class="s" x="282" y="224">answer correctness</text>
<text class="s" x="282" y="242">semantic similarity</text>
<text class="s m" x="282" y="270">is the answer true?</text>
<path class="gr" d="M260,44 V304"/>
<path class="gr" d="M90,174 H430"/>
<text class="s m" x="260" y="326" text-anchor="middle">more labels → stricter metrics → slower to build</text>
</svg>
<figcaption>Start at the bottom left (no labels), add labels only where a metric there cannot answer your question.</figcaption>
</figure>

## RAGAS: an automated evaluation framework

RAGAS (Retrieval Augmented Generation Assessment) is both a paper and a library. The paper proposes reference-free metrics for the three parts of a RAG answer: faithfulness, answer relevance and context relevance (RAGAS paper: https://arxiv.org/abs/2309.15217). The library grew into a metric collection (context precision, context recall, context entities recall, noise sensitivity, factual correctness, answer semantic similarity, ...), a synthetic test-set generator, and a workflow for evaluating a small RAG end to end (Ragas metrics: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/; RAG eval guide: https://docs.ragas.io/en/stable/getstarted/rag_eval/).

Two practical notes. Every RAGAS metric is an LLM call (often several per example), so a 200-question run is hundreds of calls: cache, pin the judge model and version, and rerun a small human-checked subset after any judge change. And a RAGAS score is only as good as the judge: the framework gives you a number, not a proof.

## ARES: judges plus statistics

ARES scores three aspects (context relevance, answer faithfulness, answer relevance) with small LLM judges fine-tuned on synthetic data, then uses prediction-powered inference (PPI) to combine the many judge labels with a few hundred human annotations (ARES: https://arxiv.org/abs/2311.09476). The point is not the judge, it is the statistics: PPI returns confidence intervals, so "system A is better than B" can be tested instead of eyeballed. That is the right pattern for any LLM-judge metric.

## The RAG triad and component debugging

TruLens popularized a triad for per-query triage: context relevance (are the retrieved chunks relevant?), groundedness (is the answer supported by them?), answer relevance (does it address the question?) (TruLens: https://www.trulens.org/getting_started/core_concepts/rag_triad/). Reading three numbers instead of one tells you where to look: low context relevance → retriever or chunking; high context relevance but low groundedness → prompt or model; both high but low answer relevance → query understanding or answer style.

Arize Phoenix's retrieval relevance evaluator follows the same split with a different name: it scores the retrieved information as a whole against the request that it served, independent of whether retrieval came from a vector DB, a tool call or web search (Phoenix docs: https://docs.arize.com/phoenix).

## Failure analysis: the seven failure points

The most useful taxonomy comes from a study of engineers building real RAG systems (Seven Failure Points: https://arxiv.org/abs/2401.05856). It names seven recurring failures:

1. **FP1 missing content** — the answer is not in the corpus at all.
2. **FP2 missed the top ranked document** — the right doc exists but was not retrieved at the top.
3. **FP3 not in context** — the doc was retrieved but the consolidation step dropped it (too many chunks, too little window).
4. **FP4 not extracted** — the doc is in context but the model fails to pull the answer out.
5. **FP5 wrong format** — the answer is right but in the wrong shape (table instead of text, wrong units).
6. **FP6 incorrect specificity** — the answer is too vague or too narrow for the question.
7. **FP7 incomplete** — part of the answer is missing.

Each failure point maps to a different fix (better corpus, better retrieval, better chunk packing, better prompt, output parsing, ...), which is exactly why an aggregate score is not enough: you need a per-example label of *which* failure happened.

RAGChecker goes further with claim-level entailment in both directions: precision from the answer's claims against the retrieved context (is it grounded?) and recall from the reference's claims against the answer (is it complete?), plus retriever-level metrics, so a score can be attributed to the retriever or the generator (RAGChecker: https://arxiv.org/abs/2408.08067).

## Lost in the middle: context order matters

Long-context models use information at the beginning and end of the context better than information in the middle, a U-shaped curve across positions (Lost in the Middle: https://arxiv.org/abs/2307.03172). For evaluation this means the same set of retrieved chunks can score differently depending on their order. Fix: keep a fixed order in the eval harness, and add one test that deliberately buries the gold chunk in the middle.

## LLM-as-judge: agreement, biases, calibration

LLM judges are now the default for open-ended generation metrics, so their failure modes are your metric's failure modes. MT-Bench measured them: strong judges agree with human preferences more than 80% of the time, about the same as humans agree with each other, but the paper also documents **position bias** (the first answer is preferred), **verbosity bias** (longer is judged better), **self-enhancement bias** (a model prefers its own output), and weak reasoning on math or logic (MT-Bench: https://arxiv.org/abs/2306.05685).

Practical mitigations, all cheap:

- Swap A and B and require both orders to agree.
- Always use a reference in the prompt when you have one.
- Use binary verdicts with a required reason, not 1–10 scales: they are more stable and easier to validate.
- Validate the judge against a human-labelled set of about 100 examples per failure mode, and report agreement; fewer than ~60 is usually too few to trust (Hamel, LLM judge: https://hamel.dev/blog/posts/llm-judge/).

## Synthetic test sets and the golden set

The expensive part of RAG eval is the labelled set. Two ways to build it:

- **Synthetic generation.** RAGAS reads your documents, extracts entities, themes and relations, builds scenarios, then writes queries and reference answers for each scenario. Queries come in four kinds: single-hop specific, single-hop abstract, multi-hop specific, multi-hop abstract (Ragas testset generation: https://docs.ragas.io/en/stable/concepts/test_data_generation/rag/). It is fast and covers a lot of the corpus, but generated questions are usually easier than real ones and can leak the wording of the source chunk.
- **Real logs.** Sample real user questions from traces, then have a domain expert write the reference answer and mark the passages that support it. Slow, but this is the distribution that matters.

The usual compromise is a small hand-checked golden set (30–100 questions, including multi-hop, unanswerable and out-of-corpus cases) plus a larger synthetic set for coverage. Hamel's evals write-up makes the same point from practice: about 30 examples are enough to *discover* failure modes, and about 100 per failure mode are needed to *validate* a judge (Hamel, evals: https://hamel.dev/blog/posts/evals/).

## End-to-end evaluation, A/B testing, monitoring

Offline metrics answer "did this change help on my set?". Production answers a different question, and both are needed:

- **Offline gate (CI).** Run the golden set on every change to prompts, chunking, embedding model or retriever; fail the build if faithfulness or Recall@k drops by more than the confidence interval.
- **A/B test.** Two variants behind a split, compare task-level outcomes (thumbs, resolution rate, escalation to a human), not just judge scores. Segment by query type: an average win can hide a loss on multi-hop questions.
- **Continuous monitoring.** Log traces (question, retrieved ids and scores, prompt, answer, tokens, latency, cost) and sample them for review (Langfuse observability: https://langfuse.com/docs/observability/overview). Watch drift: new documents, new query mix, a model or index version change. Every production failure that gets fixed should become a new golden-set case.

## The practical evaluation loop

<figure class="dg">
<svg viewBox="0 0 460 400" role="img" aria-label="A five step loop: build a golden set, score each layer, read the traces to find failure modes, fix one thing, re-measure with error bars, then return to the golden set because each new failure becomes a new test.">
<defs><marker id="p409b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="90" y="40" width="300" height="46" rx="6"/>
<text class="h" x="240" y="60" text-anchor="middle">1. Golden set</text>
<text class="s m" x="240" y="78" text-anchor="middle">30–100 real questions + gold docs</text>
<path class="ln" d="M240,86 V110" marker-end="url(#p409b)"/>
<rect class="bx" x="90" y="110" width="300" height="46" rx="6"/>
<text class="h" x="240" y="130" text-anchor="middle">2. Score each layer</text>
<text class="s m" x="240" y="148" text-anchor="middle">retrieval first, generation second</text>
<path class="ln" d="M240,156 V180" marker-end="url(#p409b)"/>
<rect class="bx" x="90" y="180" width="300" height="46" rx="6"/>
<text class="h" x="240" y="200" text-anchor="middle">3. Read the traces</text>
<text class="s m" x="240" y="218" text-anchor="middle">label why each bad answer failed</text>
<path class="ln" d="M240,226 V250" marker-end="url(#p409b)"/>
<rect class="bx" x="90" y="250" width="300" height="46" rx="6"/>
<text class="h" x="240" y="270" text-anchor="middle">4. Fix one thing</text>
<text class="s m" x="240" y="288" text-anchor="middle">chunking, retrieval, prompt or parsing</text>
<path class="ln" d="M240,296 V320" marker-end="url(#p409b)"/>
<rect class="bxo" x="90" y="320" width="300" height="46" rx="6"/>
<text class="h" x="240" y="340" text-anchor="middle">5. Re-measure</text>
<text class="s m" x="240" y="358" text-anchor="middle">compare with error bars, keep or revert</text>
<path class="la dash" d="M90,343 H60 V63 H90" marker-end="url(#p409b)"/>
<text class="s m" x="0" y="0" transform="translate(44,203) rotate(-90)" text-anchor="middle">new failures become new tests</text>
<text class="s m" x="240" y="390" text-anchor="middle">then A/B in production and keep sampling traces</text>
</svg>
<figcaption>The loop is only closed if production failures flow back into the golden set.</figcaption>
</figure>

Concretely, on a real RAG:

1. Write down what a good answer means and the failure taxonomy (the seven failure points are a good start).
2. Build the golden set: 30–100 real questions, reference answers, gold passage ids, plus unanswerable cases.
3. Measure retrieval and generation separately. Retrieval: Recall@k, MRR, nDCG@k. Generation: faithfulness, answer relevancy, factual correctness. End to end: task success, judged against the reference.
4. Read traces of the failures, label the failure point, and count them. Twenty or thirty examples usually reveal the pattern.
5. For each frequent failure mode, write a binary judge, validate it on ~100 human labels, and add it to the suite.
6. Fix one thing, re-run, compare with confidence intervals. Keep the change only if the interval excludes zero.
7. Ship, A/B, monitor, and feed failures back into the set.

### How many examples?

Every score is an estimate from a sample, so it has an error bar (Adding Error Bars to Evals: https://arxiv.org/abs/2411.00640). For a proportion `p` measured on `n` examples, the 95% half-width is about `1.96 * sqrt(p(1-p)/n)`. With `p ≈ 0.5`:

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A curve of the ninety-five percent confidence half-width against the number of examples, worst case p equals 0.5. At 20 examples the half-width is about 0.22, at 100 about 0.10, at 400 about 0.05 and at 1000 about 0.03.">
<text class="h" x="20" y="22">How wide is your error bar?</text>
<path class="ln" d="M80,40 V240 H420"/>
<text class="s m" x="70" y="244" text-anchor="end">0</text>
<text class="s m" x="70" y="164" text-anchor="end">0.10</text>
<text class="s m" x="70" y="84" text-anchor="end">0.20</text>
<text class="s m" x="250" y="272" text-anchor="middle">examples in the evaluation set</text>
<text class="s m" x="0" y="0" transform="translate(22,140) rotate(-90)" text-anchor="middle">± 95% half-width</text>
<text class="s m" x="108" y="256" text-anchor="middle">100</text>
<text class="s m" x="177" y="256" text-anchor="middle">300</text>
<text class="s m" x="420" y="256" text-anchor="middle">1000</text>
<text class="s m" x="80" y="256" text-anchor="middle">20</text>
<path class="la" d="M80,65 L90,129 L108,162 L142,185 L212,201 L420,215"/>
<circle class="fa" cx="108" cy="162" r="3"/>
<circle class="fa" cx="212" cy="201" r="3"/>
<text class="s ac" x="118" y="152">n=100 → ±0.10</text>
<text class="s ac" x="222" y="192">n=400 → ±0.05</text>
<text class="s m" x="80" y="290">worst case p = 0.5; 4× the examples halves it</text>
</svg>
<figcaption>Doubling the examples shrinks the interval by only about 30%: to halve it you need four times as many.</figcaption>
</figure>

So a 5-point difference between two systems on 100 examples is inside the noise. Either grow the set, use paired comparisons (same questions for both systems, compare per-question outcomes), or use a judge with more resolution than pass/fail.

## Common traps

- **One aggregate score.** It hides whether retrieval or generation lost the points. Always report the layers separately.
- **Faithfulness 1.0 read as "correct".** It only says the answer agrees with the context.
- **A judge you never validated.** Report its agreement with humans, and pin its model and prompt version.
- **Test-set leakage.** Synthetic queries generated from the same chunks the retriever indexes are easier than real queries. Hold out documents, not just questions.
- **Comparing at different k.** nDCG@10 with 10 chunks in the prompt is not comparable to nDCG@100 with 3 chunks.
- **No confidence intervals.** A 3-point "win" on 50 examples is noise (see above).
- **Fixed context order.** Retrieval order changes the answer (Lost in the Middle), so keep it fixed and test the middle-buried case once.
- **Never testing "I don't know".** Include unanswerable questions; a system that always answers hallucinates on them.

## Sources

- Ragas metrics: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- RAGAS paper: https://arxiv.org/abs/2309.15217
- ARES: https://arxiv.org/abs/2311.09476
- Seven Failure Points: https://arxiv.org/abs/2401.05856
- RAGChecker: https://arxiv.org/abs/2408.08067
- Evaluation of RAG: a survey: https://arxiv.org/abs/2405.07437
- CRAG benchmark: https://arxiv.org/abs/2406.04744
- Lost in the Middle: https://arxiv.org/abs/2307.03172
- BEIR: https://arxiv.org/abs/2104.08663 and https://github.com/beir-cellar/beir
- MT-Bench / LLM-as-judge: https://arxiv.org/abs/2306.05685
- Adding Error Bars to Evals: https://arxiv.org/abs/2411.00640
- TruLens RAG triad: https://www.trulens.org/getting_started/core_concepts/rag_triad/
- DeepEval faithfulness: https://deepeval.com/docs/metrics-faithfulness
- Arize Phoenix: https://docs.arize.com/phoenix
- Langfuse observability: https://langfuse.com/docs/observability/overview
- Hamel Husain, evals: https://hamel.dev/blog/posts/evals/ and LLM judges: https://hamel.dev/blog/posts/llm-judge/
- DCG / nDCG: https://en.wikipedia.org/wiki/Discounted_cumulative_gain
- MRR: https://en.wikipedia.org/wiki/Mean_reciprocal_rank
- IR evaluation measures: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)
