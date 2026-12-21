# 311 — Question Answering: Pointing vs. Generating

**Part:** NLP & Applications
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers and benchmarks → notes → diagrams

## What we are looking at

A question-answering system maps a question q and some evidence E to an answer a. E can be one paragraph, a set of retrieved passages, a table, a knowledge graph, or the model's own parameters. The fork that matters is what the model is allowed to emit.

**Pointing** emits a reference into E: a start/end token pair, a sentence, a passage, a row, an entity id. The answer string is copied from E, so it exists in the evidence by construction. **Generating** emits tokens from a vocabulary, one at a time. The answer can copy, paraphrase, normalize ("two" → "2"), combine sentences, or invent.

For a passage of T tokens and a maximum span length L, pointing scores O(T·L) candidates:

p(i, j | q, E) = p_start(i | q, E) · p_end(j | q, E), 0 ≤ i ≤ j < T, j − i ≤ L

Generating scores strings of unbounded length:

p(a | q, E) = Π_t p(a_t | a_<t, q, E)

The first is classification over candidates; the second is a sequential decision over |V|^n strings. That difference explains most of the engineering consequences: latency, provenance, evaluation, and failure modes.

## Two mechanisms, one backbone

**Span heads.** BERT is an encoder plus "just one additional output layer" [5]. For QA that layer is two linear projections over the final hidden states, one for the start position and one for the end, each followed by a softmax over tokens. Training is cross-entropy on the gold start and end indices. Inference maximizes the product over valid pairs. SQuAD fixed this shape: the answer is always a segment of the passage [2].

**No-answer.** SQuAD 2.0 adds a null candidate. A common baseline scores a special [CLS] position as "no answer" and returns the empty string when that score beats the best span [4]. This is still pointing; it points at nothing.

**Pointers as a general mechanism.** Pointer Networks [16] makes the output at each step a distribution over input positions, so the output dictionary grows with the input. Span QA is the two-step case. Copy-augmented summarization is the per-token case.

**Generation.** T5 casts every task as text-to-text and uses one decoder for classification, translation, summarization and QA [7]. The target is the answer string, so the model can emit a span, a number, yes/no, or a paragraph. GPT-3 goes further: the prompt carries the task and a few examples, and no weights change [15].

The backbone is not the distinction. A decoder-only model can point (score candidate spans, constrain output to the passage, emit a citation id). An encoder can generate once a decoder is attached. Pointing vs generating is a property of the output layer and the decoding procedure.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Question of Tq tokens and k passages of Tp tokens both feed one encoder that produces H of Tp by d. From H, a span head produces start and end distributions over Tp positions and copies a substring, while a decoder produces n tokens one at a time and may write text that is not in the passage.">
<defs><marker id="p311r3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One encoder, two exits</text>
<rect class="bx" x="20" y="34" width="180" height="28" rx="5"/>
<text class="s mono" x="110" y="53" text-anchor="middle">question (Tq)</text>
<rect class="bx" x="220" y="34" width="240" height="28" rx="5"/>
<text class="s mono" x="340" y="53" text-anchor="middle">top-k passages (k × Tp)</text>
<path class="ln" d="M110,62 V74 H240 V82" marker-end="url(#p311r3)"/>
<path class="ln" d="M340,62 V74 H240"/>
<rect class="bxa" x="120" y="86" width="240" height="30" rx="5"/>
<text class="s" x="240" y="105" text-anchor="middle">encoder → H (Tp × d)</text>
<path class="la" d="M240,116 V134" marker-end="url(#p311r3)"/>
<path class="la" d="M240,134 H130 V150" marker-end="url(#p311r3)"/>
<path class="la" d="M240,134 H350 V150" marker-end="url(#p311r3)"/>
<rect class="bxo" x="30" y="152" width="200" height="70" rx="5"/>
<text class="h" x="130" y="172" text-anchor="middle">span head</text>
<text class="s mono" x="130" y="194" text-anchor="middle">start: (Tp)  end: (Tp)</text>
<text class="s" x="130" y="212" text-anchor="middle">argmax over i ≤ j</text>
<rect class="bxo" x="250" y="152" width="200" height="70" rx="5"/>
<text class="h" x="350" y="172" text-anchor="middle">decoder</text>
<text class="s mono" x="350" y="194" text-anchor="middle">p(y_t | y_&lt;t, H)</text>
<text class="s" x="350" y="212" text-anchor="middle">n steps, one token each</text>
<path class="lo" d="M130,222 V250" marker-end="url(#p311r3)"/>
<path class="lo" d="M350,222 V250" marker-end="url(#p311r3)"/>
<rect class="bx" x="30" y="252" width="200" height="46" rx="5"/>
<text class="s mono" x="130" y="272" text-anchor="middle">answer = p[i:j]</text>
<text class="s ok" x="130" y="290" text-anchor="middle">guaranteed substring</text>
<rect class="bx" x="250" y="252" width="200" height="46" rx="5"/>
<text class="s mono" x="350" y="272" text-anchor="middle">answer = y_1..y_n</text>
<text class="s wa" x="350" y="290" text-anchor="middle">may leave the passage</text>
<text class="s m" x="20" y="320">Same encoder H; only the output layer and decoding differ.</text>
</svg>
<figcaption>The reader is shared. A span head copies a substring; a decoder writes new tokens. The difference is the exit, not the encoder.</figcaption>
</figure>

## Lineage

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Timeline of QA. 1999 TREC QA snippets and MRR; 2015 Pointer Networks; 2016 SQuAD spans and MS MARCO written answers; 2017 DrQA and pointer-generator; 2018 BERT, SQuAD 2.0 and HotpotQA; 2019 T5, ELI5 and DROP; 2020 DPR, REALM, RAG, FiD, closed-book T5, UnifiedQA and GPT-3; 2022 TruthfulQA and Attributed QA; 2023 Lost in the Middle, Self-RAG and RAGAS.">
<text class="h" x="20" y="22">QA lineage: pointing, then generating</text>
<path class="ln" d="M92,44 V398"/>
<text class="s mono m" x="84" y="64" text-anchor="end">1999</text>
<circle class="fa" cx="92" cy="60" r="3.5"/>
<text class="s" x="106" y="64">TREC QA: return snippets, score with MRR</text>
<text class="s mono m" x="84" y="104" text-anchor="end">2015</text>
<circle class="fa" cx="92" cy="100" r="3.5"/>
<text class="s" x="106" y="104">Pointer Networks: output = input positions</text>
<text class="s mono m" x="84" y="144" text-anchor="end">2016</text>
<circle class="fa" cx="92" cy="140" r="3.5"/>
<text class="s" x="106" y="144">SQuAD span answers; MS MARCO written answers</text>
<text class="s mono m" x="84" y="184" text-anchor="end">2017</text>
<circle class="fa" cx="92" cy="180" r="3.5"/>
<text class="s" x="106" y="184">DrQA retriever + reader; pointer-generator</text>
<text class="s mono m" x="84" y="224" text-anchor="end">2018</text>
<circle class="fa" cx="92" cy="220" r="3.5"/>
<text class="s" x="106" y="224">BERT; SQuAD 2.0 unanswerable; HotpotQA</text>
<text class="s mono m" x="84" y="264" text-anchor="end">2019</text>
<circle class="fa" cx="92" cy="260" r="3.5"/>
<text class="s" x="106" y="264">T5 text-to-text; ELI5 long-form; DROP</text>
<text class="s mono m" x="84" y="304" text-anchor="end">2020</text>
<circle class="fa" cx="92" cy="300" r="3.5"/>
<text class="s" x="106" y="304">DPR, REALM, RAG, FiD; closed-book T5;</text>
<text class="s" x="106" y="318">UnifiedQA; GPT-3 few-shot</text>
<text class="s mono m" x="84" y="344" text-anchor="end">2022</text>
<circle class="fa" cx="92" cy="340" r="3.5"/>
<text class="s" x="106" y="344">TruthfulQA; Attributed QA</text>
<text class="s mono m" x="84" y="384" text-anchor="end">2023</text>
<circle class="fa" cx="92" cy="380" r="3.5"/>
<text class="s" x="106" y="384">Lost in the Middle; Self-RAG; RAGAS</text>
</svg>
<figcaption>Span pointing comes first because it is easy to supervise. Generation arrives with datasets whose answers are written, then with retrieval that makes it grounded.</figcaption>
</figure>

### 1. IR-based QA: return snippets (1999–)

TREC has run a QA track since 1999. Systems answer open-domain, closed-class fact questions by returning small text snippets; evaluation is mean reciprocal rank (MRR) over the first correct answer, using answer patterns, with NIL responses from 2001 [1]. The architecture was a pipeline: question analysis, document retrieval, passage retrieval, answer extraction. Every later system keeps the first two stages.

### 2. Reading comprehension: point at a span (2016–2019)

SQuAD [2] gave 100,000+ crowd-written questions over Wikipedia paragraphs and defined the answer as a segment of the passage. A strong logistic regression reached 51.0 F1, a simple baseline 20, humans 86.8. Neural readers turned the paragraph into a classification problem. DrQA [3] took the same reader to open domain: a TF-IDF/bigram-hash retriever over Wikipedia plus an RNN that detects answer spans, trained with distant supervision. BERT pushed SQuAD v1.1 test F1 to 93.2 [5].

Then the dataset got honest. SQuAD 2.0 [4] added 50,000+ adversarial unanswerable questions. A strong neural system at 86% F1 on 1.1 fell to 66% on 2.0. Pointing alone is not enough; a system must know when not to point. BERT reached 83.1 test F1 on 2.0 [5].

### 3. Answers that people actually write (2016–2019)

MS MARCO [6] collected 1,010,916 anonymized Bing queries with human-written answers, 182,669 rewritten answers, and 8,841,823 passages from 3,563,535 documents. Many questions have several answers or none. It defined three tasks: answer given passages, generate a well-formed answer, rank passages. This is where generation stopped being a niche: real users ask questions whose answers are not a clean span.

ELI5 [8] made the long-form version explicit: 270K Reddit threads asking for multi-sentence explanations. An abstractive model with a multi-task objective beat seq2seq, language modeling, and an extractive baseline; raters still preferred the gold answer in over 86% of cases. Pointing was already the baseline that the generative model had to beat, and it did.

### 4. Retrieve, then generate (2020–2021)

Open-domain QA splits into retriever and reader. DPR [9] replaced sparse retrieval with a dual encoder trained on question–passage pairs and beat Lucene-BM25 by 9–19 points absolute in top-20 passage accuracy. REALM [10] trained the retriever through the language-modeling signal and gained 4–16 points absolute on three Open-QA benchmarks. RAG [11] made the reader a seq2seq generator conditioned on retrieved Wikipedia passages (RAG-Sequence and RAG-Token), setting SOTA on three open-domain QA tasks. FiD [12] encodes each passage separately and fuses them in the decoder; it reached SOTA on Natural Questions and TriviaQA and improved as the number of passages grew, evidence that generative readers aggregate evidence instead of just picking one passage.

The line is clear: pointing at the right passage is the bottleneck, and once the passage is there, generation can use more of it.

### 5. Closed-book and unified generation (2019–2020)

T5 [7] made generation the default interface. The closed-book T5 paper [13] removed retrieval entirely: fine-tune on QA pairs, answer from parameters. It scales with model size and is competitive with open-domain systems that retrieve. GPT-3 [15] (175B parameters) did it few-shot with no gradient updates and strong QA results, though not uniformly. UnifiedQA [14] trained one generative model on 17 QA datasets in 4 formats; it matched 9 format-specialized models and generalized to 12 unseen datasets.

Closed-book generation is compact and fluent, but it has no provenance: the knowledge is implicit, hard to update, and impossible to cite. That is the gap RAG fills.

### 6. Reasoning, attribution, and long context (2018–2023)

HotpotQA [18] (113k pairs) forces multi-hop reasoning and provides sentence-level supporting facts. DROP [19] (96k questions) requires discrete operations such as addition, counting and sorting; the best systems got 32.7 F1 against 96.0 for humans, and a task-specific model reached 47.0. Pointing at one span is not enough when the answer is computed.

TruthfulQA [20] (817 questions, 38 categories) showed the cost of fluent generation: the best model was truthful on 58% of questions versus 94% for humans, and larger models were generally less truthful. Attributed QA [21] made provenance an explicit metric with human annotations as the gold standard. Lost in the Middle [22] showed that even long-context models use evidence unevenly: performance is highest when the relevant passage is at the beginning or the end and degrades in the middle. Self-RAG [23] trains a model to decide when to retrieve and to critique its own generations with reflection tokens; RAGAS [24] evaluates retrieval and generation dimensions without reference answers.

## Pointing inside generation

The two mechanisms are not exclusive. The pointer-generator [17] computes

p(w) = p_gen · p_vocab(w) + (1 − p_gen) · Σ_{i: w_i = w} a_i

a learned gate between writing a new word and copying an input word, plus a coverage vector that discourages repetition. It beat the abstractive SOTA on CNN/Daily Mail by at least 2 ROUGE.

Modern versions of the same idea:

- **Citations** — generate the answer, then point at the supporting sentences or documents [21].
- **Constrained decoding** — mask every token that would break a required shape: a span of the evidence, a JSON object, a SQL query.
- **Tool calls** — generate a query or a function name, then point at the result.
- **Reranking** — generate several candidates, then point at the best one.
- **Retrieval** — point at passages, then generate from them (RAG).

A useful framing: generation chooses *what to say*; pointing chooses *where it came from*. Systems that need both do two passes.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The evidence ladder. Level one points at a span of one passage, with exact provenance and EM or F1 scoring. Level two points at a set of sentences or passages, with provenance per item and recall scoring. Level three generates new text and adds citations, so provenance must be verified.">
<defs><marker id="p311r4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The evidence ladder</text>
<rect class="bxo" x="20" y="34" width="440" height="54" rx="5"/>
<text class="h" x="34" y="56">1 · point at a span</text>
<text class="s" x="34" y="76">answer = p[i:j] · provenance exact · EM / F1</text>
<path class="ln" d="M240,88 V104" marker-end="url(#p311r4)"/>
<text class="s m" x="252" y="101">more answer freedom</text>
<rect class="bx" x="20" y="106" width="440" height="54" rx="5"/>
<text class="h" x="34" y="128">2 · point at a set</text>
<text class="s" x="34" y="148">answer = {sentence, passage} · provenance each · recall@k</text>
<path class="ln" d="M240,160 V176" marker-end="url(#p311r4)"/>
<text class="s m" x="252" y="173">more synthesis</text>
<rect class="bxw" x="20" y="178" width="440" height="54" rx="5"/>
<text class="h" x="34" y="200">3 · generate, then attribute</text>
<text class="s" x="34" y="220">answer = new text + cites · provenance verified</text>
<text class="s m" x="20" y="254">Each step buys coverage and costs a new failure mode:</text>
<text class="s m" x="20" y="270">wrong span → missed item → unsupported text.</text>
</svg>
<figcaption>Extraction is exact but narrow; generation is broad but needs a citation and a check. Most production systems sit on level two or three.</figcaption>
</figure>

## Trade-offs

| | Pointing | Generating |
|---|---|---|
| Answer space | spans or sentences of E | any string |
| Provenance | exact by construction | must be added |
| Paraphrase, aggregation, multi-hop | weak | strong |
| Unanswerable questions | needs a null score | can say "I don't know" (or bluff) |
| Typical failure | wrong span | fluent but unsupported |
| Evaluation | EM / F1, exact | ROUGE / LLM judge / faithfulness |
| Decoding cost | one pass + two heads | autoregressive, slower |
| Knowledge update | swap the index | retrain or retrieve |

Provenance is the big one. An extractive answer can always be highlighted in the source; a generated answer cannot, unless the system is built to cite. Coverage is the other: a span can only be as good as the passage, and cannot express "not stated", "two of them", or "because …". Generation covers those cases and pays for them with hallucination risk.

## Evaluation

Four different things get measured, often confused:

1. **Retrieval** — did the right passage make the top k? (recall@k, MRR, top-20 accuracy [9])
2. **Answerability** — is there an answer at all? (SQuAD 2.0-style null accuracy [4])
3. **Answer correctness** — EM and F1 for short answers [2]; ROUGE for long ones; LLM judges for open-ended.
4. **Faithfulness / attribution** — is the answer supported by the cited evidence? [21, 24]

EM is exact match after normalization (lowercase, strip articles, punctuation, whitespace) against any gold answer. F1 is the token-overlap harmonic mean of precision and recall, max over gold answers, averaged over examples. Both are cheap and reproducible; both punish a correct paraphrase. ROUGE is recall-oriented n-gram overlap; it rewards copying the reference and correlates loosely with what a human wants from a long answer.

Reference-free metrics (RAGAS [24]) score the retrieved context's relevance and the answer's faithfulness without gold answers, which is useful for monitoring. LLM judges are flexible but biased toward verbosity and position, so they should be checked against human labels. For anything high-stakes, humans remain the gold standard.

## Choosing in practice

- Need an auditable answer (legal, medical, finance, compliance)? Point, or generate with mandatory citations and a faithfulness check.
- Need synthesis, comparison, aggregation, explanation, or an answer that is not present verbatim? Generate.
- Need both? Retrieve → generate → attribute, and measure each stage separately.
- Latency or cost bound? Pointing is one encoder pass; generation is sequential and pays per token.
- Knowledge changes often? Retrieve; do not bake it into weights.
- Unanswerable questions are common? Train a null candidate or instruct abstention, and report abstention accuracy separately.
- Long evidence? Retrieval and ordering matter; test the middle of the context, not just the ends [22].

## Sources

1. TREC Question Answering Collections, NIST — https://trec.nist.gov/data/qa.html
2. Rajpurkar et al., *SQuAD: 100,000+ Questions for Machine Comprehension of Text*, EMNLP 2016 — https://arxiv.org/abs/1606.05250
3. Chen et al., *Reading Wikipedia to Answer Open-Domain Questions*, ACL 2017 — https://arxiv.org/abs/1704.00051
4. Rajpurkar, Jia, Liang, *Know What You Don't Know: Unanswerable Questions for SQuAD*, ACL 2018 — https://arxiv.org/abs/1806.03822
5. Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019 — https://arxiv.org/abs/1810.04805
6. Bajaj et al., *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset*, 2016/2018 — https://arxiv.org/abs/1611.09268
7. Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, JMLR 2020 — https://arxiv.org/abs/1910.10683
8. Fan et al., *ELI5: Long Form Question Answering*, ACL 2019 — https://arxiv.org/abs/1907.09190
9. Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering*, EMNLP 2020 — https://arxiv.org/abs/2004.04906
10. Guu et al., *REALM: Retrieval-Augmented Language Model Pre-Training*, ICML 2020 — https://arxiv.org/abs/2002.08909
11. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020 — https://arxiv.org/abs/2005.11401
12. Izacard, Grave, *Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering*, EACL 2021 — https://arxiv.org/abs/2007.01282
13. Roberts, Raffel, Shazeer, *How Much Knowledge Can You Pack Into the Parameters of a Language Model?*, EMNLP 2020 — https://arxiv.org/abs/2002.08910
14. Khashabi et al., *UnifiedQA: Crossing Format Boundaries With a Single QA System*, EMNLP Findings 2020 — https://arxiv.org/abs/2005.00700
15. Brown et al., *Language Models are Few-Shot Learners*, NeurIPS 2020 — https://arxiv.org/abs/2005.14165
16. Vinyals, Fortunato, Jaitly, *Pointer Networks*, NeurIPS 2015 — https://arxiv.org/abs/1506.03134
17. See, Liu, Manning, *Get To The Point: Summarization with Pointer-Generator Networks*, ACL 2017 — https://arxiv.org/abs/1704.04368
18. Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018 — https://arxiv.org/abs/1809.09600
19. Dua et al., *DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs*, NAACL 2019 — https://arxiv.org/abs/1903.00161
20. Lin, Hilton, Evans, *TruthfulQA: Measuring How Models Mimic Human Falsehoods*, ACL 2022 — https://arxiv.org/abs/2109.07958
21. Bohnet et al., *Attributed Question Answering: Evaluation and Modeling for Attributed Large Language Models*, 2022/2023 — https://arxiv.org/abs/2212.08037
22. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2023 — https://arxiv.org/abs/2307.03172
23. Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, ICLR 2024 — https://arxiv.org/abs/2310.11511
24. Es et al., *Ragas: Automated Evaluation of Retrieval Augmented Generation*, EACL 2024 demo — https://arxiv.org/abs/2309.15217
25. BackpropBytes long read, *The NLP Task Landscape* (ch11-03) — same part
26. BackpropBytes long read, *Text Generation and Translation* (ch11-04) — same part

## Related on BackpropBytes

- 08 NLP & Applications › Question Answering and Summarization (this page)
- 11 Retrieval, Search & Generative Models › Question Answering & RAG
- Long reads: *The NLP Task Landscape*, *Text Generation and Translation*
