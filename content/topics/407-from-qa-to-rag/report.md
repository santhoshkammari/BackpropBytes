# From QA to RAG

**Part:** 11 Retrieval, Search & Generative Models › Question Answering & RAG · **Status:** done · **Method:** Search → read primary sources → cross-check → notes

## Idea

Question answering (QA) is the task: take a question in natural language and return an answer (Wikipedia: [Question answering](https://en.wikipedia.org/wiki/Question_answering)). Retrieval-augmented generation (RAG) is the architecture that made QA open-ended: retrieve evidence from an external index, then let a generator answer grounded in that evidence (Lewis et al., 2020, [arXiv:2005.11401](https://arxiv.org/abs/2005.11401); Wikipedia: [Retrieval-augmented generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)).

The road from QA to RAG is the road from *where does the answer come from?* Early QA answered from a hand-built database or a handful of paragraphs. Reading-comprehension models answered by pointing at a span in a given passage. Open-domain QA added a retriever because nobody hands you the passage in real life. Generative readers replaced the span pointer with a writer. RAG made retrieval a first-class, trainable part of the whole system, and then the system learned to decide *when* and *what* to retrieve.

Two axes organize the whole family:

1. **Is the evidence given or must it be found?** Reading comprehension gets a passage; open-domain QA gets only the question.
2. **Is the answer selected or written?** Extractive systems copy a span; generative systems produce tokens.

The four common combinations are the first picture.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A two by two map of QA systems. Given passage with span answers is extractive QA such as SQuAD and BERT. Given passage with written answers is generative reading comprehension such as T5. Must retrieve with span answers is open-domain QA such as DrQA and DPR. Must retrieve with written answers is RAG such as RAG, FiD and RETRO.">
<text class="h" x="14" y="22">Two axes: evidence given? answer copied or written?</text>
<defs><marker id="r407pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="160" y="48" text-anchor="middle">passage given</text>
<text class="s m" x="363" y="48" text-anchor="middle">must retrieve first</text>
<rect class="bxa" x="70" y="60" width="180" height="86" rx="6"/>
<text class="h" x="160" y="84" text-anchor="middle">Extractive QA</text>
<text class="s" x="160" y="105" text-anchor="middle">SQuAD, BiDAF, BERT</text>
<text class="s m" x="160" y="124" text-anchor="middle">answer = start:end span</text>
<text class="s m" x="160" y="140" text-anchor="middle">EM / F1</text>
<rect class="bx" x="270" y="60" width="186" height="86" rx="6"/>
<text class="h" x="363" y="84" text-anchor="middle">Open-domain QA</text>
<text class="s" x="363" y="105" text-anchor="middle">DrQA, DPR, REALM</text>
<text class="s m" x="363" y="124" text-anchor="middle">retrieve, then span</text>
<text class="s m" x="363" y="140" text-anchor="middle">Recall@k + EM / F1</text>
<rect class="bx" x="70" y="180" width="180" height="86" rx="6"/>
<text class="h" x="160" y="204" text-anchor="middle">Generative QA</text>
<text class="s" x="160" y="225" text-anchor="middle">T5, GPT-3, long-form QA</text>
<text class="s m" x="160" y="244" text-anchor="middle">answer = free text</text>
<text class="s m" x="160" y="260" text-anchor="middle">accuracy, faithfulness</text>
<rect class="bxo" x="270" y="180" width="186" height="86" rx="6"/>
<text class="h" x="363" y="204" text-anchor="middle">RAG</text>
<text class="s" x="363" y="225" text-anchor="middle">RAG, FiD, RETRO, Atlas</text>
<text class="s m" x="363" y="244" text-anchor="middle">retrieve, then generate</text>
<text class="s m" x="363" y="260" text-anchor="middle">grounded + citable</text>
<path class="la dash" d="M256,103 H268" marker-end="url(#r407pa)"/>
<path class="la dash" d="M363,146 V178" marker-end="url(#r407pa)"/>
<path class="la dash" d="M250,223 H268" marker-end="url(#r407pa)"/>
<text class="s m" x="14" y="216">answer</text>
<text class="s m" x="14" y="232">shape</text>
<text class="s m" x="14" y="100">evidence</text>
<text class="s m" x="14" y="116">source</text>
</svg>
<figcaption>The same task splits by whether evidence is supplied and whether the answer is copied or written; RAG is the bottom-right corner generalized beyond short answers.</figcaption>
</figure>

## Extractive QA: the answer is a span

Extractive QA gives the model a question and a passage, and asks for the start and end positions of the answer inside the passage. SQuAD made this the standard: 100,000+ crowd-written questions over Wikipedia paragraphs, where every answer is a segment of the passage (Rajpurkar et al., 2016, [arXiv:1606.05250](https://arxiv.org/abs/1606.05250)). The original paper's logistic-regression baseline reached 51.0 F1 while humans reached 86.8, which is why the task attracted a wave of neural readers.

The modelling recipe is simple and that is the point. Encode the question and passage, then predict two distributions over passage tokens: one for the start index, one for the end index. BiDAF added bidirectional attention flow between question and passage (Seo et al., 2016); DrQA used a multi-layer RNN reader (Chen et al., 2017, [arXiv:1704.00051](https://arxiv.org/abs/1704.00051)); BERT replaced the RNN with a pretrained transformer and two linear heads (Devlin et al., 2018, [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)). Training is cross-entropy on the gold positions; evaluation is exact match (EM) and token-level F1.

Extractive QA is attractive because the answer is *verifiable*: it is literally in the passage, so a human can check it. Its limits are equally structural. It cannot answer when the answer is not a contiguous span ("16 weeks, split into two blocks"), cannot combine two passages, cannot paraphrase, and cannot say "the passage does not contain the answer" unless you train it to (SQuAD 2.0 added unanswerable questions in 2018). The moment the question needs evidence from more than one place, span extraction runs out of room. That pressure produced the other three corners of the map.

## Generative QA: the answer is written

Generative QA drops the span constraint. A sequence-to-sequence model reads the question (and optionally passages) and writes the answer token by token. T5 and BART made this the default fine-tuning recipe (Raffel et al., 2019); GPT-3 showed that a large decoder can answer many questions with no gradient steps at all (Brown et al., 2020). Closed-book QA asks how far pure parametric memory goes (Roberts et al., 2020); long-form QA asks for paragraph-length answers with justification, as in ELI5 (Fan et al., 2019) and ASQA (Stelmakh et al., 2022).

Generative answers are flexible: they can be abstractive, multi-sentence, can aggregate evidence, and can answer *why* and *how* questions that have no span answer. The price is that the answer is no longer guaranteed to occur in the evidence. Hallucination becomes possible, attribution becomes a separate problem, and EM/F1 become weak metrics because a correct paraphrase scores zero. That is why RAG evaluation grows generation-side metrics such as faithfulness and answer relevance (see topic 409).

## Open-domain QA: nobody gives you the passage

Open-domain QA removes the passage. The system gets a question and a corpus, and must find the evidence itself. DrQA framed this as "machine reading at scale": Wikipedia is the only knowledge source, a bigram-hash + TF-IDF retriever finds candidate articles, and an RNN reader extracts the answer span (Chen et al., 2017, [arXiv:1704.00051](https://arxiv.org/abs/1704.00051)). The paper is explicit that the task combines *document retrieval* with *machine comprehension*, and that multitask distant supervision makes the two parts work as one system.

Open-domain QA is where QA meets information retrieval, and where the retriever-reader architecture appears. It also changes the metric story. End-to-end EM/F1 hides which component failed, so you also measure retrieval: Recall@k (is the gold passage in the top k?), MRR (how high is it ranked?), and nDCG. If Recall@20 is 60%, the reader can never exceed roughly 60% end-to-end on questions whose answer needs that passage. The retriever is the ceiling.

## Retriever-reader architecture

The architecture factorizes the answer probability over retrieved documents:

```text
p(answer | question) = Σ over d in top-k  p(d | question) · p(answer | question, d)
```

The **retriever** scores every document in the index (sparse BM25, dense dual encoder, late interaction, or a hybrid) and returns the top k. The **reader** looks only at those k passages and extracts or generates the answer. This split is what makes the system affordable: retrieval runs a cheap dot product over millions of vectors, and the expensive reader runs on five to fifty passages.

Dense retrieval changed the retriever's default. DPR encodes questions and passages with two BERT encoders trained on question-passage pairs with in-batch negatives, and it beat a strong Lucene-BM25 system by 9 to 19 points absolute in top-20 passage accuracy, which translated into new state of the art on several open-domain QA benchmarks (Karpukhin et al., 2020, [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)). ColBERT kept per-token vectors and scored with late interaction (MaxSim), getting BERT-level ranking quality two orders of magnitude faster and with four orders of magnitude fewer FLOPs per query (Khattab and Zaharia, 2020, [arXiv:2004.12832](https://arxiv.org/abs/2004.12832)).

Retrieval and reading can be trained separately or together. REALM backpropagates the language-modeling loss through a retrieval step over millions of Wikipedia documents during *pretraining*, and improved open-domain QA by 4 to 16 points absolute over prior methods (Guu et al., 2020, [arXiv:2002.08909](https://arxiv.org/abs/2002.08909)). RAG fine-tunes a pretrained retriever and a seq2seq generator jointly (Lewis et al., 2020). FiD keeps the retriever frozen but encodes each passage separately and lets the decoder attend to all of them; its performance improves as you retrieve more passages, which is evidence that generative readers are good at aggregating evidence (Izacard and Grave, 2020, [arXiv:2007.01282](https://arxiv.org/abs/2007.01282)). RETRO goes the other way at scale: a frozen BERT retriever plus chunked cross-attention over a two-trillion-token database, matching GPT-3 on the Pile with 25 times fewer parameters (Borgeaud et al., 2021, [arXiv:2112.04426](https://arxiv.org/abs/2112.04426)).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Five ways a retrieved passage reaches a generator. Stuff concatenates passages and question into one prompt. Fuse encodes each passage and lets the decoder attend to all encodings, as in FiD. Cross uses chunked cross-attention over retrieved chunks, as in RETRO. Latent treats the retrieved document as a hidden variable and sums over top-k documents, as in RAG-Sequence and RAG-Token. Adapt lets the model decide whether to retrieve and critiques the result, as in Self-RAG and CRAG.">
<defs><marker id="r407ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">How the passage reaches the generator</text>
<text class="s mono m" x="14" y="66">stuff</text>
<rect class="bx" x="80" y="46" width="85" height="28" rx="4"/><text class="s" x="122" y="65" text-anchor="middle">d1..dk + Q</text>
<rect class="bxa" x="180" y="46" width="85" height="28" rx="4"/><text class="s" x="222" y="65" text-anchor="middle">LLM</text>
<rect class="bxo" x="280" y="46" width="85" height="28" rx="4"/><text class="s" x="322" y="65" text-anchor="middle">answer y</text>
<path class="la" d="M165,60 H178" marker-end="url(#r407ba)"/><path class="la" d="M265,60 H278" marker-end="url(#r407ba)"/>
<text class="s m" x="80" y="88">naive RAG: one long prompt</text>
<text class="s mono m" x="14" y="124">fuse</text>
<rect class="bx" x="80" y="104" width="85" height="28" rx="4"/><text class="s" x="122" y="123" text-anchor="middle">enc d1..dk</text>
<rect class="bxa" x="180" y="104" width="85" height="28" rx="4"/><text class="s" x="222" y="123" text-anchor="middle">decoder</text>
<rect class="bxo" x="280" y="104" width="85" height="28" rx="4"/><text class="s" x="322" y="123" text-anchor="middle">answer y</text>
<path class="la" d="M165,118 H178" marker-end="url(#r407ba)"/><path class="la" d="M265,118 H278" marker-end="url(#r407ba)"/>
<text class="s m" x="80" y="146">FiD: sum in decoder</text>
<text class="s mono m" x="14" y="182">cross</text>
<rect class="bx" x="80" y="162" width="85" height="28" rx="4"/><text class="s" x="122" y="181" text-anchor="middle">chunks</text>
<rect class="bxa" x="180" y="162" width="85" height="28" rx="4"/><text class="s" x="222" y="181" text-anchor="middle">retriever</text>
<rect class="bxo" x="280" y="162" width="85" height="28" rx="4"/><text class="s" x="322" y="181" text-anchor="middle">cross-attn</text>
<path class="la" d="M165,176 H178" marker-end="url(#r407ba)"/><path class="la" d="M265,176 H278" marker-end="url(#r407ba)"/>
<text class="s m" x="80" y="204">RETRO: per layer</text>
<text class="s mono m" x="14" y="240">latent</text>
<rect class="bx" x="80" y="220" width="85" height="28" rx="4"/><text class="s" x="122" y="239" text-anchor="middle">z ~ p(z|x)</text>
<rect class="bxa" x="180" y="220" width="85" height="28" rx="4"/><text class="s" x="222" y="239" text-anchor="middle">p(y|x,z)</text>
<rect class="bxo" x="280" y="220" width="85" height="28" rx="4"/><text class="s" x="322" y="239" text-anchor="middle">Σ over z</text>
<path class="la" d="M165,234 H178" marker-end="url(#r407ba)"/><path class="la" d="M265,234 H278" marker-end="url(#r407ba)"/>
<text class="s m" x="80" y="262">RAG-Seq / RAG-Token</text>
<text class="s mono m" x="14" y="298">adapt</text>
<rect class="bx" x="80" y="278" width="85" height="28" rx="4"/><text class="s" x="122" y="297" text-anchor="middle">decide</text>
<rect class="bxa" x="180" y="278" width="85" height="28" rx="4"/><text class="s" x="222" y="297" text-anchor="middle">retrieve?</text>
<rect class="bxo" x="280" y="278" width="85" height="28" rx="4"/><text class="s" x="322" y="297" text-anchor="middle">critique</text>
<path class="la" d="M165,292 H178" marker-end="url(#r407ba)"/><path class="la" d="M265,292 H278" marker-end="url(#r407ba)"/>
<text class="s m" x="80" y="320">Self-RAG, CRAG</text>
</svg>
<figcaption>Five integration points, from pasting passages into a prompt to letting the model decide and check its own retrieval.</figcaption>
</figure>

## Retrieval-generation integration

The spectrum from "two frozen components" to "one learned system" is the most useful way to place any RAG variant:

| Integration | Retriever | Generator | Examples |
| --- | --- | --- | --- |
| Prompt stuffing | frozen | frozen or lightly prompted | naive RAG, copy the top-k into the prompt |
| Frozen retriever, trained generator | frozen | trained | FiD, RETRO |
| Trained retriever, trained generator | trained | trained | RAG, REALM, Atlas |
| Adaptive | model decides | model critiques | Self-RAG, CRAG, ReAct-style agents |

The RAG paper names the key design choice. Treat the retrieved document as a latent variable `z` and marginalize:

```text
p(y | x) = Σ over z  p(z | x) · p(y | x, z)
```

**RAG-Sequence** uses the same retrieved document for the whole output; **RAG-Token** can switch documents at every generated token (Lewis et al., 2020, [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)). The abstract describes exactly these two formulations: one conditions on the same passages across the sequence, the other uses different passages per token. That single choice changes what the model can do: sequence-level RAG is better for a single coherent answer, token-level RAG is better when different parts of the answer need different evidence.

Integration also changes training. The retrieval step is discrete, so gradients do not flow through it naturally. REALM uses a score-function estimator over the top-k documents; RAG differentiates the marginal likelihood; DPR sidesteps the problem by training the retriever with a contrastive proxy before the reader. All three are answers to the same question: *what signal tells the retriever which documents the reader will find useful?*

Adaptive systems move the decision into the model. Self-RAG trains reflection tokens that say whether to retrieve, and then whether the answer is supported and relevant (Asai et al., 2023). CRAG adds a lightweight retrieval evaluator and falls back to web search when the local index looks wrong (Yan et al., 2024). ReAct turns retrieval into a tool call inside a reason-act-observe loop (Yao et al., 2022). The trade-off is always the same: more flexibility and fewer wasted retrievals, but more latency, less predictability, and harder debugging.

## Multi-hop questions

A multi-hop question cannot be answered from one passage. HotpotQA introduced 113,000 Wikipedia-based question-answer pairs that require finding and reasoning over multiple supporting documents, with sentence-level supporting facts provided as supervision (Yang et al., 2018, [arXiv:1809.09600](https://arxiv.org/abs/1809.09600)). 2WikiMultiHopQA (Ho et al., 2020) and MuSiQue (Trivedi et al., 2021) followed with cleaner hop structure and harder composition.

The core difficulty is that *the next query depends on what you just read*. You cannot retrieve everything up front: the second hop's search terms are produced by the first hop's answer. Three families of solutions:

- **Decompose first.** Self-Ask asks the model "are follow-up questions needed here?" and answers sub-questions one at a time (Press et al., 2022). Step-back prompting asks a more general question first and then the specific one (Zheng et al., 2023).
- **Interleave retrieval and reasoning.** IRCoT alternates chain-of-thought sentences with retrieval: the reasoning guides the next retrieval, and the retrieved text improves the reasoning. On four datasets it improved retrieval by up to 21 points and downstream QA by up to 15 points (Trivedi et al., 2022, [arXiv:2212.10509](https://arxiv.org/abs/2212.10509)).
- **Build a structure.** GraphRAG extracts entities and relations into a knowledge graph, clusters them into communities, summarizes each community, and answers global questions from those summaries (Edge et al., 2024). This trades indexing cost for queries that no top-k search can answer.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A multi-hop loop. The question about parental leave for London contractors retrieves a policy saying it applies to full-time employees. Reasoning produces a second question: are contractors full-time? A second retrieval finds contractor classification: part-time consultants. The answer is no, and the loop can repeat up to a hop cap.">
<defs><marker id="r407ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r407cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Two hops, one question</text>
<rect class="bx" x="14" y="34" width="150" height="34" rx="5"/><text class="s" x="89" y="49" text-anchor="middle">Q: leave for London</text><text class="s" x="89" y="63" text-anchor="middle">contractors?</text>
<rect class="bxa" x="184" y="34" width="80" height="34" rx="5"/><text class="s" x="224" y="55" text-anchor="middle">retrieve</text>
<rect class="bx" x="284" y="34" width="182" height="34" rx="5"/><text class="s" x="375" y="49" text-anchor="middle">policy: applies to</text><text class="s" x="375" y="63" text-anchor="middle">full-time employees</text>
<path class="la" d="M164,51 H182" marker-end="url(#r407ca)"/><path class="la" d="M264,51 H282" marker-end="url(#r407ca)"/>
<path class="la" d="M375,68 V92 H244 V102" marker-end="url(#r407ca)"/>
<rect class="bxa" x="184" y="104" width="80" height="34" rx="5"/><text class="s" x="224" y="125" text-anchor="middle">reason</text>
<rect class="bx" x="14" y="104" width="150" height="34" rx="5"/><text class="s" x="89" y="119" text-anchor="middle">Q1: are contractors</text><text class="s" x="89" y="133" text-anchor="middle">full-time?</text>
<path class="la" d="M184,121 H166" marker-end="url(#r407ca)"/>
<rect class="bxa" x="184" y="168" width="80" height="34" rx="5"/><text class="s" x="224" y="189" text-anchor="middle">retrieve</text>
<rect class="bx" x="284" y="168" width="182" height="34" rx="5"/><text class="s" x="375" y="183" text-anchor="middle">contractor guide:</text><text class="s" x="375" y="197" text-anchor="middle">part-time consultants</text>
<path class="la" d="M89,138 V185 H182" marker-end="url(#r407ca)"/><path class="la" d="M264,185 H282" marker-end="url(#r407ca)"/>
<path class="la" d="M375,202 V226 H100 V240" marker-end="url(#r407ca)"/>
<rect class="bxo" x="14" y="242" width="150" height="34" rx="5"/><text class="s" x="89" y="257" text-anchor="middle">No: not employees,</text><text class="s" x="89" y="271" text-anchor="middle">so leave does not apply</text>
<path class="lw dash" d="M224,138 V166" marker-end="url(#r407cb)"/>
<text class="s wa" x="232" y="156">hop again, up to a cap</text>
</svg>
<figcaption>Each hop turns an answer into the next query; the hop cap stops the loop when the model keeps asking.</figcaption>
</figure>

## Parametric vs retrieval memory

A language model has **parametric memory**: facts stored in its weights. A retriever index has **non-parametric memory**: facts stored outside the model, in documents and vectors. The distinction is the conceptual core of RAG.

Parametric memory is fast and always available. It also goes stale, cannot be inspected, cannot cite, and cannot hold a company's private wiki that was never in pretraining. LAMA showed that BERT already contains substantial relational knowledge, competitive with traditional methods that get oracle access to a knowledge base (Petroni et al., 2019, [arXiv:1909.01066](https://arxiv.org/abs/1909.01066)). That result cuts both ways: models *do* store facts, and probing them is unreliable, uneven across relations, and blind to updates.

Non-parametric memory fixes the update problem: re-index a document and the answer changes immediately; no retraining. It also gives provenance (the chunk id is the citation), supports private data without putting it into weights, and scales beyond any context window. The costs are retrieval errors, index maintenance, latency, and the need for a retriever that generalizes to your domain.

KILT made the comparison concrete by grounding five task families (fact checking, open-domain QA, dialogue, entity linking, slot filling) in one Wikipedia snapshot, so models and memory components can be compared without re-indexing per task (Petroni et al., 2020, [arXiv:2009.02252](https://arxiv.org/abs/2009.02252)). Its finding is worth remembering: a shared dense index plus a seq2seq model is a strong general baseline, beating more tailored approaches on several tasks.

There is a third option: **long context**. Put the whole corpus in the prompt and skip retrieval. This works for small, tightly related corpora, but tokens cost money and time, and recall degrades for facts buried in the middle of a long context (Liu et al., 2023). Long context does not replace retrieval; it raises the value of good retrieval, because you can now afford to pass more retrieved evidence into the prompt. The practical recipe is retrieve-then-read with a larger context budget.

Knowledge editing (ROME, MEMIT; Meng et al., 2022) is a parametric update: change a few weights so a fact changes. It is precise for single facts and fragile for broad, evolving knowledge. It is not a database replacement, and it cannot provide provenance.

## Timeline

| Year | Step | Why it matters |
| --- | --- | --- |
| 1961-73 | BASEBALL, LUNAR | QA as natural-language interface to a structured database |
| 1999 | TREC QA track | QA becomes a shared retrieval-and-extraction benchmark |
| 2011 | IBM Watson wins Jeopardy! | Hybrid IR + many experts + confidence scoring at scale |
| 2013-15 | MCTest, CNN/Daily Mail cloze | Reading comprehension becomes a supervised learning task |
| 2016 | SQuAD, MS MARCO, BiDAF | Span QA gets a standard dataset and strong neural baselines |
| 2017 | DrQA, TriviaQA | Open-domain QA = retriever + reader; Wikipedia as corpus |
| 2018 | BERT, HotpotQA, SQuAD 2.0 | Pretrained readers; multi-hop and unanswerable questions |
| 2019 | Natural Questions, LAMA, ORQA | Real user questions; probing parametric memory; dense retriever pretraining |
| 2020 | DPR, FiD, RAG, REALM, ColBERT, KILT | Dense retrieval, generative readers, joint training, late interaction |
| 2021 | RETRO, MuSiQue | Retrieval at pretraining scale; harder multi-hop data |
| 2022 | Atlas, IRCoT, Self-Ask, ReAct, HyDE | Few-shot RAG; interleaved and decomposed retrieval; query generation |
| 2023 | Self-RAG, RAGAS, lost-in-the-middle, RAG survey | Adaptive retrieval, evaluation frameworks, long-context reality check |
| 2024 | CRAG, GraphRAG | Corrective retrieval; graph-structured global questions |
| 2025-26 | Agentic / adaptive RAG, multimodal RAG | The LLM plans retrieval as tool calls and routes easy queries cheaply |

## Numbers that matter

| Claim | Number | Source |
| --- | --- | --- |
| SQuAD size | 100,000+ questions | Rajpurkar et al., 2016 |
| SQuAD human vs baseline F1 | 86.8 vs 51.0 | Rajpurkar et al., 2016 |
| HotpotQA size | 113k QA pairs | Yang et al., 2018 |
| DPR vs BM25 top-20 accuracy | +9 to +19 points absolute | Karpukhin et al., 2020 |
| REALM vs prior open-QA | +4 to +16 points absolute | Guu et al., 2020 |
| RETRO corpus | 2 trillion tokens | Borgeaud et al., 2021 |
| RETRO parameters vs GPT-3 | 25× fewer | Borgeaud et al., 2021 |
| IRCoT gains | +21 retrieval, +15 QA | Trivedi et al., 2022 |
| ColBERT speed | 2 orders of magnitude faster, 4 orders fewer FLOPs | Khattab and Zaharia, 2020 |
| RRF constant | k = 60 | Cormack et al., 2009 |

## Failure modes and what they teach

- **The retriever misses.** End-to-end accuracy collapses; fix recall (better embeddings, hybrid search, more k), not the prompt.
- **The retriever returns near-misses.** Cosine similarity is high but the fact is absent; add a cross-encoder reranker.
- **The question needs two passages.** One-shot retrieval cannot bridge them; decompose or iterate.
- **The index is stale.** The model answers from old weights or old chunks; make re-indexing part of the pipeline.
- **The answer is unsupported.** Retrieval was fine but the generator added facts; measure faithfulness and constrain the prompt.
- **The question is ambiguous.** The retriever guesses; rewrite the query first.
- **The context is too long.** Recall drops in the middle; retrieve less but better, or place evidence at the edges.

## Recall

1. What is the difference between extractive QA and generative QA?
2. In a retriever-reader system, why is Recall@k an upper bound on end-to-end accuracy?
3. How do RAG-Sequence and RAG-Token differ?
4. Why does a multi-hop question break one-shot retrieval?
5. What are parametric and non-parametric memory, and one strength of each?

<details><summary>Answers</summary>

1. Extractive QA copies a span from a given passage (start/end prediction, EM/F1). Generative QA writes the answer token by token, so it can paraphrase, combine evidence and answer long-form questions, at the cost of hallucination and harder evaluation.
2. If the gold passage is not in the top k, the reader never sees it, so it cannot produce the right answer. End-to-end accuracy is bounded by how often retrieval finds the evidence.
3. RAG-Sequence samples one retrieved document and conditions the whole output on it. RAG-Token marginalizes over documents at each generated token, so different tokens can draw on different passages.
4. The next query depends on the answer to the previous hop, so you cannot retrieve all needed evidence up front; you have to retrieve, reason, and retrieve again.
5. Parametric memory is knowledge in model weights: fast, always available, but stale and unverifiable. Non-parametric memory is an external index: updatable, citable, private-data friendly, but it depends on retrieval quality and adds latency.

</details>

## Sources

Primary papers read for this note:

- Rajpurkar et al., 2016. *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* [arXiv:1606.05250](https://arxiv.org/abs/1606.05250)
- Chen et al., 2017. *Reading Wikipedia to Answer Open-Domain Questions.* [arXiv:1704.00051](https://arxiv.org/abs/1704.00051)
- Yang et al., 2018. *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* [arXiv:1809.09600](https://arxiv.org/abs/1809.09600)
- Karpukhin et al., 2020. *Dense Passage Retrieval for Open-Domain Question Answering.* [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
- Guu et al., 2020. *REALM: Retrieval-Augmented Language Model Pre-Training.* [arXiv:2002.08909](https://arxiv.org/abs/2002.08909)
- Lewis et al., 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- Izacard and Grave, 2020. *Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering.* [arXiv:2007.01282](https://arxiv.org/abs/2007.01282)
- Khattab and Zaharia, 2020. *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.* [arXiv:2004.12832](https://arxiv.org/abs/2004.12832)
- Petroni et al., 2019. *Language Models as Knowledge Bases?* [arXiv:1909.01066](https://arxiv.org/abs/1909.01066)
- Petroni et al., 2020. *KILT: a Benchmark for Knowledge Intensive Language Tasks.* [arXiv:2009.02252](https://arxiv.org/abs/2009.02252)
- Borgeaud et al., 2021. *Improving language models by retrieving from trillions of tokens.* [arXiv:2112.04426](https://arxiv.org/abs/2112.04426)
- Trivedi et al., 2022. *Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions.* [arXiv:2212.10509](https://arxiv.org/abs/2212.10509)
- Wikipedia: [Question answering](https://en.wikipedia.org/wiki/Question_answering), [Retrieval-augmented generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)

Also cited by author and year: Seo et al., 2016 (BiDAF); Devlin et al., 2018 (BERT); Raffel et al., 2019 (T5); Brown et al., 2020 (GPT-3); Roberts et al., 2020 (closed-book QA); Fan et al., 2019 (ELI5); Stelmakh et al., 2022 (ASQA); Ho et al., 2020 (2WikiMultiHopQA); Trivedi et al., 2021 (MuSiQue); Press et al., 2022 (Self-Ask); Zheng et al., 2023 (step-back); Yao et al., 2022 (ReAct); Gao et al., 2022 (HyDE); Izacard et al., 2022 (Atlas); Asai et al., 2023 (Self-RAG); Yan et al., 2024 (CRAG); Edge et al., 2024 (GraphRAG); Es et al., 2023 (RAGAS); Liu et al., 2023 (lost in the middle); Meng et al., 2022 (ROME, MEMIT); Cormack et al., 2009 (reciprocal rank fusion).
