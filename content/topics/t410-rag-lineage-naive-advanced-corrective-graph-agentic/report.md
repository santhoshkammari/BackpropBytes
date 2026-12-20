# 410 — RAG lineage: naive → advanced → corrective → graph / agentic

**Part:** 11 Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

RAG is not one architecture; it is a lineage of patches. Each generation keeps the previous
one's skeleton and fixes the failure that showed up in production:

- **Naive RAG (2020):** embed the question, take top-k chunks, paste them into the prompt,
  generate. Lewis et al. named the pattern and showed it works.
- **Advanced RAG (2022–23):** leave the retrieve-then-read shape alone but improve each
  stage: transform the query before searching, retrieve from several indexes, rerank the
  candidates, chunk better.
- **Corrective RAG (2023–24):** let the model *grade* what it retrieved and act on the
  grade: retrieve again, fall back to web search, or skip retrieval entirely. Self-RAG
  and CRAG are the two canonical papers.
- **Graph RAG (2024):** index entities and relations, not only flat chunks, so questions
  about the whole corpus have somewhere to land. Microsoft's GraphRAG is the reference.
- **Agentic / adaptive RAG (2024–26):** retrieval becomes one tool among many inside a
  plan-execute-observe loop, and a router sends easy questions down the cheap path so not
  every query pays for the loop.

The through-line: every step moves *decisions* from the developer's fixed pipeline into the
model, and pays for that with extra LLM calls. The engineering question at each step is
whether the added call buys enough accuracy to justify its latency and cost.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Five generations of RAG stacked top to bottom: naive 2020 retrieve once; advanced 2022 to 2023 transform the query and rerank; corrective 2023 to 2024 grade the retrieval and retry; graph 2024 index entities and relations; agentic and adaptive 2024 to 2026 treat retrieval as a tool in a loop with a cheap router.">
<defs><marker id="t410a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Each generation fixes the last one's failure</text>
<rect class="bx" x="20" y="32" width="300" height="38" rx="5"/>
<text class="s mono" x="30" y="48">naive · 2020</text>
<text class="s" x="30" y="63">embed → top-k → paste → generate</text>
<text class="s wa" x="330" y="55">one shot, no check</text>
<path class="la" d="M60,70 V82" marker-end="url(#t410a)"/>
<rect class="bx" x="20" y="84" width="300" height="38" rx="5"/>
<text class="s mono" x="30" y="100">advanced · 2022–23</text>
<text class="s" x="30" y="115">rewrite / HyDE / decompose → hybrid → rerank</text>
<text class="s wa" x="330" y="107">better recall, still</text>
<text class="s wa" x="330" y="121">no self-check</text>
<path class="la" d="M60,122 V134" marker-end="url(#t410a)"/>
<rect class="bx" x="20" y="136" width="300" height="38" rx="5"/>
<text class="s mono" x="30" y="152">corrective · 2023–24</text>
<text class="s" x="30" y="167">grade retrieval → retry / web / skip</text>
<text class="s wa" x="330" y="159">extra calls per</text>
<text class="s wa" x="330" y="173">query</text>
<path class="la" d="M60,174 V186" marker-end="url(#t410a)"/>
<rect class="bx" x="20" y="188" width="300" height="38" rx="5"/>
<text class="s mono" x="30" y="204">graph · 2024</text>
<text class="s" x="30" y="219">entities + relations → communities → summaries</text>
<text class="s wa" x="330" y="211">expensive index</text>
<path class="la" d="M60,226 V238" marker-end="url(#t410a)"/>
<rect class="bxa" x="20" y="240" width="300" height="38" rx="5"/>
<text class="s mono" x="30" y="256">agentic / adaptive · 2024–26</text>
<text class="s" x="30" y="271">router → cheap path or plan → tool → repeat</text>
<text class="s ac" x="330" y="263">flexible, harder</text>
<text class="s ac" x="330" y="277">to debug</text>
</svg>
<figcaption>The lineage is cumulative: agentic RAG still calls the naive retriever, but decides when and how often.</figcaption>
</figure>

## Deep reads

### Source 1: Lewis et al., RAG for Knowledge-Intensive NLP Tasks (2020)
**URL:** https://arxiv.org/abs/2005.11401 (NeurIPS 2020)
- RAG combines "pre-trained parametric and non-parametric memory for language generation":
  a seq2seq generator plus "a dense vector index of Wikipedia, accessed with a pre-trained
  neural retriever".
- Two formulations: one conditions on the same passages for the whole answer, the other
  can use "different passages per token".
- It set state of the art on three open-domain QA tasks and beat parametric-only seq2seq
  baselines on generation quality.
- This is the "naive" reference point: retrieval happens once, and nothing checks whether
  the passages were any good.

### Source 2: Gao et al., RAG for LLMs: A Survey (2023)
**URL:** https://arxiv.org/abs/2312.10997
- The survey names the progression "Naive RAG, the Advanced RAG, and the Modular RAG".
- Naive: index, retrieve, generate in a fixed chain. Advanced: pre-retrieval and
  post-retrieval improvements (query transforms, reranking, chunking). Modular: mix and
  match modules, including iterative retrieval.
- This is the taxonomy the lineage on this page follows; it is also evidence that the
  community treats "advanced RAG" as a *stage*, not a product.

### Source 3: Ma et al., Query Rewriting for Retrieval-Augmented LLMs (2023)
**URL:** https://arxiv.org/abs/2305.14283 (EMNLP 2023)
- Replaces retrieve-then-read with **Rewrite-Retrieve-Read**: "there is inevitably a gap
  between the input text and the needed knowledge in retrieval".
- The rewriter can be a prompted LLM, or a small trainable model tuned with RL from the
  reader's feedback.
- Query transformation is the cheapest advanced-RAG lever: one extra call before search.

### Source 4: Gao et al., Precise Zero-Shot Dense Retrieval (HyDE) (2022)
**URL:** https://arxiv.org/abs/2212.10496
- HyDE: given a query, "zero-shot instructs an instruction-following language model to
  generate a hypothetical document", then encodes that document with a contrastive encoder
  and uses the vector to retrieve real documents.
- The trick is space alignment: questions and answers do not look alike, but the
  hypothetical answer looks like the corpus.
- The encoder "filters out the incorrect details" of the hallucinated document, so the
  fake answer does not need to be true to be useful.

### Source 5: Zheng et al., Take a Step Back (2023)
**URL:** https://arxiv.org/abs/2310.06117 (ICLR 2024)
- Step-back prompting makes the model "derive high-level concepts and first principles
  from instances containing specific details", then reason from those.
- Reported gains: +7% and +11% on MMLU Physics and Chemistry for PaLM-2L, +27% on
  TimeQA, +7% on MuSiQue.
- For RAG, the abstracted question is the retrieval query; the original question is the
  one you answer.

### Source 6: Zhou et al., Least-to-Most Prompting (2022)
**URL:** https://arxiv.org/abs/2205.10625 (ICLR 2023)
- "Break down a complex problem into a series of simpler subproblems and then solve them
  in sequence", with each answer feeding the next.
- This is the decomposition half of multi-query decomposition: one hard query becomes a
  list of retrievable sub-queries.
- On SCAN, least-to-most reached at least 99% with 14 exemplars where chain-of-thought
  reached 16%.

### Source 7: Press et al., Self-Ask (2022)
**URL:** https://arxiv.org/abs/2210.03350 (Findings of EMNLP 2023)
- Defines the *compositionality gap*: models often answer every sub-question right yet
  fail the composed question, and the gap does not shrink with scale.
- Self-Ask has the model "explicitly ask itself (and answer) follow-up questions before
  answering the initial question".
- The structured follow-ups "easily plug in a search engine", which is exactly the
  multi-hop retrieval pattern used later by agentic RAG.

### Source 8: Trivedi et al., IRCoT (2022)
**URL:** https://arxiv.org/abs/2212.10509 (ACL 2023)
- Interleaves retrieval with chain-of-thought steps: "what to retrieve depends on what has
  already been derived, which in turn may depend on what was previously retrieved".
- With GPT-3 it improved retrieval by up to 21 points and QA by up to 15 points on
  HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC.
- The key design insight: the query for hop *n+1* is written from the partial reasoning,
  not from the original question.

### Source 9: Yao et al., ReAct (2022)
**URL:** https://arxiv.org/abs/2210.03629 (ICLR 2023)
- Interleaves reasoning traces and actions: reasoning updates the plan, actions query
  external sources such as a Wikipedia API.
- On HotpotQA and Fever, interacting with the API reduced hallucination and error
  propagation compared with chain-of-thought alone.
- This is the control loop that agentic RAG later wraps around a retriever: thought →
  action → observation → thought.

### Source 10: Asai et al., Self-RAG (2023)
**URL:** https://arxiv.org/abs/2310.11511 (ICLR 2024)
- Trains one LM to "adaptively retrieve passages on-demand" and to "generate and reflect
  on retrieved passages and its own generations using special tokens, called reflection
  tokens".
- The reflection tokens cover: whether to retrieve, whether a passage is relevant,
  whether the generation is supported by the passage, and whether the response is useful
  overall. The model is trained with a critic that labels data, then the generator learns
  to emit the tokens.
- At inference, tokens are controllable knobs: raise the retrieval threshold to retrieve
  less, or weight the "supported" token to trade fluency for citation precision.
- Their ablation: retrieving less hurt open-domain QA a lot (PopQA, 40% relative drop) but
  barely hurt fact verification (PubHealth, 2%) — adaptivity pays off unevenly by task.
- 7B and 13B versions beat ChatGPT and retrieval-augmented Llama2-chat on several tasks
  (the authors' claim, measured on six tasks).

### Source 11: Yan et al., Corrective RAG (CRAG) (2024)
**URL:** https://arxiv.org/abs/2401.15884
- A "lightweight retrieval evaluator" scores retrieved documents and returns a confidence
  degree; the confidence picks the action.
- Three actions: **correct** (documents look good → refine and use), **incorrect**
  (discard → web search as the fallback corpus), **ambiguous** (combine both).
- A "decompose-then-recompose algorithm" keeps the key strips of each document and drops
  the irrelevant rest before generation.
- It is plug-and-play: the same wrapper sits on top of different RAG pipelines. Evaluated
  on four datasets, short and long form.

### Source 12: Edge et al., GraphRAG (2024)
**URL:** https://arxiv.org/abs/2404.16130
- Targets the class of questions RAG is worst at: global, corpus-wide questions like
  "What are the main themes?", which are query-focused summarization, not retrieval.
- Two-stage LLM-built index: derive an entity knowledge graph from the documents, then
  "pregenerate community summaries for all groups of closely related entities".
- At query time, each community summary produces a partial answer, and the partial answers
  are summarized again into the final answer.
- On global sensemaking questions over ~1M-token datasets, better comprehensiveness and
  diversity than conventional RAG (the paper's evaluation).
- Microsoft's docs add the practical shape: TextUnits → entities, relationships and claims
  → Leiden hierarchical clustering → bottom-up community summaries; query modes are
  Global, Local, DRIFT and Basic.

### Source 13: Peng et al., Graph RAG: A Survey (2024)
**URL:** https://arxiv.org/abs/2408.08921
- Formalizes GraphRAG as three stages: **graph-based indexing**, **graph-guided
  retrieval**, **graph-enhanced generation**.
- Motivation: relations among entities are structure that flat chunk retrieval throws
  away, so graph-aware retrieval is "more precise and comprehensive".
- The survey is the map of the design space (graph source, retrieval strategy, generator).

### Source 14: Guo et al., LightRAG (2024)
**URL:** https://arxiv.org/abs/2410.05779
- Keeps GraphRAG's graph-plus-vector idea but adds "dual-level retrieval" (low-level
  entities and high-level themes) and an incremental update algorithm, so new documents do
  not force a full re-index.
- Positioned as "simple and fast": the GraphRAG critique it answers is indexing and update
  cost, not answer quality.

### Source 15: Jeong et al., Adaptive-RAG (2024)
**URL:** https://arxiv.org/abs/2403.14403 (NAACL 2024)
- A classifier, "a smaller LM trained to predict the complexity level of incoming
  queries", routes each question to one of three strategies: no retrieval, single-step
  retrieval, or iterative multi-step retrieval.
- Labels are collected automatically from model outcomes and dataset biases, so the
  router is cheap to train.
- This is the "router sends simple queries down the cheap pipeline" half of the 2025–26
  pattern: most queries do not need the expensive loop.

### Source 16: Singh et al., Agentic RAG: A Survey (2025)
**URL:** https://arxiv.org/abs/2501.09136
- Traditional RAG is "constrained by static workflows"; Agentic RAG embeds agents that use
  "reflection, planning, tool use, and multi-agent collaboration" to manage retrieval.
- Taxonomizes architectures by agent cardinality, control structure, autonomy and
  knowledge representation.
- Open challenges named in the abstract: evaluation, coordination, memory management,
  efficiency, governance. Flexibility is real; predictability and cost are the price.

### Source 17: Chen et al., MuRAG (2022)
**URL:** https://arxiv.org/abs/2210.02928 (EMNLP 2022)
- Multimodal RAG: retrieves from "an external non-parametric multimodal memory" of images
  and text, instead of text only.
- Pretrained on image-text and text-only corpora with a joint contrastive and generative
  loss; evaluated on WebQA and MultimodalQA.
- Reported 10–20% absolute gains over prior models in distractor and full-wiki settings.

### Source 18: Faysse et al., ColPali (2024)
**URL:** https://arxiv.org/abs/2407.01449 (ICLR 2025)
- Embeds *images of document pages* directly with a vision-language model and matches with
  late interaction (multi-vector), skipping brittle text extraction for visually rich PDFs.
- Introduces ViDoRe, a page-level visual document retrieval benchmark.
- Outperforms text-extraction pipelines while being simpler and end-to-end trainable.
- This is the modern multimodal-RAG retrieval layer: retrieve the page image, let the VLM
  read it.

## The single fact

**The RAG lineage is the story of moving one decision at a time from the pipeline into
the model: first *what to search* (query transformation), then *whether the evidence is
good* (Self-RAG, CRAG), then *what structure to search* (GraphRAG), and finally *whether
to search at all and how many times* (adaptive / agentic RAG) — each step buying
robustness with extra LLM calls.**

## What is still missing

- Search was unavailable in this environment (Firecrawl limit), so sources were read
  directly from arXiv, Microsoft's GraphRAG docs and the Self-RAG project page. Each
  headline claim above comes from the paper's own abstract or docs page; benchmark numbers
  were not re-run.
- CRAG's exact evaluator model and the precise Self-RAG token names are in the papers' full
  text, not their abstracts; the report states only what the abstracts confirm.
- GraphRAG's indexing cost in dollars is workload-dependent and not quoted here.
- Multimodal RAG beyond image+text retrieval (video, audio, tables as images) is only
  sketched by MuRAG and ColPali.

## Next targets

- Full text of Self-RAG and CRAG for the token set and evaluator details.
- GraphRAG's evaluation notebooks (comprehensiveness vs diversity metrics) to see how
  much of the win is summarization rather than graph structure.
- Agentic RAG routing and evaluation benchmarks for 2025–26, once search works.
- Multimodal RAG surveys for 2025–26.

## Source list

1. https://arxiv.org/abs/2005.11401 — Lewis et al., RAG (NeurIPS 2020)
2. https://arxiv.org/abs/2312.10997 — Gao et al., RAG survey (Naive/Advanced/Modular)
3. https://arxiv.org/abs/2305.14283 — Ma et al., Rewrite-Retrieve-Read (EMNLP 2023)
4. https://arxiv.org/abs/2212.10496 — Gao et al., HyDE
5. https://arxiv.org/abs/2310.06117 — Zheng et al., Step-Back (ICLR 2024)
6. https://arxiv.org/abs/2205.10625 — Zhou et al., Least-to-Most (ICLR 2023)
7. https://arxiv.org/abs/2210.03350 — Press et al., Self-Ask (Findings EMNLP 2023)
8. https://arxiv.org/abs/2212.10509 — Trivedi et al., IRCoT (ACL 2023)
9. https://arxiv.org/abs/2210.03629 — Yao et al., ReAct (ICLR 2023)
10. https://arxiv.org/abs/2310.11511 — Asai et al., Self-RAG (ICLR 2024)
11. https://arxiv.org/abs/2401.15884 — Yan et al., CRAG
12. https://arxiv.org/abs/2404.16130 — Edge et al., GraphRAG
13. https://arxiv.org/abs/2408.08921 — Peng et al., Graph RAG survey
14. https://arxiv.org/abs/2410.05779 — Guo et al., LightRAG
15. https://arxiv.org/abs/2403.14403 — Jeong et al., Adaptive-RAG (NAACL 2024)
16. https://arxiv.org/abs/2501.09136 — Singh et al., Agentic RAG survey
17. https://arxiv.org/abs/2210.02928 — Chen et al., MuRAG (EMNLP 2022)
18. https://arxiv.org/abs/2407.01449 — Faysse et al., ColPali (ICLR 2025)
19. https://microsoft.github.io/graphrag/ — Microsoft GraphRAG docs
20. https://selfrag.github.io/ — Self-RAG project page
