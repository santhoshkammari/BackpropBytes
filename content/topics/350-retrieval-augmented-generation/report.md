# 350 — Retrieval-augmented generation

**Part:** 09 Large Language Models > Building With LLMs — Prompting, Structured Output, Context & RAG > Retrieval-augmented generation
**Status:** done
**Started:** 2026-12-20
**Method:** syllabus outline → primary papers and docs → notes → report

## Idea

A language model answers from its weights. Retrieval-augmented generation (RAG) adds one step before the answer: look up relevant text in an external corpus, put it in the prompt, and let the model read it. The model stops guessing from memory and starts quoting a source it was just given. Lewis et al. named the pattern in 2020 and framed it as combining **parametric memory** (what the weights store) with **non-parametric memory** (an index you can update, inspect and cite) (https://arxiv.org/abs/2005.11401).

The rest of the topic is engineering that one idea: how to cut documents, how to find the right pieces fast, how to rank them, and how to tell whether any of it worked.

## Why parametric memory fails

Three limits show up in every company assistant:

- **Hallucination.** Ask about a parental-leave policy and the model writes a confident, detailed answer that sounds like the handbook. It never read the handbook. It has no clean "I don't know"; it always produces something.
- **Knowledge cutoff.** The world moved after training stopped. Last Tuesday's deployment change is invisible to the weights.
- **Private and rare data.** HR pages, internal runbooks, customer tickets: none of it was in the training set. A bigger model does not fix this.

All three have the same root: knowledge is compressed into parameters, and parameters are expensive to update and impossible to cite. REALM made the modularity argument early: a latent retriever over Wikipedia is trained jointly with the language model, which keeps knowledge in an inspectable index instead of only in weights (Guu et al. 2020: https://arxiv.org/abs/2002.08909). RETRO pushed the same idea to a 2 trillion token database and matched GPT-3 and Jurassic-1 on the Pile with 25× fewer parameters (Borgeaud et al. 2022: https://arxiv.org/abs/2112.04426). The RAG paper itself combined a pre-trained seq2seq generator with a dense Wikipedia index and set state of the art on three open-domain QA tasks, with two formulations: RAG-Sequence conditions on the same passages for the whole answer, RAG-Token can use different passages per token (https://arxiv.org/abs/2005.11401).

RAG is not a truth machine. It only helps if the retrieved text is right and the model actually uses it; an experience report across three domains concludes that RAG validation is only feasible during operation and that robustness evolves rather than being designed in at the start (Barnett et al. 2024: https://arxiv.org/abs/2401.05856).

## The naive pipeline, end to end

Two pipelines share one index.

**Offline (indexing), runs once and then on document change:**

```text
documents → parse to text → chunk → embed each chunk → vector index + metadata
```

**Online (querying), runs per question:**

```text
question → embed with the same model → top-k search → (rerank) → prompt(context + question) → answer + citations
```

```python
# offline
chunks = [c for doc in load_documents("./docs") for c in split(doc, size=512, overlap=50)]
index.add(embed([c.text for c in chunks]), metadata=[c.meta for c in chunks])

# online
hits = index.search(embed(question), k=5)
answer = llm(f"Answer from the context.\n{format(hits)}\n\nQ: {question}")
```

Dense passage retrieval made the online half practical. DPR trains a simple dual encoder on question-passage pairs and beats a strong Lucene-BM25 system by 9 to 19 points absolute in top-20 passage accuracy, which then lifts end-to-end QA (Karpukhin et al. 2020: https://arxiv.org/abs/2004.04906). Fusion-in-Decoder showed the generator side: feeding more retrieved passages keeps improving open-domain QA, because the model aggregates evidence across them (Izacard & Grave 2021: https://arxiv.org/abs/2007.01282).

### Embeddings as semantic coordinates

An embedding is a vector of numbers standing for meaning. Text with similar meaning lands nearby, so "What is our parental leave policy?" and "How many weeks of leave do new parents get?" can be close even with no shared words. Proximity is usually cosine similarity: 1 means the same direction, 0 unrelated, negative opposite. Sentence-BERT made this cheap enough to be standard by fine-tuning BERT-style encoders into a bi-encoder that produces sentence vectors directly (Reimers & Gurevych 2019: https://arxiv.org/abs/1908.10084); MTEB is the benchmark that now compares them across task types (Muennighoff et al. 2022: https://arxiv.org/abs/2210.07316).

Rules that matter in practice: use the same model for queries and documents, normalize vectors if the index uses inner product, and remember that cosine ranks neighbours, it does not decide relevance. A chunk can be semantically close and still not answer the question.

### Chunking: the art of slicing documents

You cannot embed a 50-page handbook as one vector: embeddings have token limits, and a single vector over everything becomes a vague average that matches nothing strongly. So you cut the document into focused pieces, and each piece gets its own vector.

- **Fixed-size** with overlap is fast and deterministic, but cuts ignore meaning; a boundary can land between "submit Form PL-7 to HR" and "at least 30 days before".
- **Recursive character splitting** tries paragraph breaks first, then sentences, then words. It respects structure and is the common default.
- **Semantic chunking** embeds consecutive sentences and cuts where similarity drops, so boundaries follow topic shifts. Better boundaries, slower and more complex.
- **Parent-document retrieval** keeps both levels: embed small chunks for precise matching, but send the larger parent section to the LLM.
- **RAPTOR** goes further and builds a tree of recursively summarized clusters, so retrieval can pick a leaf or a summary at the right abstraction level (Sarthi et al. 2024: https://arxiv.org/abs/2401.18059).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One nine-line passage cut three ways. Fixed 200-token chunks split the Form PL-7 instruction from its 30-day deadline. Recursive splitting follows paragraph breaks into three chunks. Semantic chunking keeps all six parental-leave lines together and splits before Return to Work.">
<text class="h" x="14" y="20">One passage, three cuts</text>
<text class="s m" x="14" y="40">line</text>
<text class="s" x="272" y="32" text-anchor="middle">fixed</text>
<text class="s m" x="272" y="47" text-anchor="middle">200 tok</text>
<text class="s" x="352" y="32" text-anchor="middle">recursive</text>
<text class="s m" x="352" y="47" text-anchor="middle">¶ breaks</text>
<text class="s" x="432" y="32" text-anchor="middle">semantic</text>
<text class="s m" x="432" y="47" text-anchor="middle">topic shift</text>
<text class="s mono ac" x="14" y="64"># Parental Leave Policy</text>
<text class="s mono" x="14" y="88">16 weeks paid leave</text>
<text class="s mono" x="14" y="112">or two blocks</text>
<text class="s mono" x="14" y="136">Form PL-7 to HR</text>
<text class="s mono" x="14" y="160">30 days ahead</text>
<text class="s mono" x="14" y="184">case by case</text>
<text class="s mono ac" x="14" y="208"># Return to Work</text>
<text class="s mono" x="14" y="232">flexible 8 weeks</text>
<text class="s mono" x="14" y="256">ask manager + HR</text>
<rect class="bxw" x="240" y="52" width="64" height="96" rx="4"/><text class="s" x="272" y="104" text-anchor="middle">1</text>
<rect class="bxw" x="240" y="148" width="64" height="120" rx="4"/><text class="s" x="272" y="212" text-anchor="middle">2</text>
<path class="lw dash" d="M228,146 H316"/>
<rect class="bx" x="320" y="52" width="64" height="72" rx="4"/><text class="s" x="352" y="92" text-anchor="middle">1</text>
<rect class="bx" x="320" y="124" width="64" height="72" rx="4"/><text class="s" x="352" y="164" text-anchor="middle">2</text>
<rect class="bx" x="320" y="196" width="64" height="72" rx="4"/><text class="s" x="352" y="236" text-anchor="middle">3</text>
<rect class="bxo" x="400" y="52" width="64" height="144" rx="4"/><text class="s" x="432" y="128" text-anchor="middle">1</text>
<rect class="bxo" x="400" y="196" width="64" height="72" rx="4"/><text class="s" x="432" y="236" text-anchor="middle">2</text>
<text class="s wa" x="14" y="280">fixed: the cut splits "PL-7" from "30 days"</text>
<text class="s ok" x="14" y="296">semantic: each topic stays whole</text>
</svg>
<figcaption>The same nine lines grouped into chunks; only the semantic cut keeps the leave policy together.</figcaption>
</figure>

The tension never fully disappears. Small chunks retrieve precisely but lose context; large chunks keep context but dilute the vector. The reliable fix is to inspect what actually gets retrieved and adjust, or to keep small chunks for matching and their parent for generation.

### Vector search and the nearest neighbor problem

Once chunks are vectors, a query needs the chunks closest to it. Exact search compares the query against every vector: with 10 million chunks and 1 microsecond per comparison that is 10 seconds per question, which is not interactive. The answer is **approximate nearest neighbor (ANN)** search.

**HNSW** (hierarchical navigable small world) is the dominant graph index. It builds layered proximity graphs: sparse upper layers act like express lanes, and the search hops greedily toward the query, drops a layer, and repeats. The paper shows logarithmic complexity scaling (Malkov & Yashunin 2018: https://arxiv.org/abs/1603.09320). It is approximate by design, trading a little recall for a large speed win. Knobs are the graph degree `M` and build-time candidate list `ef_construction`, plus query-time `ef_search`; pgvector ships defaults `m=16`, `ef_construction=64`, `hnsw.ef_search=40`, and says higher values buy recall at the cost of speed (https://github.com/pgvector/pgvector).

Alternatives worth knowing:

- **IVF** clusters vectors into lists and searches only the nearest `nprobe` lists; **product quantization** compresses each vector into a short code, trading accuracy for memory. FAISS popularized both and scales to billions of vectors (Johnson et al. 2019: https://arxiv.org/abs/1702.08734).
- **Vector databases** wrap an index with metadata filters, persistence and replication. pgvector adds vectors to Postgres (and defaults to exact search until you add an index), Qdrant pairs a filterable HNSW with payload indexes and BM25 full-text search (https://qdrant.tech/documentation/), and Pinecone, Weaviate and Chroma cover managed, self-hosted and prototyping niches respectively.
- Filtering changes the problem: post-filtering after ANN can return too few results, pre-filtering can break graph navigation. Check how your database executes `WHERE` before blaming the embeddings.

## Where naive RAG breaks down

The prototype works, then users arrive:

1. **Vocabulary mismatch.** "How do I revert a deploy?" against a runbook that says "roll back". Dense retrieval handles that, but "PL-7" is not a meaning, it is an identifier; embeddings have no reason to know it. Keyword search finds it instantly.
2. **Wrong chunk, confidently served.** Chunks about flexible return-to-work outrank the leave-splitting policy because both are about parental leave. High cosine, wrong fact.
3. **Multi-hop questions.** "If I take leave and then request a flexible return, how long can I be on a modified schedule?" needs two sections; no single chunk contains the answer.
4. **Ambiguous queries.** "What are the policies?" is too vague to disambiguate; retrieval returns a random assortment.

Each failure has a matching fix, and the fixes stack: hybrid retrieval (1), reranking (2), multi-hop or graph retrieval (3), query rewriting (4). The experience report above adds the meta-lesson: expect failures you cannot see in a demo, and evaluate in production (https://arxiv.org/abs/2401.05856).

### Hybrid retrieval: sparse meets dense

Run both retrievers and fuse their ranked lists.

**BM25** is the classic lexical scorer: sum over query terms of IDF times a saturated term frequency, normalized by document length. It is exact about "PL-7" because the string matches, and it needs no model. Dense retrieval is the opposite: good at paraphrase, weak on rare identifiers. BEIR's 18-dataset study found BM25 to be a robust zero-shot baseline, while reranking and late interaction gave the best zero-shot effectiveness at much higher cost (Thakur et al. 2021: https://arxiv.org/abs/2104.08663).

**Reciprocal Rank Fusion (RRF)** combines lists without tuning score scales: for each document, sum `1 / (k + rank)` over the lists containing it, with `k` typically 60 (Cormack et al. 2009; Elasticsearch's RRF retriever defaults `rank_constant` to 60: https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html). A worked example with `k=60`:

```text
BM25 ranks:   chunk_42=1  chunk_17=2  chunk_91=3
dense ranks:  chunk_17=1  chunk_55=2  chunk_42=3

chunk_17: 1/62 + 1/61 = 0.0325   ← appears in both
chunk_42: 1/61 + 1/63 = 0.0323
chunk_55: 1/62       = 0.0161
chunk_91: 1/63       = 0.0159
```

Being mediocre in both lists beats being first in one: that is the point of fusion.

### Reranking with cross-encoders

Retrieval embeddings come from **bi-encoders**: query and document are encoded independently, which is what makes precomputation possible but also means the model never sees them together. A **cross-encoder** concatenates query and document and runs them through the transformer jointly, so it can attend across the pair and judge relevance far more accurately (Nogueira & Cho 2019: https://arxiv.org/abs/1901.04085).

It cannot precompute anything, so you never run it over the corpus. You run it over the top 20 to 50 candidates from a cheap retriever, then keep the best 5. That **retrieve-then-rerank** pattern typically costs 50 to 100 ms and is usually the cheapest accuracy gain in the whole pipeline.

### ColBERT and late interaction

ColBERT sits between the two. It keeps per-token embeddings for query and document, precomputes document tokens offline, and scores with **MaxSim**: for each query token take its maximum similarity against any document token, then sum. It retains fine-grained token matching while staying precomputable (Khattab & Zaharia 2020: https://arxiv.org/abs/2004.12832). The paper reports effectiveness competitive with BERT rankers while running two orders of magnitude faster with four orders of magnitude fewer FLOPs per query. Use it when you need both scale and accuracy; for a few thousand documents a cross-encoder reranker is simpler.

### Advanced query strategies

The query is often the weakest link: short, informal question versus long, formal document.

- **Query rewriting:** an LLM rewrites "what about the last CEO?" into a self-contained question, resolving pronouns and missing context.
- **HyDE:** generate a hypothetical *answer* document, embed that, and search with it. It moves the query into document space, so vocabulary and structure match (Gao et al. 2023: https://arxiv.org/abs/2212.10496).
- **Step-back:** ask a more general question first ("what is the leave policy?"), retrieve for it, and use the results to ground the specific question (Zheng et al. 2024: https://arxiv.org/abs/2310.06117).

Each costs one extra LLM call, so compose only the ones that pay for themselves.

### Multi-hop RAG

Step-back decomposes before retrieval. Multi-hop generalizes it into a loop: retrieve → read → decide whether you know enough → retrieve again with a follow-up query. The first hop reveals the gap ("policy applies to full-time employees" → now check whether contractors count). Bound the loop with a maximum hop count, and expect 2 to 4 seconds of extra latency per hop. IRCoT is the same idea with chain-of-thought guiding each retrieval step (Trivedi et al. 2023: https://arxiv.org/abs/2212.10509).

### GraphRAG: knowledge graphs meet retrieval

Vector search treats chunks as independent points; documents actually reference each other through entities. GraphRAG indexes an entity-relationship graph, clusters it into communities, and pre-generates a summary per community. Local questions use graph-informed retrieval; global questions ("what are the main themes across all HR policies?") are answered by summarizing community summaries, which top-k retrieval cannot do because the answer is not in any chunk (Edge et al. 2024: https://arxiv.org/abs/2404.16130). The cost is real: graph construction takes many LLM calls at index time, and the benefit is largest for global sensemaking, smaller for factoids.

### Agentic RAG

Instead of a fixed pipeline, let the model choose the retrieval action: search the vector store, run SQL, call a web API, retrieve again after reading. **Self-RAG** trains the model to emit reflection tokens that decide whether to retrieve and whether a passage supports the claim (Asai et al. 2024: https://arxiv.org/abs/2310.11511). **CRAG** adds a lightweight retrieval evaluator that scores retrieved documents and triggers corrective actions such as web search or decomposition when confidence is low (Yan et al. 2024: https://arxiv.org/abs/2401.15884). ReAct supplies the general reason-act loop (Yao et al. 2023: https://arxiv.org/abs/2210.03629). The trade is flexibility against predictability, debuggability and cost; add agency only where a fixed pipeline demonstrably fails.

### Fine-tuning embedding models

Off-the-shelf embeddings do not know internal acronyms. Contrastive fine-tuning fixes that: pull (query, relevant passage) pairs close and push everything else away. `MultipleNegativesRankingLoss` uses the other positives in a batch as negatives, so you get negatives for free (https://sbert.net/docs/package_reference/losses.html). Hard negatives, passages that are topically similar but wrong, matter most: the flexible-return chunk is the hard negative for "can I split my leave". LoRA keeps the adaptation cheap (Hu et al. 2022: https://arxiv.org/abs/2106.09685). Fine-tune only after measuring: if retrieval is not the bottleneck, a better base model from MTEB may beat a fine-tuned weaker one.

## Long-context windows vs RAG

If a model takes a million tokens, why retrieve? Sometimes you should just paste. But four things still bite:

- **Lost in the middle.** Models use information at the start and end of a long context much better than information in the middle, even explicitly long-context models (Liu et al. 2024: https://arxiv.org/abs/2307.03172). Retrieval decides *what* is in the window; stuffing everything does not.
- **Cost.** Token pricing is linear; a million-token prompt per question is orders of magnitude more expensive than five chunks.
- **Latency.** Long prompts delay the first token.
- **Scale.** Enterprise corpora are tens of millions of tokens; no window holds them.

Long context wins when the material is tightly interrelated (one contract, one codebase) and you need global structure. The emerging default is hybrid: retrieve to narrow, then give the model a generous context of the narrowed set.

## Evaluating RAG

RAGAS is the standard reference-free framework: it scores the pipeline without human labels by using an LLM as judge (Es et al. 2023: https://arxiv.org/abs/2309.15217). Four metrics, each aimed at one link:

- **Faithfulness** (context → answer): every claim in the answer is supported by the retrieved context. Claims supported / total claims.
- **Answer relevance** (answer → question): generate questions from the answer and compare them to the original; if the answer addresses the question, they match.
- **Context precision** (ranking): relevant chunks should be ranked above irrelevant ones. Mean precision@k over the retrieved list.
- **Context recall** (coverage): the retrieved context contains the claims of the reference answer.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="RAGAS puts one check on each link of the pipeline. Context precision checks question against retrieved context. Faithfulness checks retrieved context against answer. Answer relevancy checks answer against question. Context recall checks retrieved context against ground truth.">
<defs><marker id="p350ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p350eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="16">RAGAS: one check per link</text>
<rect class="bx" x="20" y="30" width="120" height="36" rx="5"/><text x="80" y="53" text-anchor="middle">question</text>
<rect class="bx" x="340" y="30" width="120" height="36" rx="5"/><text x="400" y="53" text-anchor="middle">answer</text>
<rect class="bxa" x="175" y="140" width="130" height="36" rx="5"/><text class="s" x="240" y="163" text-anchor="middle">retrieved context</text>
<rect class="bx" x="175" y="240" width="130" height="36" rx="5"/><text x="240" y="263" text-anchor="middle">ground truth</text>
<path class="la" d="M135,64 L178,138" marker-end="url(#p350ea)"/>
<path class="la" d="M302,140 L383,68" marker-end="url(#p350ea)"/>
<path class="ln dash" d="M142,48 H338" marker-start="url(#p350eb)" marker-end="url(#p350eb)"/>
<path class="ln dash" d="M240,176 V240" marker-start="url(#p350eb)" marker-end="url(#p350eb)"/>
<text class="s" x="152" y="112" text-anchor="end">context precision</text>
<text class="s" x="332" y="112">faithfulness</text>
<text class="s" x="240" y="64" text-anchor="middle">answer relevancy</text>
<text class="s" x="262" y="214">context recall</text>
<text class="s m" x="14" y="292">solid = data flow · dashed = check</text>
</svg>
<figcaption>Each metric isolates one link, so a low score tells you which part to fix.</figcaption>
</figure>

The diagnostic combinations are the useful part:

- High faithfulness, low context recall → the model is honest but retrieval is missing evidence. Fix chunking or embeddings.
- Low faithfulness, high context recall → the right evidence is there and the model still invents. Tighten the prompt or use a more instruction-following model.
- Low context precision → too much noise ranked high. Add a reranker or reduce k.

For the retrieval component alone, classic IR metrics are cheaper and faster to iterate on: **Recall@k** (is the right chunk in the top k?) and **MRR** (how high does it rank on average?). LLM-judged metrics for the end-to-end answer, IR metrics for the retriever, and a fixed evaluation set you rerun after every change.

## Production checklist

- **Parent-document retrieval** for the chunk-size dilemma: match on small chunks, generate from their parents.
- **Metadata filters** before vector search: tenant, date, section, language. Precision for free when the query has scope.
- **Citations** for every answer. Users need to verify, and you need to debug.
- **Feedback loops**: which answers were accepted, corrected or followed up on. That data becomes eval cases and embedding training pairs.
- **Debug retrieval before generation.** When an answer is bad, print the chunks. Ask whether *you* could answer from them. Usually the answer is no, and the fix is upstream.

## Recall

1. What three limits of parametric memory does RAG address?
2. Why is a cross-encoder more accurate than a bi-encoder, and where is it affordable?
3. How does RRF combine two ranked lists?
4. What does ColBERT's MaxSim compute?
5. Faithfulness is high but context recall is low. What is broken?
6. When is a long context a better choice than RAG?

<details><summary>Answers</summary>

1. Hallucination, stale knowledge after the training cutoff, and no access to private or rare data.
2. A cross-encoder reads query and document together, so it can attend across them; nothing can be precomputed, so it is only affordable on a small candidate set (top 20 to 50), not the corpus.
3. For each document, sum 1/(k + rank) over every list it appears in, k typically 60. Documents ranked well in both lists rise; documents in one list still get credit.
4. For each query token, the maximum similarity to any document token; then sum over query tokens. It scores token-level matches while document tokens stay precomputable.
5. The model is honest about what it reads, but retrieval is missing the evidence needed for the question: fix chunking, embeddings or the index.
6. When the material is one tightly interrelated document (a contract, a codebase), you need global structure rather than a factoid, and the corpus fits comfortably in the window.

</details>

## Sources

- Lewis et al., RAG, 2020: https://arxiv.org/abs/2005.11401
- Guu et al., REALM, 2020: https://arxiv.org/abs/2002.08909
- Borgeaud et al., RETRO, 2022: https://arxiv.org/abs/2112.04426
- Karpukhin et al., DPR, 2020: https://arxiv.org/abs/2004.04906
- Izacard & Grave, FiD, 2021: https://arxiv.org/abs/2007.01282
- Reimers & Gurevych, Sentence-BERT, 2019: https://arxiv.org/abs/1908.10084
- Muennighoff et al., MTEB, 2022: https://arxiv.org/abs/2210.07316
- Sarthi et al., RAPTOR, 2024: https://arxiv.org/abs/2401.18059
- Malkov & Yashunin, HNSW, 2018: https://arxiv.org/abs/1603.09320
- Johnson et al., FAISS, 2019: https://arxiv.org/abs/1702.08734
- pgvector: https://github.com/pgvector/pgvector
- Thakur et al., BEIR, 2021: https://arxiv.org/abs/2104.08663
- Cormack et al., RRF, 2009; Elasticsearch RRF docs: https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html
- Nogueira & Cho, Passage Re-ranking with BERT, 2019: https://arxiv.org/abs/1901.04085
- Khattab & Zaharia, ColBERT, 2020: https://arxiv.org/abs/2004.12832
- Gao et al., HyDE, 2023: https://arxiv.org/abs/2212.10496
- Zheng et al., Step-back, 2024: https://arxiv.org/abs/2310.06117
- Trivedi et al., IRCoT, 2023: https://arxiv.org/abs/2212.10509
- Edge et al., GraphRAG, 2024: https://arxiv.org/abs/2404.16130
- Asai et al., Self-RAG, 2024: https://arxiv.org/abs/2310.11511
- Yan et al., CRAG, 2024: https://arxiv.org/abs/2401.15884
- Yao et al., ReAct, 2023: https://arxiv.org/abs/2210.03629
- Hu et al., LoRA, 2022: https://arxiv.org/abs/2106.09685
- Liu et al., Lost in the Middle, 2024: https://arxiv.org/abs/2307.03172
- Es et al., RAGAS, 2023: https://arxiv.org/abs/2309.15217
- Barnett et al., Seven Failure Points, 2024: https://arxiv.org/abs/2401.05856

## Related on BackpropBytes
- [09 Large Language Models](../parts/09-large-language-models.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [RAG & Semantic Search](../notes/rag-semantic-search.html)
