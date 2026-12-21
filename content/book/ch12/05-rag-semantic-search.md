# RAG & Semantic Search

*Advanced RAG Patterns & Production Pipelines*

## Idea
An LLM only knows what is in its weights, so it guesses about private, new or rare facts. RAG looks up the right documents first and puts them in the prompt.
This section builds a RAG system step by step, from chunking and vector search to reranking, advanced patterns, evaluation and production.

## Picture
```mermaid
flowchart LR
    accTitle: RAG & Semantic Search
    accDescr: Flowchart: Offline pipeline; Documents; Chunking; Embeddings; Vector DB HNSW, FAISS; Online pipeline; ...
  subgraph OFF["Offline pipeline"]
    A["Documents"] --> B["Chunking"]
    B --> C["Embeddings"]
    C --> D["Vector DB<br/>HNSW, FAISS"]
  end
  subgraph ON["Online pipeline"]
    Q["User query<br/>rewrite, HyDE, step-back"] --> R["Hybrid search<br/>BM25 + dense, RRF"]
    R --> S["Rerank<br/>cross-encoder"]
    S --> T["Prompt with context"]
    T --> U["LLM answer with sources"]
  end
  D --> R
  U --> V["Evaluate<br/>RAGAS metrics"]
```

Naive RAG pipeline—chunk documents, embed them, search vectors, paste results into prompt—easy build. Making it work on messy real-world documents—internal wikis, engineering runbooks, product specs full of tables and acronyms—different problem. Here dive.

**Retrieval-Augmented Generation (RAG)** came from Lewis et al. at Meta in 2020. Retrieval component plus sequence-to-sequence generator. Core idea: stop relying on LLM training memory; fetch relevant documents at inference time and feed them into prompt. By 2024, RAG became most deployed production architecture pattern for LLM systems, from customer support bots to internal search tools to coding assistants.

## Why Parametric Memory Fails

To understand why RAG matters, feel pain of not having it.

Imagine company knowledge assistant called **AskIntern**. Employees type questions like “What’s our parental leave policy?” or “How do I roll back a deployment in staging?” and AskIntern answers. First instinct: use large language model—GPT-4, Claude, Llama. Model knows lot. Maybe enough.

It doesn’t. Reasons fundamental. Scaling up won’t fix them.

First problem: **hallucination**. Ask about company parental leave policy and model generates confident, detailed, fictional answer. Sounds like employee handbook. It didn’t read handbook. Model has no real “I don’t know”; it always produces *something*, and that something often looks like truth.

Second problem: **knowledge cutoff**. Model’s world understanding froze when training ended. Engineering team changed deployment process last Tuesday. Model still believes old system. Fine-tuning to update knowledge is expensive, slow, and adds hallucination risk—model “sort of remembers” instead of reading source.

Third problem: **private data**. HR policies, Confluence pages, Slack threads, proprietary runbooks—none of that was in training set. Model literally cannot answer questions about domain-specific data, no matter how large model gets.

Same root cause. LLM stores what it knows inside weights—researchers call this **parametric memory**. Like answering every question from memory alone, never looking anything up. For general knowledge, maybe close. For specific document you read last month, guessing.

RAG says: stop guessing. Look it up first. Before model generates answer, retrieve relevant documents from external knowledge base and inject them into prompt. Now LLM reads source material instead of guessing from parametric memory. This is **non-parametric memory**—knowledge outside model, updatable anytime, citable, verifiable.

Best analogy: librarian. You ask question. Bad librarian answers from memory. Good librarian says “hold on,” walks into stacks, pulls three relevant books, reads passages, answers. RAG turns LLM into good librarian. Analogy keeps working as architecture gets more sophisticated.

## Embeddings as Semantic Coordinates

If RAG’s big idea is “look up relevant documents before answering,” we need way to define “relevant.” For that, we need embeddings.

An **embedding** is vector—list of numbers—representing meaning of text. Not words themselves, but what words *mean*. Sentence “What is our parental leave policy?” and “How many weeks of leave do new parents get?” use different words, but embedding model maps them to nearly identical vectors because *intent* is same.

Think of embeddings as **GPS coordinates in meaning-space**. Every text gets location. Similar meanings land nearby. Unrelated topics land far apart. Spatial metaphor, yes. Also literal math. Embedding models like `text-embedding-3-small` from OpenAI or `all-MiniLM-L6-v2` from sentence-transformers produce vectors with hundreds of dimensions (768 or 1536 common). Each dimension captures some facet of meaning, and distance between two vectors tells semantic similarity.

Make this concrete with AskIntern example. Suppose company knowledge base has three documents:

```text
Doc A: "New parents receive 16 weeks of paid parental leave..."
Doc B: "To roll back a staging deployment, run: kubectl rollout undo..."
Doc C: "Our Q3 revenue exceeded projections by 12%..."
```

Run each through embedding model, get three vectors. Actual numbers mean little to humans; *distances* matter. If someone asks “What’s our parental leave policy?” query embedding lands near Doc A and far from Doc B and Doc C. We measure distance with **cosine similarity**—cosine of angle between two vectors. 1.0 means identical direction (identical meaning). Zero means orthogonal (unrelated). Negative means opposite.

<figure class="dg">
<svg viewBox="0 0 500 260" role="img" aria-label="Embedding space drawn in 2D: the query vector points almost the same way as Doc A about leave, while Doc B about rollback and Doc C about revenue point far away."><title>Embedding space drawn in 2D: the query vector points almost the same way as Doc A about leave, while Doc B about rollback and Doc C about revenue point far away.</title><desc>The leave question points almost the same way as the leave document, so their cosine is high; the other documents point away.</desc>
<defs><marker id="b1205ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1205bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1205bc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Meaning-space (2 of 768+ dims)</text>
<path class="gr" d="M60,220 H330 M60,220 V36"/>
<path class="ln" d="M60,220 L91,43" marker-end="url(#b1205ba)"/>
<text class="s" x="99" y="46">Doc C: revenue</text>
<path class="ln" d="M60,220 L218,192" marker-end="url(#b1205ba)"/>
<text class="s" x="224" y="196">Doc B: rollback</text>
<path class="lo" d="M60,220 L198,104" marker-end="url(#b1205bc)"/>
<text class="s ok" x="206" y="110">Doc A: leave</text>
<path class="la" d="M60,220 L183,86" marker-end="url(#b1205bb)"/>
<text class="s ac" x="160" y="76">query</text>
<text class="s m" x="66" y="242">origin</text>
<line class="gr" x1="345" y1="30" x2="345" y2="245"/>
<text class="h" x="356" y="48">cosine</text>
<text class="s" x="356" y="74">cos 1.0 = same</text>
<text class="s" x="356" y="96">cos 0 = unrelated</text>
<text class="s" x="356" y="118">cos &lt; 0 = opposite</text>
<text class="s ok" x="356" y="152">query vs Doc A:</text>
<text class="s ok" x="356" y="170">small angle,</text>
<text class="s ok" x="356" y="188">high cosine</text>
<text class="s m" x="356" y="222">compare angles,</text>
<text class="s m" x="356" y="240">not words</text>
</svg>
<figcaption>The leave question points almost the same way as the leave document, so their cosine is high; the other documents point away.</figcaption>
</figure>

Foundation of semantic search: convert text to vectors, then find vectors closest to query. No keyword matching required. Query “maternity leave duration” finds Doc A even though word “maternity” never appears in it. That is embedding power over BM25 keyword search—and, later, weakness. Keyword search still has role.

## Chunking — The Art of Slicing Documents

First sharp edge: chunking. You have 50-page employee handbook. You can’t embed whole thing as one vector—embedding models have token limits (typically 512 tokens for older models, 8192 for newer ones), and even if you could, resulting vector would be vague average of all topics inside. Question about parental leave would match weakly because handbook also covers expense reports, dress codes, and office hours. Signal drowns in noise.

So you **chunk** it. Split document into smaller pieces, each focused enough for embedding to capture specific topic. Each chunk gets own vector. Now parental-leave query can find specific paragraphs.

Question that haunted me early: how big should chunks be? No universal answer. Trial and error taught this.

Walk through three chunking strategies with concrete example. Imagine employee handbook has this passage:

```markdown
# Parental Leave Policy

New parents receive 16 weeks of paid parental leave, beginning
on the date of birth or adoption. Leave may be taken consecutively
or split into two blocks within the first year.

To request leave, submit Form PL-7 to HR at least 30 days before
your expected start date. Emergency situations are handled on a
case-by-case basis.

# Return to Work

Upon returning, employees may request a flexible schedule for
up to 8 weeks. Contact your manager and HR to arrange this.
```

First approach: **fixed-size chunking**. Pick token count—say 200 tokens—and split at boundary. Fast. Deterministic. But split might land between “submit Form PL-7 to HR” and “at least 30 days before your expected start date.” Now neither chunk contains complete instruction. Fix: add **overlap**. Each chunk includes last 50 tokens of previous chunk, so context bleeds across boundary. Helps, but still bandage. Splitting has no awareness of meaning.

Second approach: **recursive character splitting**. LangChain’s `RecursiveCharacterTextSplitter` does this. It tries paragraph breaks first. If chunks stay too large, it splits on sentences. Still too large, on words. This respects document structure better than fixed-size and is most common approach in practice.

Third approach: **semantic chunking**. Do not split by character count or structure. Embed consecutive sentences and split when embedding similarity between adjacent sentences drops below threshold. Idea: if consecutive sentences have very different embeddings, topic probably changed, so boundary is natural. Most sophisticated approach. Often best results. Also slower and more complex to implement.

For handbook example, semantic chunking keeps parental leave section together and splits cleanly before “Return to Work.” Exactly what we want. Fixed-size chunking might butcher it.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The handbook passage as nine lines, and how three chunking methods group them. Fixed-size cuts between the Form PL-7 line and the 30-day line. Recursive splits at paragraph breaks. Semantic keeps all of parental leave together and splits before Return to Work."><title>The handbook passage as nine lines, and how three chunking methods group them. Fixed-size cuts between the Form PL-7 line and the 30-day line. Recursive splits at paragraph breaks. Semantic keeps all of parental leave together and splits before Return to Work.</title><desc>Each column groups the same nine lines into chunks; only the semantic split follows the topics.</desc>
<text class="h" x="14" y="22">One passage, three ways to cut</text>
<text class="s m" x="14" y="50">passage line</text>
<text class="s" x="248" y="44" text-anchor="middle">fixed</text>
<text class="s m" x="248" y="60" text-anchor="middle">200 tok</text>
<text class="s" x="338" y="44" text-anchor="middle">recursive</text>
<text class="s m" x="338" y="60" text-anchor="middle">¶ breaks</text>
<text class="s" x="428" y="44" text-anchor="middle">semantic</text>
<text class="s m" x="428" y="60" text-anchor="middle">topic shift</text>
<text class="s mono ac" x="14" y="88"># Parental Leave Policy</text>
<text class="s mono" x="14" y="112">16 weeks paid leave</text>
<text class="s mono" x="14" y="136">consecutive or 2 blocks</text>
<text class="s mono" x="14" y="160">submit Form PL-7 to HR</text>
<text class="s mono" x="14" y="184">at least 30 days before</text>
<text class="s mono" x="14" y="208">emergency: case by case</text>
<text class="s mono ac" x="14" y="232"># Return to Work</text>
<text class="s mono" x="14" y="256">flex schedule, 8 weeks</text>
<text class="s mono" x="14" y="280">contact manager and HR</text>
<rect class="bxw" x="212" y="72" width="72" height="94" rx="4"/><text class="s" x="248" y="123" text-anchor="middle">1</text>
<rect class="bxw" x="212" y="170" width="72" height="118" rx="4"/><text class="s" x="248" y="233" text-anchor="middle">2</text>
<path class="lw dash" d="M196,168 H292"/>
<rect class="bx" x="302" y="72" width="72" height="70" rx="4"/><text class="s" x="338" y="111" text-anchor="middle">1</text>
<rect class="bx" x="302" y="146" width="72" height="70" rx="4"/><text class="s" x="338" y="185" text-anchor="middle">2</text>
<rect class="bx" x="302" y="220" width="72" height="68" rx="4"/><text class="s" x="338" y="258" text-anchor="middle">3</text>
<rect class="bxo" x="392" y="72" width="72" height="144" rx="4"/><text class="s" x="428" y="148" text-anchor="middle">1</text>
<rect class="bxo" x="392" y="220" width="72" height="68" rx="4"/><text class="s" x="428" y="258" text-anchor="middle">2</text>
<text class="s wa" x="14" y="312">fixed: the cut splits "PL-7" from "30 days"</text>
<text class="s ok" x="14" y="332">semantic: leave stays whole, cut before Return</text>
</svg>
<figcaption>Each column groups the same nine lines into chunks; only the semantic split follows the topics.</figcaption>
</figure>

Tension never fully resolves. Smaller chunks give precise retrieval—you find exact paragraph. But they lose context. Chunk that says “Leave may be taken consecutively or split into two blocks” is useless without knowing *which* leave we’re talking about. Larger chunks preserve context but dilute embedding. I still get chunk size wrong on new projects, and only reliable fix is to inspect what gets retrieved and adjust. More elegant solution—parent document retrieval—comes later.

## Vector Search and the Nearest Neighbor Problem

Now chunks are vectors. Query is vector. Need chunks whose vectors sit closest to query vector. In AskIntern example with three documents, trivial—compute three cosine similarities and pick highest. Real knowledge bases have millions of chunks. Computing similarity against every chunk is too slow for interactive use. If each comparison takes 1 microsecond and you have 10 million chunks, that’s 10 seconds per query. Unacceptable.

This is **approximate nearest neighbor (ANN)** problem. Rich literature here. Most popular production algorithm is **HNSW**—Hierarchical Navigable Small World graphs. Intuition: social network. Everyone connects to few friends, and friends-of-friends form navigable web. To find someone, don’t check everyone—start at random node, hop to neighbor most similar to target, keep hopping. Higher-level “express lanes” let you skip across graph fast, then lower layers add precision. HNSW doesn’t guarantee absolute nearest neighbor, but in practice finds one that’s 95%+ as good in fraction of time.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Brute force checks 10 million chunks at 1 microsecond each, 10 seconds per query. HNSW enters at a sparse top layer, hops greedily toward the query, drops to denser layers, and ends near the query in the bottom layer."><title>Brute force checks 10 million chunks at 1 microsecond each, 10 seconds per query. HNSW enters at a sparse top layer, hops greedily toward the query, drops to denser layers, and ends near the query in the bottom layer.</title><desc>HNSW uses sparse upper layers as express lanes, then walks the dense bottom layer to a near neighbor.</desc>
<defs><marker id="b1205da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="14" y="10" width="452" height="30" rx="5"/>
<text class="s" x="240" y="30" text-anchor="middle">brute force: 10M chunks × 1 µs = 10 s per query</text>
<rect class="bx" x="14" y="54" width="452" height="62" rx="5"/>
<rect class="bx" x="14" y="128" width="452" height="62" rx="5"/>
<rect class="bx" x="14" y="202" width="452" height="62" rx="5"/>
<text x="22" y="80">layer 2</text><text class="s m" x="22" y="100">few nodes</text>
<text x="22" y="154">layer 1</text><text class="s m" x="22" y="174">more nodes</text>
<text x="22" y="228">layer 0</text><text class="s m" x="22" y="248">all chunks</text>
<path class="ln" d="M130,85 H300 M300,85 H430"/>
<path class="ln" d="M130,159 H210 M210,159 H300 M300,159 H370 M370,159 H430"/>
<path class="ln" d="M130,233 H450"/>
<circle class="fm" cx="300" cy="85" r="5"/><circle class="fm" cx="430" cy="85" r="5"/>
<circle class="fm" cx="130" cy="159" r="5"/><circle class="fm" cx="210" cy="159" r="5"/><circle class="fm" cx="300" cy="159" r="5"/><circle class="fm" cx="430" cy="159" r="5"/>
<circle class="fm" cx="130" cy="233" r="5"/><circle class="fm" cx="160" cy="233" r="5"/><circle class="fm" cx="190" cy="233" r="5"/><circle class="fm" cx="220" cy="233" r="5"/><circle class="fm" cx="250" cy="233" r="5"/><circle class="fm" cx="280" cy="233" r="5"/><circle class="fm" cx="310" cy="233" r="5"/><circle class="fm" cx="370" cy="233" r="5"/><circle class="fm" cx="400" cy="233" r="5"/><circle class="fm" cx="425" cy="233" r="5"/><circle class="fm" cx="450" cy="233" r="5"/>
<circle class="fa" cx="130" cy="85" r="6"/><text class="s ac" x="130" y="70" text-anchor="middle">enter</text>
<path class="la" d="M136,79 Q215,62 292,80" marker-end="url(#b1205da)"/>
<path class="la dash" d="M300,91 V150" marker-end="url(#b1205da)"/>
<circle class="fa" cx="370" cy="159" r="6"/>
<path class="la" d="M306,153 Q335,140 362,153" marker-end="url(#b1205da)"/>
<path class="la dash" d="M370,165 V224" marker-end="url(#b1205da)"/>
<circle class="fo" cx="340" cy="233" r="7"/>
<path class="la" d="M364,227 Q355,218 348,226" marker-end="url(#b1205da)"/>
<text class="s ok" x="340" y="256" text-anchor="middle">near query</text>
<text class="s" x="14" y="288">hop to the neighbor closest to the query,</text>
<text class="s" x="14" y="306">then drop a layer: 95%+ as good, far faster</text>
</svg>
<figcaption>HNSW uses sparse upper layers as express lanes, then walks the dense bottom layer to a near neighbor.</figcaption>
</figure>

**FAISS** (Facebook AI Similarity Search) is most popular library for this. It implements ANN algorithms including HNSW and IVF (Inverted File Index), supports GPU acceleration, and handles billions of vectors. For prototyping, keep everything in memory with flat index. For production, add quantization to compress vectors and trade small accuracy loss for massive memory savings.

Beyond FAISS, vector database ecosystem exploded. **Pinecone** offers fully managed service, so you never think about infrastructure. **Qdrant** and **Weaviate** are open-source alternatives you can self-host. **pgvector** adds vector search to PostgreSQL, useful if team already runs Postgres and wants no extra database. **Chroma** is lightweight and popular for prototyping. Choice depends on scale, ops preferences, and infrastructure appetite. For most teams starting out: Chroma or FAISS for development, Qdrant or Pinecone for production.

## The Naive RAG Pipeline, End to End

All pieces in place. Now wire complete RAG system for AskIntern. Architecture has two pipelines. Keep them separate: **offline** (indexing) and **online** (querying).

**Offline pipeline** runs once, or on schedule when documents change. Take raw documents—PDFs, Markdown files, Confluence exports, whatever—and parse them into clean text. Then chunk that text using one strategy we discussed. Each chunk gets embedded into vector. Those vectors, plus original chunk text and metadata (source document, page number, section heading), go into vector database.

```python
# Offline pipeline (pseudocode)
documents = load_documents("./company-docs/")
chunks = []
for doc in documents:
    chunks.extend(split_into_chunks(doc, chunk_size=512, overlap=50))

embeddings = embedding_model.encode([c.text for c in chunks])
vector_db.add(embeddings, metadata=[c.metadata for c in chunks])
```

**Online pipeline** runs for every user query. User asks question. Embed question with same embedding model. Search vector database for top-K most similar chunks (typically K=3 to K=10). Construct prompt with those chunks as context plus user’s question. Send prompt to LLM. LLM generates answer grounded in retrieved context.

```python
# Online pipeline (pseudocode)
query = "What's our parental leave policy?"
query_embedding = embedding_model.encode(query)

retrieved_chunks = vector_db.search(query_embedding, top_k=5)

prompt = f"""Answer the question based on the context below.

Context:
{format_chunks(retrieved_chunks)}

Question: {query}
Answer:"""
answer = llm.generate(prompt)
```

Librarian analogy maps cleanly. Offline pipeline is librarian organizing books on shelves (indexing). Online pipeline is librarian hearing question, walking to right shelves (vector search), pulling relevant books (top-K retrieval), reading relevant pages (context injection), and answering (generation). Back to AskIntern: employee asks about parental leave, vector search finds parental leave chunks, those chunks enter prompt, and LLM synthesizes natural-language answer citing specific policy details.

That’s naive RAG. It works. For many use cases, it works surprisingly well. For AskIntern prototype with few hundred well-structured documents, this might be all you need.

## Where Naive RAG Breaks Down

AskIntern prototype is live. Employees use it. Bug reports roll in.

**Failure mode 1: vocabulary mismatch.** Engineer asks “how do I revert a deploy?” Runbook says “roll back a deployment.” Dense embeddings might catch this—“revert” and “roll back” are semantically similar. But “PL-7” is different. That is form number from parental leave policy. Embeddings do not know what “PL-7” means—not semantic concept, specific term. Keyword search finds it instantly. Dense retrieval fails on exact terms, acronyms, and identifiers.

**Failure mode 2: wrong chunks, confidently served.** Someone asks “Can I split my parental leave?” System retrieves chunks about flexible return-to-work schedules instead of leave-splitting policy. Cosine similarity scores are high—both chunks are about parental leave—but needed fact lives in different chunk. Top-K results are semantically similar, not actually relevant.

**Failure mode 3: multi-hop questions.** Employee asks “If I take parental leave and then request flexible return, how much total time can I be on a modified schedule?” Answer requires combining information from two handbook sections. No single chunk contains complete answer. Naive RAG retrieves some relevant chunks but misses connection between them.

**Failure mode 4: ambiguous queries.** “What are the policies?” Policies about what? Without context, system retrieves random assortment of policy documents. Query is too vague for vector search to disambiguate.

Each failure points to specific improvement. Work through them.

## Hybrid Retrieval — Sparse Meets Dense

Failure mode 1—vocabulary mismatch—has elegant fix: don’t choose between keyword search and semantic search. Use both.

**BM25** is classic keyword retrieval algorithm. Backbone of search engines since 1990s. BM25 counts how often query terms appear in document, adjusted for document length and term rarity. Excellent at exact matches, specific terms, and identifiers. When someone searches for “PL-7,” BM25 finds it because it literally matches string. No embeddings needed.

Dense retrieval with embeddings is excellent at understanding meaning. “Revert a deploy” matches “roll back a deployment” because embeddings capture semantic equivalence. But it struggles with exact terms and rare identifiers.

**Hybrid retrieval** runs both in parallel. You get ranked list from BM25 and ranked list from dense search. Next question: how do you combine them? Most common approach is **Reciprocal Rank Fusion (RRF)**. For each document, take rank in each list, compute 1/(k + rank) for constant k (typically 60), and sum across lists. Documents high in both lists get highest combined score. Documents high in one list but not other still get credit.

```python
# Reciprocal Rank Fusion
# doc_ranks_bm25 = {"chunk_42": 1, "chunk_17": 2, "chunk_91": 3}
# doc_ranks_dense = {"chunk_17": 1, "chunk_42": 3, "chunk_55": 2}

k = 60
rrf_scores = {}
for doc_id in all_docs:
    score = 0
    if doc_id in bm25_ranks:
        score += 1.0 / (k + bm25_ranks[doc_id])
    if doc_id in dense_ranks:
        score += 1.0 / (k + dense_ranks[doc_id])
    rrf_scores[doc_id] = score
# chunk_17: 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325 (top!)
# chunk_42: 1/(60+1) + 1/(60+3) = 0.0164 + 0.0159 = 0.0323
# chunk_55: 0      + 1/(60+2) = 0.0161
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Reciprocal Rank Fusion of the example: chunk_17 scores 0.0325, chunk_42 0.0323, chunk_55 0.0161, chunk_91 0.0159. Chunks in both lists score about twice as high as chunks in one list."><title>Reciprocal Rank Fusion of the example: chunk_17 scores 0.0325, chunk_42 0.0323, chunk_55 0.0161, chunk_91 0.0159. Chunks in both lists score about twice as high as chunks in one list.</title><desc>Bars are the fused scores from the code: being ranked in both lists matters more than being first in one.</desc>
<text class="h" x="14" y="22">RRF with k = 60</text>
<text class="s m" x="14" y="50">chunk</text>
<text class="s m" x="122" y="50" text-anchor="middle">BM25</text>
<text class="s m" x="176" y="50" text-anchor="middle">dense</text>
<text class="s m" x="214" y="50">Σ 1/(60 + rank)</text>
<text class="mono s" x="14" y="80">chunk_17</text><text class="s" x="122" y="80" text-anchor="middle">2</text><text class="s" x="176" y="80" text-anchor="middle">1</text>
<rect class="bxo" x="214" y="64" width="200" height="22"/><text class="s ok" x="420" y="80">0.0325</text>
<text class="mono s" x="14" y="114">chunk_42</text><text class="s" x="122" y="114" text-anchor="middle">1</text><text class="s" x="176" y="114" text-anchor="middle">3</text>
<rect class="bxo" x="214" y="98" width="199" height="22"/><text class="s ok" x="420" y="114">0.0323</text>
<text class="mono s" x="14" y="148">chunk_55</text><text class="s m" x="122" y="148" text-anchor="middle">—</text><text class="s" x="176" y="148" text-anchor="middle">2</text>
<rect class="bx" x="214" y="132" width="99" height="22"/><text class="s" x="320" y="148">0.0161</text>
<text class="mono s" x="14" y="182">chunk_91</text><text class="s" x="122" y="182" text-anchor="middle">3</text><text class="s m" x="176" y="182" text-anchor="middle">—</text>
<rect class="bx" x="214" y="166" width="98" height="22"/><text class="s" x="320" y="182">0.0159</text>
<line class="gr" x1="14" y1="200" x2="466" y2="200"/>
<text class="s ok" x="14" y="222">in both lists: about 2× the score</text>
<text class="s m" x="14" y="242">in one list: still gets credit</text>
</svg>
<figcaption>Bars are the fused scores from the code: being ranked in both lists matters more than being first in one.</figcaption>
</figure>

In practice, hybrid retrieval with RRF consistently beats BM25 alone or dense retrieval alone across benchmarks. Rare free improvement. Add BM25 index (fast, cheap) and fusion step (trivial). For AskIntern, search for “PL-7” now works via BM25 even when dense retrieval misses it, and search for “revert a deploy” still works via dense retrieval even when BM25 misses it.

Limitation: hybrid retrieval gives better recall—more relevant chunks in top results—but ranking inside those results can still be noisy. We need way to re-sort retrieved chunks by true relevance. That’s where reranking comes in.

## Reranking with Cross-Encoders

Nuance that took me while to internalize: embedding models used for retrieval—models producing vector representations—are **bi-encoders**. They encode query and each document independently, then compare with cosine similarity. That makes them fast: precompute document embeddings offline and compute only query embedding at search time. But independence is limitation. Bi-encoder never sees query and document together. It can’t reason about interaction.

**Cross-encoder** takes different approach. It feeds query and document as one concatenated input into transformer, which outputs relevance score directly. Because model sees both texts at once, it can attend across them—noticing that “split my leave” in query relates to “taken consecutively or split into two blocks” in document. Cross-encoders are substantially more accurate than bi-encoders for relevance scoring.

Catch: cross-encoders are slow. You can’t precompute anything because score depends on specific (query, document) pair. Running cross-encoder against 10 million chunks is not feasible. Running it against top 20 chunks from fast bi-encoder? Milliseconds. This is **retrieve-then-rerank** pattern: use fast bi-encoder (or hybrid retrieval) to get top 20–50 candidates, then use cross-encoder to re-sort candidates by true relevance and keep top 5.

```python
# Retrieve-then-rerank pipeline
candidates = hybrid_search(query, top_k=30)  # fast, broad

# Cross-encoder re-scores each candidate
reranked = cross_encoder.rank(
    query=query,
    documents=[c.text for c in candidates]
)

top_chunks = reranked[:5]  # feed these to the LLM
```

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Retrieve-then-rerank funnel: millions of chunks, hybrid search keeps the top 30, a cross-encoder re-sorts those 30, and the top 5 go to the LLM."><title>Retrieve-then-rerank funnel: millions of chunks, hybrid search keeps the top 30, a cross-encoder re-sorts those 30, and the top 5 go to the LLM.</title><desc>A cheap search narrows the pool; the slow, accurate cross-encoder only scores the 30 survivors.</desc>
<polygon class="bx" points="14,14 346,14 316,54 44,54"/><text x="180" y="39" text-anchor="middle">millions of chunks</text>
<polygon class="bxa" points="50,60 310,60 280,100 80,100"/><text x="180" y="85" text-anchor="middle">hybrid → top 30</text>
<polygon class="bxa" points="86,106 274,106 244,146 116,146"/><text class="s" x="180" y="131" text-anchor="middle">cross-encoder</text>
<polygon class="bxo" points="122,152 238,152 210,192 150,192"/><text x="180" y="177" text-anchor="middle">top 5</text>
<text class="s m" x="330" y="84">fast, broad</text>
<text class="s m" x="330" y="124">re-sort only 30:</text>
<text class="s wa" x="330" y="142">50–100 ms</text>
<text class="s ok" x="330" y="176">→ prompt, LLM</text>
<text class="s" x="14" y="222">cheapest accuracy win: no new infra</text>
</svg>
<figcaption>A cheap search narrows the pool; the slow, accurate cross-encoder only scores the 30 survivors.</figcaption>
</figure>

Popular cross-encoder rerankers include Cohere Rerank, `cross-encoder/ms-marco-MiniLM-L-6-v2` from sentence-transformers, and Jina Reranker. Adding reranker is consistently cheapest accuracy improvement you can make to RAG pipeline. Typical cost: 50–100ms latency, no infrastructure changes. For AskIntern, difference is dramatic: user asking “Can I split my parental leave?” now gets correct chunk about leave splitting ranked first instead of vaguely related chunk about flexible schedules.

Still spectrum between fast-but-shallow bi-encoders and accurate-but-slow cross-encoders. What if we could find middle ground?

## ColBERT and Late Interaction

ColBERT looked unnecessary at first. We had bi-encoders for speed and cross-encoders for accuracy. Gap remained. Big gap at scale.

**ColBERT** (Contextualized Late Interaction over BERT) came from Omar Khattab in 2020. It occupies interesting middle ground. Instead of compressing whole document into single vector (like bi-encoder) or processing query and document together (like cross-encoder), ColBERT keeps **per-token embeddings** for both.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Three ways to score relevance. Bi-encoder encodes query and doc apart and compares two vectors with cosine. Cross-encoder reads query and doc together in one transformer. ColBERT keeps 8 query token vectors and 200 doc token vectors and scores them with MaxSim."><title>Three ways to score relevance. Bi-encoder encodes query and doc apart and compares two vectors with cosine. Cross-encoder reads query and doc together in one transformer. ColBERT keeps 8 query token vectors and 200 doc token vectors and scores them with MaxSim.</title><desc>Bi-encoders compare two finished vectors, cross-encoders read the pair together, and ColBERT matches token vectors late, at scoring time.</desc>
<defs><marker id="b1205fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1205fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="82" y="22" text-anchor="middle">bi-encoder</text>
<text class="h" x="240" y="22" text-anchor="middle">cross-encoder</text>
<text class="h" x="398" y="22" text-anchor="middle">ColBERT</text>
<line class="gr" x1="160" y1="34" x2="160" y2="300"/><line class="gr" x1="320" y1="34" x2="320" y2="300"/>
<rect class="bx" x="16" y="40" width="60" height="28" rx="4"/><text class="s" x="46" y="59" text-anchor="middle">query</text>
<rect class="bx" x="88" y="40" width="60" height="28" rx="4"/><text class="s" x="118" y="59" text-anchor="middle">doc</text>
<path class="ln" d="M46,68 V90" marker-end="url(#b1205fa)"/><path class="ln" d="M118,68 V90" marker-end="url(#b1205fa)"/>
<rect class="bx" x="16" y="92" width="60" height="28" rx="4"/><text class="s" x="46" y="111" text-anchor="middle">encode</text>
<rect class="bx" x="88" y="92" width="60" height="28" rx="4"/><text class="s" x="118" y="111" text-anchor="middle">encode</text>
<path class="ln" d="M46,120 V136" marker-end="url(#b1205fa)"/><path class="ln" d="M118,120 V136" marker-end="url(#b1205fa)"/>
<rect class="bxa" x="22" y="138" width="48" height="12"/><rect class="bxa" x="94" y="138" width="48" height="12"/>
<text class="s m" x="82" y="170" text-anchor="middle">1 vector each</text>
<path class="ln" d="M46,176 L68,194" marker-end="url(#b1205fa)"/><path class="ln" d="M118,176 L96,194" marker-end="url(#b1205fa)"/>
<rect class="bxa" x="36" y="196" width="92" height="28" rx="4"/><text class="s" x="82" y="215" text-anchor="middle">cosine</text>
<path class="ln" d="M82,224 V236" marker-end="url(#b1205fa)"/><text class="s" x="82" y="252" text-anchor="middle">score</text>
<text class="s ok" x="82" y="278" text-anchor="middle">fast, precompute</text>
<text class="s wa" x="82" y="298" text-anchor="middle">never sees pair</text>
<rect class="bx" x="175" y="40" width="130" height="28" rx="4"/><text class="s" x="240" y="59" text-anchor="middle">query + doc</text>
<path class="la" d="M240,68 V90" marker-end="url(#b1205fb)"/>
<rect class="bxa" x="175" y="92" width="130" height="60" rx="4"/><text class="s" x="240" y="116" text-anchor="middle">transformer</text>
<text class="s m" x="240" y="136" text-anchor="middle">attends across</text>
<path class="la" d="M240,152 V194" marker-end="url(#b1205fb)"/>
<rect class="bxo" x="200" y="196" width="80" height="28" rx="4"/><text class="s" x="240" y="215" text-anchor="middle">score</text>
<text class="s ok" x="240" y="278" text-anchor="middle">most accurate</text>
<text class="s wa" x="240" y="298" text-anchor="middle">no precompute</text>
<rect class="bx" x="331" y="40" width="60" height="28" rx="4"/><text class="s" x="361" y="59" text-anchor="middle">query</text>
<rect class="bx" x="403" y="40" width="60" height="28" rx="4"/><text class="s" x="433" y="59" text-anchor="middle">doc</text>
<path class="ln" d="M361,68 V90" marker-end="url(#b1205fa)"/><path class="ln" d="M433,68 V90" marker-end="url(#b1205fa)"/>
<rect class="bx" x="331" y="92" width="60" height="28" rx="4"/><text class="s" x="361" y="111" text-anchor="middle">encode</text>
<rect class="bx" x="403" y="92" width="60" height="28" rx="4"/><text class="s" x="433" y="111" text-anchor="middle">encode</text>
<path class="ln" d="M361,120 V136" marker-end="url(#b1205fa)"/><path class="ln" d="M433,120 V136" marker-end="url(#b1205fa)"/>
<rect class="bxa" x="340" y="140" width="9" height="9"/><rect class="bxa" x="356" y="140" width="9" height="9"/><rect class="bxa" x="372" y="140" width="9" height="9"/>
<rect class="bxa" x="406" y="140" width="9" height="9"/><rect class="bxa" x="418" y="140" width="9" height="9"/><rect class="bxa" x="430" y="140" width="9" height="9"/><rect class="bxa" x="442" y="140" width="9" height="9"/><rect class="bxa" x="454" y="140" width="9" height="9"/>
<text class="s m" x="361" y="170" text-anchor="middle">8 vecs</text>
<text class="s m" x="433" y="170" text-anchor="middle">200 vecs</text>
<path class="ln" d="M370,176 L386,194" marker-end="url(#b1205fa)"/><path class="ln" d="M426,176 L410,194" marker-end="url(#b1205fa)"/>
<rect class="bxa" x="352" y="196" width="92" height="28" rx="4"/><text class="s" x="398" y="215" text-anchor="middle">MaxSim</text>
<path class="ln" d="M398,224 V236" marker-end="url(#b1205fa)"/><text class="s" x="398" y="252" text-anchor="middle">score</text>
<text class="s ok" x="398" y="278" text-anchor="middle">precompute docs</text>
<text class="s ok" x="398" y="298" text-anchor="middle">token matches</text>
</svg>
<figcaption>Bi-encoders compare two finished vectors, cross-encoders read the pair together, and ColBERT matches token vectors late, at scoring time.</figcaption>
</figure>

How it works. Query with 8 tokens becomes 8 separate vectors. Document with 200 tokens becomes 200 separate vectors. Document token vectors can be precomputed and stored, same as bi-encoder. At query time, compute 8 query token vectors, then score each document with mechanism called **MaxSim**.

MaxSim works like this: for each query token, find document token most similar to it (maximum cosine similarity). Then sum those maximum similarities across all query tokens.

```text
Score(Q, D) = Σ over query tokens qi of: max over doc tokens dj of (qi · dj)

Example with a tiny query ["parental", "leave", "split"]:

"parental" → max similarity with any doc token → 0.92 (matches "parental")
"leave"    → max similarity with any doc token → 0.89 (matches "leave")
"split"    → max similarity with any doc token → 0.85 (matches "split...two blocks")

Score = 0.92 + 0.89 + 0.85 = 2.66
```

Beauty here: every query token independently finds best match in document. ColBERT captures fine-grained token-level interactions (like cross-encoder) while still allowing document embeddings to be precomputed (like bi-encoder). “Late” in “late interaction” means query and document tokens interact only at final scoring step, not during encoding.

Use ColBERT when added complexity buys something. Empirical evidence suggests ColBERT shines when you need both speed and accuracy at large scale—millions of documents where reranking top-K is too slow or too expensive. For AskIntern with few thousand documents, reranker is sufficient. For customer-facing search engine over millions of pages, ColBERT looks very attractive.

## Advanced Query Strategies — HyDE, Step-Back, Query Rewriting

We’ve been improving retrieval and ranking side. Now improve what we actually search for—query itself. Failure mode 4 was ambiguous queries. But even non-ambiguous queries can underperform because RAG has fundamental asymmetry: user’s question is short and informal, while documents are long and formal. Embedding question doesn’t always land near embedding of its answer.

**Query rewriting** is most straightforward fix. Before retrieval, ask LLM to reformulate user’s query into something more precise. “What about the last CEO?” becomes “Who was the most recent CEO of the company, and when did they serve?” In conversational system, query rewriting also resolves pronouns: “What about their salary?” becomes “What was the salary of [person from previous turn]?” Cost is low—one quick LLM call—and retrieval quality improves measurably.

**HyDE (Hypothetical Document Embeddings)** takes more surprising approach. Instead of searching with query, ask LLM to generate *hypothetical answer*—fake document that *would* answer question if it existed. Then embed that hypothetical answer and search for real documents similar to it.

Why does this work? Hypothetical answer lives in “document space”—it uses same vocabulary, structure, and style as actual documents in knowledge base. Query “What is our parental leave policy?” might not embed close to actual policy document. But hypothetical answer like “Our parental leave policy provides 16 weeks of paid leave for new parents...” will embed very close to real document because it shares vocabulary and structure. Back to GPS analogy: HyDE teleports you from “question-space” to “document-space.” Then search starts.

**Step-back prompting** handles complex questions by decomposing them. Instead of searching for original question directly, LLM “steps back” and asks: what sub-questions do I need first? “If I take parental leave and then request flexible return, how much total time can I be on a modified schedule?” becomes two sub-questions: “How long is parental leave?” and “How long is the flexible return period?” Each sub-question gets its own retrieval pass. Results get combined, and LLM synthesizes final answer from all retrieved context.

These three strategies can be combined. In sophisticated pipeline, you might rewrite query for clarity, generate HyDE document for better embedding, and decompose into sub-queries for complex questions. Each adds one LLM call of latency, so tradeoff is quality versus speed.

## Multi-Hop RAG

Step-back prompting decomposes question into sub-questions *before* retrieval. Multi-hop RAG is more general pattern: retrieve, reason, then decide whether you need to retrieve *again*.

Concrete example for AskIntern. Employee asks: “Does the parental leave policy apply to contractors in the London office?” First retrieval finds parental leave policy. But policy says “applies to all full-time employees.” Now we need second question: “Are London-based contractors classified as full-time employees?” Second retrieval finds contractor classification document. Now LLM has both pieces and can answer: “No, London-based contractors are classified as part-time consultants and the parental leave policy does not apply to them.”

This iterative retrieve-reason-retrieve pattern is **multi-hop RAG**. Each “hop” is retrieval step informed by what previous step learned. Key insight: LLM doesn’t know what it needs until it sees what it got. First retrieval reveals knowledge gap, which triggers second retrieval.

Implementation-wise, this is loop. Retrieve. Feed context to LLM. Ask LLM: “Do you have enough information to answer, or do you need to look up something else?” If it needs more, extract follow-up query and retrieve again. Repeat until LLM is satisfied or you hit maximum hop count (to prevent infinite loops).

Limitation of multi-hop RAG is latency. Each hop adds retrieval step plus LLM inference step. Two hops might add 2–4 seconds. For time-sensitive applications, decide whether accuracy improvement is worth delay. For AskIntern, where employees will wait few seconds for thorough answer, multi-hop is usually worth it.

## GraphRAG — Knowledge Graphs Meet Retrieval

Vector search treats every chunk as independent point in embedding space. It has no concept of relationships between chunks. But documents are not isolated—they reference each other, share entities, and form web of connected knowledge. Employee handbook references contractor classification document, which references London office guidelines, which references UK employment law. These connections matter.

**GraphRAG**, introduced by Microsoft Research in 2024, addresses this by building **knowledge graph** over your documents before retrieval. Offline pipeline extracts entities (people, policies, teams, products) and relationships (references, depends-on, applies-to) from every document, then organizes them into graph. Graph is further analyzed with community detection algorithms, which cluster related entities into communities. Each community gets **summary**—natural-language description of what that cluster of entities is about.

At query time, GraphRAG can do two things naive RAG cannot. For **local queries** (“What is the parental leave policy?”), it works like standard RAG but with graph-informed retrieval—fetching not only directly relevant chunks but also connected entities and their context. For **global queries** (“What are the main themes across all our HR policies?”), it uses community summaries. No amount of top-K vector search can answer global query, because answer isn’t in any single chunk—it’s in relationships between them.

Interesting part about GraphRAG: aside from high-level intuition, no one is fully certain how much graph structure helps versus naive retrieval across different query types. Microsoft paper showed dramatic improvements on global questions over datasets like news articles, where relationships between entities are dense. On straightforward factoid questions, improvement is smaller. Cost is significant—building graph requires many LLM calls during indexing, and graph adds maintenance complexity. For AskIntern, GraphRAG makes sense if employees frequently ask synthesizing questions like “What are the differences between our policies for US and UK employees?” For straightforward lookups, it might be overkill.

## Agentic RAG

All RAG patterns we’ve discussed so far follow fixed pipeline. Developer decides in advance: do hybrid search, rerank, generate. But what if LLM itself could decide what kind of retrieval to do, how many hops to take, or whether to retrieve at all?

In **agentic RAG**, LLM acts as orchestrator. Given query, it decides: Should I search vector database? Should I run SQL query against structured data? Should I call web API? Should I retrieve more after seeing initial results? LLM is not passive generator waiting for context—it’s active agent choosing its own retrieval strategy.

Back to librarian analogy: naive RAG librarian always walks to same shelf and pulls top 5 books. Agentic RAG librarian thinks first. “This is question about recent policy changes—I should check latest policy updates section. Since it mentions contractors, I should also check contractor classification guide. User mentioned ‘London office’—I should verify whether UK-specific policies override global ones.” Agent decides retrieval strategy on fly.

Related pattern is **self-corrective RAG** (sometimes called CRAG). After generating answer, system reflects: “Is this answer fully supported by retrieved context? Did I actually address user’s question?” If self-check fails, it automatically triggers new retrieval with reformulated query and regenerates. This loop catches cases where initial retrieval missed right chunks—system notices its own failure and corrects it.

Frameworks that make this practical include **LangChain** (with agent executors and tool-calling), **LlamaIndex** (with query engine abstractions), and raw function-calling APIs from OpenAI, Anthropic, and Google. ReAct pattern (Reason + Act) is most common architecture: LLM alternates between reasoning (“I need to find information about X”) and acting (calling retrieval tool) in loop.

Tradeoff: agentic RAG is more flexible and handles wider range of queries, but it’s less predictable, harder to debug, and more expensive (each agent step is LLM call). For AskIntern, good heuristic is: start with fixed pipeline, add agentic behavior only for query types where fixed pipeline consistently fails.

## Long-Context Windows vs RAG

Common question. Answer keeps shifting. Gemini 1.5 Pro supports 1 million tokens. Claude supports 200K. GPT-4 Turbo supports 128K. If entire knowledge base fits into context window, why bother with RAG at all?

Appeal is obvious. No chunking, no embeddings, no vector databases, no retrieval pipeline. Paste everything in and ask question. For small knowledge bases—say under 50 pages of text—this can work well, and simplicity is hard to argue with.

But real problems exist. First is **“lost in the middle” phenomenon**. Research shows LLMs pay most attention to information at beginning and end of context window, with much worse recall for information in middle. If answer is buried on page 30 of 100-page context, model might miss it entirely. Not minor effect—recall can drop by 20–30% for middle information versus edges.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Lost in the middle: recall is high when the fact sits at the start or end of the context and 20 to 30 percent lower when it sits in the middle."><title>Lost in the middle: recall is high when the fact sits at the start or end of the context and 20 to 30 percent lower when it sits in the middle.</title><desc>A fact buried in the middle of a long context is recalled much worse than one near the start or end.</desc>
<defs><marker id="b1205ia" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,40 V190 H446"/>
<text class="s m" x="66" y="36">recall</text>
<path class="gr dash" d="M70,60 H430"/>
<path class="la" d="M70,60 C170,175 330,175 430,60"/>
<circle class="fo" cx="70" cy="60" r="5"/><circle class="fo" cx="430" cy="60" r="5"/><circle class="fw" cx="250" cy="146" r="5"/>
<path class="lw" d="M250,64 V138" marker-start="url(#b1205ia)" marker-end="url(#b1205ia)"/>
<text class="s wa" x="258" y="106">20–30% lower</text>
<text class="s" x="70" y="208" text-anchor="middle">start</text>
<text class="s" x="250" y="208" text-anchor="middle">middle</text>
<text class="s" x="430" y="208" text-anchor="middle">end</text>
<text class="s m" x="250" y="230" text-anchor="middle">where the fact sits in the context</text>
</svg>
<figcaption>A fact buried in the middle of a long context is recalled much worse than one near the start or end.</figcaption>
</figure>

Second problem is **cost**. Token pricing is linear. Processing 1 million tokens of context for every query is 1000x more expensive than processing 5 retrieved chunks of 200 tokens each. At scale, difference is enormous.

Third problem is **latency**. Processing million tokens takes time. First token of response might not appear for 10–30 seconds. RAG with 5 chunks responds in milliseconds.

Fourth problem is **scale**. Even 1 million tokens has limits. Many enterprise knowledge bases are tens of millions of tokens. You cannot fit them in any context window.

So when does long context beat RAG? When information is **tightly interrelated**—single long document where cross-references matter, like legal contract or codebase. When you need model to understand **global structure** of document, not answer factoid questions. When knowledge base is **small enough** to fit comfortably.

Emerging best practice is **hybrid**: use RAG to retrieve most relevant chunks, then feed those chunks (not entire corpus) into moderately large context window. This gives retrieval precision plus cross-referencing ability of larger context. For AskIntern, answer is clear: knowledge base is too large and too dynamic for context stuffing. RAG wins.

## Fine-Tuning Embedding Models

So far, off-the-shelf embedding models. They work well for general-purpose text. But AskIntern has vocabulary full of internal acronyms (PL-7, SRE-L2, Q3-OKR), product names, and domain jargon that generic embedding models have never seen. Embeddings for these terms will be essentially random—model doesn’t know that “SRE-L2” is about site reliability engineering.

**Fine-tuning an embedding model** on domain data teaches it your vocabulary and semantic relationships in corpus. Approach uses **contrastive learning**: you provide pairs of (query, relevant passage), and model learns to embed them close together while pushing irrelevant passages apart.

Most popular training loss for this is **MultipleNegativesRankingLoss** from sentence-transformers library. For each (query, positive passage) pair in batch, every other positive passage in batch acts as negative example. Efficient because you don’t need to explicitly mine negative examples—batch provides them automatically.

```python
# Fine-tuning an embedding model (sentence-transformers)
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

model = SentenceTransformer("all-MiniLM-L6-v2")

# Domain-specific (query, relevant_passage) pairs
train_examples = [
    InputExample(texts=["parental leave policy",
                         "New parents receive 16 weeks..."]),
    InputExample(texts=["PL-7 form",
                         "Submit Form PL-7 to HR..."]),
    InputExample(texts=["rollback staging",
                         "kubectl rollout undo deployment..."]),
]

train_dataloader = DataLoader(train_examples, batch_size=32, shuffle=True)
train_loss = losses.MultipleNegativesRankingLoss(model)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=3,
    warmup_steps=100
)
```

Hardest part isn’t training—it’s creating training data. You need (query, relevant passage) pairs that reflect real user questions. Options include mining search logs, generating synthetic queries with LLM, or manual curation. **Hard negatives** matter enormously: passages that are topically similar but not correct answer. Chunk about “flexible return-to-work schedules” is hard negative for query “Can I split my parental leave?” Training with hard negatives forces model to make finer-grained distinctions.

For parameter-efficient fine-tuning, **LoRA** (Low-Rank Adaptation) works well here too—you can adapt embedding model to your domain without retraining all parameters. Practical even with limited GPU resources.

Practical guideline: start with off-the-shelf embeddings. Measure retrieval quality. If retrieval is bottleneck (not chunking or ranking), fine-tune. Check **MTEB leaderboard** (Massive Text Embedding Benchmark) for current best general-purpose models before investing in fine-tuning—sometimes better base model beats fine-tuned weaker one.

## Evaluating RAG — The RAGAS Framework

Evaluating RAG systems felt more subjective than I expected. You can look at answers and say “that seems right” or “that missed the point,” but you need numbers to make systematic improvements. **RAGAS** (Retrieval Augmented Generation Assessment), introduced in 2023, provides exactly that.

RAGAS defines four metrics that together give complete picture of RAG system quality. Each metric isolates different pipeline component. Essential for debugging.

**Faithfulness** measures whether generated answer is supported by retrieved context. If LLM says “You get 20 weeks of leave” but retrieved context says “16 weeks,” faithfulness is low. This catches hallucination—model making up information not present in context. RAGAS measures this by breaking answer into individual claims and checking whether each claim can be inferred from retrieved passages.

**Answer relevance** measures whether answer actually addresses user’s question. Answer might be faithful to context (everything it says is true) but not relevant (it talks about wrong topic). RAGAS measures this by generating hypothetical questions from answer and checking how similar they are to original question—if answer is relevant, generated questions should be close to original.

**Context precision** measures how much of retrieved context is actually useful. If you retrieved 5 chunks but only 1 is relevant, context precision is low. High-ranked irrelevant chunks are penalized more heavily. This is diagnostic for retrieval pipeline: are you fetching too much noise?

**Context recall** measures whether retrieved context contains all information needed to answer question. If answer requires facts from two documents but you only retrieved one, context recall is low. This tells you whether retrieval is missing relevant chunks.

```python
# Evaluating with RAGAS
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.metrics import context_precision, context_recall

results = evaluate(
    dataset=eval_dataset,  # questions, contexts, answers, ground_truth
    metrics=[faithfulness, answer_relevancy,
             context_precision, context_recall]
)

# Example output:
# faithfulness:       0.89  (good - answers are grounded)
# answer_relevancy:   0.92  (good - answers address the questions)
# context_precision:  0.67  (medium - too much irrelevant context)
# context_recall:     0.74  (medium - missing some relevant chunks)
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="RAGAS metrics placed on the pipeline. Context precision checks question to retrieved context, 0.67. Faithfulness checks context to answer, 0.89. Answer relevance checks answer against question, 0.92. Context recall checks context against ground truth, 0.74."><title>RAGAS metrics placed on the pipeline. Context precision checks question to retrieved context, 0.67. Faithfulness checks context to answer, 0.89. Answer relevance checks answer against question, 0.92. Context recall checks context against ground truth, 0.74.</title><desc>Each RAGAS metric checks one link of the pipeline, so a low score points at the part to fix; scores are the example output above.</desc>
<defs><marker id="b1205ja" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="130" height="36" rx="5"/><text x="85" y="53" text-anchor="middle">question</text>
<rect class="bx" x="330" y="30" width="130" height="36" rx="5"/><text x="395" y="53" text-anchor="middle">answer</text>
<rect class="bxa" x="165" y="150" width="150" height="36" rx="5"/><text class="s" x="240" y="173" text-anchor="middle">retrieved context</text>
<rect class="bx" x="165" y="250" width="150" height="36" rx="5"/><text x="240" y="273" text-anchor="middle">ground truth</text>
<path class="la" d="M100,66 L189,147" marker-end="url(#b1205ja)"/>
<path class="la" d="M290,150 L379,69" marker-end="url(#b1205ja)"/>
<path class="ln dash" d="M150,48 H330"/>
<path class="ln dash" d="M240,186 V250"/>
<text class="s" x="240" y="72" text-anchor="middle">answer relevance</text>
<text class="s ok" x="240" y="90" text-anchor="middle">0.92</text>
<text class="s" x="140" y="112" text-anchor="end">context precision</text>
<text class="s wa" x="140" y="130" text-anchor="end">0.67</text>
<text class="s" x="342" y="112">faithfulness</text>
<text class="s ok" x="342" y="130">0.89</text>
<text class="s" x="250" y="222">context recall</text>
<text class="s wa" x="358" y="222">0.74</text>
<text class="s m" x="14" y="256">solid = data flow</text>
<text class="s m" x="14" y="276">dashed = check</text>
</svg>
<figcaption>Each RAGAS metric checks one link of the pipeline, so a low score points at the part to fix; scores are the example output above.</figcaption>
</figure>

Power of these four metrics is diagnostic story they tell. High faithfulness but low context recall means: LLM is honest about what it reads, but retrieval is missing relevant documents—fix chunking or embedding model. Low faithfulness but high context recall means: right documents are being retrieved, but LLM is hallucinating beyond them—tighten prompt or use more instruction-following model. Low context precision means: you’re retrieving too much noise—add reranker or reduce K.

Beyond RAGAS, retrieval-specific metrics from information retrieval are still useful. **Recall@K** measures whether correct document appears in top K results. **MRR (Mean Reciprocal Rank)** measures how high correct document ranks on average. These are easier to compute (they don’t require LLM) and useful for rapid iteration on retrieval component specifically.

## Production Patterns

Building demo RAG system takes day. Making it production-ready takes months. Here are patterns that close gap, based on what I’ve seen work and fail in real deployments.

**Parent document retrieval** addresses chunk-size dilemma from earlier. Remember tension: small chunks give precise retrieval but lose context. Parent document retrieval resolves this by maintaining two levels. You chunk documents into small pieces for embedding and retrieval. But each small chunk stores reference to its “parent”—larger section or full document it came from. When small chunk is retrieved, you fetch parent and send *that* to LLM instead. You get retrieval precision of small chunks plus contextual richness of large chunks. LlamaIndex calls this “hierarchical index.” LangChain has `ParentDocumentRetriever`.

**Metadata filtering** adds structured constraints to vector search. Instead of searching all chunks, filter first: only search chunks from HR policy section, or only chunks updated after January 2024, or only chunks tagged as “engineering.” This dramatically improves precision for queries with clear scope. For AskIntern, if someone from London office asks about leave policy, filtering to UK-relevant documents before vector search eliminates most irrelevant results.

**Source citation** is non-negotiable in production. Every answer should include references to specific documents and chunks it was generated from. This lets users verify answer and builds trust. Implementation is straightforward: pass chunk metadata (document name, page, URL) through pipeline and include it in prompt template so LLM can reference sources.

**Feedback loops** are how RAG system gets better over time. Track which answers users accept, which they report as incorrect, which they follow up on. Use this data to identify retrieval failures, create fine-tuning pairs for embedding model, and surface documents that need updating. Best production RAG systems have flywheel: user feedback improves retrieval, which improves answers, which increases trust, which increases usage.

**The tooling landscape** in 2024–2025 centers on two frameworks. **LangChain** is Swiss Army knife—it supports every retriever, every vector store, every LLM, and every chain pattern you can imagine. It’s flexible but can feel over-abstracted. **LlamaIndex** is more opinionated and focused on data indexing and retrieval, with excellent support for hierarchical indexing, knowledge graphs, and structured data. Both are maturing rapidly. For quick prototyping, either works. For production, evaluate based on specific needs: LlamaIndex if challenge is data indexing complexity, LangChain if challenge is orchestration complexity.

**Debug retrieval before generation.** When AskIntern gives bad answer, 80% of time problem is retrieval, not generation. Before tweaking prompt or switching models, print retrieved chunks. Read them yourself. Ask: “Could *I* answer this question from these chunks alone?” If not, LLM cannot either. Fix retrieval first. Always.

## Recall
1. What three problems of parametric memory does RAG fix?
2. What is the trade-off between small and large chunks, and which pattern resolves it?
3. How does Reciprocal Rank Fusion combine BM25 and dense results?
4. Why are cross-encoders more accurate but slower than bi-encoders, and how are they used?
5. What does it mean if faithfulness is high but context recall is low?

<details><summary>Answers</summary>

1. Hallucination, knowledge cutoff, and no access to private data.
2. Small chunks give precise retrieval but lose context; large chunks keep context but dilute the embedding. Parent document retrieval embeds small chunks but sends their larger parent section to the LLM.
3. For each document, sum 1/(k + rank) over the lists it appears in (k is typically 60). Documents high in both lists score highest; documents in only one list still get credit.
4. A cross-encoder reads query and document together, so it can attend across them, but nothing can be precomputed. So use retrieve-then-rerank: a fast bi-encoder or hybrid search gets 20–50 candidates, then the cross-encoder re-sorts them and keeps the top 5.
5. The LLM is honest about what it reads, but retrieval is missing relevant documents. Fix chunking or the embedding model.

</details>

## Related on BackpropBytes
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
- [190 — Postgres for ML — pgvector, JSONB, EXPLAIN ANALYZE](../topics/190-postgres-for-ml-pgvector-jsonb-explain.html)
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
- [10 Agents](../parts/10-agents.html)
