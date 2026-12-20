# The basic pipeline

*Retrieval-augmented generation, end to end: load, chunk, embed, retrieve, generate.*

## 1. RAG fundamentals

An LLM answers from its weights. That works for general knowledge and fails for three kinds
of questions: facts invented outright (hallucination), facts newer than the training cutoff,
and facts that were never public (your wiki, your tickets, your contracts). Fine-tuning can
push new facts in, but it is slow, expensive, and the model still "sort of remembers" instead
of reading the source.

**Retrieval-augmented generation (RAG)** separates the two jobs. The model keeps its language
ability in **parametric memory** (the weights) and gets the facts at question time from
**non-parametric memory** (an external index it can read, update and cite). Lewis et al. named
the pattern in 2020 and combined a dense retriever over a Wikipedia index with a
sequence-to-sequence generator, beating the open-domain QA and generation baselines of the
time ([arXiv:2005.11401](https://arxiv.org/abs/2005.11401)). Their two variants are still the
two ways to wire a generator:

- **RAG-Sequence** - retrieve once, and every output token is conditioned on the same
  document set.
- **RAG-Token** - each token can attend to a different retrieved document before moving on.

The second is more flexible; the first is cheaper and easier to cite. Most production systems
today are closer to RAG-Sequence: retrieve *k* chunks, put them in the prompt, generate one
grounded answer with sources.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Two kinds of memory: parametric weights on the left, which are fixed after training and cannot be cited, and a non-parametric document index on the right, which changes without retraining and can be cited.">
<text class="h" x="20" y="22">Where the model's knowledge lives</text>
<rect class="bx" x="20" y="40" width="200" height="150" rx="8"/>
<text class="s h" x="120" y="62" text-anchor="middle">Parametric</text>
<rect class="bxa" x="60" y="76" width="120" height="30" rx="5"/>
<text class="s mono" x="120" y="96" text-anchor="middle">weights</text>
<text class="s m" x="120" y="126" text-anchor="middle">baked in at training</text>
<text class="s m" x="120" y="146" text-anchor="middle">frozen until retrain</text>
<text class="s m" x="120" y="166" text-anchor="middle">cannot cite a source</text>
<rect class="bx" x="260" y="40" width="200" height="150" rx="8"/>
<text class="s h" x="360" y="62" text-anchor="middle">Non-parametric</text>
<rect class="bxo" x="300" y="76" width="120" height="30" rx="5"/>
<text class="s mono" x="360" y="96" text-anchor="middle">doc index</text>
<text class="s m" x="360" y="126" text-anchor="middle">update any time</text>
<text class="s m" x="360" y="146" text-anchor="middle">no retraining</text>
<text class="s m" x="360" y="166" text-anchor="middle">every claim traceable</text>
</svg>
<figcaption>RAG keeps language skill in the weights and moves the facts into an index you can update and cite.</figcaption>
</figure>

Why not just use a huge context window and paste everything? Because of three limits:

1. **Length.** A corpus does not fit, and even the part that fits degrades the model (section 4).
2. **Cost and latency.** Every token in the prompt is paid for on every call.
3. **Precision.** A model given 200 pages and one relevant sentence finds it less reliably
   than a model given the sentence.

So retrieval is not a workaround for small context windows. It is how you choose *what*
context the model sees.

The standard taxonomy ([Gao et al. survey, arXiv:2312.10997](https://arxiv.org/abs/2312.10997))
has three stages: **naive RAG** (chunk, embed, top-k, stuff), **advanced RAG** (better
pre-retrieval, retrieval and post-retrieval steps such as query rewriting, hybrid search,
reranking), and **modular RAG** (swappable modules: routing, memory, tool use, self-check).
This note covers naive RAG done well, which is the foundation everything else stands on.

The seven documented failure points
([Barnett et al., arXiv:2401.05856](https://arxiv.org/abs/2401.05856)) are worth memorizing,
because each maps to a stage of the pipeline:

| # | Failure | Where it is fixed |
|---|---------|-------------------|
| 1 | Missing content | loading / coverage |
| 2 | Missed the top-ranked documents | retrieval, chunking, hybrid search |
| 3 | Not in context (consolidation limits) | context assembly |
| 4 | Not extracted | prompt, parsing of tables |
| 5 | Wrong format | prompt, output schema |
| 6 | Incorrect specificity | prompt, chunk granularity |
| 7 | Incomplete answer | generation strategy |

Notice that five of the seven are not "the LLM is bad". They are pipeline problems.

## 2. Pipeline mechanics

Every RAG system is two pipelines that meet at an index.

**Offline (per document, once, or when a document changes)**

1. **Ingest** - find files, records, pages; keep source metadata and permissions.
2. **Parse** - turn PDFs, HTML, DOCX, tickets into text plus structure (headings, tables).
3. **Chunk** - cut into units small enough to embed and specific enough to match.
4. **Enrich** - attach metadata (source, section path, page, date) and optionally a summary
   or generated context per chunk.
5. **Embed** - one vector per chunk, from the *same* model used at query time.
6. **Index** - write vectors + payload into a vector store (HNSW, IVF, FAISS, Milvus,
   Chroma, pgvector) and the raw text into a document store.

**Online (per question)**

1. **Query understanding** - optionally rewrite, expand, decompose, or classify the query.
2. **Retrieve** - embed the query, search top-*k* (dense), optionally also BM25 (sparse),
   fuse the lists.
3. **Rerank** - score the *k* candidates with a cross-encoder and keep the best *n*.
4. **Assemble** - order, dedupe, compress, add citations, fill the prompt.
5. **Generate** - the LLM answers from the context, with source markers.
6. **Check** - groundedness, format, "is anything missing" (optionally one more retrieval).

<figure class="dg">
<svg viewBox="0 0 520 306" role="img" aria-label="Two lanes. The offline lane runs docs, load, chunk, embed, index once per document. The online lane runs query, embed, top-k, prompt, answer for each question, and reads from the index.">
<defs><marker id="t408pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t408pb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s h" x="16" y="24">offline: once per document</text>
<rect class="bx" x="16" y="36" width="86" height="34" rx="5"/>
<text class="s" x="59" y="58" text-anchor="middle">docs</text>
<rect class="bx" x="114" y="36" width="86" height="34" rx="5"/>
<text class="s" x="157" y="58" text-anchor="middle">load</text>
<rect class="bx" x="212" y="36" width="86" height="34" rx="5"/>
<text class="s" x="255" y="58" text-anchor="middle">chunk</text>
<rect class="bx" x="310" y="36" width="86" height="34" rx="5"/>
<text class="s" x="353" y="58" text-anchor="middle">embed</text>
<rect class="bxa" x="408" y="36" width="86" height="34" rx="5"/>
<text class="s" x="451" y="58" text-anchor="middle">index</text>
<path class="ln" d="M102,53 H112" marker-end="url(#t408pa)"/>
<path class="ln" d="M200,53 H210" marker-end="url(#t408pa)"/>
<path class="ln" d="M298,53 H308" marker-end="url(#t408pa)"/>
<path class="ln" d="M396,53 H406" marker-end="url(#t408pa)"/>
<path class="ln" d="M451,70 V132" marker-end="url(#t408pa)"/>
<text class="s m" x="16" y="164">online: per question</text>
<rect class="bx" x="16" y="176" width="86" height="34" rx="5"/>
<text class="s" x="59" y="198" text-anchor="middle">query</text>
<rect class="bx" x="114" y="176" width="86" height="34" rx="5"/>
<text class="s" x="157" y="198" text-anchor="middle">embed</text>
<rect class="bxa" x="212" y="176" width="86" height="34" rx="5"/>
<text class="s" x="255" y="198" text-anchor="middle">top-k</text>
<rect class="bx" x="310" y="176" width="86" height="34" rx="5"/>
<text class="s" x="353" y="198" text-anchor="middle">prompt</text>
<rect class="bxo" x="408" y="176" width="86" height="34" rx="5"/>
<text class="s" x="451" y="198" text-anchor="middle">answer</text>
<path class="ln" d="M102,193 H112" marker-end="url(#t408pa)"/>
<path class="la" d="M200,193 H210" marker-end="url(#t408pb)"/>
<path class="ln" d="M298,193 H308" marker-end="url(#t408pa)"/>
<path class="ln" d="M396,193 H406" marker-end="url(#t408pa)"/>
<text class="s m" x="16" y="252">the query is embedded with the same model</text>
<text class="s m" x="16" y="272">as the chunks, or the vectors do not compare.</text>
<text class="s m" x="16" y="292">top-k reads the index built above.</text>
</svg>
<figcaption>The offline lane builds the index; the online lane reads it. Both must share one embedding model.</figcaption>
</figure>

Two mechanics details that bite people:

- **Same embedding model, same normalization.** A query embedded by a different model (or
  a different version, or without the instruction prefix the model expects) is a random
  vector relative to your index. Store the model name and version with the index.
- **Top-k is not the answer set.** Retrieve generously (20-100), rerank, then keep 3-8
  chunks for the prompt. The retriever optimizes recall; the reranker and the prompt
  optimize precision.

Retrieval itself has two families. **Sparse** (BM25, TF-IDF) matches words exactly, is fast,
needs no training, and shines on names, codes and rare terms. **Dense** matches meaning: a
bi-encoder maps query and passage into one vector space. DPR showed the gap clearly: a
dual-encoder trained with in-batch and hard negatives beat a strong Lucene-BM25 system by
9-19 points absolute in top-20 passage accuracy on open-domain QA
([Karpukhin et al., arXiv:2004.04906](https://arxiv.org/abs/2004.04906)). Hybrid search
(BM25 + dense, fused with reciprocal rank fusion) is the common default because each covers
the other's misses.

## 3. A basic implementation

The whole naive pipeline is about thirty lines. No framework needed to see the shape:

```python
from sentence_transformers import SentenceTransformer
import numpy as np

embed = SentenceTransformer("BAAI/bge-small-en-v1.5")

# ---- offline ----
docs = load_files("docs/")                       # [{"text": ..., "meta": {...}}]
chunks = [c for d in docs for c in split(d["text"], size=400, overlap=50)]
X = embed.encode([c["text"] for c in chunks], normalize_embeddings=True)  # (N, 384)

# ---- online ----
def answer(question, k=5):
    q = embed.encode([question], normalize_embeddings=True)[0]
    scores = X @ q                               # cosine, because both are unit norm
    top = np.argsort(-scores)[:k]
    context = "\n\n".join(f"[{i+1}] {chunks[j]['text']}" for i, j in enumerate(top))
    return llm(f"""Answer using only the sources. Cite them as [n].
If the answer is not there, say you don't know.

{context}

Question: {question}""")
```

What each line hides:

- `split` - the chunker (section 6): by tokens, on paragraph boundaries, with overlap.
- `normalize_embeddings=True` - then dot product *is* cosine similarity.
- `X @ q` - exact search over *N* vectors. Fine to a few hundred thousand chunks; swap in
  HNSW/FAISS/Milvus after that.
- the prompt - the actual product surface. It carries the grounding instruction, the
  citation format, the refusal rule, and the context order.

The prompt is worth as much attention as the retriever. A minimal grounded prompt has four
parts: a role, a hard constraint ("only the sources"), a citation convention, and an escape
hatch ("say you don't know"). Without the escape hatch the model invents; without the
citation convention you cannot check it.

A production loop adds: metadata filters before search, reranking after it, deduplication,
token-budget trimming, conversation history, and logging of (question, retrieved ids,
answer) for evaluation.

## 4. Context-aware generation

Retrieval decides *what* the model sees; this section is about *how* it sees it. The naive
assumption - a model treats token 1 and token 10,000 the same - is false, and measurably so.

**Position matters.** Liu et al. tested multi-document QA and key-value retrieval with the
gold passage at different positions and found a U-shaped curve: accuracy is highest when the
evidence is at the start or the end of the context, and drops significantly when it sits in
the middle - even for models built for long context
([Lost in the Middle, arXiv:2307.03172](https://arxiv.org/abs/2307.03172)). Practical
consequence: put the most relevant chunks first (or last), not in the middle, and never
assume that adding more retrieved documents is monotonically better.

**Length itself hurts.** Chroma's *Context Rot* study ran 18 LLMs on needle-in-a-haystack,
distractor and long-question tasks and found performance varying non-uniformly with input
length: the drop depends on the task, the model, and how similar the distractors are to the
question - not just on how many tokens there are
([Context Rot, 2025](https://research.trychroma.com/context-rot)). A model that is perfect at
2k tokens is not the same model at 50k. This is the argument for reranking and trimming
instead of stuffing everything that was retrieved.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A U-shaped curve: answer accuracy is high when the evidence is at the start of the context, lowest in the middle, and high again at the end.">
<defs><marker id="t408ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="gr" d="M60,200 H430 M60,200 V40"/>
<text class="s m" x="50" y="46" text-anchor="end">high</text>
<text class="s m" x="50" y="196" text-anchor="end">low</text>
<text class="s m" x="60" y="222" text-anchor="middle">start</text>
<text class="s m" x="245" y="222" text-anchor="middle">middle</text>
<text class="s m" x="430" y="222" text-anchor="middle">end</text>
<text class="s m" x="18" y="120" transform="rotate(-90 18 120)">accuracy</text>
<path class="la" d="M60,62 C130,58 180,168 245,172 C310,168 360,58 430,62"/>
<text class="s ac" x="245" y="194" text-anchor="middle">evidence position in the prompt</text>
<text class="s ok" x="80" y="52">easy</text>
<text class="s wa" x="228" y="158">hard</text>
<text class="s ok" x="400" y="52">easy</text>
</svg>
<figcaption>Recall of the gold passage is U-shaped: strong at the edges, weakest in the middle (Liu et al. 2023).</figcaption>
</figure>

**Chunk context is missing context.** A chunk that says "the rate rises to 4.2% in that case"
is unanswerable alone - "that case" lived in the previous paragraph. Anthropic's *contextual
retrieval* fixes this at index time: ask a cheap model to write a one-sentence context for
each chunk ("this is from ACME's 2023 policy, about parental leave") and prepend it before
embedding and before BM25. Measured on their benchmark, this cut top-20 retrieval failure
by 35% with contextual embeddings, 49% when the same context was added to BM25, and 67%
when combined with reranking (5.7% down to 1.9%). With prompt caching the contextualization
costs about $1.02 per million document tokens
([Anthropic, 2024](https://www.anthropic.com/news/contextual-retrieval)).

**Generation strategies.** When the retrieved set is bigger than the budget, the three classic
shapes are:

- **Stuff** - all chunks in one prompt. Cheapest, best coherence, limited by the window.
- **Map-reduce** - answer each chunk separately, then summarize the answers. Scales, loses
  cross-chunk reasoning, and can drop a detail in the merge.
- **Refine** - answer on the first chunk, then improve the answer with each next chunk.
  Sequential and slower, but keeps one evolving answer.

**Make the model check itself.** Self-RAG trains the model to emit reflection tokens for
"should I retrieve", "is this passage relevant", "is it supported", "is it useful"
([arXiv:2310.11511](https://arxiv.org/abs/2310.11511)). CRAG adds a lightweight retrieval
evaluator that labels the retrieved set correct, incorrect or ambiguous, and falls back to web
search when it is bad ([arXiv:2401.15884](https://arxiv.org/abs/2401.15884)). Both are ways of
turning "context in, answer out" into a loop with a quality gate.

Finally, context engineering for agents
([Anthropic, 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents))
adds two ideas that apply directly: keep the context **small and high-signal** (every token
competes for attention), and prefer **just-in-time retrieval** (let the agent search with
tools) over pre-loading everything. For a fixed pipeline, the same ideas translate to
reranking, compression, and deduplication.

## 5. Document loading

Garbage in, garbage out is literal here: the retriever can only find what the parser kept.
Loading is the least glamorous and most failure-prone stage.

**What loading produces.** Not a string - a list of *elements* with structure:

```text
Document(source="policy.pdf", page=3)
  ├─ Title("Parental Leave")
  ├─ NarrativeText("New parents receive 16 weeks ...")
  ├─ Table(caption="Leave by region", rows=[...])
  └─ ListItem("Submit the form within 30 days.")
```

Keeping the element type, the heading path, the page number and the table structure is what
lets the chunker cut on real boundaries and lets the prompt cite "policy.pdf, p.3".

**Parsers.**

- **Docling** (IBM, [arXiv:2408.09869](https://arxiv.org/abs/2408.09869),
  [docs](https://docling-project.github.io/docling/)) does layout analysis, reading order,
  table structure recognition and OCR for PDFs and office formats, and exports Markdown,
  JSON or its DocTags representation. It is the current default for "I have PDFs".
- **Unstructured** ([docs](https://docs.unstructured.io/)) partitions files into typed
  elements (`Title`, `NarrativeText`, `Table`, `ListItem`, `Header`, `Footer`, ...) with a
  `fast` strategy (rules) and a `hi_res` strategy (layout model + OCR). Its element types are
  the de facto vocabulary.
- **LlamaIndex `SimpleDirectoryReader`** walks a directory, picks a reader per extension
  through `file_extractor`, and returns `Document` objects with metadata
  ([docs](https://developers.llamaindex.ai/python/framework/module_guides/loading/simpledirectoryreader/)).
- For HTML, tickets, emails and code, plain extraction plus the surrounding metadata
  (title, author, timestamp, URL) is usually enough.

**What to keep from each document**

- `source` (path or URL), `title`, `page`, `section` path, `modified_at`, `mime_type`
- access control (who may see it) - filter on it at query time, never at display time
- a stable `doc_id` and `chunk_id` so an answer can point back and a re-index can replace

**Loading pitfalls**

- PDF text order: two-column layouts and tables come out interleaved unless the parser knows
  layout. This is the single biggest cause of "the answer is in the document but not in the index".
- Headers, footers and page numbers repeat on every page and pollute every chunk.
- Scanned pages have no text layer; without OCR they are silently empty.
- Spreadsheets and tables: keep the header with each row, or the row means nothing.
- Duplicates (the same file in three folders) inflate retrieval and crowd out diversity;
  dedupe by content hash.
- Incremental updates: you need a way to delete and re-add one document without rebuilding
  the whole index.

## 6. Document chunking

A chunk is the unit of retrieval, of embedding and of context. Its size is the central
trade-off of the whole pipeline:

- **Too small** - precise matching, but the chunk may not contain the answer; the model gets
  fragments and has to guess.
- **Too large** - the answer is present, but the embedding is an average over many topics, so
  the match is vague; and you burn context on irrelevant text.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two chunks. The small chunk matches the query precisely but holds only part of the answer. The large chunk holds the whole answer but its embedding mixes several topics, so the match is less precise.">
<defs><marker id="t408da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one size never wins</text>
<text class="s h" x="20" y="52">small chunk (200 tokens)</text>
<rect class="bx" x="20" y="62" width="180" height="60" rx="5"/>
<rect class="bxo" x="28" y="70" width="70" height="18" rx="3"/>
<text class="s" x="63" y="83" text-anchor="middle">answer bit</text>
<text class="s m" x="28" y="106">... but the rest is gone</text>
<text class="s ok" x="20" y="146">match: precise</text>
<text class="s wa" x="20" y="166">answer: may be cut</text>
<text class="s h" x="260" y="52">large chunk (1200 tokens)</text>
<rect class="bx" x="260" y="62" width="200" height="60" rx="5"/>
<rect class="bxo" x="268" y="70" width="70" height="18" rx="3"/>
<text class="s" x="303" y="83" text-anchor="middle">answer bit</text>
<text class="s m" x="268" y="106">topic A, topic B, topic C ...</text>
<text class="s ok" x="260" y="146">answer: present</text>
<text class="s wa" x="260" y="166">match: diluted vector</text>
<path class="ln" d="M20,196 H460"/>
<text class="s m" x="20" y="218">goal: unit of matching = unit of meaning = unit of context</text>
</svg>
<figcaption>Small chunks match well but carry little; large chunks carry the answer but match vaguely.</figcaption>
</figure>

**The mechanics**

- Measure in **tokens of the embedding model's tokenizer**, not characters. 400 tokens is
  not 400 words.
- Respect the embedding model's max length: text past it is silently truncated, so an
  oversized chunk is embedded from its prefix only.
- **Overlap** (typically 10-20%) protects a sentence split across a boundary. It also
  duplicates content: more index, more near-duplicate hits, and fuzzy evaluation (Chroma
  measured exactly this, below).
- **Split on structure first**: headings, then paragraphs, then sentences, then words. A
  chunk that starts mid-sentence is a chunk that starts mid-idea.
- **Carry metadata into the chunk** (heading path, source, page). It costs nothing at
  retrieval and everything without.
- **Prepend rather than append** context. Models and embeddings weight the start of a chunk more.

**What the evidence says**

Chroma's chunking evaluation
([Smith & Troynikov, 2024](https://research.trychroma.com/evaluating-chunking)) built a
token-level ground truth and scored strategies by recall, precision and IoU. Findings:

- Different strategies differ by up to **9% in recall** - chunking is a real variable, not a detail.
- `RecursiveCharacterTextSplitter` at **200 tokens, no overlap** was a strong all-round baseline.
- The OpenAI Assistants default (800 tokens, 400 overlap) did poorly - a reminder that
  defaults are not tuned for your corpus.
- Overlap generally **hurt IoU**: duplicated text makes chunks look more relevant than they are.
- `LLMSemanticChunker` had the highest recall (91.9%); `ClusterSemanticChunker` at 200 tokens
  had the best precision and IoU.

On financial reports, Jimeno Yepes et al. found that element-based chunking (tables and
sections kept whole, with metadata) beat naive paragraph chunking for RAG, and that small
chunks with metadata plus a reranker worked best
([arXiv:2402.05131](https://arxiv.org/abs/2402.05131)). Different corpora, different optima -
which is why chunking must be measured on *your* documents.

## 7. Chunking philosophies

Six families, from dumbest to smartest, with when each wins:

1. **Fixed-size / token window.** Cut every *n* tokens with overlap. Simple, uniform, fast.
   Good for prose with no structure, bad across tables and headings.
   (*When:* baseline, logs, transcripts.)

2. **Recursive / structure-aware.** Try separators in order: `\n\n`, `\n`, sentence end,
   space. This is `RecursiveCharacterTextSplitter` and LlamaIndex's `SentenceSplitter`.
   Keeps paragraphs and sentences whole. (*When:* default for mixed prose.)

3. **Element / layout-aware.** Chunk on the parser's structure: one section per chunk, a
   table kept whole with its caption and header, a list kept together. Docling's
   `HierarchicalChunker` emits one chunk per document element and carries headings and
   captions into the chunk; its `HybridChunker` then merges/splits to a token budget and
   repeats table headers when a table must be split
   ([Docling chunking docs](https://docling-project.github.io/docling/concepts/chunking/)).
   Unstructured chunks "by title" the same way. (*When:* PDFs, reports, contracts, anything
   with real structure.)

4. **Semantic.** Embed sentences, cut where consecutive embeddings diverge (a breakpoint
   threshold), or cluster sentences into *n* groups. Chroma's numbers above show it can win
   on recall; it costs an embedding pass per sentence and can produce wildly uneven chunk
   sizes. (*When:* long unstructured prose where topics drift without headings.)

5. **Granularity-first.** Choose the retrieval unit to be the smallest thing that answers a
   question. Dense X Retrieval compared passages, sentences and **propositions** (self-contained
   factual statements) and found proposition-level retrieval beat passage-level on their
   benchmark ([arXiv:2312.06648](https://arxiv.org/abs/2312.06648)). At the other end,
   RAPTOR summarizes clusters recursively into a tree, so a query can hit a leaf detail or a
   high-level summary ([arXiv:2401.18059](https://arxiv.org/abs/2401.18059)). (*When:* you can
   afford an LLM pass at index time.)

6. **Late chunking.** Chunk boundaries are chosen as usual, but the *embedding* is computed
   differently: embed the whole document with a long-context embedding model, then mean-pool
   the token embeddings inside each chunk boundary. Each chunk vector has seen the whole
   document. Günther et al. report BEIR nDCG@10 gains over naive chunking - NFCorpus from
   23.46 to 29.98 - with the benefit growing on longer documents
   ([arXiv:2409.04701](https://arxiv.org/abs/2409.04701),
   [Jina blog](https://jina.ai/news/late-chunking-in-long-context-embedding-models/)).
   (*When:* your embedding model has a long context and your documents are long.)

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Late chunking: the whole document goes through the embedding model first, producing token vectors. Then each chunk boundary pools its own token vectors into one chunk vector, so each chunk embedding carries document context.">
<defs><marker id="t408ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">late chunking</text>
<rect class="bx" x="20" y="40" width="440" height="32" rx="5"/>
<text class="s mono" x="240" y="61" text-anchor="middle">whole document (fits the long-context model)</text>
<path class="ln" d="M240,72 V94" marker-end="url(#t408ea)"/>
<rect class="bxa" x="150" y="96" width="180" height="28" rx="5"/>
<text class="s" x="240" y="115" text-anchor="middle">embedding model</text>
<path class="ln" d="M240,124 V146" marker-end="url(#t408ea)"/>
<g class="fa">
<rect x="20" y="150" width="16" height="10" rx="2"/><rect x="40" y="150" width="16" height="10" rx="2"/><rect x="60" y="150" width="16" height="10" rx="2"/><rect x="80" y="150" width="16" height="10" rx="2"/><rect x="100" y="150" width="16" height="10" rx="2"/><rect x="120" y="150" width="16" height="10" rx="2"/><rect x="140" y="150" width="16" height="10" rx="2"/><rect x="160" y="150" width="16" height="10" rx="2"/><rect x="180" y="150" width="16" height="10" rx="2"/><rect x="200" y="150" width="16" height="10" rx="2"/><rect x="220" y="150" width="16" height="10" rx="2"/><rect x="240" y="150" width="16" height="10" rx="2"/><rect x="260" y="150" width="16" height="10" rx="2"/><rect x="280" y="150" width="16" height="10" rx="2"/><rect x="300" y="150" width="16" height="10" rx="2"/><rect x="320" y="150" width="16" height="10" rx="2"/><rect x="340" y="150" width="16" height="10" rx="2"/><rect x="360" y="150" width="16" height="10" rx="2"/><rect x="380" y="150" width="16" height="10" rx="2"/><rect x="400" y="150" width="16" height="10" rx="2"/><rect x="420" y="150" width="16" height="10" rx="2"/><rect x="440" y="150" width="16" height="10" rx="2"/>
</g>
<text class="s m" x="20" y="180">token vectors, each already aware of the whole document</text>
<path class="gr" d="M20,196 H150 M150,196 V208 M150,196 H290 M290,196 V208 M290,196 H460 M460,196 V208"/>
<rect class="bxo" x="55" y="212" width="80" height="26" rx="4"/>
<text class="s mono" x="95" y="230" text-anchor="middle">chunk 1</text>
<rect class="bxo" x="210" y="212" width="80" height="26" rx="4"/>
<text class="s mono" x="250" y="230" text-anchor="middle">chunk 2</text>
<rect class="bxo" x="370" y="212" width="80" height="26" rx="4"/>
<text class="s mono" x="410" y="230" text-anchor="middle">chunk 3</text>
<text class="s m" x="20" y="264">pool tokens per boundary: the cut happens after embedding, not before.</text>
</svg>
<figcaption>Late chunking embeds the whole document first, then pools each chunk's tokens, so every chunk vector carries document context.</figcaption>
</figure>

Two more philosophies cross the others:

- **Contextual chunking** (Anthropic): keep normal chunks, but prepend a generated
  one-sentence context to each before indexing. It is chunk-level, model-generated metadata.
- **Summary-augmented**: index a chunk together with a short summary of it, or index the
  summary as a separate entry pointing at the chunk. RAPTOR generalizes this to a tree.

A practical default for a new corpus: parse with structure, chunk by section with a
200-500 token cap and no overlap, keep the heading path in metadata, then measure recall on
20 real questions before trying anything fancier.

## 8. Parent-child chunking

The trade-off in section 6 has a clean escape: use **different units for matching and for
context**. Index small children (precise vectors), but hand the model the parent that
contains them (complete answer). This is "small-to-big", and every major framework ships it.

**Parent document retriever** (LangChain). Split documents into large parents and small
children. Store parents in a docstore keyed by id; store each child in the vector index with
`parent_id` in its metadata. On query: match children, look up their parents, dedupe, return
the parents. The
[LangChain docs](https://docs.langchain.com/oss/python/langchain/chunking#retrieve-more-context-than-you-embed)
state the pattern plainly: "Small chunks match precisely, but they can leave out the
surrounding context a model needs to answer."

**Sentence window** (LlamaIndex). Index one sentence per node, but keep `window` = the *k*
sentences before and after in metadata. Retrieve the sentence, then a
`MetadataReplacementPostProcessor` swaps the node text for the window
([LlamaIndex node postprocessors](https://developers.llamaindex.ai/python/framework/module_guides/querying/node_postprocessors/node_postprocessors/)).
Cheapest version: the match is a sentence, the context is a paragraph.

**Hierarchical + auto-merge** (LlamaIndex). `HierarchicalNodeParser` builds a tree with, by
default, 2048 / 512 / 128-token levels. Leaves are indexed. `AutoMergingRetriever` checks
whether enough children of a parent were retrieved (a majority threshold) and, if so, returns
the parent instead of the scattered children
([Auto Merging Retriever](https://developers.llamaindex.ai/python/framework/integrations/retrievers/auto_merging_retriever/)).
This is dynamic: it expands only when the evidence agrees.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="One parent document holds four child chunks. Only the children are indexed. A query matches child 2, and the system returns the whole parent to the model.">
<defs><marker id="t408fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t408fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">match small, return big</text>
<rect class="bx" x="20" y="40" width="260" height="120" rx="7"/>
<text class="s m" x="34" y="60">parent (section, 1200 tokens)</text>
<rect class="bx" x="34" y="72" width="230" height="18" rx="3"/>
<text class="s" x="42" y="85">child 1</text>
<rect class="bxo" x="34" y="96" width="230" height="18" rx="3"/>
<text class="s" x="42" y="109">child 2  (match)</text>
<rect class="bx" x="34" y="120" width="230" height="18" rx="3"/>
<text class="s" x="42" y="133">child 3</text>
<text class="s m" x="34" y="152">one parent, many children</text>
<path class="ln" d="M280,90 H320" marker-end="url(#t408fa)"/>
<rect class="bxa" x="322" y="70" width="120" height="40" rx="5"/>
<text class="s" x="382" y="88" text-anchor="middle">index</text>
<text class="s m" x="382" y="104" text-anchor="middle">children only</text>
<text class="s" x="20" y="196">query -> child 2 -> parent_id -> docstore</text>
<path class="lo" d="M322,130 H302 V222 H282" marker-end="url(#t408fb)"/>
<rect class="bxo" x="20" y="206" width="260" height="36" rx="5"/>
<text class="s" x="150" y="228" text-anchor="middle">parent goes into the prompt</text>
<text class="s m" x="340" y="196">the model never</text>
<text class="s m" x="340" y="214">sees a fragment</text>
<text class="s m" x="340" y="232">without its section</text>
</svg>
<figcaption>Children are what gets matched; the parent is what gets read. The docstore maps one to the other.</figcaption>
</figure>

**Costs and traps**

- **Index size and storage**: children are many, parents are stored separately. Budget for a
  docstore, not just a vector DB.
- **Duplicates**: five matching children from one parent become one parent - dedupe by parent id,
  or the prompt repeats the same section five times.
- **Budget overflow**: parents can be large. Cap the total parent tokens and rank parents by
  their best child score.
- **Precision loss**: if a child matches for a reason that lives only in the child, the parent
  adds noise. Usually worth it; measure it.
- **Staleness**: children and parents must be updated together on re-index.

**How to know it helped.** Build 20-50 question/answer pairs with the true source spans.
Measure retrieval recall@k at the parent level, answer correctness with and without the
parent expansion, and the prompt tokens per query. Parent-child usually wins on answer
completeness and loses on tokens - know which one you are paying for.

## Sources

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering*, [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
- Izacard & Grave, *Leveraging Passage Retrieval with Generative Models for Open Domain QA* (FiD), [arXiv:2007.01282](https://arxiv.org/abs/2007.01282)
- Liu et al., *Lost in the Middle*, [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
- Gao et al., *RAG for Large Language Models: A Survey*, [arXiv:2312.10997](https://arxiv.org/abs/2312.10997)
- Wang et al., *Searching for Best Practices in RAG*, [arXiv:2407.01219](https://arxiv.org/abs/2407.01219)
- Barnett et al., *Seven Failure Points When Engineering a RAG System*, [arXiv:2401.05856](https://arxiv.org/abs/2401.05856)
- Chen et al., *Dense X Retrieval*, [arXiv:2312.06648](https://arxiv.org/abs/2312.06648)
- Sarthi et al., *RAPTOR*, [arXiv:2401.18059](https://arxiv.org/abs/2401.18059)
- Günther et al., *Late Chunking*, [arXiv:2409.04701](https://arxiv.org/abs/2409.04701)
- Jimeno Yepes et al., *Financial Report Chunking for Effective RAG*, [arXiv:2402.05131](https://arxiv.org/abs/2402.05131)
- Auer et al., *Docling Technical Report*, [arXiv:2408.09869](https://arxiv.org/abs/2408.09869)
- Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE), [arXiv:2212.10496](https://arxiv.org/abs/2212.10496)
- Asai et al., *Self-RAG*, [arXiv:2310.11511](https://arxiv.org/abs/2310.11511)
- Yan et al., *Corrective RAG*, [arXiv:2401.15884](https://arxiv.org/abs/2401.15884)
- Smith & Troynikov, *Evaluating Chunking Strategies for Retrieval*, [Chroma](https://research.trychroma.com/evaluating-chunking)
- Hong et al., *Context Rot*, [Chroma](https://research.trychroma.com/context-rot)
- Anthropic, *Introducing Contextual Retrieval*, [anthropic.com](https://www.anthropic.com/news/contextual-retrieval)
- Anthropic, *Effective context engineering for AI agents*, [anthropic.com](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Pinecone, *Chunking Strategies for LLM Applications*, [pinecone.io](https://www.pinecone.io/learn/chunking-strategies/)
- Docling, [chunking concepts](https://docling-project.github.io/docling/concepts/chunking/)
- LlamaIndex, [SimpleDirectoryReader](https://developers.llamaindex.ai/python/framework/module_guides/loading/simpledirectoryreader/), [node parsers](https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/), [auto-merging retriever](https://developers.llamaindex.ai/python/framework/integrations/retrievers/auto_merging_retriever/)
- LangChain, [chunking: retrieve more context than you embed](https://docs.langchain.com/oss/python/langchain/chunking#retrieve-more-context-than-you-embed)
