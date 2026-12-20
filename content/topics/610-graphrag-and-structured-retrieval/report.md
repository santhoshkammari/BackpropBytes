# 610 — GraphRAG and Structured Retrieval

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Question Answering & RAG
**Status:** done

## What it is

Chunk RAG treats the corpus as a bag of passages: embed each chunk, retrieve the nearest
ones, put them in the prompt. GraphRAG (graph-based retrieval-augmented generation) treats
the corpus as a *structure* instead. An LLM reads the documents and writes down entities,
the relationships between them, and often claims attached to them. That extraction becomes
a knowledge graph. The graph is then clustered into communities, each community gets an
LLM-written summary, and retrieval walks the structure rather than a flat vector index.

*Structured retrieval* is the wider family: any index whose unit is a structure rather than
a chunk. Graphs are the most popular member, but the same idea covers summary trees
(RAPTOR), tables and SQL schemas (Text-to-SQL), property graphs queried with Cypher, and
routers that pick a structure per question (StructRAG).

The motivation is simple. Some questions have no single chunk as their answer:

- **Multi-hop** — "Who founded the company that built X?" The facts live in two places,
  joined by an entity.
- **Global** — "What are the main themes across these 500 reports?" The answer is a
  summary of the whole corpus, not any one passage.
- **Relational** — "Which suppliers connect these two subsidiaries?" The answer is a path.
- **Auditable** — "Where exactly does the claim come from?" A graph can point from an
  answer back to the entity, the relationship, and the text units that mention it.

## From chunks to a graph: the Microsoft GraphRAG pipeline

The reference implementation (Edge et al., 2024; `microsoft/graphrag`) defines the
canonical pipeline:

| # | Stage | What happens | Output |
|---|---|---|---|
| 1 | Text units | Documents are split into overlapping chunks (600 tokens, 100 overlap in the paper) | text units, each with an id |
| 2 | Extraction | An LLM reads each chunk and extracts entities, relationships and optional claims, with descriptions and severity/weight | entity and relationship records |
| 3 | Merging | Same-named entities and edges are merged, descriptions concatenated, mentions linked back to text units | one graph + provenance |
| 4 | Communities | Hierarchical Leiden clustering partitions the graph at several levels, coarse to fine | community ids per level |
| 5 | Reports | An LLM summarizes each community bottom-up: leaf communities from their entities and edges, higher levels from child reports | community reports |
| 6 | Query | Global search, local search or DRIFT over the reports and graph | answer |

Notes on the stages:

- **Extraction is the expensive part.** It is one LLM call per chunk (plus "gleaning"
  passes that ask for anything missed), and it is what turns prose into structure. The
  paper's Podcast corpus was 1,669 chunks of 600 tokens; indexing took 281 minutes with
  gpt-4-turbo on a 16 GB VM.
- **Communities are hierarchical.** Leiden (Traag et al., 2019) is used because it
  guarantees well-connected communities, unlike plain Louvain, which can leave
  communities internally disconnected. Each level is a different zoom: level 0 is broad
  themes, deeper levels are tight groups.
- **Reports are summaries of summaries.** A leaf report is written from its entities,
  relationships and claims; a parent report is written from its children's reports. That
  is why the top level is cheap to read and the bottom level is detailed.
- **The graph is not the retrieval unit by itself.** GraphRAG still stores text chunks and
  embeddings; the graph decides *what* to pull and *how* to summarize it.

On the same ~1M-token Podcast corpus the resulting graph was 8,564 nodes and 20,691 edges
(News: 15,754 nodes and 19,520 edges).

## Query modes

| Mode | Question it fits | How it works |
|---|---|---|
| **Global search** | Corpus-wide sensemaking: "main themes", "how do these incidents differ" | Map: each community report (at a chosen level) answers the question with a helpfulness score. Reduce: the best partial answers are concatenated until the context is full, then a final answer is generated. |
| **Local search** | Entity-centric: "What did the regulator say about this bank?" | Match entities in the question, fan out to their relationships, claims, community context and source text units, rank, and answer from that bundle. |
| **DRIFT** | A mix: a broad question that needs follow-ups | Starts from community context (like global), then runs local-style follow-up searches on what it finds, priming each round with what earlier rounds learned. |

Global search is map-reduce over summaries, so its cost depends on the number of reports
you map over, not on corpus size directly. Local search is closer to ordinary RAG but the
candidate set comes from graph neighbors instead of embedding distance alone.

## What the evidence says

GraphRAG is not a free win, and the literature is now clear about where it helps.

**The original paper (2404.16130).** On ~1M-token corpora, GraphRAG's global approaches
beat vector RAG on answer *comprehensiveness* (win rates 72–83% for podcasts, 72–80% for
news) and *diversity* (75–82% and 62–71%) in LLM-judged head-to-head comparisons. Vector
RAG remained the most *direct*: for a question one passage answers, it is hard to beat.
Root-level community summaries used 9×–43× fewer query tokens than map-reduce text
summarization, and over 97% fewer than summarizing all source text.

**GraphRAG-Bench (2506.05690).** A systematic evaluation across construction, retrieval
and generation found that GraphRAG helps on complex reasoning, contextual summarization
and creative generation, but *not* on simple fact retrieval. Vanilla RAG can win there: the
study cites 13.4% lower accuracy on Natural Questions for a GraphRAG system, with a 16.6%
accuracy drop on time-sensitive questions that need fresh knowledge. Its conclusion is
that graph structure pays off as question difficulty and required context grow, and that
graph construction quality bounds everything downstream.

**LazyGraphRAG (Microsoft Research).** The same team's later design defers the expensive
graph work: it uses a lightweight graph during indexing and does the community summarization
lazily at query time. Reported: indexing cost is 0.1% of full GraphRAG, and global query
cost is more than 700× lower, at comparable answer quality.

**E²GraphRAG (2505.24226).** Frames the trade-off as a Pareto frontier: most GraphRAG
variants buy accuracy with many LLM calls, and cheaper extraction plus better repair can
move the frontier rather than just sliding along it.

## The variant family

| System | Structure | One-line idea |
|---|---|---|
| **GraphRAG** (Microsoft) | entity graph + hierarchical communities | Extract a graph, summarize communities, answer globally by map-reduce over the summaries. |
| **LightRAG** (2410.05779) | entity graph, no reports | Dual-level retrieval: low level for specific entities and relations, high level for themes. Incremental update inserts new nodes/edges without rebuilding the index. |
| **HippoRAG** (2405.14831) | entity graph as memory | Personalized PageRank from entities named in the question spreads activation through the graph, returning a multi-hop context in one retrieval step. Up to 20% better on multi-hop QA than the previous best, 10–30× cheaper and 6–13× faster than iterative IRCoT. |
| **HippoRAG 2** (2502.14802) | graph + passages + schema | Adds passage nodes and open-schema extraction; frames it as non-parametric continual learning: associativity, senses, and continual updates. |
| **RAPTOR** (2401.18059) | summary tree | Recursively cluster chunks, summarize each cluster, and retrieve from every level of the tree ("collapsed tree"). No relations, but the same idea: structure beats flat chunks for broad questions. |
| **StructRAG** (2410.08815, ICLR 2025) | router over structures | A router picks one of five structure types per task: table for statistics, graph for long chains, algorithm for planning, catalogue for summarization, chunk for single-hop. It then reconstructs the documents in that shape and reasons over it. A 7B router can be DPO-trained. |
| **E²GraphRAG** (2505.24226) | graph, efficiency-focused | Rethinks extraction and summarization to get more accuracy per LLM call. |

Three design axes separate them:

1. **What is extracted** — entities and relations only, or claims, passages, schemas too.
2. **What is summarized** — nothing (LightRAG), communities (GraphRAG), or clusters of
   chunks (RAPTOR).
3. **How retrieval moves** — map-reduce over summaries (GraphRAG global), graph walk or
   PageRank (HippoRAG), keyword/entity match plus neighbors (LightRAG, local search), or a
   router that picks the structure (StructRAG).

## Structured retrieval beyond graphs

The graph is one structure among many, and production stacks usually mix them.

- **Property graphs + Cypher.** Neo4j's GraphRAG package builds a KG from unstructured
  text with a pipeline: loader → splitter → chunk embedder → schema builder → lexical graph
  → entity/relation extractor → entity resolver (exact, semantic, fuzzy) → pruner →
  writer. Retrieval can then be vector search, Cypher, or both.
- **Retriever types in LlamaIndex's PropertyGraphIndex** show the menu: `LLMSynonymRetriever`
  (LLM expands the question into graph keywords), `VectorContextRetriever` (embedding match
  on nodes, then expand), `TextToCypherRetriever` (LLM writes Cypher), and
  `CypherTemplateRetriever` (fill a vetted query template).
- **Tables and SQL.** Text-to-SQL is structured retrieval over a schema: the structure
  (tables, columns, foreign keys) is the index. It is the right structure for aggregation
  questions that a chunk bag cannot answer.
- **Trees and catalogues.** Summary trees (RAPTOR) and catalogues are cheap structures
  when the question is broad but not relational.

The engineering rule: **pick the smallest structure that answers the question.** A chunk
index is a structure too, and often enough.

## When graph beats chunk RAG

Use a graph when most of these hold:

- The question needs several linked facts (multi-hop), or asks about relationships,
  paths, or "who is connected to whom".
- The question is corpus-global ("themes", "differences", "risks") and no chunk contains
  the answer.
- Answers must be audited back to source passages.
- The corpus is stable enough to justify indexing, or the system supports incremental
  updates.
- You have a schema (or can extract one) and entity resolution you trust; noisy extraction
  adds edges that look authoritative and are wrong.

Stay with chunk RAG (or add a summary layer) when:

- Most questions are simple fact lookup, or time-sensitive and need the freshest text.
- The corpus changes constantly and re-indexing is unaffordable.
- The corpus is small enough to fit selected chunks in context.
- Latency and cost budgets are tight and the graph's gains would be marginal.

A practical ladder, cheapest first: chunk retrieval → chunk + rerank → summary tree →
entity graph with local search → entity graph with community reports → agentic router that
chooses among them.

## Costs, failure modes and evaluation

- **Indexing cost** scales with corpus tokens × extraction calls, plus one summarization
  call per community. It is the dominant cost; the GraphRAG paper's 281 minutes for 1M
  tokens is a useful order of magnitude, and LazyGraphRAG exists precisely to cut it.
- **Query cost** for global search scales with the number of reports mapped, not with raw
  corpus size; root-level summaries are the cheap extreme.
- **Extraction quality is the ceiling.** Missed entities and wrong relations cannot be
  repaired at query time. Evaluate extraction (precision/recall on a sample) before tuning
  retrieval.
- **Entity duplication** is the classic bug: "IBM", "I.B.M." and "International Business
  Machines" become three nodes. Use normalization plus embedding/fuzzy resolution.
- **Community reports hallucinate** like any summary, and errors propagate upward because
  parents are built from children.
- **Staleness**: full rebuilds are expensive, so incremental update (LightRAG-style) or
  lazy summarization is what makes graph RAG operable.
- **Evaluate in stages** (GraphRAG-Bench's lesson): graph construction, retrieval, and
  generation each have their own metrics; an end-to-end score hides which stage failed.
  Also check the baseline honestly: plain RAG with reranking is a strong opponent.

## Sources

- Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*, arXiv:2404.16130.
- Microsoft GraphRAG docs: indexing dataflow, outputs, global/local/DRIFT search, `microsoft.github.io/graphrag`.
- Microsoft Research, *LazyGraphRAG: setting a new standard for quality and cost*.
- Xiang et al., *When to use Graphs in RAG: A Comprehensive Analysis for Graph Retrieval-Augmented Generation* (GraphRAG-Bench), arXiv:2506.05690.
- Guo et al., *LightRAG: Simple and Fast Retrieval-Augmented Generation*, arXiv:2410.05779.
- Gutiérrez et al., *HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs*, arXiv:2405.14831.
- Gutiérrez et al., *From RAG to Memory: Non-Parametric Continual Learning for LLMs* (HippoRAG 2), arXiv:2502.14802.
- Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*, arXiv:2401.18059.
- Li et al., *StructRAG: Boosting Knowledge Intensive Reasoning of LLMs via Inference-time Hybrid Information Structurization*, arXiv:2410.08815 (ICLR 2025).
- Zhao et al., *E²GraphRAG: Advancing the Empirical Pareto Frontier in Efficiency and Effectiveness for Graph-based RAG*, arXiv:2505.24226.
- Traag et al., *From Louvain to Leiden: guaranteeing well-connected communities*, arXiv:1810.08473.
- Surveys: Peng et al., arXiv:2408.08921; Han et al., arXiv:2501.00309; Zhang et al., arXiv:2501.13958.
- Neo4j GraphRAG for Python (knowledge graph builder, retriever docs); LlamaIndex PropertyGraphIndex docs.
