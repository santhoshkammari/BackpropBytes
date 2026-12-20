# 406 — Tooling & production

**Part:** 11 Retrieval, Search & Generative Models > Vector Indexes & Databases > Tooling & production
**Status:** done
**Started:** 2026-12-20
**Method:** Primary docs and papers → notes → report

This is the practical layer of the vector branch: which tool does what, what each one costs you in memory and operations, and where the production failure modes hide. The algorithms (HNSW, IVF, PQ, DiskANN) are covered by the sibling topics. Here the question is how they are packaged, filtered, scaled and served.

## The stack in one picture

Four layers get confused with each other because marketing calls all of them "vector database":

1. **Index library** (FAISS): the ANN data structure as a library. You own everything around it.
2. **Embedded store / extension** (Chroma embedded, pgvector, sqlite-vec, LanceDB): persistence and a query API, often inside an existing database or process.
3. **Vector database** (Qdrant, Weaviate, Milvus): a server with collections, metadata indexes, replication, sharding, auth, backups.
4. **Managed service** (Pinecone, Zilliz Cloud, Qdrant Cloud, Weaviate Cloud, Chroma Cloud): the database operated for you, usually with usage-based pricing.

```mermaid
flowchart TB
    L["Index library<br/>FAISS"] --> E["Embedded store or extension<br/>Chroma embedded, pgvector, LanceDB"]
    E --> D["Vector database<br/>Qdrant, Weaviate, Milvus"]
    D --> M["Managed service<br/>Pinecone, Zilliz Cloud, Qdrant Cloud"]
    subgraph adds["What each layer adds"]
      A1["ANN index + tuning knobs"]
      A2["persistence, CRUD, metadata filter"]
      A3["shards, replicas, tenants, auth, backups"]
      A4["no ops, elastic capacity, metered cost"]
    end
    L --- A1
    E --- A2
    D --- A3
    M --- A4
```

The rest of this note walks down that stack, then covers the two cross-cutting production topics: filtering and scaling.

## FAISS: the index toolkit

FAISS (Facebook AI Similarity Search) is a C++ library with Python bindings for efficient similarity search and clustering of dense vectors (https://github.com/facebookresearch/faiss). It is the reference implementation of most classical ANN index families and the thing many vector databases embed or imitate. Version 1.16.1 was released 2026-12-04 (https://github.com/facebookresearch/faiss/blob/main/CHANGELOG.md).

**It is a library, not a database.** There is no server, no user management, no metadata store, no transactions. It stores vectors and integer ids; persistence is `write_index` / `read_index` to a file. String ids are not supported (https://github.com/facebookresearch/faiss/wiki/FAQ). Metadata filtering, tenant isolation, replication and backups are all your code.

Its index families (https://github.com/facebookresearch/faiss/wiki/Faiss-indexes):

| Family | Index | Idea | Bytes per vector |
| --- | --- | --- | --- |
| Exact | `IndexFlatL2` / `IndexFlatIP` | brute-force scan | `4*d` |
| IVF | `IndexIVFFlat` | k-means cells, scan `nprobe` of them | `4*d + 8` |
| PQ | `IndexPQ` | split into `M` subvectors, one byte each | `M` |
| IVF-PQ | `IndexIVFPQ` | cells + compressed codes | `M` + overhead |
| HNSW | `IndexHNSWFlat` | multilayer proximity graph | `4*d + M*2*4` |
| LSH | `IndexLSH` | random-projection hashing | `ceil(nbits/8)` |
| SQ | `IndexScalarQuantizer` | 8-bit (or 4/6-bit) scalar codes | about `d` |

Numbers that matter in practice:

- HNSW memory is `(d*4 + M*2*4)` bytes per vector: the raw vector plus 2·M neighbours at 4 bytes per id (https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index). At `d=768`, `M=32` that is about 3.3 KB per vector, so 10M vectors is about 33 GB.
- IVF `nlist` starts around `4*sqrt(N)` to `16*sqrt(N)`; `nprobe` is tuned at query time for the recall/latency point you need (https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index).
- PQ gives `M` bytes per vector. `M=64` on 768-d vectors is 48x smaller than float32, at a recall cost that a reranker can partly recover.
- IVF and PQ need a **training** step on representative vectors; Flat and HNSW do not.
- All FAISS indexes live in the process's RAM (https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index). Searches can run concurrently from several threads, but additions are not thread-safe (https://github.com/facebookresearch/faiss/wiki/FAQ).
- Cosine similarity is not a separate index: normalize vectors and use inner product (`IndexFlatIP`).
- GPU indexes exist for building and serving (`faiss-gpu`), and are the usual reason to reach for FAISS in a research pipeline.

Use FAISS when you want the index primitive inside your own service, for offline experiments, for clustering/quantization utilities, or for a single-process RAG prototype where SQLite or Postgres already holds the metadata. Do not use it as your production "vector database" unless you are prepared to build the database around it.

## The vector database landscape

A vector database is what you get when you put the index inside a database: durable storage, a schema, CRUD by id, metadata indexes, filtering, replication, sharding, snapshots, authentication and an API. The five systems in the syllabus (plus Milvus, next section) sit at different points on the convenience/control line.

### Pinecone

Fully managed and proprietary; no self-hosted option. The serverless design stores each namespace's data as immutable **slabs** in distributed object storage, with a **memtable** for recent writes, a request log for durability, and separate **query routers** and **query executors** for reads (https://docs.pinecone.io/guides/get-started/architecture). Writes and reads scale independently. Namespaces are the multitenancy unit, and metadata filters are applied by the executors *before* finding the best matches. The older pod-based indexes are legacy. You get zero ops and elastic scale; you give up control of index parameters, portability and (often) cost predictability.

### Qdrant

Rust, Apache-2.0, self-hostable or Qdrant Cloud. A collection is split into **segments**, each with its own vector storage, payload storage and indexes (https://qdrant.tech/documentation/manage-data/storage/). HNSW is the vector index; payload indexes (keyword, integer, float, datetime, geo, text) power filtering. Filterable HNSW adds graph links between points that share a payload value so a selective filter does not disconnect the graph (https://qdrant.tech/articles/filtrable-hnsw/). Quantization is first-class: scalar (4x), binary (up to 32x), product (up to 64x), plus TurboQuant 4x to 32x, with optional rescoring (https://qdrant.tech/documentation/guides/quantization/). Distributed mode uses Raft for cluster consensus: 3 nodes minimum for a majority, replication factor 2 or more for fault tolerance (https://qdrant.tech/documentation/scaling/). A single node handles about 100M vectors depending on dimensionality and quantization.

### Weaviate

Go, BSD-3-Clause, self-hosted or Weaviate Cloud. Each collection is split into **shards**; a shard contains an object store (LSM-tree key-value store), an inverted index for filters and BM25, and a vector index (custom HNSW with full CRUD, or flat/dynamic/HFresh) (https://docs.weaviate.io/weaviate/concepts/storage). Multiple shards spread across nodes. Cluster metadata is replicated with Raft, while data replication is leaderless and tunable (replication factor, consistency ONE/QUORUM/ALL) (https://docs.weaviate.io/weaviate/concepts/replication-architecture). Multi-tenancy is first-class: in a multi-tenant collection each tenant is one shard, which gives physical isolation and lets tenants be hot, cold or offloaded. Hybrid search (BM25 + vector, fused) is built in.

### Chroma

Apache-2.0, designed to be the easiest thing to start with: `pip install chromadb`, persistent local client or client-server. Collections are configured with HNSW (`max_neighbors` 16, `ef_construction` 100, `ef_search` 100 by default) and metadata filtering with `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or` (https://docs.trychroma.com/docs/collections/configure, https://docs.trychroma.com/docs/querying-collections/metadata-filtering). Chroma Cloud / distributed deployments use SPANN, a centroid-based index with a bounded search budget (`search_nprobe`, max 128). Great for prototypes, notebooks and small-to-medium apps; think before using the single-node path for a heavy production load.

### pgvector

A PostgreSQL extension, so vectors live next to your relational data with ACID, joins, `WHERE` clauses, row-level security and the whole Postgres ecosystem (https://github.com/pgvector/pgvector). It supports `vector` (indexed up to 2,000 dimensions), `halfvec` (4,000), `bit` (64,000) and `sparsevec` (1,000 non-zero elements), exact search without an index, and two approximate index types: HNSW (better speed/recall, slower build, more memory; defaults `m=16`, `ef_construction=64`, `ef_search=40`) and IVFFlat (faster build and less memory; `lists` around `rows/1000` up to 1M rows, `sqrt(rows)` above; `probes` around `sqrt(lists)`). Version 1.0.0 (2026-12-08) made iterative index scans the HNSW default, which is exactly the fix for "filter matches few rows, ANN returns too few results" (https://github.com/pgvector/pgvector/blob/master/CHANGELOG.md).

pgvector is the right default when you already run Postgres, your corpus is up to tens of millions of vectors, and you value transactions and joins more than the last 20% of latency. It is not the right default for a billion-vector, multi-tenant, GPU-accelerated service.

### Side by side

| | Form | Vector index | Filtering | Scale story | License |
| --- | --- | --- | --- | --- | --- |
| FAISS | library | Flat, IVF, PQ, HNSW, LSH, GPU | none (ids only) | one process's RAM, sharded by hand | MIT |
| pgvector | Postgres extension | HNSW, IVFFlat | full SQL `WHERE`, GIN/B-tree on columns | vertical + Postgres replicas/partitions | PostgreSQL |
| Chroma | embedded / server / cloud | HNSW (SPANN in Cloud) | metadata `where`, document filters | single node → SPANN cloud | Apache-2.0 |
| Qdrant | server / cloud | HNSW + quantization | payload indexes, filterable HNSW | Raft, shards, replicas, ~100M/node | Apache-2.0 |
| Weaviate | server / cloud | HNSW (flat, dynamic, HFresh) | inverted index, BM25, hybrid | shards, leaderless replication, tenants | BSD-3 |
| Milvus | lite / standalone / distributed | many (HNSW, IVF, DiskANN, GPU) | scalar indexes, partition key | 4-layer distributed, tens of billions | Apache-2.0 |
| Pinecone | managed only | proprietary | metadata filters, namespaces | serverless slabs on object storage | proprietary |

## Milvus: the distributed vector database

Milvus (Apache-2.0) is the "purpose-built distributed database" option: it separates compute and storage and scales each layer independently (https://milvus.io/docs/overview.md). Its architecture has four layers:

- **Access layer**: stateless proxies that validate requests and return results.
- **Coordinator layer**: root, query, data and index coordinators that assign work and manage metadata.
- **Worker layer**: query nodes (search), data nodes (ingest/compaction), index nodes (build indexes).
- **Storage layer**: etcd for metadata, object storage (MinIO/S3/GCS) for segments, and a write-ahead log for durability (Woodpecker by default in current releases; Kafka or Pulsar are options) (https://milvus.io/docs/install-overview.md).

Deployment shapes:

- **Milvus Lite**: `pip install pymilvus`, a local file-backed backend for notebooks and edge devices. It implements a subset of the RPCs; no auth/RBAC, no partition-level load/release, one process per storage directory (https://milvus.io/docs/milvus_lite.md).
- **Milvus Standalone**: one Docker image, single machine, Woodpecker embedded by default.
- **Milvus Distributed**: Kubernetes, one pod per role, for production; the docs describe it as able to sustain tens of billions of vectors (https://milvus.io/docs/install-overview.md).

The data model is database → collection → partition → segment. Fields are scalar and vector types, plus a dynamic JSON field. Two partitioning mechanisms matter:

- **Manual partitions**: up to 1,024 per collection; you route entities yourself, which narrows the search scope.
- **Partition key**: designate a scalar field (for example `tenant_id`); Milvus creates 16 partitions automatically and routes each entity by hash. It is the recommended multi-tenancy path, with an isolation mode that dedicates partitions to hot tenants (https://milvus.io/docs/use-partition-key.md).

The index list is the broadest of any system here: FLAT, IVF_FLAT, IVF_SQ8, IVF_PQ, HNSW, HNSW_SQ, HNSW_PQ, HNSW_PRQ, SCANN, DiskANN for float vectors; BIN_FLAT/BIN_IVF_FLAT for binary; SPARSE_INVERTED_INDEX (with WAND/BM25) for sparse (https://milvus.io/docs/index.md). DiskANN is the memory escape hatch: the Vamana graph lives on SSD, compressed PQ codes stay in RAM for approximate distance, and only the most promising candidates are read from disk for exact distance (https://milvus.io/docs/diskann.md). Consistency is selectable per collection: Strong, Bounded staleness, Session, Eventually (https://milvus.io/docs/consistency.md).

Milvus is the choice when you need billion-scale, multi-tenant, GPU-optional vector search and you have Kubernetes skills. It is overkill for a 100k-chunk RAG app.

## Vector database options: how to choose

There is no "best" vector database; there is a best fit for a workload shape. Useful axes:

- **Scale**: 100k (prototype), 10M (product), 1B+ (platform). Memory and sharding dominate above 10M.
- **Query mix**: pure ANN, filtered ANN, hybrid lexical + dense, aggregations. Filtering is the hardest one.
- **Latency target**: p50 vs p95 vs p99; a demo at p50 hides the tail.
- **Tenancy**: one tenant per deployment vs thousands of tenants in one collection.
- **Write pattern**: bulk load once vs continuous upserts and deletes.
- **Operational reality**: who pages at 3am, backups, upgrades, on-prem vs cloud, license and cost.
- **Data gravity**: if the documents already live in Postgres or S3, moving them has a cost.

A pragmatic decision table:

| Situation | Start with | Why |
| --- | --- | --- |
| Prototype, notebook, <1M vectors | Chroma embedded or FAISS | zero setup, one process |
| Existing Postgres, <20M vectors | pgvector | one system, ACID, joins, RLS |
| RAG product, 1M–100M, filtering | Qdrant or Weaviate | payload indexes, quantization, hybrid |
| Multi-tenant SaaS with many small tenants | Weaviate tenants or Milvus partition key | isolation per tenant |
| 1B+ vectors, on Kubernetes | Milvus Distributed or managed | layered scale-out, DiskANN |
| No ops team, elastic demand | Pinecone or a cloud offering | managed control plane |
| Offline recall experiments | FAISS | all index families, GPU |

**Benchmark on your data, not on the leaderboard.** VectorDBBench compares mainstream vector databases and cloud services on recall, QPS and cost-effectiveness (https://github.com/zilliztech/VectorDBBench). ann-benchmarks is the classic recall/QPS harness but is no longer actively maintained; its README points to VIBE (https://github.com/erikbern/ann-benchmarks). The trap: a benchmark with a different embedding model, dimensionality, filter selectivity or batch size tells you little about your workload. Fix your embeddings and your filter mix, measure recall@10 against exact search, then compare p95 latency and cost per million queries.

## Vector stores: the application-layer abstraction

"Vector store" is the RAG framework's word for the persistence + similarity-search interface. LangChain's `VectorStore` gives you `add_documents`, `similarity_search`, `similarity_search_with_score`, `max_marginal_relevance_search`, `as_retriever` and `from_texts`; every backend (Chroma, FAISS, pgvector, Pinecone, Qdrant, …) implements that one interface (https://python.langchain.com/docs/concepts/vectorstores/). LlamaIndex has the analogous `VectorStoreIndex` / vector store modules (https://docs.llamaindex.ai/en/stable/module_guides/storing/vector_stores/).

The abstraction buys portability and a common retriever API. It hides exactly the things that decide production quality:

- index parameters and quantization settings,
- filter syntax and whether filtering is pre- or post-search,
- consistency, transactions and deletion semantics,
- batching, retries and timeouts on ingest,
- multi-tenancy and namespaces.

A common anti-pattern is treating the vector store as "the RAG system". It is one component. Chunking, embedding model, query rewriting, hybrid retrieval and reranking usually move end-to-end quality more than swapping the store. Use the abstraction to prototype; drop to the native client when you need to tune a filter, an index parameter or a consistency setting.

## Metadata filtering

Filtering is where vector search meets databases, and where naive implementations lose recall. Given `WHERE tenant = 'acme' AND year > 2023`, three strategies exist:

1. **Post-filter**: run ANN over the whole corpus, then drop non-matching results. Cheap to implement, catastrophic when the filter is selective: top-10 ANN results may contain zero matches, so you return nothing even though thousands of matching vectors exist.
2. **Pre-filter (brute force)**: find all matching ids, then scan exactly. Perfect recall, but O(matches) distance computations; fine when the filter is very selective, terrible when it matches millions.
3. **Filtered search (single stage)**: the ANN index itself knows about the filter. Graph indexes add links between same-payload points or traverse with predicate awareness; systems estimate filter cardinality and switch between strategies.

```mermaid
flowchart LR
    Q["query + filter"] --> P{"how many points match?"}
    P -->|"few (1%)"| B["brute force over matches<br/>exact, cheap"]
    P -->|"medium"| F["filtered HNSW<br/>extra links, predicate-aware walk"]
    P -->|"many (90%)"| A["plain ANN<br/>filter as post-check"]
    B --> R["top-k results"]
    F --> R
    A --> R
```

This cardinality-based plan is the core idea in Qdrant's filterable HNSW design and in its current query planner (https://qdrant.tech/articles/filtrable-hnsw/). Weaviate uses an inverted index plus a filter strategy for the vector index (https://docs.weaviate.io/weaviate/concepts/filtering). Milvus uses scalar indexes and bitmaps, plus partition pruning (https://milvus.io/docs/boolean.md). Pinecone applies the filter inside the executors before ranking (https://docs.pinecone.io/guides/get-started/architecture). pgvector relies on the Postgres planner: a B-tree (or other Postgres index) narrows rows, then the HNSW scan runs; iterative scans (default since 1.0) keep scanning until enough rows survive the filter.

What to index: every field you filter on. Qdrant and Weaviate have explicit payload/inverted indexes; Milvus has scalar indexes; Postgres uses ordinary B-tree/GIN. Unindexed payload fields mean a full scan of the payload or a filter applied after the ANN search.

Query language is broadly similar across systems: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or` (Chroma and Pinecone both document this set), plus `$exists`, text match, geo and range operators in some systems.

**Multitenancy is filtering with a business meaning.** The mechanisms:

- Pinecone namespaces: one namespace per tenant inside an index.
- Weaviate tenants: one shard per tenant, with hot/cold/offload states.
- Qdrant: a payload index on the tenant field, with `is_tenant` optimization, or one collection per tenant.
- Milvus: partition key on the tenant field (16 partitions by default).
- Postgres: schema per tenant, or a tenant column with row-level security.

One shared collection with a tenant filter is easiest to operate; one collection/shard per tenant gives isolation and makes per-tenant backup, deletion and tuning possible. Choose by tenant size distribution and by how much isolation the product promises.

Production rules for filters: keep metadata small and typed, index the fields you filter, test the *selective* filter at p99 (not the average), and verify recall against an exact search with the same filter.

## Scaling strategies

Scaling a vector system is a sequence of levers, cheapest first (https://qdrant.tech/documentation/scaling/):

**1. Tune the index before adding hardware.** HNSW `M` and `ef_construction` set memory and build cost; `ef_search` is the runtime recall/latency dial. IVF `nlist`/`nprobe` and PQ `M`/`nbits` do the same for the IVF family. Most "we need a bigger machine" problems are really "ef_search is 200".

**2. Compress.** Quantization is the biggest memory lever: scalar 8-bit is 4x, binary is up to 32x, product quantization up to 64x (https://qdrant.tech/documentation/guides/quantization/). Rescoring with original vectors recovers recall for the top candidates. Binary quantization needs centered, high-dimensional embeddings to work well; 4-bit scalar or TurboQuant is often the better default. pgvector's `halfvec` halves storage; Matryoshka-trained embeddings let you truncate dimensions.

**3. Vertical scale.** More RAM, faster NVMe, more cores. Qdrant's docs suggest RAM approaching 80% is the signal to resize. This is simple and reversible; do it before distributing.

**4. Shard.** Split the data by tenant, hash or range across nodes. A shard is the unit of placement and rebalancing. Sharding increases total memory and parallelism, but every query now fans out and merges, so tail latency gets worse if you shard too finely.

**5. Replicate.** Copies of a shard serve reads and survive failures. Quorum-based systems need an odd majority: Qdrant needs 3 nodes for Raft consensus and recommends replication factor ≥ 2. Weaviate's leaderless replication takes ONE/QUORUM/ALL consistency per operation. Replicas multiply memory cost; they buy availability and read throughput.

```mermaid
flowchart TB
    Q["queries"] --> R1["router / coordinator"]
    R1 --> S1["shard 1<br/>replica A"]
    R1 --> S2["shard 2<br/>replica A"]
    S1 --- S1b["replica B"]
    S2 --- S2b["replica B"]
    S1 --> M[("object storage<br/>segments, backups")]
    S2 --> M
    I["ingest"] --> W["WAL / request log"]
    W --> S1
    W --> S2
```

**6. Move cold data to disk.** DiskANN/Vamana keeps the graph on SSD and PQ codes in RAM (Milvus DiskANN). Weaviate's HFresh keeps most data on disk. Qdrant can store vectors on disk with memory-mapped files. This trades latency for capacity and works well for long-tail data.

**7. Cut work per query.** Cache embeddings and frequent results, use hybrid retrieval with rank fusion instead of a huge `k`, rerank a small candidate set, route simple queries to a cheaper index, and batch.

**8. Fix ingestion.** Bulk loads should build indexes in large segments; continuous small upserts cause compaction churn. Batch writes, set index-build thresholds, and watch segment counts.

**Capacity math you should do before choosing a box:** memory ≈ `N × bytes_per_vector × (1 + replicas) + graph overhead + payload`. With 10M 768-d float32 vectors: 30.7 GB raw, ~33 GB HNSW at `M=32`, ~8 GB with 8-bit scalar quantization, ~1 GB with 64-byte PQ. That is the difference between one node and a cluster.

## Production checklist

- Pin versions and record index parameters; an index rebuilt with different `M` is a different index.
- Measure recall@k against exact search on a sample, with filters, before and after every change.
- Track p50/p95/p99 latency, QPS, error rate, segment count, memory and disk.
- Have a snapshot/restore story; test it.
- Plan deletes and updates: tombstones and compaction are where vector systems quietly degrade.
- Keep the embedding model versioned with the index; mixing embeddings from two models silently ruins recall.
- Put a reranker after ANN; the index optimizes speed, not final relevance.
- Load-test with the real filter mix, not with an empty `WHERE`.

## Sources

- FAISS repository, wiki (indexes, guidelines, FAQ) and CHANGELOG: https://github.com/facebookresearch/faiss, https://github.com/facebookresearch/faiss/wiki
- The Faiss library, arXiv:2401.08281: https://arxiv.org/abs/2401.08281
- Billion-scale similarity search with GPUs (Johnson, Douze, Jégou), arXiv:1702.08734: https://arxiv.org/abs/1702.08734
- Efficient and robust approximate nearest neighbor search using HNSW (Malkov, Yashunin), arXiv:1603.09320: https://arxiv.org/abs/1603.09320
- pgvector README and CHANGELOG: https://github.com/pgvector/pgvector
- Qdrant docs (storage, indexing, quantization, scaling) and filterable HNSW article: https://qdrant.tech/documentation/, https://qdrant.tech/articles/filtrable-hnsw/
- Weaviate docs (storage, cluster, replication, filtering, vector index, hybrid search): https://docs.weaviate.io/
- Pinecone docs (architecture, indexing, metadata filtering): https://docs.pinecone.io/
- Milvus docs (overview, deployment, index, partition key, DiskANN, consistency, Lite): https://milvus.io/docs/
- Chroma docs (configure collections, metadata filtering, clients): https://docs.trychroma.com/
- VectorDBBench: https://github.com/zilliztech/VectorDBBench
- ann-benchmarks: https://github.com/erikbern/ann-benchmarks
- LangChain vector stores: https://python.langchain.com/docs/concepts/vectorstores/
- LlamaIndex vector stores: https://docs.llamaindex.ai/en/stable/module_guides/storing/vector_stores/
