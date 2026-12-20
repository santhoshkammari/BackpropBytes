# 404 — Vector database motivation

**Part:** 11 Retrieval, Search & Generative Models (Vector Indexes & Databases)
**Status:** done
**Started:** 2026-12-20
**Method:** read primary sources (paper abstracts, official docs, the ANN datasets page), cross-check the numbers, then do the arithmetic myself.

## What we are looking at

An embedding turns a document, an image or a user into a point in `R^d` (d = 384, 768, 1536, 3072 in current models). Retrieval is then one question, asked millions of times: *which stored points are nearest to this query point?* That is exact k-nearest-neighbour search (kNN). It is simple, correct, and linear in both the number of stored vectors `N` and the dimension `d` for every query.

A **vector database** exists because three independent pressures arrive at once:

1. **The scan does not fit a product budget.** At a billion points one exact query costs seconds of CPU, not milliseconds.
2. **The classic index does not rescue you.** Tree indexes that prune beautifully in 2-D and 3-D lose their pruning power as dimension grows; the geometry itself changes.
3. **The application wants a database, not a function.** Filters, updates, deletes, tenants, persistence, replicas and hybrid lexical+dense scoring are not part of a nearest-neighbour library.

The syllabus section states the thesis plainly: *"dense retrieval only scales with approximate nearest-neighbour indexes. This branch explains the recall/latency/memory knobs every vector DB exposes."* This note is the motivation for that branch: it shows where the cost comes from and why the answer is an index plus a database, with a knob on every trade-off.

## 1. The baseline: one query reads everything

For one query `q` over `N` stored vectors of dimension `d`, exact kNN computes `N` distances. Each distance is `d` subtract-multiply-adds, and each vector must be read from memory: `d × 4` bytes for float32.

```
ops per query      = N × d
bytes per query    = N × d × 4
bytes stored       = N × d × 4
```

At `d = 768`:

| N | bytes read per query | distance ops per query |
|---|---|---|
| 1,000,000 | 3.07 GB | 768 M |
| 100,000,000 | 307 GB | 76.8 G |
| 1,000,000,000 | 3.07 TB | 768 G |

These are arithmetic, not measurements: `768 × 4 = 3072` bytes per vector, so 1M vectors = 3.072 GB, 1B = 3.072 TB. A scan is memory-bandwidth bound, so at an optimistic 10 GB/s one core needs about 0.3 s for 1M, 30 s for 100M and 5 minutes for 1B, per query. The numbers move with the hardware; the linear growth does not.

The ANN benchmark datasets page gives measured exhaustive-search times on real data: on a 2.8 GHz Xeon core, one pass over **ANN_SIFT1M** (1M vectors, d=128) for its 10,000 queries takes **212 s**, i.e. about **21 ms per query**; over **ANN_SIFT1B** (1B vectors) it takes **260,862 s** for the same 10,000 queries, about **26 s per query** (the page notes a more realistic estimate of 215,360 s, ~21.5 s per query, measured on 100M vectors without concurrent load). SIFT is 128-dimensional; a 768-dimensional embedding reads six times more bytes per vector for the same N.

That is the first motive in one number: **at a billion points, a single core spends ~26 seconds per query**. If the product needs 50 ms, you either buy ~500 cores per query or you stop comparing against everything.

Reducing `k` does not help. You still need one pass over all vectors; `k` only changes the size of the heap that keeps the running best. The only asymptotic lever is to *not look at most vectors*.

Even the GPU does not change the shape. FAISS's billion-scale paper treats brute force as one of three search modes to optimize on the GPU (next to approximate and compressed-domain search), and its gains come from parallelism and a better k-selection kernel, not from a better complexity class. It reports building a k-NN graph over 95M images in 35 minutes and over 1B vectors in under 12 hours on four Maxwell Titan X GPUs: impressive constants, same `O(N·d)` per query.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two panels: a flat scan compares the query with every stored row, six of six; a graph walk follows five links from the query to the nearest node.">
<defs><marker id="p404r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two ways to answer one query</text>
<text class="s m" x="125" y="44" text-anchor="middle">flat scan: compare with all</text>
<text class="s m" x="355" y="44" text-anchor="middle">graph walk: follow links</text>
<rect class="bx" x="20" y="54" width="210" height="170" rx="5"/>
<rect class="bxa" x="30" y="112" width="46" height="26" rx="4"/>
<text class="s" x="53" y="129" text-anchor="middle">query</text>
<rect class="bx" x="96" y="70" width="120" height="16"/>
<rect class="bx" x="96" y="94" width="120" height="16"/>
<rect class="bx" x="96" y="118" width="120" height="16"/>
<rect class="bx" x="96" y="142" width="120" height="16"/>
<rect class="bx" x="96" y="166" width="120" height="16"/>
<rect class="bxo" x="96" y="190" width="120" height="16"/>
<path class="ln" d="M76,125 L94,78" marker-end="url(#p404r1a)"/>
<path class="ln" d="M76,125 L94,102" marker-end="url(#p404r1a)"/>
<path class="ln" d="M76,125 L94,126" marker-end="url(#p404r1a)"/>
<path class="ln" d="M76,125 L94,150" marker-end="url(#p404r1a)"/>
<path class="ln" d="M76,125 L94,174" marker-end="url(#p404r1a)"/>
<path class="ln" d="M76,125 L94,198" marker-end="url(#p404r1a)"/>
<rect class="bx" x="250" y="54" width="210" height="170" rx="5"/>
<rect class="bxa" x="258" y="112" width="46" height="26" rx="4"/>
<text class="s" x="281" y="129" text-anchor="middle">query</text>
<circle class="fm" cx="350" cy="80" r="8"/>
<circle class="fm" cx="390" cy="110" r="8"/>
<circle class="fm" cx="340" cy="140" r="8"/>
<circle class="fm" cx="390" cy="170" r="8"/>
<circle class="bxo" cx="430" cy="140" r="9"/>
<path class="ln" d="M304,125 L340,84" marker-end="url(#p404r1a)"/>
<path class="ln" d="M358,84 L382,106" marker-end="url(#p404r1a)"/>
<path class="ln" d="M385,117 L347,135" marker-end="url(#p404r1a)"/>
<path class="ln" d="M347,146 L382,165" marker-end="url(#p404r1a)"/>
<path class="ln" d="M397,167 L423,146" marker-end="url(#p404r1a)"/>
<text class="s ok" x="430" y="118" text-anchor="middle">nearest</text>
</svg>
<figcaption>The scan touches every row before it can be sure; the graph touches a handful of neighbours per hop. Schematic: real N is millions to billions.</figcaption>
</figure>

## 2. Why "just add a tree index" does not work

The classic answer to nearest neighbour search is a space-partitioning tree: a k-d tree splits on one coordinate at a time, an R-tree groups bounding boxes, a ball tree nests spheres. A query descends to a leaf, then backtracks, and **prunes a subtree when its bounding box is farther than the best candidate so far**. In two or three dimensions that prunes almost everything.

In high dimensions the geometry stops helping. When points are spread over many coordinates, the distances from a query to all points concentrate: the farthest point and the nearest point become almost equally far. Beyer, Goldstein, Ramakrishnan and Shaft made this precise in *When Is "Nearest Neighbor" Meaningful?* (ICDT 1999): for a range of data distributions, the ratio `(dist_max − dist_min) / dist_min` tends to 0 as `d → ∞`. If every candidate is at roughly the same distance, a bounding box that is "a bit farther" rules out almost nothing.

The standard reference formulates the consequence for search: *"It is not possible to quickly reject candidates by using the difference in one coordinate as a lower bound for a distance based on all the dimensions."* That is exactly what a k-d tree does, and it is why tree indexes degrade toward a linear scan as dimension rises.

Two caveats keep this from being the whole story:

- **Intrinsic dimension matters, not just ambient dimension.** Real embeddings are highly correlated and lie near a lower-dimensional manifold. The Wikipedia article notes that the number of dimensions alone does not necessarily cause difficulties, since relevant dimensions can increase contrast; noise dimensions are what flatten the distance function. This is the "blessing of dimensionality" side: high-dimensional data has structure to exploit.
- **The structure must be learned from the data.** Data-independent partitioning (trees, LSH) cannot exploit a manifold it does not know. Data-dependent indexes (IVF centroids, product-quantization codebooks, HNSW graphs) can, which is why they dominate practice.

There is also a stranger phenomenon: **hubness**. In high dimensions some points appear in many more neighbour lists than others, so a few "hub" vectors crowd out diverse results in k-NN graphs. It is one more reason the geometry needs care rather than a textbook index.

The practical conclusion: an index is a bet about the data distribution, so its quality must be measured on *your* data. That is why ANN-Benchmarks exists as a shared harness and why every vector DB exposes recall-tuning knobs.

## 3. Approximation is the product decision: recall, latency, memory

Approximate nearest neighbour (ANN) search gives up the guarantee that the returned list is exactly the top-k, in exchange for touching far fewer vectors. The quality measure is **recall@k**: *"the fraction of true nearest neighbors found, on average over all queries"* (ANN-Benchmarks). The SIFT datasets page uses recall@R, the average rate of queries whose 1-nearest neighbour is in the top R, "to allow a direct comparison of your system with most of the results reported in the literature".

Every ANN index then exposes three knobs and pays with three budgets:

```
                 recall
                /      \
             speed ---- memory
```

You can move along the frontier, you cannot leave it. Concretely:

- **IVF `nprobe`** (how many cells to scan): more probes → higher recall, more distance computations.
- **HNSW `ef` (efSearch)** (size of the candidate list at query time): more candidates → higher recall, more latency. hnswlib's README describes `ef` as the query-time accuracy/speed trade-off and warns `ef` should always be `> k`.
- **HNSW `M` and `efConstruction`**: more links and a deeper build beam → better graph and higher recall, but more memory (each link is stored) and slower build.
- **IVF `nlist`**: more cells → each probe scans fewer vectors, but the true neighbour's cell is less likely to be probed at fixed `nprobe`.
- **PQ / quantization**: fewer bytes per vector → more vectors fit in RAM and cache, but the distance is estimated on compressed codes, so recall drops; re-scoring the top candidates with full vectors recovers much of it.

Real defaults show the shape of the trade-off. pgvector's HNSW index defaults to `m = 16`, `ef_construction = 64` and `ef_search = 40`; hnswlib defaults to `M = 16`, `ef_construction = 200`, and query `ef` must be set by the user. pgvector's IVFFlat guidance is `lists ≈ rows / 1000` up to 1M rows and `≈ sqrt(rows)` above, with `probes ≈ sqrt(lists)`; the FAISS wiki gives the same rule of thumb from a cost balance, `nlist = C·sqrt(n)` with `C ≈ 10`.

Exact search remains a mode, not a different system:

- pgvector: *"By default, pgvector performs exact nearest neighbor search, which provides perfect recall"*; adding an approximate index trades recall for speed, and *"unlike typical indexes, you will see different results for queries after adding an approximate index."*
- IVFFlat with `probes = lists` is exact (the planner then may not use the index at all).
- HNSW is approximate by construction: it searches a candidate list, not the whole set.

And recall has to be measured, not assumed: pgvector's own README suggests comparing the approximate result with exact search by turning index scans off. The same discipline appears in every serious deployment: keep a sample of queries, compute ground truth by brute force, plot recall against latency and index size, and choose the operating point from that plot.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Sketch of recall against latency: two rising curves for HNSW and IVF, exact search at recall one but far to the right, and a better arrow towards the top left.">
<defs><marker id="p404r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The frontier every index sits on</text>
<path class="ln" d="M50,220 H440" marker-end="url(#p404r2a)"/>
<path class="ln" d="M50,220 V50" marker-end="url(#p404r2a)"/>
<text class="s m" x="245" y="248" text-anchor="middle">latency per query →</text>
<text class="s m" x="50" y="40">recall@10 ↑</text>
<text class="s m" x="42" y="224" text-anchor="end">0</text>
<text class="s m" x="42" y="58" text-anchor="end">1.0</text>
<path class="gr" d="M50,70 H440"/>
<path class="gr" d="M50,145 H440"/>
<path class="la" d="M60,215 C100,150 140,90 220,70 C300,56 380,52 430,50"/>
<text class="s ac" x="250" y="64">HNSW</text>
<path class="lo" d="M60,215 C120,192 180,124 260,96 C340,78 390,70 430,64"/>
<text class="s ok" x="280" y="112">IVF</text>
<circle class="bxo" cx="432" cy="50" r="5"/>
<text class="s ok" x="426" y="38" text-anchor="end">exact: recall 1, slow</text>
<path class="ln dash" d="M180,82 L140,120" marker-end="url(#p404r2a)"/>
<text class="s m" x="186" y="80">ef ↑ / nprobe ↑</text>
<text class="s m" x="440" y="160" text-anchor="end">better ↖</text>
</svg>
<figcaption>A sketch, not a measurement: pushing `ef` or `nprobe` up buys recall with latency. Every deployed index is a chosen point on such a curve.</figcaption>
</figure>

## 4. The index families, in one page each

The following topics in this section go deep on each family. Here is the map, with the one number each is built around.

### LSH (1998) — hash so that near points collide

Locality-sensitive hashing uses a family of hash functions where *similar inputs collide with higher probability*. Formally, a family is `(r, cr, P1, P2)`-sensitive for a metric if points within `r` collide with probability at least `P1` and points at least `cr` apart collide with at most `P2`. You concatenate `k` functions into one key, build `L` hash tables, and look up the query's buckets.

The guarantee is sublinear: query time `O(n^ρ)` and space `O(n^{1+ρ})` with `ρ = log(1/P1) / log(1/P2)`. That is the "first sublinear ANN with guarantees" the syllabus calls it. The practical weakness is exactly what the FAISS wiki says: LSH needs *"a lot of hash functions (= partitions) to achieve acceptable results, leading to a lot of extra memory"*, and the hash functions are not adapted to the input data, which is *"good for proofs but leads to suboptimal choice results in practice"*. Data-dependent indexes (IVF, HNSW) outgrew it.

### IVF — partition with k-means, probe a few cells

Train `nlist` centroids (k-means), assign every vector to its nearest cell, store each cell as a posting list. At query time compute the distance to the `nlist` centroids, pick the `nprobe` nearest cells, and scan only those lists. This is a "cell-probe method" in the FAISS vocabulary: the failure case is that the true nearest neighbour's cell is not probed.

Cost: query `O(nprobe × d + nprobe/nlist × N × d)`, memory `N×d×4` bytes plus 8 bytes per id (FAISS's table). The lever is `nlist` versus `nprobe`, and the rule of thumb `nlist ≈ 10·sqrt(n)` balances centroid assignment against list scanning.

### PQ — compress each vector to a few bytes

Product quantization splits a `d`-dim vector into `m` sub-vectors of `d/m` dims, and quantizes each sub-space with its own 256-centroid k-means codebook. A vector becomes `m` bytes instead of `4d`. For `d = 768`, `m = 96`, `8 bits` → **96 bytes instead of 3,072, 32× smaller**. Distances can be computed directly on codes with lookup tables (asymmetric distance computation), which is also faster than decoding.

The price is lossy distance estimates; re-ranking a short list with the original vectors is the standard fix. Qdrant summarizes the family: scalar quantization is 4× with *"minimal accuracy loss"*, binary quantization up to 32× (best for high-dimensional, centered vectors), product quantization up to 64× *"when minimizing memory is the top priority"*.

### IVF-PQ (IVFADC) — the billion-scale workhorse

Combine a coarse quantizer (IVF) with product quantization of the *residuals* (vector minus its cell centroid). The posting list stores `m`-byte codes plus the id. FAISS's `IndexIVFPQ` is described as *"probably the most useful indexing structure for large-scale search"*. This is the design behind many pre-2020 billion-scale systems: fits in RAM, fast, recall tuned by `nprobe` and `m`.

### HNSW — a navigable graph with a hierarchy

HNSW builds a proximity graph in layers. Every element is in layer 0; each higher layer keeps an exponentially thinned random subset. Search starts at the top layer, greedily walks to the closest node, drops one layer and repeats, then runs a beam search of width `ef` at layer 0. The paper's claim: *"the maximum layer in which an element is present is selected randomly with an exponentially decaying probability distribution"*, which *"allows a logarithmic complexity scaling"*.

It is the default in Weaviate, hnswlib, pgvector (as one option) and many others because it wins on the speed-recall frontier, is incremental, and needs no training step (pgvector notes an HNSW index can be built on an empty table, unlike IVFFlat). Its costs: memory (`4d + ~8M` bytes per vector per FAISS's formula, plus level metadata), slow builds, and awkward deletes: FAISS's wiki says HNSW *"does not support removing vectors from the index. This would destroy the graph structure."*

### DiskANN / Vamana (2019) — put the graph on the SSD

In-memory graphs cap you at the RAM you can buy. DiskANN keeps full-precision vectors on SSD, a compressed (PQ) copy in RAM, and a Vamana graph that is navigated with SSD reads. The NeurIPS 2019 paper reports: on the billion-point SIFT1B dataset, *"> 5000 queries a second with < 3ms mean latency and 95%+ 1-recall@1 on a 16 core machine"* with just **64 GB RAM and an SSD**, where comparable-memory FAISS and IVFOADC+G+P *"plateau at around 50% 1-recall@1"*; in the high-recall regime it indexes *"5 − 10x more points per node"* than HNSW or NSG.

That is the memory dimension of the trade-off made explicit: you cannot fit a billion 768-d float32 vectors in RAM (3 TB), so the index hierarchy must live across RAM and disk.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: a space cut into four IVF cells, the query in one probed cell. Right: a vector split into four chunks, each chunk mapped to one byte, so m chunks become m bytes.">
<defs><marker id="p404r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two levers: fewer candidates, fewer bytes</text>
<rect class="bx" x="20" y="36" width="210" height="190" rx="5"/>
<text class="s h" x="125" y="58" text-anchor="middle">IVF: probe a few cells</text>
<rect class="bx" x="35" y="72" width="82" height="60"/>
<rect class="bxa" x="117" y="72" width="82" height="60"/>
<rect class="bx" x="35" y="132" width="82" height="60"/>
<rect class="bx" x="117" y="132" width="82" height="60"/>
<circle class="fm" cx="76" cy="102" r="4"/>
<circle class="fm" cx="158" cy="102" r="4"/>
<circle class="fm" cx="76" cy="162" r="4"/>
<circle class="fm" cx="158" cy="162" r="4"/>
<circle class="fa" cx="176" cy="116" r="5"/>
<text class="s m" x="125" y="215" text-anchor="middle">nprobe of nlist lists scanned</text>
<rect class="bx" x="250" y="36" width="210" height="190" rx="5"/>
<text class="s h" x="355" y="58" text-anchor="middle">PQ: m chunks, m bytes</text>
<rect class="bx" x="262" y="78" width="186" height="24"/>
<path class="gr" d="M308,78 V102"/>
<path class="gr" d="M355,78 V102"/>
<path class="gr" d="M401,78 V102"/>
<text class="s m" x="285" y="94" text-anchor="middle">chunk</text>
<text class="s m" x="331" y="94" text-anchor="middle">chunk</text>
<text class="s m" x="378" y="94" text-anchor="middle">chunk</text>
<text class="s m" x="424" y="94" text-anchor="middle">chunk</text>
<path class="ln" d="M285,104 V126" marker-end="url(#p404r3a)"/>
<path class="ln" d="M331,104 V126" marker-end="url(#p404r3a)"/>
<path class="ln" d="M378,104 V126" marker-end="url(#p404r3a)"/>
<path class="ln" d="M424,104 V126" marker-end="url(#p404r3a)"/>
<rect class="bx" x="262" y="130" width="46" height="24"/>
<rect class="bx" x="308" y="130" width="46" height="24"/>
<rect class="bx" x="355" y="130" width="46" height="24"/>
<rect class="bx" x="401" y="130" width="46" height="24"/>
<text class="s mono" x="285" y="147" text-anchor="middle">10</text>
<text class="s mono" x="331" y="147" text-anchor="middle">01</text>
<text class="s mono" x="378" y="147" text-anchor="middle">11</text>
<text class="s mono" x="424" y="147" text-anchor="middle">00</text>
<text class="s m" x="355" y="180" text-anchor="middle">each chunk → nearest of 256 codes</text>
<text class="s m" x="355" y="200" text-anchor="middle">4 bytes instead of 4 × d</text>
</svg>
<figcaption>IVF cuts the number of candidates; PQ cuts the bytes per candidate. Combining them (IVF-PQ) is what made billion-scale search fit in RAM.</figcaption>
</figure>

## 5. What makes it a *database*

An ANN library (FAISS) gives you an index in a process. A vector database adds the things an application needs around it. Pinecone's write-up lists the gap: data management (insert/update/delete), metadata storage and filtering, scalability, real-time updates, backups/collections, ecosystem integration, and security/access control including multitenancy. Its definition: *"A vector database indexes and stores vector embeddings for fast retrieval and similarity search, with capabilities like CRUD operations, metadata filtering, horizontal scaling, and serverless."*

Those features are not decoration; each changes the index design.

### Filtering is the hard part

A query is rarely "nearest 10 of all 1M"; it is "nearest 10 *where tenant = 7 and year > 2024*". Two naive implementations both fail in characteristic ways:

- **Pre-filter then ANN**: run the ANN search over only the matching subset. If the filter is selective (1k rows) it is fast and exact-ish; if it keeps 90% it is as slow as before. Worse, a graph built without the filter can be disconnected inside the subset: the matching points may have no links to each other, so the walk cannot reach them.
- **Post-filter**: retrieve top-k, then discard non-matching. With a 1% filter you usually end up with fewer than k results, and you must over-fetch by an unknown factor to fix it.

Systems engineer around this. Qdrant builds a **filterable HNSW**: payload indexes are created first, and the graph gets extra filter-aware edges so traversal stays connected under filters (`CREATE INDEX` before ingest; "if you create a payload index after data has already been ingested, you need to rebuild the HNSW index"). pgvector leans on ordinary Postgres tools: a B-tree on the filter column, multicolumn indexes, partial indexes (`WHERE category_id = 123`), and list partitioning; its README warns that a shared approximate index across tenants lets one tenant's vectors affect another's recall and speed. Pinecone draws the same pre/post distinction. Filtering is also where the *database* part pays for itself: a vector index alone has no payload index to consult.

### Updates, freshness, sharding, replicas

Vectors change: documents are edited, users are deleted, tenants come and go. Weaviate runs an asynchronous indexing queue because HNSW updates are expensive; deletes mark objects and a background cleanup rebuilds the graph edges. FAISS's HNSW cannot delete at all. pgvector gets durability and replication from Postgres: *"pgvector uses the write-ahead log (WAL), which allows for replication and point-in-time recovery"*. Pinecone describes sharding (partition data across nodes, scatter-gather queries) and replication (copies for fault tolerance, with eventual vs strong consistency as the trade-off). Milvus separates compute from storage and scales query nodes and data nodes independently.

### Hybrid search

Modern retrieval mixes lexical and dense signals. Milvus supports BM25 full-text search and learned sparse vectors (SPLADE, BGE-M3) in the same collection as dense vectors, with rerankers to fuse the results. Chroma advertises *"dense, sparse, and hybrid search"* plus metadata filtering and full-text search. Once you have both indexes, the "database" is the thing that can run both and merge them with one query plan.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Query flows from the embedding model into a vector database holding a vector index, a payload index, storage with a write-ahead log, and shards with replicas; results come out as top-k ids, are re-ranked, and go to an LLM.">
<defs><marker id="p404r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="120" height="34" rx="5"/>
<text class="s" x="80" y="42" text-anchor="middle">user query</text>
<path class="ln" d="M140,37 H168" marker-end="url(#p404r4a)"/>
<rect class="bx" x="170" y="20" width="140" height="34" rx="5"/>
<text class="s" x="240" y="42" text-anchor="middle">embedding model</text>
<path class="ln" d="M240,54 V78" marker-end="url(#p404r4a)"/>
<rect class="bx" x="20" y="80" width="440" height="140" rx="6"/>
<text class="s m" x="34" y="100">vector database</text>
<rect class="bxa" x="35" y="110" width="190" height="42" rx="4"/>
<text class="s" x="130" y="127" text-anchor="middle">vector index</text>
<text class="s m" x="130" y="144" text-anchor="middle">HNSW · IVF · PQ · DiskANN</text>
<rect class="bx" x="250" y="110" width="190" height="42" rx="4"/>
<text class="s" x="345" y="127" text-anchor="middle">payload index</text>
<text class="s m" x="345" y="144" text-anchor="middle">filters · tenants</text>
<rect class="bx" x="35" y="162" width="190" height="42" rx="4"/>
<text class="s" x="130" y="179" text-anchor="middle">storage + WAL</text>
<text class="s m" x="130" y="196" text-anchor="middle">durability, backups</text>
<rect class="bx" x="250" y="162" width="190" height="42" rx="4"/>
<text class="s" x="345" y="179" text-anchor="middle">shards + replicas</text>
<text class="s m" x="345" y="196" text-anchor="middle">scale, fault tolerance</text>
<path class="ln" d="M240,220 V240" marker-end="url(#p404r4a)"/>
<rect class="bxo" x="35" y="244" width="150" height="34" rx="5"/>
<text class="s" x="110" y="266" text-anchor="middle">top-k ids + payloads</text>
<path class="ln" d="M185,261 H205" marker-end="url(#p404r4a)"/>
<rect class="bx" x="208" y="244" width="100" height="34" rx="5"/>
<text class="s" x="258" y="266" text-anchor="middle">rerank</text>
<path class="ln" d="M308,261 H328" marker-end="url(#p404r4a)"/>
<rect class="bxa" x="330" y="244" width="110" height="34" rx="5"/>
<text class="s" x="385" y="266" text-anchor="middle">LLM answer</text>
</svg>
<figcaption>A vector database is an ANN index plus the things around it: payload indexes for filters, durable storage, sharding and replicas, and a query path to rerank and generation.</figcaption>
</figure>

## 6. The landscape, and when you do not need one

| System | What it is | Index menu | Pick it when |
|---|---|---|---|
| **FAISS** | C++/GPU library, not a server | Flat, IVF, PQ, IVF-PQ, HNSW, LSH | research, batch, you own the storage layer |
| **pgvector** | Postgres extension | HNSW, IVFFlat (+ exact) | you already have Postgres, need JOINs/ACID/filters |
| **Milvus** | distributed vector DB (C++, Apache 2.0) | FLAT, IVF, HNSW, DiskANN, SCANN, GPU CAGRA | billions, multi-tenant, hybrid dense+sparse |
| **Qdrant** | Rust vector DB | HNSW (filterable), quantization | heavy filtering, payloads, on-disk tiers |
| **Weaviate** | vector-first DB | HNSW, flat, dynamic, HFresh | default HNSW with CRUD, disk-backed option |
| **Chroma** | embedded/cloud DB for AI apps | dense/sparse/hybrid, metadata filter | prototyping, small-to-medium apps |
| **Pinecone** | managed serverless | proprietary ANN | you want ops-free scale and multitenancy |

The more important list is when *not* to reach for one. A rough decision rule:

- **Under ~100k vectors, one tenant, batch refresh**: brute force in NumPy, or pgvector without an index. At 100k × 768 that is 307 MB and a scan is milliseconds. An index adds build time and recall surprises for nothing.
- **You need SQL semantics** (joins, transactions, filters on many columns): pgvector, not a separate database.
- **You need scale, isolation or managed infra**: a dedicated vector DB.
- **You are doing research on index quality**: FAISS + ANN-Benchmarks.

The reason to learn the index internals is that the database hides none of the trade-offs: every one of them exposes `M`, `ef`, `nprobe`, `lists`, quantization and a recall metric. Choosing an index is choosing a point on the recall/latency/memory surface for your data.

## 7. The numbers to remember

| What | Number | Where it comes from |
|---|---|---|
| one 768-d float32 vector | 3,072 B | arithmetic |
| 1M / 100M / 1B of them | 3.07 GB / 307 GB / 3.07 TB | arithmetic |
| exact query over SIFT1M (d=128) | ~21 ms per query, one core | ANN datasets page: 212 s / 10k queries |
| exact query over SIFT1B | ~26 s per query, one core | ANN datasets page: 260,862 s / 10k queries |
| HNSW graph overhead (M=16) | ~128 B per vector | FAISS: `4d + x·M·2·4` |
| PQ (m=96, 8 bit) at d=768 | 96 B per vector, 32× smaller | FAISS: `ceil(M·nbits/8)` |
| scalar / binary quantization | 4× / up to 32× | Qdrant docs |
| IVF lists | `≈ 10·sqrt(n)` | FAISS wiki |
| pgvector HNSW defaults | `m=16`, `ef_construction=64`, `ef_search=40` | pgvector README |
| DiskANN on 1B points | 64 GB RAM, <3 ms, 5k QPS, 95%+ recall@1 | DiskANN, NeurIPS 2019 |

## Sources

1. **ANN datasets page** (Hervé Jégou, Laurent Amsaleg) — https://corpus-texmex.irisa.fr/ : exhaustive-search timings for SIFT1M (212 s) and SIFT1B (260,862 s) over 10k queries; recall@R definition; dataset sizes.
2. **HNSW paper** (Malkov & Yashunin) — https://arxiv.org/abs/1603.09320 : multilayer graph, exponential layer assignment, logarithmic scaling, proximity-graph neighbour heuristic.
3. **DiskANN** (Subramanya, Devvrit, Kadekodi, Krishnaswamy, Simhadri; NeurIPS 2019) — https://www.microsoft.com/en-us/research/publication/diskann-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node/ : 1B points, 64 GB RAM + SSD, >5000 QPS, <3 ms, 95%+ 1-recall@1; Vamana index; 5-10x points per node vs HNSW/NSG.
4. **FAISS billion-scale paper** (Johnson, Douze, Jégou) — https://arxiv.org/abs/1702.08734 : GPU k-selection, 1B-vector graph in <12 h on 4 Titan X, 95M images in 35 min.
5. **FAISS wiki, Faiss indexes** — https://github.com/facebookresearch/faiss/wiki/Faiss-indexes : index table with bytes/vector; IVF cell-probe description; `nlist ≈ C·sqrt(n)`; HNSW parameters; PQ and IVF-PQ; LSH weaknesses; HNSW cannot delete vectors.
6. **pgvector README** — https://github.com/pgvector/pgvector : exact search by default; HNSW/IVFFlat; defaults and tuning; filtering, multitenancy, quantization, WAL replication.
7. **hnswlib README** — https://github.com/nmslib/hnswlib : `M=16`, `ef_construction=200` defaults; `ef` query trade-off; "ef should always be > k".
8. **Milvus docs, What is Milvus** — https://milvus.io/docs/overview.md : vector DB features, index types (IVF, HNSW, DiskANN, FLAT, SCANN, CAGRA), distributed architecture, billion/tens-of-billions scale, BM25 + sparse hybrid search.
9. **Weaviate docs, Vector Indexing** — https://docs.weaviate.io/weaviate/concepts/vector-index : HNSW layers, log complexity, memory table (node `4B × dims`, edge ~`10B × 20`), flat index, HFresh, dynamic index.
10. **Qdrant docs, Indexing** — https://qdrant.tech/documentation/concepts/indexing/ : payload indexes, filterable HNSW edges, tenant/principal indexes, on-disk payload index.
11. **Qdrant docs, Quantization** — https://qdrant.tech/documentation/guides/quantization/ : scalar 4×, binary up to 32×, PQ up to 64×, rescoring and oversampling, binary needs high-d centered data.
12. **Pinecone, What is a Vector Database** — https://www.pinecone.io/learn/vector-database/ : vector DB vs standalone index; CRUD, metadata filtering, scaling, freshness, sharding/replication, security; pre- vs post-filtering.
13. **Chroma docs** — https://docs.trychroma.com/ : collections with embeddings and metadata, dense/sparse/hybrid search, metadata filtering, multimodal.
14. **Wikipedia, Curse of dimensionality** — https://en.wikipedia.org/wiki/Curse_of_dimensionality : distance concentration, k-d-tree pruning failure, intrinsic dimension/blessing caveat, hubness; cites Beyer et al. 1999.
15. **Wikipedia, Locality-sensitive hashing** — https://en.wikipedia.org/wiki/Locality-sensitive_hashing : `(r, cr, P1, P2)` family definition, AND/OR amplification, query `O(n^ρ)` and space `O(n^{1+ρ})`, `ρ = log P1 / log P2`; cites Indyk & Motwani 1998.

## The single fact

**Exact kNN costs `O(N·d)` per query, and that is fatal at scale (1B SIFT points: ~26 s per query on one core), while high-dimensional geometry defeats the tree indexes that would prune it; so the only way forward is a data-dependent approximate index that trades a measured amount of recall for orders of magnitude less work and memory (IVF probes, PQ codes, HNSW graphs, DiskANN tiers), and once you own that trade-off you inevitably need the rest of a database around it: payload filters, updates, durability, sharding, replicas, hybrid scoring.**

## What is still missing

- A hands-on recall/latency measurement on this repo's own data: build HNSW and IVF-PQ over the same 1M vectors, sweep `ef`/`nprobe`, plot.
- The query-time cost model of filtered search (how much over-fetching a 1% filter needs) is stated qualitatively here; the Qdrant filtering guide has the details.
- GPU indexes (CAGRA) and binary/integer embeddings (Cohere, OpenAI dimension truncation) are mentioned but not developed.
- DiskANN's Vamana construction parameters (`R`, `L`, `α`) and the SSD layout deserve their own note.

## Next targets

- 405: "ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN"
- 406: "Tooling & production"
- The section's prerequisite: 02 DSA › Hashing, graphs & trees.
