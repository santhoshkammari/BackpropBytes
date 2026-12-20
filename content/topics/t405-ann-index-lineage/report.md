# 405 — ANN index lineage: LSH → IVF/PQ → HNSW → DiskANN

**Part:** 11 Retrieval, Search & Generative Models > Vector Indexes & Databases
**Status:** done
**Started:** 2026-12-20
**Method:** Read the primary papers (LSH 1998, PQ 2011, HNSW 2016, DiskANN 2019) and the library docs that ship the ideas (Faiss, pgvector, pgvectorscale, SQL Server), then cross-check every number in at least two sources.

## The problem

Exact nearest-neighbour search compares the query with every vector: `n × D` multiply-adds per query. At a billion vectors that is 10^9 × 128 ≈ 1.3 × 10^11 operations, and no tree helps much: in high dimensions a k-d tree visits almost every branch, so it degrades to a linear scan (Indyk & Motwani 1998; DiskANN 2019).

Approximate nearest-neighbour (ANN) search gives up exactness for speed. It returns a set whose *k-recall@k* is the fraction of the true k nearest neighbours it found:

```
k-recall@k = |returned ∩ true kNN| / k
```

Every index in this lineage trades three resources against recall:

- **time** — distance computations per query,
- **memory** — bytes per vector kept in RAM,
- **I/O** — random reads per query when the index lives on disk.

Each generation is best understood as fixing the bottleneck the previous one hit.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A chain of six indexes. LSH 1998 hashes. IVF 2003 partitions. PQ 2011 compresses. IVF-PQ combines partition and compression. HNSW 2016 navigates a graph. DiskANN 2019 puts the graph on SSD with compressed vectors in RAM.">
<defs><marker id="r14lada" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">One lineage, six fixes</text>
<rect class="bx" x="40" y="34" width="400" height="40" rx="6"/>
<text class="s mono" x="56" y="52">LSH · 1998</text>
<text class="s m" x="56" y="67">hash: sublinear query, worst-case guarantees</text>
<path class="ln" d="M240,74 V82" marker-end="url(#r14lada)"/>
<rect class="bx" x="40" y="82" width="400" height="40" rx="6"/>
<text class="s mono" x="56" y="100">IVF · 2003</text>
<text class="s m" x="56" y="115">partition: compare only the nearest cells</text>
<path class="ln" d="M240,122 V130" marker-end="url(#r14lada)"/>
<rect class="bx" x="40" y="130" width="400" height="40" rx="6"/>
<text class="s mono" x="56" y="148">PQ · 2011</text>
<text class="s m" x="56" y="163">compress: m bytes per vector</text>
<path class="ln" d="M240,170 V178" marker-end="url(#r14lada)"/>
<rect class="bx" x="40" y="178" width="400" height="40" rx="6"/>
<text class="s mono" x="56" y="196">IVF-PQ · 2011</text>
<text class="s m" x="56" y="211">partition + compress: billions on one node</text>
<path class="ln" d="M240,218 V226" marker-end="url(#r14lada)"/>
<rect class="bx" x="40" y="226" width="400" height="40" rx="6"/>
<text class="s mono" x="56" y="244">HNSW · 2016</text>
<text class="s m" x="56" y="259">graph: log hops, best in-memory recall</text>
<path class="ln" d="M240,266 V274" marker-end="url(#r14lada)"/>
<rect class="bxo" x="40" y="274" width="400" height="40" rx="6"/>
<text class="s mono" x="56" y="292">DiskANN · 2019</text>
<text class="s m" x="56" y="307">SSD graph + RAM codes: a billion per node</text>
</svg>
<figcaption>Each step keeps what worked and removes one bottleneck: LSH's data independence, IVF's wasted comparisons, PQ's memory, HNSW's RAM, DiskANN's disk latency.</figcaption>
</figure>

## Stage 1 — LSH (1998): hash so neighbours collide

**Source:** Indyk & Motwani, *Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality*, STOC 1998 ([paper](https://people.csail.mit.edu/indyk/nndraft.ps)). Cross-checked with the [Wikipedia article](https://en.wikipedia.org/wiki/Locality-sensitive_hashing).

The paper's definition (§4, Definition 7): a family `H` of hash functions is `(r1, r2, p1, p2)`-sensitive for a distance measure `D` if, for any `p, q`:

- if `p ∈ B(q, r1)` then `Pr[h(q) = h(p)] ≥ p1`,
- if `p ∉ B(q, r2)` then `Pr[h(q) = h(p)] ≤ p2`.

Near points must collide often; far points must collide rarely. The useful case is `p1 > p2` and `r1 < r2`.

A single hash is too weak, so the paper amplifies it both ways:

- **AND** — concatenate `k` hashes into one key `g(p) = (h1(p), …, hk(p))`. A near pair collides with probability `p1^k`, a far pair with `p2^k`.
- **OR** — build `l` tables with independent `g` functions. A near pair is found if any table collides: `1 − (1 − p1^k)^l`.

Choosing `k = log_{1/p2} n` and `l = n^ρ` with

```
ρ = log(1/p1) / log(1/p2)
```

gives (Theorem 5):

- space `O(dn + n^(1+ρ))`,
- query `O(n^ρ)` hash evaluations.

So the exponent `ρ` is the whole game: `ρ` close to 1 means little gain over brute force; `ρ` close to 0 means almost constant query time at the cost of huge tables. For Hamming space the paper's example family is "pick one random coordinate", with `p1 = 1 − r/d` and `p2 = 1 − r(1+ε)/d` (§4, Proposition 4). Euclidean space is handled by embedding into Hamming.

**Why it matters:** this was the first ANN algorithm with polynomial preprocessing and query time polynomial in `d` and `log n` (the paper's own claim). **Why it lost:** the tables are data-independent. They do not exploit the fact that real vectors cluster, and `E2LSH` memory can exceed the memory of the original vectors (PQ paper §I). DiskANN's introduction sums it up: LSH gives near-optimal worst-case guarantees but is beaten by data-dependent methods on real data.

## Stage 2 — IVF (2003): partition the space

**Source:** Sivic & Zisserman, *Video Google: A Text Retrieval Approach to Object Matching in Videos*, ICCV 2003. In the ANN line it is the "inverted file" idea: a k-means codebook of visual words and one inverted list per word. The PQ paper (§IV-A) builds directly on it: "Similar to the Video-Google approach, a codebook is learned using k-means, producing a quantizer qc, referred to as the coarse quantizer."

IVF keeps a **coarse quantizer** with `k′` centroids (Voronoi cells) and, for each centroid, a list of the vector ids that fall in its cell.

- **Index:** train k-means on a sample, assign every vector to its nearest centroid, append the id to that list.
- **Query:** compare the query with the `k′` centroids, probe the `w` nearest lists, and scan only those.

The cost model is simple: about `n × w / k′` entries are scanned instead of `n` (PQ paper §IV-C, assuming balanced lists). `w` is the recall knob: `w = k′` is an exact scan.

Practical settings in [pgvector](https://github.com/pgvector/pgvector#ivfflat) (`IVFFlat`):

- `lists`: start at `rows / 1000` up to 1M rows, `sqrt(rows)` above 1M,
- `probes`: start at `sqrt(lists)` (the default since pgvector 1.0).

The failure mode is the boundary: the true neighbour may sit in a cell adjacent to the query's cell, which is why the query probes several lists while database vectors are assigned to only one.

## Stage 3 — PQ (2011): compress the vector

**Source:** Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI 33(1):117–128, 2011, DOI [10.1109/TPAMI.2010.57](https://doi.org/10.1109/TPAMI.2010.57).

A product quantizer splits a `D`-dimensional vector into `m` sub-vectors of dimension `D* = D/m`, and learns a separate k-means codebook with `k*` centroids for each subspace:

- the codebook is the Cartesian product `C = C1 × … × Cm`,
- the effective number of centroids is `k = (k*)^m`,
- a vector is encoded by the `m` centroid ids, one per subspace.

With the usual `k* = 256` (8 bits) and `m = 8`, a code is 8 bytes and has `256^8 = 2^64` possible centroids while the codebook stores only `m × 256` of them. This is the trick: a huge effective codebook with tiny memory and `m × 256` training cost, not `(k*)^m`.

Distance computation has two variants (§III-A):

- **SDC (symmetric):** quantize the query too and look up centroid-to-centroid distances in `m` tables of `k* × k*`.
- **ADC (asymmetric):** leave the query exact, precompute `d(u_j(x), c_j,i)^2` for every subspace `j` and centroid `i` (an `m × k*` table), then sum `m` looked-up values per database vector. ADC is more accurate, at the same query-preparation cost.

The cost per database vector drops from `D` multiply-adds to `m` lookups and `m − 1` adds. For `D = 128, m = 8`, that is 8 lookups instead of 128 multiply-adds, and the stored vector drops from 512 bytes (float32) to 8 bytes: 64× compression. The price is quantization error: distances are approximate, so recall has a ceiling unless the top candidates are re-ranked with exact vectors.

## Stage 4 — IVF-PQ (2011): partition + compress

The PQ paper combines the two ideas into **IVFADC** (§IV):

1. The coarse quantizer `qc` maps a vector `y` to a centroid; the residual is `r(y) = y − qc(y)`.
2. The residual, not the vector, is encoded with the product quantizer.
3. An inverted-list entry is `(id, PQ code)`; `id` is the overhead, the code is `m × log2(k*)` bits.
4. At query time, probe the `w` nearest centroids, and for each probed list build the ADC lookup table from `x − qc(y)`, then scan the list.

This is the design that made billion-scale search on one machine possible: the PQ paper validates it on a dataset of two billion vectors, and it is the `IndexIVFPQ` of [Faiss](https://github.com/facebookresearch/faiss/wiki/Lower-memory-footprint). Faiss's GPU version ([Johnson, Douze & Jégou, 2017](https://arxiv.org/abs/1702.08734)) later built a k-NN graph over 1 billion vectors in under 12 hours on 4 Maxwell Titan X GPUs.

**The wall:** lossy codes cap 1-recall@1. DiskANN's evaluation measured IVFOADC+G+P at 37.04% (16-byte codes) and 62.74% (32-byte codes) 1-recall@1 on SIFT1B, despite high 1-recall@100. The candidate is often somewhere in the list, but the compressed distance cannot rank it first.

## Stage 5 — HNSW (2016): navigate a graph

**Source:** Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search using Hierarchical Navigable Small World Graphs*, [arXiv:1603.09320](https://arxiv.org/abs/1603.09320).

The graph idea: each vector is a node, edges connect near neighbours, and search is greedy walking toward the query. A flat "navigable small world" graph works but scales polylogarithmically at best: greedy search has to cross many short-range links.

HNSW separates links by length scale into layers:

- every element gets a maximum layer `l`, sampled with an exponentially decaying probability (a geometric distribution),
- layer 0 contains everything and has short links; higher layers contain exponentially fewer points and longer links,
- search starts at the top layer, greedily descends to a local minimum, then restarts from that point one layer down, and finally runs an `ef`-wide best-first search at layer 0.

The structure is the skip list generalized from a linked list to a proximity graph. With a constant average degree per layer, the expected number of steps per layer is bounded by a geometric series, so the routing scales logarithmically with the dataset size.

Parameters (paper §4; [hnswlib](https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md)):

- `M` — links per element per layer; `Mmax0 = 2M` at layer 0 is recommended; `mL = 1/ln(M)`,
- `efConstruction` — candidate-list size during build (index quality vs build time),
- `ef` / `efSearch` — candidate-list size at query time (recall vs speed; must be ≥ `k`).

[pgvector](https://github.com/pgvector/pgvector#hnsw) defaults: `m = 16`, `ef_construction = 64`, `ef_search = 40`. hnswlib calls `M = 12–48` fine for most cases and notes memory grows with `M`.

HNSW was the state of the art for in-memory search when DiskANN appeared, and DiskANN's paper compares against it directly. Its weakness is RAM: the links and vectors all live in memory. DiskANN's paper notes that an NSG index for 100M 128-d floats is already about 75 GB.

## Stage 6 — DiskANN / Vamana (2019): put the graph on SSD

**Source:** Subramanya, Devvrit, Kadekodi, Krishnaswamy & Simhadri, *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node*, NeurIPS 2019 ([PDF](https://papers.nips.cc/paper/9527-rand-nsg-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node.pdf)).

The setting: a billion 128-d vectors. An in-memory graph index needs many machines (the paper cites a Taobao deployment of 2B points across 32 shards). A naive graph search on SSD is worse: hundreds of random 4 KB reads per query, each a few hundred microseconds.

Two pieces make it work.

**Vamana, the graph.** A directed graph with out-degree ≤ `R`, built by:

- starting from a random `R`-regular graph, with the dataset medoid as the entry point,
- for each point `p` in random order: greedy search to `p` with list size `L`, then `RobustPrune(p, V, α, R)` over all visited points `V`,
- adding backward edges and re-pruning any node that exceeds degree `R`,
- two passes: the first with `α = 1`, the second with the user's `α ≥ 1`.

`RobustPrune` keeps a candidate `p*` and discards any `p′` with `α · d(p*, p′) ≤ d(p, p′)`. With `α > 1` this keeps long-range edges that a plain nearest-neighbour prune would drop, shrinking the graph diameter. HNSW and NSG implicitly use `α = 1`; the paper argues this is why Vamana gets a better degree-vs-diameter trade-off and 2–3× fewer hops.

**DiskANN, the system.**

- SSD stores, per point, the full-precision vector followed by its ≤ `R` neighbour ids, padded to a fixed size so offsets are arithmetic, not a table.
- RAM stores the PQ codes of every point (the paper's example: 32 bytes each), which are used for cheap distance estimates during search.
- Search is **BeamSearch**: take the `W` closest unvisited candidates, fetch all their neighbourhoods in one round trip (`W = 4` or 8), update the list, repeat. One random sector costs about the same as several, so batching hides SSD latency.
- Full-precision vectors piggyback on the same 4 KB reads as the neighbour lists, so the final top-k can be re-ranked exactly at no extra I/O.

Results on SIFT1B (1 billion points, 128-d, 16-core machine, 64 GB RAM + SSD):

- > 5000 queries/s, < 3 ms mean latency, 95%+ 1-recall@1,
- FAISS and IVFOADC+G+P plateau at about 50% 1-recall@1 at a similar memory footprint,
- 5–10× more points per node than HNSW/NSG in the high-recall regime,
- a single-shot Vamana index reached 98.68% 1-recall@1 at < 5 ms.

Building at that scale: partition into `k = 40` k-means clusters, assign each point to the `ℓ = 2` closest, build a Vamana index per cluster, and union the edge sets. The merged 348 GB index (average degree 92.1) took about 5 days on a workstation while staying under 64 GB RAM; the one-shot index took about 2 days on a 1792 GB machine and peaked near 1100 GB. The merged index costs at most ~20% extra latency for the same recall.

Later work in the same family, all in the [microsoft/DiskANN](https://github.com/microsoft/DiskANN) repo: FreshDiskANN ([arXiv:2105.09613](https://arxiv.org/abs/2105.09613)) for real-time streaming inserts and deletes, filtered DiskANN for metadata constraints, and IP-DiskANN ([arXiv:2502.13826](https://arxiv.org/abs/2502.13826)) for in-place updates instead of batch consolidation.

## Where the lineage is used now

- **pgvector** ships `HNSW` and `IVFFlat` only ([README](https://github.com/pgvector/pgvector#indexing)).
- **pgvectorscale** adds `StreamingDiskANN`, "inspired by the DiskANN algorithm", plus statistical binary quantization and label filtering ([README](https://github.com/timescale/pgvectorscale)).
- **SQL Server 2025** vector indexes are DiskANN-based: "In the SQL Database engine, vector indexes are based on the DiskANN algorithm" ([Microsoft docs](https://learn.microsoft.com/en-us/sql/relational-databases/vectors/vectors-sql-server)). The vector type and functions are GA; vector indexes are preview in SQL Server 2025 and GA in Azure SQL Database, SQL database in Fabric, and Azure SQL MI on the "Always up to date" policy.
- **Faiss** carries IVF, PQ, IVF-PQ, HNSW and GPU versions of them.

## Trade-off table

| index | memory | per-query work | recall | build |
|---|---|---|---|---|
| brute force | vectors | n × D | 100% | none |
| LSH | O(n^(1+ρ)) ids + vectors | O(n^ρ) hash evals | probabilistic, data-independent | hash tables |
| IVF | vectors + k′ centroids | n × w/k′ distances | depends on w | k-means |
| PQ | m bytes/vector | m lookups | lossy, capped | m × 256-centroid k-means |
| IVF-PQ | m bytes/vector + lists | w/k′ × n × m lookups | lower than graph | k-means + PQ |
| HNSW | graph links + vectors | O(log n) hops × M | very high | graph insert |
| DiskANN | PQ codes + cache in RAM; vectors + graph on SSD | hops × W SSD reads | very high at ms latency | Vamana passes |

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Sketch of 1-recall@1 against latency. The IVF-PQ curve rises quickly then flattens near 0.5. The graph curve keeps rising but needs more time at high recall. The DiskANN curve reaches 0.95 at under 3 milliseconds.">
<text class="h" x="20" y="20">1-recall@1 vs latency</text>
<path class="ln" d="M60,230 H440"/>
<path class="ln" d="M60,230 V40"/>
<text class="s m" x="250" y="256" text-anchor="middle">latency (ms, growing)</text>
<text class="s m" x="18" y="140" transform="rotate(-90 18 140)" text-anchor="middle">recall</text>
<text class="s m" x="52" y="234" text-anchor="end">0</text>
<text class="s m" x="52" y="160" text-anchor="end">0.5</text>
<text class="s m" x="52" y="66" text-anchor="end">1.0</text>
<path class="gr dash" d="M60,160 H440"/>
<path class="la" d="M60,230 C110,190 150,165 200,160 C260,156 340,155 430,154"/>
<text class="s ac" x="300" y="146">IVF-PQ: plateaus ≈ 0.5</text>
<path class="lo" d="M60,230 C120,140 180,90 260,70 C330,55 390,50 430,48"/>
<text class="s ok" x="255" y="88">graph (HNSW)</text>
<path class="lw" d="M60,230 C100,120 140,80 190,66"/>
<circle class="fw" cx="190" cy="66" r="4"/>
<text class="s wa" x="200" y="62">DiskANN: 95%+ at &lt; 3 ms</text>
</svg>
<figcaption>Compression buys speed but caps 1-recall@1; a graph with exact re-ranking keeps climbing, and DiskANN reaches high recall at millisecond latency by keeping the graph on SSD.</figcaption>
</figure>

## The through-line

1. **LSH** made ANN rigorous but data-blind.
2. **IVF** made it data-aware by clustering, cutting comparisons.
3. **PQ** made memory small enough for billions of vectors.
4. **IVF-PQ** combined 2 and 3, but lossy codes capped 1-recall@1.
5. **HNSW** replaced partitions with a navigable graph, raising recall at low latency, but pays RAM.
6. **DiskANN** kept the graph and the compression but moved the graph and full vectors to SSD, keeping only codes in RAM, so one node serves a billion points at millisecond latency.

The same three knobs recur at every stage: how many candidates you touch (`w`, `ef`, `L`, `W`), how many bytes each candidate costs (`m`, `M`, `R`), and where those bytes live (RAM, SSD).

## Sources

- Indyk & Motwani, STOC 1998: https://people.csail.mit.edu/indyk/nndraft.ps
- Wikipedia, Locality-sensitive hashing: https://en.wikipedia.org/wiki/Locality-sensitive_hashing
- Sivic & Zisserman, Video Google, ICCV 2003 (cited as [26] in the PQ paper)
- Jégou, Douze & Schmid, TPAMI 2011: https://doi.org/10.1109/TPAMI.2010.57
- Faiss wiki, building blocks: https://github.com/facebookresearch/faiss/wiki/Faiss-building-blocks:-clustering,-PCA,-quantization
- Faiss wiki, lower memory footprint: https://github.com/facebookresearch/faiss/wiki/Lower-memory-footprint
- Johnson, Douze & Jégou, 2017: https://arxiv.org/abs/1702.08734
- Malkov & Yashunin, HNSW: https://arxiv.org/abs/1603.09320
- hnswlib parameters: https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md
- pgvector: https://github.com/pgvector/pgvector
- pgvectorscale: https://github.com/timescale/pgvectorscale
- Subramanya et al., DiskANN, NeurIPS 2019: https://papers.nips.cc/paper/9527-rand-nsg-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node.pdf
- microsoft/DiskANN: https://github.com/microsoft/DiskANN
- SQL Server vector docs: https://learn.microsoft.com/en-us/sql/relational-databases/vectors/vectors-sql-server
