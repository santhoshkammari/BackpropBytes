# 09. Other index families: LSH, NSG, NNDescent, PiPNN, binary hash, lattice, codecs

> Scope: `faiss/IndexLSH.*`, `IndexNSG.*`, `IndexNNDescent.*`, `IndexPiPNN.*`, `IndexBinaryHash.*`, `IndexLattice.*`, `IndexRowwiseMinMax.*`, `IndexNeuralNetCodec.*`, `IndexEDEN.*`, `impl/NSG.*`, `impl/NNDescent.*`, `impl/DeterministicNNDescent.*`, `impl/nndescent/`, `impl/GraphSinkRepair.h`, `impl/EDENQuantizer.h`, `impl/lattice_Zn.*`, `impl/pipnn/`, `impl/PdxLayout.*`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    I["Index (section 02)"]
    I --> LSH["IndexLSH: sign bits of a rotated vector"]
    I --> NSG["IndexNSG: navigating spreading-out graph"]
    I --> NN["IndexNNDescent: NN-descent graph"]
    NN --> DNN["DeterministicNNDescent: same graph for any thread count"]
    I --> PIP["IndexPiPNN: partition-based graph"]
    I --> BH["IndexBinaryHash and MultiHash"]
    I --> LAT["IndexLattice: Zn lattice codec"]
    I --> MM["IndexRowwiseMinMax: row scaling codec"]
    I --> NNC["IndexNeuralNetCodec: QINCo"]
    I --> ED["IndexEDEN: Lloyd-Max scalar code"]
    NSG --> ST["storage: flat, PQ or SQ"]
    PIP --> ST
    NN --> ST
```

Beyond flat, IVF and HNSW, FAISS keeps a collection of smaller families. Each one answers "can we do better on a special case?" with a different idea: hashing, a graph built by another method, a lattice code, a scalar code, a neural code, or a wrapper that rescales vectors before a sub-index.

## What this part does

- **Binary and hashing indexes**: `IndexLSH` (sign random projection), `IndexBinaryHash` / `IndexBinaryMultiHash` (hash the first bits, scan a few flipped buckets).
- **Graph indexes**: `IndexNSG` (a pruned graph with a navigating entry point), `IndexNNDescent` (a kNN graph built by NN-descent), `IndexPiPNN` (partition-based proximity graph).
- **Graph builders**: `NSG`, `NNDescent`, `DeterministicNNDescent`, `PiPNN`, plus `GraphSinkRepair` shared with HNSW.
- **Codec indexes**: `IndexLattice` (Zn lattice), `IndexRowwiseMinMax` (row-wise scaling), `IndexNeuralNetCodec` / `IndexQINCo` (learned codec), `IndexEDEN` (Lloyd-Max scalar code).

Inputs are vectors or binary codes; outputs are neighbors, usually with a storage index providing the vectors.

## File map

| Path | What it does |
|---|---|
| `IndexLSH.h` / `.cpp` | Sign-of-component hashing, optional random rotation and trained thresholds. |
| `IndexNSG.h` / `.cpp`, `impl/NSG.h` / `.cpp` | NSG graph structure, build from a kNN graph, search. |
| `IndexNNDescent.h` / `.cpp`, `impl/NNDescent.h` / `.cpp` | NN-descent graph structure and its index wrapper. |
| `impl/DeterministicNNDescent.h` / `.cpp` | Thread-count-independent kNN graph build. |
| `impl/nndescent/gram*.cpp`, `gram.h` | Inner-product kernels for the graph joins (AVX2, AVX-512, NEON). |
| `IndexPiPNN.h` / `.cpp`, `impl/PiPNN.h` / `.cpp`, `impl/pipnn/` | Partition-based graph, robust pruning, hash pruning. |
| `impl/GraphSinkRepair.h` | Sink detection and link repair shared by graph indexes. |
| `IndexBinaryHash.h` / `.cpp` | Hash on leading bits; multi-hash variant over a flat storage. |
| `IndexLattice.h` / `.cpp`, `impl/lattice_Zn.h` / `.cpp` | Zn lattice sphere codec. |
| `IndexRowwiseMinMax.h` / `.cpp` | Row-wise [0,1] scaling wrapper, fp16 and fp32 coefficient variants. |
| `IndexNeuralNetCodec.h` / `.cpp`, `utils/NeuralNet.*` | Neural codec and QINCo. |
| `IndexEDEN.h` / `.cpp`, `impl/EDENQuantizer.h` | EDEN Lloyd-Max scalar quantization. |
| `impl/PdxLayout.*` | Permutation layout helper used by partition-based builds. |

## How it works, step by step

### 1. LSH: random sign projections

`IndexLSH(d, nbits, rotate_data, train_thresholds)` maps a vector to `nbits` bits:

1. Optionally rotate with a `RandomRotationMatrix` (`rrot`).
2. For each of the `nbits` output dimensions, compare the value to a threshold and write one bit. The threshold is 0 by default, or learned from the training set when `train_thresholds` is true (`thresholds` vector).
3. Store the bits as a flat code of `nbits/8` bytes.

Search compares the query bits to database bits with a popcount-based distance and keeps the smallest. `apply_preprocess(n, x)` returns the preprocessed matrix (possibly the input pointer). `transfer_thresholds(LinearTransform* vt)` moves the learned thresholds into a preprocessing transform and disables training. `sa_decode` returns ±1 values, not 0/1, because the code is a sign code.

The classic result is that hamming distance on sign random projections approximates angular distance. This index is a baseline, not a competitive ANN index.

### 2. NSG: navigating spreading-out graph

`NSG` (from the VLDB 2019 paper) stores a directed graph with out-degree `R` (`data`, `K`, `N`, `own_fields`). `IndexNSG` wraps it around a `storage` index:

| Field | Meaning |
|---|---|
| `nsg` | The graph. |
| `storage` | Vectors or codes for distance computation. |
| `is_built` | Whether the graph exists. |
| `GK` | Size of the kNN graph used for building (default 64). |
| `build_type` | 0: brute-force kNN, 1: NNDescent. |
| `nndescent_S`, `nndescent_R`, `nndescent_L`, `nndescent_iter` | NN-descent parameters for `build_type = 1`. |

`build(n, x, knn_graph, GK)` takes (or computes) a kNN graph, then prunes it into the NSG: candidates are explored from a navigating entry point, a spread-out pruning keeps edges that improve reachability, and the entry point is chosen. `add` adds vectors to storage; `search` walks the graph from the entry point with a visited table and a candidate heap. `IndexNSGFlat`, `IndexNSGPQ` and `IndexNSGSQ` differ only in storage. `check_knn_graph(knn_graph, n, K)` validates an input graph.

### 3. NNDescent: build a kNN graph by joining neighborhoods

`NNDescent(d, K)` is the classic algorithm from Dong, Charikar and Li:

- `init_graph(qdis)` fills each node's pool with K random neighbors, with real distances.
- Each `Nhood` has a `pool` (a max-heap of `Neighbor { id, distance, flag }`), a mutex, `M` new neighbors to operate on, and four lists: old/new neighbors and old/new reverse neighbors.
- One round: for each node, join its new neighbors with its old neighbors and reverse neighbors, compute distances of the pairs, and insert them into both endpoints' pools under their locks. A pool keeps the best K by distance.
- `build(qdis, n, verbose)` repeats rounds until the graph stops improving; `search(qdis, topk, indices, dists, vt)` then walks the final graph.

`IndexNNDescent` wraps it around storage, and `IndexNNDescentFlat` uses a flat storage.

`DeterministicNNDescent` is the newer, reproducible variant. Its header explains the design: initialization by random cluster trees (split points by the nearer of two random pivots until leaves of at most 512 points), then rounds that read a fixed snapshot of the graph. Each round computes a local join over a node's K neighbors and R nearest reverse neighbors, only for pairs where at least one member is new, and merges candidates by `(distance, id)`. Because the kept set does not depend on candidate order, the result does not depend on the thread count. `NNDescentParams` holds `K`, `R` (0 means `2K`) and `sample` (0 means all). Distances come from float inner products: the `nndescent::gram_upper_rows` kernel on AVX2/AVX-512/NEON/SVE, else BLAS.

One NN-descent round:

```mermaid
flowchart TD
    G["initial graph: K random neighbors per node"] --> RD["round"]
    RD --> J["for each node u: join new neighbors with old neighbors and reverse neighbors"]
    J --> DD["compute distances of the pairs"]
    DD --> INS["insert each candidate into both endpoints' pools"]
    INS --> LOCK["lock the pool, keep the best K"]
    LOCK --> CH{"any pool changed?"}
    CH -->|"yes"| RD
    CH -->|"no"| OUT["final kNN graph"]
    OUT --> SEARCH["search walks the graph from the entry point"]
```

### 4. PiPNN: a partition-based graph

`PiPNN` (Rubel et al., KDD '26, arXiv:2602.21247) builds a proximity graph by recursive partitioning:

- Points are split into partitions with leaders, down to leaves between `c_min` (128) and `c_max` (1024).
- `leader_cap` (1000) and `leader_fraction` (0.005) limit leaders per split.
- `fanout = {10, 3}` joins leaders per depth, then one.
- Each point keeps a reservoir of candidates (`reservoir_size`, 0 = auto), and `RobustPrune` (the same diversity idea as HNSW) keeps at most `R` (64) out-neighbors.
- `HashPrune` keeps one candidate per hash bucket (`hash_bits = 12`).
- `alpha` (0 = 1.2) is the pruning factor; `ip_partition_by_angle` changes leader ranking for inner product; `partition_wave_budget` bounds memory.
- The result is `graph` (`ntotal × R`, `-1` padded), `next_copy` (duplicate codes), and `entry_point` (the L2 medoid).

`IndexPiPNN(storage, R)` wraps it. `defer_build` lets `add()` only append to storage and `build()` construct the graph later. `search_L` is the default beam width (`SearchParametersPiPNN::search_L` overrides it). `link_samples_per_node` controls sink repair when the graph is an IVF centroid graph, the same idea as HNSW's level-0 link repair. `IndexPiPNNFlat` and `IndexPiPNNSQ` are the storage variants.

### 5. Binary hash indexes

`IndexBinaryHash(d, b)` uses the first `b` bits of a code as a hash key. Each `InvertedList` stores ids and vectors. Search looks at the query's bucket and at buckets obtained by flipping up to `nflip` bits, scans them, and keeps the best by Hamming distance. `range_search` does the same with a radius. `IndexBinaryMultiHash(d, nhash, b)` stores the ids in `nhash` independent hash maps over an `IndexBinaryFlat` storage, so a query can gather candidates from several hashes before exact re-ranking. Stats are in `indexBinaryHash_stats` (`nq`, `n0`, `nlist`, `ndis`). These are memory-efficient for binary data but not high-recall ANN structures.

### 6. Lattice codec

`IndexLattice(d, nsq, scale_nbit, r2)` splits the vector into `nsq` sub-vectors of dimension `dsq`, and encodes each with a Zn lattice quantizer (`ZnSphereCodecAlt`). Each sub-vector code has a scale (a per-subquantizer norm range from `trained`) and a lattice index (`lattice_nbit`). `train` records the min and max norm per sub-quantizer. It is a pure codec index: `IndexFlatCodes` storage, no search acceleration beyond flat scanning.

### 7. Row-wise scaling wrapper

`IndexRowwiseMinMaxBase` wraps a sub-index and rescales each vector row to [0,1] before training/encoding:

```text
scaler = max(x) - min(x)              # per row
minv   = min(x)
x_norm = (x - minv) / scaler
code   = [scaler][minv][ sub_index.sa_encode(x_norm) ]
decode: x = scaler * sub_index.sa_decode(code) + minv
```

`IndexRowwiseMinMaxFP16` stores the two coefficients as fp16 (4 extra bytes per code), `IndexRowwiseMinMax` as fp32 (8 bytes). `train_inplace` scales the input, trains, and scales it back, avoiding a copy. `rowwise_minmax_sa_encode_bs` and `_decode_bs` set the block size for bulk encoding.

### 8. Neural codec and EDEN

`IndexNeuralNetCodec` stores codes produced by a `NeuralNetCodec` (an MLP), and `IndexQINCo` is the QINCo variant: a residual-quantizer-like neural code with `M` codebooks, `nbits` per level, `L` layers and hidden width `h`. Training learns the network, encoding runs it, decoding reconstructs. This is a research codec: the index is flat over the learned codes.

`IndexEDEN` stores EDEN Lloyd-Max scalar codes (1 to 8 bits per dimension) with a center vector. `EDENScaleType` selects the unbiased or MSE-minimizing (biased) scale. The factory strings are `EDEN`, `EDEN<n>`, `EDENBIASED`, `EDEN<n>BIASED`. It searches like a flat code index, with a dedicated distance computer.

### 9. Sink repair shared across graphs

`impl/GraphSinkRepair.h` holds the common pieces used by HNSW and PiPNN link repair: a distance tolerance (`kSinkDistanceTolerance = 1e-5`), a comparison that respects similarity versus distance (`is_better`), a chunk size for scans (`kSinkChunk = 16384`), and `SinkScan` with `n_exact_searches`, the sorted sink list, and the most frequent nearer targets per sink. Keeping it in one header means both graph families use the same definition of a "sink".

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `IndexLSH` | `IndexLSH.h` | `nbits`, `rotate_data`, `train_thresholds`, `rrot`, `thresholds`. |
| `IndexNSG` | `IndexNSG.h` | `nsg`, `storage`, `is_built`, `GK`, `build_type`, NN-descent parameters. |
| `NSG` | `impl/NSG.h` | Graph `data`, `K`, `N`, entry point, search parameters. |
| `IndexNNDescent` | `IndexNNDescent.h` | `nndescent`, `storage`. |
| `NNDescent` | `impl/NNDescent.h` | `KNNGraph` of `Nhood` pools, `K`, `d`. |
| `Nhood` | `impl/NNDescent.h` | `lock`, `pool`, `M`, `nn_old`, `nn_new`, `rnn_old`, `rnn_new`. |
| `NNDescentParams` | `DeterministicNNDescent.h` | `K`, `R`, `sample`; `nreverse()`, `nsample()`. |
| `PiPNN` | `impl/PiPNN.h` | `R`, `leaf_k`, `hash_bits`, `reservoir_size`, `c_max`, `c_min`, `leader_cap`, `leader_fraction`, `alpha`, `fanout`, `seed`, `search_L`, `graph`, `next_copy`, `entry_point`, `ntotal`. |
| `IndexPiPNN` | `IndexPiPNN.h` | `pipnn`, `storage`, `own_fields`, `defer_build`, `link_samples_per_node`, `use_visited_hashset`. |
| `IndexBinaryHash` | `IndexBinaryHash.h` | `invlists` (map id to `InvertedList` of ids and vectors), `b`, `nflip`. |
| `IndexBinaryMultiHash` | same | `storage`, `maps` (nhash maps), `nhash`, `b`, `nflip`. |
| `IndexLattice` | `IndexLattice.h` | `nsq`, `dsq`, `zn_sphere_codec`, `scale_nbit`, `lattice_nbit`, `trained`. |
| `IndexRowwiseMinMaxBase` | `IndexRowwiseMinMax.h` | `index`, `own_fields`; `train_inplace` is pure virtual. |
| `IndexNeuralNetCodec` | `IndexNeuralNetCodec.h` | `net`, `M`, `nbits`; `IndexQINCo` adds `qinco`. |
| `IndexEDEN` | `IndexEDEN.h` | `sq`, `scale_type`, `center`. |

## Pseudocode

```text
# LSH encode, simplified
sa_encode(x):
    xr = rotate_data ? rrot.apply(x) : x
    for j in 0 .. nbits-1:
        bit[j] = xr[j] > thresholds[j]
    pack bits into nbits/8 bytes

# NN-descent round, simplified from NNDescent
round():
    for each node u in parallel:
        with lock(u): new_u, rev_u = pool.new_lists(u)
        for v in new_u + rev_u:
            for w in neighbors(v):
                d = distance(u, w)
                with lock(w): pool(w).insert(u, d)
                with lock(u): pool(u).insert(w, d)
    if no pool changed: stop

# PiPNN build, simplified
build(storage):
    entry_point = medoid(storage)                 # point closest to the mean
    partition recursively:
        split points into leaves with leaders, until c_min <= size <= c_max
        for each point: reservoir += candidates from its leaf and leaders
    for each point p:
        cand = sort by distance to p
        graph[p] = RobustPrune(p, cand, alpha, R)   # keep diverse neighbors
    fill short rows with nearest pruned candidates if saturate

# Hamming hash search, simplified
search(x, k):
    candidates = []
    for key in buckets(x, b, nflip):                # base key plus flipped bits
        candidates += invlists[key].ids
    return exact top-k by Hamming(x, candidate)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `IndexLSH::nbits`, `rotate_data`, `train_thresholds` | `IndexLSH.h` | Signature length, rotation, learned thresholds. |
| `IndexNSG::R`, `GK`, `build_type`, `nndescent_*` | `IndexNSG.h` | Graph degree, kNN graph size, builder, NN-descent effort. |
| `NNDescentParams::K`, `R`, `sample` | `DeterministicNNDescent.h` | Graph degree, reverse neighbors, join sample. |
| `PiPNN::R`, `leaf_k`, `hash_bits`, `reservoir_size`, `c_min`, `c_max`, `leader_cap`, `leader_fraction`, `alpha`, `fanout`, `search_L` | `impl/PiPNN.h` | Graph shape, pruning, search beam. |
| `IndexPiPNN::defer_build`, `link_samples_per_node` | `IndexPiPNN.h` | Build timing and sink repair. |
| `IndexBinaryHash::b`, `nflip` | `IndexBinaryHash.h` | Hash bits and bit flips at search. |
| `IndexBinaryMultiHash::nhash`, `b`, `nflip` | same | Number of independent hashes. |
| `IndexLattice::nsq`, `scale_nbit`, `lattice_nbit` | `IndexLattice.h` | Sub-vectors and bits for scale and lattice index. |
| `IndexRowwiseMinMax*::index` | `IndexRowwiseMinMax.h` | The wrapped sub-index. |
| `IndexQINCo::M`, `nbits`, `L`, `h` | `IndexNeuralNetCodec.h` | Neural codec size. |
| `IndexEDEN::nb_bits`, `scale_type` | `IndexEDEN.h` | Scalar code precision and scaling rule. |

## How it connects

- **Downward:** `Index` (02), `IndexFlat`/`IndexFlatCodes` (03), quantizers (04), heaps (01), `VisitedTable` (02), `DistanceComputer` (02).
- **Upward:** the factory (10) exposes some of these (`LSH`, `NSG`, `NNDescent`, `EDEN`, `PiPNN`, `Lattice`); the GPU layer (12) has CAGRA, a graph index in the same family; `IndexPreTransform` (03) can wrap any codec.
- **Sideways:** `GraphSinkRepair` is shared with HNSW (08); `PdxLayout` is used by partition-based builds; `IndexNSG` can use `NNDescent` to build its kNN graph.

## Not confirmed

- The NSG pruning rule and entry-point selection were read from the header comments and the main loop, not derived from the paper.
- PiPNN's partition parameters and their auto values are documented in its header; their effect on quality was not measured.
- `IndexQINCo` training details live in the neural net code; only its role is described.
- `IndexLattice`'s exact bit allocation was read from the header, not from the codec internals.
