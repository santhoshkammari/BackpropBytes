# 03. Flat indexes and composite indexes

> Scope: `faiss/IndexFlat.*`, `faiss/IndexFlatCodes.*`, `faiss/IndexBinary.*`, `faiss/IndexBinaryFlat.*`, `faiss/IndexBinaryFromFloat.*`, `faiss/IndexIDMap.*`, `faiss/IndexShards*`, `faiss/IndexReplicas.*`, `faiss/IndexPreTransform.*`, `faiss/IndexRefine.*`, `faiss/IndexRandom.*`, `faiss/IndexSplitVectors` in `MetaIndexes.*`, `faiss/VectorTransform.*`, `faiss/impl/ThreadedIndex*`, `faiss/impl/Panorama.*`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    I["Index (section 02)"]
    I --> FC["IndexFlatCodes: codes vector + codec"]
    FC --> F["IndexFlat: exhaustive float search"]
    F --> FIP["IndexFlatIP"]
    F --> FL2["IndexFlatL2 with cached L2 norms"]
    F --> F1D["IndexFlat1D: sorted 1D"]
    F --> FP["IndexFlatPanorama: batch layout"]
    I --> B["IndexBinary: bit vectors, int32 distances"]
    B --> BF["IndexBinaryFlat"]
    BF --> BFF["IndexBinaryFromFloat: wraps a float index"]
    I --> ID["IndexIDMapTemplate: translate ids"]
    I --> PT["IndexPreTransform: chain of VectorTransform"]
    I --> RF["IndexRefine: fast base then exact refine"]
    I --> SV["IndexSplitVectors: split dimension"]
    I --> RD["IndexRandom: benchmark stub"]
    TI["ThreadedIndex: run work on sub-indexes"] --> SH["IndexShards: concat results"]
    TI --> RP["IndexReplicas: same data on each"]
```

Flat indexes are the honest baseline: they store every vector and compare the query with all of them. Composite indexes do not store vectors themselves. They wrap one or more sub-indexes and change the ids, the vectors, or the way results are combined. Both kinds are small classes, but they define the behavior every other index is compared against.

## What this part does

- **`IndexFlatCodes`** is the storage layer for any index whose database is a list of fixed-size codes. It owns a `MaybeOwnedVector<uint8_t> codes` of `ntotal * code_size` bytes and implements add, reset, reconstruct, remove and merge in terms of `sa_encode` / `sa_decode`.
- **`IndexFlat`** specializes it for raw float vectors: `code_size = sizeof(float) * d`, and the codes *are* the vectors. Its search is exhaustive, with specialized kernels for L2, inner product and extra metrics.
- **`IndexBinary` / `IndexBinaryFlat`** do the same for bit vectors: `d` bits per vector, distances are `int32_t` Hamming distances.
- **Composite indexes** (`IndexIDMap`, `IndexShards`, `IndexReplicas`, `IndexPreTransform`, `IndexRefine`, `IndexSplitVectors`, `IndexRandom`) hold pointers to sub-indexes and forward work. They are the glue that the factory (section 10) uses to build a big index from small pieces.
- **`VectorTransform`** classes are the preprocessing steps that `IndexPreTransform` chains: PCA, OPQ, random rotation, normalization, centering, dimension remap, ITQ.

Input: vectors and ids. Output: distances and labels, possibly remapped, concatenated, or refined.

## File map

| Path | What it does |
|---|---|
| `IndexFlatCodes.h` / `.cpp` | Code storage, default add/search/range/reconstruct, `CodePacker`, merge and permute. |
| `IndexFlat.h` / `.cpp` | `IndexFlat`, `IndexFlatIP`, `IndexFlatL2`, `IndexFlat1D`, `IndexFlatPanorama`, `IndexFlatL2Panorama`. |
| `IndexBinary.h` | `IndexBinary` base: `d` in bits, `code_size = d/8`, `int32_t` distances, `search`, `add`, `reconstruct`, `remove_ids`. |
| `IndexBinaryFlat.h` / `.cpp` | Exhaustive Hamming search over packed bits, heap or counting selection, approximate top-k mode. |
| `IndexBinaryFromFloat.h` / `.cpp` | Wraps a float `Index`, binarizes queries and adds, so a float index serves as a binary one. |
| `IndexIDMap.h` / `.cpp` | `IndexIDMapTemplate<IndexT>` and the `IndexIDMap` / `IndexIDMap2` aliases: an `id_map` from internal to external ids. |
| `IndexShards.h` / `.cpp` | `IndexShardsTemplate`: query several sub-indexes and merge their results; `successive_ids` shifts ids. |
| `IndexReplicas.h` / `.cpp` | `IndexReplicasTemplate`: the same data on every sub-index, used to split work over devices. |
| `IndexPreTransform.h` / `.cpp` | Applies a chain of `VectorTransform` before the sub-index, and the inverse transform on reconstruction. |
| `IndexRefine.h` / `.cpp` | Searches a fast base index for `k * k_factor` results, then re-ranks them with an exact index. |
| `IndexRandom.h` (in `MetaIndexes.h`) / `.cpp` | Returns random results; used for timing the plumbing, not for quality. |
| `IndexSplitVectors` (in `MetaIndexes.h` / `.cpp`) | Splits the query dimension across sub-indexes, then merges their results. |
| `VectorTransform.h` / `.cpp` | `VectorTransform`, `LinearTransform`, `RandomRotationMatrix`, `HadamardRotation`, `PCAMatrix`, `ITQMatrix`, `ITQTransform`, `OPQMatrix`, `RemapDimensionsTransform`, `NormalizationTransform`, `CenteringTransform`. |
| `impl/ThreadedIndex.h` / `-inl.h` | Base for indexes made of sub-indexes: each sub-index can run in its own `WorkerThread`. |
| `impl/Panorama.h` / `.cpp` | Batch-wise cumulative-sum layout used by `IndexFlatPanorama`. |

## How it works, step by step

Wrappers nest. One possible stack, from the caller inward and back out:

```mermaid
flowchart TD
    U["user calls the outermost index"] --> ID["IndexIDMap: translate external ids"]
    ID --> PT["IndexPreTransform: apply the transforms"]
    PT --> RF["IndexRefine: search the base index"]
    RF --> SH["IndexShards: dispatch to sub-indexes"]
    SH --> SUB["concrete sub-index: flat, IVF, graph"]
    SUB --> RS["results return up the same stack"]
    RS --> RF2["IndexRefine: re-rank with the refine index"]
    RF2 --> ID2["IndexIDMap: ids back to the caller"]
    ID2 --> OUT["distances and labels"]
```

Each layer changes one thing: ids, vectors, result quality, or how work is split. The concrete index at the bottom does the search.

### 1. `IndexFlatCodes`: one codes array and a codec

The class is deliberately small:

```cpp
struct IndexFlatCodes : Index {
    size_t code_size;
    MaybeOwnedVector<uint8_t> codes;   // ntotal * code_size bytes
    void add(idx_t n, const float* x) override;      // sa_encode into codes
    void reconstruct(idx_t key, float* recons) const; // sa_decode from codes
    size_t remove_ids(const IDSelector& sel) override;
    ...
};
```

`add()` grows `codes` and calls `sa_encode(n, x, codes + old_size)`. `reconstruct(key)` calls `sa_decode(1, codes + key * code_size, recons)`. `remove_ids()` keeps the codes whose id fails the selector and **shifts the remaining ids down**: after removal, an id is its new position. This is different from an index with an id map, and the header says so.

`merge_from(other, add_id)` appends the other index's codes, and `check_compatible_for_merge` requires the same `d`, `code_size` and metric. `add_sa_codes(n, codes, xids)` adds already-encoded codes, optionally with ids (which requires an id map or sequential ids).

`get_CodePacker()` returns the object that moves codes between the flat layout and the blocked layout used by fast-scan indexes (section 04).

`MaybeOwnedVector` is a pointer plus an ownership flag. It lets an index wrap an existing buffer without copying, or own its own. The zero-copy support is recent and visible in `IndexIDMap`'s `id_map` too.

### 2. `IndexFlat`: exhaustive search

`IndexFlat` sets `code_size = sizeof(float) * d`, so `get_xb()` is just `(float*)codes.data()`. Its `search()` was shown in section 02: it picks a heap type from the metric and calls one of the `knn_*` functions in `faiss/utils/distances`.

- `knn_L2sqr(x, xb, d, n, ntotal, res, init_finalize_heap, sel)` compares every query with every database vector. For small batches it uses the SIMD distance kernels; for large batches it uses the BLAS path (`sgemm` computes `||x||^2 + ||y||^2 - 2 x·y`).
- `knn_inner_product` is the same with `fvec_inner_product`.
- `knn_extra_metrics` handles L1, Linf, Lp and scipy metrics.
- `range_search` calls `range_search_L2sqr` / `range_search_inner_product`, which fill a `RangeSearchResult` (section 02).

`reconstruct(key)` copies `d` floats out of `codes`. `compute_distance_subset(n, x, k, distances, labels)` computes distances only for the given labels, which is useful after a coarse search. `sa_encode` / `sa_decode` are `memcpy`, so flat codes are exactly the input vectors.

`IndexFlatL2` adds `cached_l2norms`: if the norms of the database vectors are cached, the distance becomes `||q||^2 + ||x||^2 - 2 q·x`, which can use a faster inner-product kernel. `sync_l2norms()` and `clear_l2norms()` manage the cache.

`IndexFlat1D` keeps a sorted 1D index and searches by binary search. `IndexFlatPanorama` stores vectors in a batch layout with cumulative sums; `Panorama` (section 07 uses it for IVF) is the codec.

`search_ex` overrides the base fp16 widening for L2/IP and calls native fp16 kernels (`knn_L2sqr_fp16`, `knn_inner_product_fp16`).

### 3. Binary flat indexes

`IndexBinary` is a separate base because distances are integers and vectors are bits. It has `d` (in bits), `code_size = d / 8`, and `int32_t` distances. `IndexBinaryFlat` stores `MaybeOwnedVector<uint8_t> xb` and searches with Hamming kernels (section 01). Two knobs change selection: `use_heap` chooses a heap versus a counting sort when scanning, and `query_batch_size` controls blocking. `approx_topk_mode` allows an approximate top-k selection for speed. `remove_ids` shifts ids, like flat codes.

`IndexBinaryFromFloat` wraps a float index and a threshold: it converts float vectors to bits on add and search, then forwards. It lets a binary application use a float index as its backend.

### 4. `IndexIDMap`: translating ids

`IndexIDMapTemplate<IndexT>` derives from `IndexT` (so `IndexIDMap` is an `Index` and `IndexBinaryIDMap` is an `IndexBinary`). It holds `IndexT* index`, `bool own_fields`, and `MaybeOwnedVector<idx_t> id_map`.

- `add_with_ids(n, x, xids)` calls the sub-index's `add_with_ids` or `add`, then appends `xids` to `id_map`.
- `add()` throws: with an id map you must supply ids.
- `search()` calls the sub-index, then replaces each label `i` by `id_map[i]` (and leaves `-1`).
- `range_search()` does the same on the labels in the result buffers.
- `remove_ids(sel)` removes from the sub-index and from `id_map`.

`IndexIDMap2` additionally rebuilds the map when the sub-index changes ids. This is the class the factory adds when the inner index does not support `add_with_ids`.

### 5. Shards and replicas: several sub-indexes

`ThreadedIndex<IndexT>` is the base. It owns a vector of `(IndexT*, WorkerThread*)` pairs and an `own_indices` flag. `runOnIndex(f)` runs a function on each sub-index, in that sub-index's thread if threading is on. `reset()` broadcasts. It is not itself thread safe; the worker threads are.

`IndexShardsTemplate<IndexT>` splits vectors across shards:

- With `successive_ids = true`, shard `i` stores ids starting at its offset, and search adds the offsets back.
- With `false`, ids are passed through.
- `add()` without ids requires `successive_ids`; `add_with_ids()` distributes ids over shards.
- `search()` queries all shards and merges the results with a heap, per query.

`IndexReplicasTemplate<IndexT>` stores the same vectors in every sub-index. Adds and searches go to all of them; search keeps the result from the first replica (they should agree). It is used to put one copy of a CPU index on each GPU.

### 6. `IndexPreTransform`: change the vectors first

A `VectorTransform` is a `d_in → d_out` map, with `apply()` for one vector and `apply_noalloc()` for a batch. The concrete transforms are linear (`PCAMatrix`, `OPQMatrix`, `RandomRotationMatrix`), rotations (`HadamardRotation`, `ITQMatrix`), normalizations (`NormalizationTransform`, `CenteringTransform`) and dimension edits (`RemapDimensionsTransform`).

`IndexPreTransform` holds `std::vector<VectorTransform*> chain` and `Index* index`. `add` and `search` apply the chain in order, then call the sub-index. `reconstruct` calls the sub-index and then the chain in reverse, each transform's `reverse_transform`. `train` trains each transform on the data, transforms it, and passes the result to the next stage. `prepend_transform()` adds a step at the front.

### 7. `IndexRefine`, `IndexSplitVectors`, `IndexRandom`

- `IndexRefine` keeps a `base_index` (fast, approximate) and a `refine_index` (exact, often flat). `search` asks the base for `k * k_factor` results, reconstructs those vectors from the refine index, and re-ranks them with exact distances. `IndexRefineSearchParameters` carries `k_factor` and `base_index_params`. This is how FAISS turns any approximate index into a higher-recall one at a known cost.
- `IndexSplitVectors` splits the query dimension: sub-index `i` sees a slice of the `d` coordinates. `add` and `train` split each vector; `search` queries each sub-index and combines the results. It exists for the `MultiIndexQuantizer` of an additive quantizer, where each sub-quantizer sees its own subspace.
- `IndexRandom` ignores the data and returns random labels and distances. Its only purpose is to time the surrounding machinery.

### 8. Panorama

`Panorama` is a storage layout for flat vectors arranged in batches with cumulative sums. `IndexFlatPanorama` builds on it with `n_levels` and `batch_size`, and supports add, search, range search, subset search, reconstruct, remove and merge over that layout. The same codec is reused by `IndexIVFFlatPanorama` (section 07). The idea is to compute partial sums once per batch and reuse them for many queries, trading memory for arithmetic.

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `IndexFlatCodes` | `IndexFlatCodes.h` | `code_size`, `codes` (`MaybeOwnedVector<uint8_t>`). |
| `IndexFlat` | `IndexFlat.h` | Inherits the above; `get_xb()`; `cached_l2norms` in `IndexFlatL2`. |
| `IndexBinary` | `IndexBinary.h` | `d` (bits), `ntotal`, `metric_type` (Hamming), `is_trained`. |
| `IndexBinaryFlat` | `IndexBinaryFlat.h` | `xb`, `use_heap`, `query_batch_size`, `approx_topk_mode`. |
| `IndexIDMapTemplate<IndexT>` | `IndexIDMap.h` | `index`, `own_fields`, `id_map`. |
| `ThreadedIndex<IndexT>` | `impl/ThreadedIndex.h` | `indices_` (index, worker thread), `own_indices`, `threaded`. |
| `IndexShardsTemplate<IndexT>` | `IndexShards.h` | `successive_ids`, plus the threaded base. |
| `IndexPreTransform` | `IndexPreTransform.h` | `chain`, `index`, `own_fields`. |
| `IndexRefine` | `IndexRefine.h` | `base_index`, `refine_index`, `k_factor`, ownership flags. |
| `VectorTransform` | `VectorTransform.h` | `d_in`, `d_out`, `is_trained`, `type`; `apply`, `reverse_transform`. |

## Pseudocode

```text
# IndexFlat.search, simplified from IndexFlat.cpp
search(n, x, k, dis, ids, params):
    sel = params ? params.sel : null
    if metric == INNER_PRODUCT:
        knn_inner_product(x, xb, d, n, ntotal, min_heap(n,k,dis,ids), sel)
    elif metric == L2:
        knn_L2sqr(x, xb, d, n, ntotal, max_heap(n,k,dis,ids), sel)
    else:
        knn_extra_metrics(x, xb, d, n, ntotal, metric, metric_arg, k, dis, ids, sel)

# IndexIDMap.search, simplified
search(n, x, k, dis, ids, params):
    sub.search(n, x, k, dis, ids, params)
    for i in 0 .. n*k:
        if ids[i] >= 0: ids[i] = id_map[ids[i]]

# IndexShards.search, simplified
search(n, x, k, dis, ids, params):
    for each shard s:
        s.search(n, x, k, dis_s, ids_s, params)
        if successive_ids: ids_s += s.offset
        merge into top-k heaps (dis, ids)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `IndexFlatL2::cached_l2norms` | `IndexFlatL2` | Uses dot products plus cached norms instead of direct L2. |
| `IndexBinaryFlat::use_heap` | `IndexBinaryFlat.h` | Heap vs counting selection. |
| `IndexBinaryFlat::query_batch_size` | same | Batch size for binary queries. |
| `approx_topk_mode` | same | Exact or approximate top-k in binary scans. |
| `IndexShards::successive_ids` | `IndexShards.h` | Shift ids per shard or pass them through. |
| `ThreadedIndex::threaded` | `impl/ThreadedIndex.h` | Run each sub-index in its own worker thread. |
| `IndexRefine::k_factor` | `IndexRefine.h` | How many candidates the base index returns per result. |
| `IndexRefineSearchParameters::base_index_params` | same | Search parameters forwarded to the base index. |
| `own_fields`, `own_indices`, `own_refine_index` | composite headers | Whether the wrapper deletes its sub-indexes. |

## How it connects

- **Downward:** every class here derives from `Index` or `IndexBinary` (section 02), uses heaps and distance kernels (01), and binary ones use Hamming kernels (01).
- **Upward:** the factory (10) builds these wrappers around IVF/HNSW indexes; `IndexShards` and `IndexReplicas` are the CPU side of the GPU multi-device setup (12); `IndexPreTransform` is how OPQ/PCA preprocessing reaches any index; `IndexRefine` composes coarse and exact search.
- **Sideways:** `IndexFlat` is the default quantizer of many IVF indexes (07), and the refine index of `IndexRefine`.

## Not confirmed

- `IndexFlat1D` is read only at a high level; its binary-search details are not described here.
- The exact speedup from `IndexFlatL2`'s norm cache depends on `d` and the kernels; it is a comment-backed claim, not measured here.
- `IndexBinaryFromFloat` threshold semantics were skimmed; see its header for the exact conversion.
