# 07. IVF indexes: coarse quantizer, inverted lists and scanners

> Scope: `faiss/IndexIVF.*`, `IndexIVFFlat.*`, `IndexIVFPQ.*`, `IndexIVFScalarQuantizer.*`, `IndexIVFAdditiveQuantizer*`, `IndexIVFResidualQuantizer*`, `IndexIVFLocalSearchQuantizer*`, `IndexIVFFastScan.*`, `IndexIVFPQFastScan.*`, `IndexIVFSQFastScan.*`, `IndexIVFRaBitQ*`, `IndexIVFSpectralHash.*`, `IndexIVFIndependentQuantizer.*`, `IndexIVFEDEN.*`, `IndexIVFFlatPanorama.*`, `IndexShardsIVF.*`, `Index2Layer.*`, `IVFlib.*`, `impl/expanded_scanners.h`, `impl/Panorama.*`, `impl/InvertedListScannerStats.h`, `IndexBinaryIVF.*`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    A["add: x, ids"] --> B["quantizer.search x, 1"]
    B --> C["list_no per vector"]
    C --> D["encode_vectors: code per vector"]
    D --> E["invlists.add_entries list_no, id, code"]
    E --> F["direct_map add id to list and offset"]
    Q["search: x, k, nprobe"] --> R["quantizer.search x, nprobe"]
    R --> S["keys and coarse distances"]
    S --> T["search_preassigned"]
    T --> U["for each query and probed list"]
    U --> V["get_InvertedListScanner"]
    V --> W["scanner.set_query, set_list"]
    W --> X["scan codes, update heap"]
    X --> Y["distances and labels"]
    T --> Z["IndexIVFStats: nlist, ndis, nheap"]
```

IVF is the workhorse index of FAISS. A coarse quantizer maps each vector to one of `nlist` cells. Each cell is an inverted list holding ids and compressed codes. At search time only the `nprobe` nearest cells are scanned. The design separates three concerns: the coarse quantizer (which cell?), the codec (how is the vector compressed inside the cell?), and the storage (where do the lists live?).

## What this part does

- **`Level1Quantizer`**: owns the coarse quantizer and the parameters to train it.
- **`IndexIVF`**: the base index. It trains the quantizer, encodes vectors, appends to inverted lists, and searches preassigned results with scanners.
- **`InvertedListScanner`**: per-query, per-list distance engine. Each IVF variant supplies its own.
- **`SearchParametersIVF`**: `nprobe`, `max_codes`, `max_lists_num`, `ensure_topk_full`, `max_empty_result_buckets`, `sel_after_distance`, `quantizer_params`, `inverted_list_context`.
- **Concrete IVF variants**: flat, PQ, SQ, additive/residual/local-search, fast scan, RaBitQ (RAM and SSD), spectral hash, independent quantizer, EDEN, Panorama.
- **`IndexIVFStats`**: counters for lists scanned, distances computed, heap updates, quantization time and search time.

## File map

| Path | What it does |
|---|---|
| `IndexIVF.h` / `.cpp` | `Level1Quantizer`, `SearchParametersIVF`, `IndexIVFInterface`, `IndexIVF`, `InvertedListScanner`, `IndexIVFStats`. The 1900-line `.cpp` has the search loops, add, train, remove, merge and direct-map handling. |
| `IndexIVFFlat.h` / `.cpp` | Stores raw float vectors in the lists; `IVFFlatScanner`. |
| `IndexIVFPQ.h` / `.cpp` | Stores PQ codes; `pq`, `by_residual`, `precomputed_table`, polysemous options. |
| `IndexIVFScalarQuantizer.h` / `.cpp` | Stores SQ codes; selects a scanner from the SQ type. |
| `IndexIVFAdditiveQuantizer*`, `IndexIVFResidualQuantizer*`, `IndexIVFLocalSearchQuantizer*` | Store AQ/RQ/LSQ codes, search with LUTs or decompression. |
| `IndexIVFFastScan.h` / `.cpp`, `IndexIVFPQFastScan.*`, `IndexIVFSQFastScan.*`, `IndexIVFAdditiveQuantizerFastScan.*`, `IndexIVFResidualQuantizerFastScan.*`, `IndexIVFRaBitQFastScan.*` | SIMD block layout in the lists, kernel-driven scanning. |
| `IndexIVFRaBitQ.*`, `IndexIVFRaBitQSSD.*` | RaBitQ codes in RAM or split RAM/SSD. |
| `IndexIVFSpectralHash.*` | Binary signature from a random-rotation-like transform. |
| `IndexIVFIndependentQuantizer.*` | Coarse quantizer with a different input dimension, bridged by a `VectorTransform`. |
| `IndexIVFEDEN.*`, `IndexIVFFlatPanorama.*` | EDEN scalar codes, and flat IVF with Panorama levels. |
| `IndexShardsIVF.*` | IVF split over several sub-indexes. |
| `Index2Layer.*` | IVF coarse assignment plus PQ, stored flat (no lists) for random access. |
| `IVFlib.h` / `.cpp` | Helpers: extract the IVF from wrappers, merge, compute centroids, search with the `IndexIVF` inside a transform. |
| `IndexBinaryIVF.*` | The binary counterpart: Hamming distances, `IndexBinary` quantizer. |
| `impl/expanded_scanners.h` | Scanner specializations expanded for code types. |
| `impl/Panorama.*`, `impl/PdxLayout.*` | Level layout and permutation helpers used by Panorama/PiPNN. |
| `impl/InvertedListScannerStats.h` | Scan counters. |

## How it works, step by step

### 1. `Level1Quantizer`: train the coarse quantizer

Fields: `Index* quantizer`, `size_t nlist`, `char quantizer_trains_alone`, `bool own_fields`, `ClusteringParameters cp`, `Index* clustering_index`.

`quantizer_trains_alone` has three modes:

- `0`: the quantizer is used *inside* k-means as the assignment index (default for a flat quantizer: `Clustering` adds centroids to it).
- `1`: the training set goes straight to `quantizer->train()` (the quantizer trains itself, e.g. a GPU index or a hierarchical one).
- `2`: k-means runs on a flat index, then the centroids are added to the quantizer (for quantizers that cannot assign during training).

`train_q1(n, x, verbose, metric_type)` runs `Clustering(d, nlist, cp)` with the appropriate index and stores the centroids in the quantizer. `train_q1_ex` does the same for fp16 input (native clustering, section 05), and `train_q1_encoded` decodes codes on the fly. `cp` can request `SuperKMeans` or `Emeans` for large `nlist`.

`coarse_code_size()` is the number of bytes needed to store `nlist - 1` (0 for `nlist = 1`, 1 for up to 256 lists, and so on). `encode_listno` / `decode_listno` write and read it in little-endian order, so a code that includes the list number is self-contained.

### 2. Adding vectors

`IndexIVF::add_with_ids(n, x, xids)`:

1. Coarse assignment: `quantizer->assign(n, x, list_nos)` (or `search` when it needs the one nearest).
2. `encode_vectors(n, x, list_nos, codes, include_listno)`: each variant fills the code. By default the code is the residual `x - centroid[list_no]` (`by_residual = true`), encoded by the variant's codec.
3. `add_core(n, x, xids, list_nos)`: for each vector, `invlists->add_entry(list_no, id, code)`. If a direct map exists, `DirectMapAdd` records `(list_no, offset)` for each id.
4. If `xids` is null, ids are `ntotal .. ntotal+n-1`.

`add_core` is virtual because some variants do the encoding and adding together. `IndexIVFPQ::add_core_o` also returns the second-level residuals, which training uses.

The inverted lists are often an `ArrayInvertedLists`, but any `InvertedLists` works (section 06): on-disk, block layout, SSD, sliced.

Where the residual goes:

```mermaid
flowchart TD
    X["vector x"] --> Q["coarse quantizer: nearest centroid c"]
    Q --> BR{"by_residual?"}
    BR -->|"yes"| RES["encode x - c"]
    BR -->|"no"| RAW["encode x"]
    RES --> ENC["variant codec"]
    RAW --> ENC
    ENC --> ADD["store id and code in the list of c"]
    ADD --> SR["search: scan the codes of the probed lists"]
    SR --> DD{"by_residual?"}
    DD -->|"yes"| RE["distance combines the code distance and the coarse distance"]
    DD -->|"no"| PD["distance from the code alone"]
    RE --> HP["heap"]
    PD --> HP
```

### 3. Searching

`IndexIVF::search(n, x, k, distances, labels, params)`:

1. Coarse search: `quantizer->search(n, x, nprobe, coarse_dis, keys)`. The result is `n × nprobe` list numbers and distances.
2. `search_preassigned(n, x, k, keys, coarse_dis, distances, labels, store_pairs, params, stats)`.

`search_preassigned` is the core. Simplified:

```text
cur_nprobe = min(nlist, params ? params.nprobe : this.nprobe)
sel = params ? params.sel : null
if parallel_mode in {0, 3}:
    # parallel over queries
    for each query q in parallel:
        scanner = get_InvertedListScanner(store_pairs, sel, params)
        scanner.set_query(x[q])
        heap = init(k)
        for j in 0 .. cur_nprobe-1:
            scan_one_list(keys[q][j], coarse_dis[q][j], heap)
        reorder heap into distances[q], labels[q]
else:
    # parallel over lists (mode 1), or over both (mode 2)
    per (query, list) pair in parallel:
        scanner = new per-thread scanner
        scanner.set_query(x[q])
        scan list into a local heap
    merge local heaps per query
```

`scan_one_list(list_no, coarse_dis, heap)` skips empty lists, calls `scanner->set_list(list_no, coarse_dis)`, and either gets `codes`/`ids` and calls `scan_codes(...)` (optionally filtering by an `IDSelectorRange` shortcut on sorted ids), or, for iterable lists, gets an iterator and calls `iterate_codes(...)`. `max_codes` is checked between lists: it counts scanned codes (or post-selector ones when `sel_after_distance`). `ensure_topk_full` raises the budget to at least `k` when the caller wants a chance to fill the heap. `max_empty_result_buckets` stops range search after a run of lists with no result.

Parallel modes:

| `parallel_mode` | Parallel over |
|---|---|
| 0 (default) | Queries. Each query scans its lists sequentially. |
| 1 | Inverted lists. |
| 2 | Both queries and lists. |
| 3 | Queries, finer granularity (for many threads and few queries). |

`PARALLEL_MODE_NO_HEAP_INIT` (1024) is OR-ed in to skip heap initialization and finalization, useful when the caller reuses heaps.

`store_pairs` changes what goes into the labels: instead of the vector id, the label is `list_no << 32 | offset`. This lets a caller reconstruct a result without a direct map.

`range_search_preassigned` mirrors this with a `RangeSearchResult` and a radius, and `search1` takes a `ResultHandler` instead of arrays.

### 4. The scanner

`InvertedListScanner` is the interface between an IVF variant and the search loop:

```cpp
struct InvertedListScanner {
    idx_t list_no; bool keep_max, store_pairs; const IDSelector* sel;
    virtual void set_query(const float* query) = 0;
    virtual void set_list(idx_t list_no, float coarse_dis);
    virtual float distance_to_code(const uint8_t* code) const = 0;
    virtual size_t scan_codes(size_t n, const uint8_t* codes, const idx_t* ids,
                             float* distances, idx_t* labels, size_t k) const;
    virtual size_t iterate_codes(InvertedListsIterator* it, float* distances,
                                 idx_t* labels, size_t k, size_t& list_size) const;
    virtual void scan_codes_range(size_t n, const uint8_t* codes, const idx_t* ids,
                                  float radius, RangeQueryResult& result) const;
    virtual size_t scan_codes(size_t n, const uint8_t* codes, const idx_t* ids,
                              ResultHandler& handler) const;
};
```

`keep_max` says whether larger distances are better (inner product). `set_list` gives the scanner the coarse distance, which residual codecs add back. The default `scan_codes` loops, calls `distance_to_code`, tests the selector (`sel->is_member(ids[i])` or the context-aware dispatch of section 02), and calls `heap_replace_top`. Variants override it with batch kernels (`distances_to_codes`) or fast-scan SIMD accumulators.

### 5. The main variants

- **`IndexIVFFlat`**: codes are the raw vectors (or residuals, if `by_residual`). `IVFFlatScanner` holds a `VectorDistance` (L2 or IP) and calls `vd` per code. No codec, no training of an encoder.
- **`IndexIVFPQ`**: `pq` encodes residuals. During search it either builds a full PQ distance table (`Precomputed` mode) or computes distances on the fly. `precomputed_table` (size `nlist * pq.M * ksub`) caches per-list, per-subquantizer tables when `by_residual` and L2; `precomputed_table_max_bytes` bounds it. Polysemous filtering compares the Hamming distance of PQ codes first and only computes the full distance for close codes (`polysemous_ht`).
- **`IndexIVFScalarQuantizer`**: an SQ codec; the scanner comes from the SQ type.
- **`IndexIVFAdditiveQuantizer` / `ResidualQuantizer` / `LocalSearchQuantizer`**: AQ codes with LUT or decompression search.
- **`IndexIVFFastScan`**: lists are `BlockInvertedLists`, codes are 4-bit blocks, and the scan uses SIMD accumulators. Its `implem` field selects the kernel: 0 auto, 1/2 original variants, 10/11 heap or reservoir without query batching, 12/13 with `qbs`, 14/15 multithreaded, and `+100` forces single-thread scanning. Only 10 and 12 support range search. `qbs`, `qbs2`, `M2`, `ksub` and `bbs` control the layout.
- **`IndexIVFRaBitQ`**: RaBitQ codes in RAM. **`IndexIVFRaBitQSSD`**: the code is split between RAM and an `O_DIRECT` file (section 06).
- **`IndexIVFSpectralHash`**: transforms the vector (`vt`, random rotation by default) to `nbit` dimensions, thresholds each coordinate and stores the resulting bit signature. `threshold_type` is global, centroid, centroid-half or median; `period` sets the interval.
- **`IndexIVFIndependentQuantizer`**: the coarse quantizer sees the original vectors, while the IVF payload is produced after a `VectorTransform`; useful when the two dimensions differ.
- **`IndexIVFEDEN`**: EDEN scalar codes.
- **`IndexIVFFlatPanorama`**: flat IVF with the Panorama level layout.
- **`Index2Layer`**: not an IVF at search time. It applies the level-1 quantizer and a PQ, but stores codes sequentially in an `IndexFlatCodes` for random access. Its `search` is not implemented.
- **`IndexShardsIVF`**: an `IndexShards` of IVF sub-indexes, with a shared quantizer.

### 6. `IVFlib` helpers

`IVFlib` groups operations that apply to an IVF even when it is wrapped:
`check_compatible_for_merge`, `extract_index_ivf` / `try_extract_index_ivf` (unwrap `IndexPreTransform` etc.), `merge_into(index0, index1, shift_ids)`, `get_centroid_ids(embeddings)`, `search_preassigned` helpers and `sa_decode`-style utilities. The point is that callers should not need to know the wrapper chain.

### 7. Stats and binary IVF

`IndexIVFStats` counts `nq`, `nlist` (lists scanned), `ndis` (distances), `nheap_updates`, `quantization_time`, `search_time`. `add()` is atomic, so all threads can add to the global `indexIVF_stats`.

`IndexBinaryIVF` is the same structure for binary vectors: a binary coarse quantizer, Hamming distances, `InvertedListScanner` in bits, `nprobe`, `max_codes`. It shares the `InvertedLists` storage.

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `Level1Quantizer` | `IndexIVF.h` | `quantizer`, `nlist`, `quantizer_trains_alone`, `own_fields`, `cp`, `clustering_index`. |
| `SearchParametersIVF` | `IndexIVF.h` | `nprobe`, `max_codes`, `max_lists_num`, `ensure_topk_full`, `max_empty_result_buckets`, `sel_after_distance`, `quantizer_params`, `inverted_list_context`. |
| `IndexIVF` | `IndexIVF.h` | `invlists`, `own_invlists`, `code_size`, `parallel_mode`, `direct_map`, `by_residual`, plus `nprobe`, `max_codes` from the interface. |
| `InvertedListScanner` | `IndexIVF.h` | `list_no`, `keep_max`, `store_pairs`, `sel`, `sel_after_distance`, `code_size`. |
| `IndexIVFPQ` | `IndexIVFPQ.h` | `pq`, `do_polysemous_training`, `polysemous_training`, `scan_table_threshold`, `polysemous_ht`, `use_precomputed_table`, `precomputed_table`. |
| `IndexIVFFastScan` | `IndexIVFFastScan.h` | `bbs`, `M`, `nbits`, `ksub`, `M2`, `implem`, `skip`, `qbs`, `qbs2`, `fine_quantizer`. |
| `IndexIVFSpectralHash` | `IndexIVFSpectralHash.h` | `vt`, `own_fields`, `nbit`, `period`, `threshold_type`, trained threshold. |
| `IndexIVFStats` | `IndexIVF.h` | `nq`, `nlist`, `ndis`, `nheap_updates`, `quantization_time`, `search_time`. |

## Pseudocode

```text
# add, simplified from IndexIVF
add_with_ids(n, x, xids):
    list_nos = quantizer.assign(n, x)
    codes = encode_vectors(n, x, list_nos)          # residual + codec
    for i in 0 .. n-1:
        offset = invlists.add_entry(list_nos[i], xids[i], codes[i])
        if direct_map: direct_map.add_single_id(xids[i], list_nos[i], offset)
    ntotal += n

# search, simplified from IndexIVF::search_preassigned
search_preassigned(n, x, k, keys, coarse_dis, dis, ids, store_pairs, params):
    nprobe = min(nlist, params.nprobe)
    parallel for q in 0 .. n-1 over queries:
        scanner = get_InvertedListScanner(store_pairs, params.sel, params)
        scanner.set_query(x[q])
        heap = init(k)
        for j in 0 .. nprobe-1:
            list_no = keys[q*nprobe + j]
            if invlists.list_size(list_no) == 0: continue
            scanner.set_list(list_no, coarse_dis[q*nprobe + j])
            codes = invlists.get_codes(list_no); ids = invlists.get_ids(list_no)
            scanner.scan_codes(size, codes, ids, heap)
            invlists.release_codes(list_no, codes); invlists.release_ids(list_no, ids)
        dis[q], ids[q] = sorted(heap)

# scanner scan, simplified
scan_codes(n, codes, ids, heap, k):
    updates = 0
    for i in 0 .. n-1:
        if sel and not sel.is_member(ids[i]): continue
        d = distance_to_code(codes + i*code_size)
        if C.cmp(heap.top, d):
            heap_replace_top(k, heap, d, ids[i]); updates += 1
    return updates
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `nlist` | constructor | Number of cells. Bigger = finer partition, more memory. |
| `nprobe` | `IndexIVF` / `SearchParametersIVF` | Cells scanned per query. The recall/speed dial. |
| `max_codes` | same | Cap on scanned codes per query. |
| `max_lists_num` | `SearchParametersIVF` | FastScan-only cap on lists. |
| `ensure_topk_full` | same | Treat `max_codes` as at least `k`. |
| `max_empty_result_buckets` | same | Range-search early stop. |
| `sel_after_distance` | same | Test the selector only for heap candidates. |
| `parallel_mode` | `IndexIVF` | What is parallelized. |
| `by_residual` | `IndexIVF` | Encode residuals instead of raw vectors. |
| `store_pairs` | search argument | Labels become list-plus-offset pairs. |
| `quantizer_trains_alone` | `Level1Quantizer` | How the coarse quantizer is trained. |
| `use_precomputed_table` | `IndexIVFPQ` | Cache per-list PQ tables. |
| `polysemous_ht` | `IndexIVFPQ` | Hamming threshold for polysemous filtering. |
| `implem`, `bbs`, `qbs` | `IndexIVFFastScan` | Kernel choice and blocking. |
| `direct_map` type | `IndexIVF` | Enables reconstruct/update by id. |

## How it connects

- **Downward:** `Index`/`IndexFlat` coarse quantizer (03), quantizers and codecs (04), clustering (05), inverted lists and direct map (06), result handlers and selectors (02), distance kernels (01).
- **Upward:** the factory (10) builds `IVF<nlist>,PQ<...>` etc.; `IndexPreTransform` (03) wraps IVF for OPQ; `IndexRefine` re-ranks IVF results; `IndexShards` splits it.
- **Sideways:** the GPU layer (12) mirrors IVF with `GpuIndexIVF*`; HNSW (08) can be the coarse quantizer (`IndexHNSWFlat` as quantizer); binary IVF shares the list storage.

## Not confirmed

- The exact per-mode loop structure of `search_preassigned` (especially modes 1 and 2) was read partially; the summary above follows the code comments and the main branch of the function.
- The `IndexIVFPQ` precomputed-table memory accounting was read at the header level; `precomputed_table_max_bytes` decides whether the table is built.
- Some variant headers (`IndexIVFEDEN`, `IndexIVFFlatPanorama`, `IndexIVFRaBitQSSD`) were skimmed for their role, not traced through every method.
- `IndexBinaryIVF` is described from its header and the shared IVF logic; its scanner details are in its own file.
