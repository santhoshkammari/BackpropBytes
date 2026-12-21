# 02. Search machinery: the Index API, result handlers and selectors

> Scope: `faiss/Index.h`, `faiss/Index.cpp`, `faiss/MetricType.h`, `faiss/impl/ResultHandler.h`, `faiss/impl/DistanceComputer.h`, `faiss/impl/AuxIndexStructures.*`, `faiss/impl/IDSelector.*`, `faiss/impl/VisitedTable.*`, `faiss/impl/result_handler/`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    Q["user: index.search n, x, k"] --> IDX["Index sub-class search()"]
    IDX --> SEL{"params and params.sel?"}
    SEL -->|"yes"| SEC["IDSelector: is_member id"]
    SEL -->|"no"| NOS["all ids accepted"]
    IDX --> DC["DistanceComputer or InvertedListScanner"]
    DC --> DIST["distance kernels"]
    DIST --> RH["BlockResultHandler"]
    RH --> TK["TopkBlockResultHandler"]
    TK --> H["Heap CMax for L2 or CMin for IP"]
    TK --> RS["RangeSearchBlockResultHandler"]
    RS --> RSR["RangeSearchResult"]
    H --> OUT["distances and labels arrays"]
    RSR --> OUT2["lims, labels, distances"]
```

The `Index` base class is the contract. Every index implements `add()`, `search()` and `reset()`, and inherits default implementations for training, reconstruction, range search, assign, codec operations and merging. Search results are collected by handler classes, and optional ID selectors filter candidates without changing the index code.

## What this part does

This subsystem is the shared vocabulary of every index:

- **The `Index` abstract class** (`Index.h`, `Index.cpp`): five data fields and about thirty virtual methods. It defines what "an index" means in FAISS.
- **`MetricType`**: which distance an index uses. L2 and inner product are the common ones; flat indexes also support L1, Linf, Lp and several scipy-style metrics.
- **`DistanceComputer`**: random access to one vector's distance to the current query. It is what HNSW, NSG and NNDescent walk with.
- **Result handlers** (`ResultHandler.h`): classes that receive (distance, id) pairs and keep the top-k, the top-1, a reservoir sample, or all results inside a radius.
- **Auxiliary structures** (`AuxIndexStructures.h`): `RangeSearchResult` and its incremental builders, plus the interrupt/timeout callback used to stop long searches.
- **`IDSelector`**: the filter interface behind `SearchParameters::sel`, used by search and by `remove_ids`.
- **`VisitedTable`**: the bitmap that graph indexes use to avoid revisiting a node.

Inputs: a query matrix `n × d`, `k` or a radius, and optional `SearchParameters`. Outputs: `distances` and `labels` arrays of size `n × k`, or a filled `RangeSearchResult`.

## File map

| Path | What it does |
|---|---|
| `Index.h` | `SearchParameters`, `Index`, version macros, `NumericType` enum. |
| `Index.cpp` | Default implementations: range search and merge throw, `assign` calls `search`, `reconstruct_batch` loops with OpenMP, `search_ex` widens fp16 queries, `generic DistanceComputer` reconstructs vectors. |
| `MetricType.h` | `MetricType` enum, `idx_t`, `is_similarity_metric()`, `metric_type_from_int()`, `metric_type_count()`. |
| `impl/ResultHandler.h` | `ResultHandlerUnordered`, `ResultHandlerT`, `BlockResultHandler`, `TopkBlockResultHandler`, `Top1BlockResultHandler`, `Top2BlockResultHandler`, `HeapBlockResultHandler`, `ReservoirBlockResultHandler`, `RangeSearchBlockResultHandler`, `SingleQueryBlockResultHandler`, and their `SingleResultHandler` inner classes. |
| `impl/DistanceComputer.h` | `DistanceComputer`, `NegativeDistanceComputer`, `FlatCodesDistanceComputer`. |
| `impl/AuxIndexStructures.h` / `.cpp` | `RangeSearchResult`, `BufferList`, `RangeQueryResult`, `RangeSearchPartialResult`, `InterruptCallback`, `TimeoutCallback`. |
| `impl/IDSelector.h` / `.cpp` | `IDSelector`, `IDScanContext`, `IDSelectorWithContext`, `IDSelectorContextDispatch`, `IDSelectorRange`, `IDSelectorArray`, `IDSelectorBatch`, `IDSelectorBitmap`, `IDSelectorNot`, `IDSelectorAll`, `IDSelectorAnd`, `IDSelectorOr`, `IDSelectorXOr`. |
| `impl/VisitedTable.h` / `.cpp` | `VisitedTable`: a byte array plus a generation number, so a graph search resets in O(1). |
| `impl/result_handler/` | Specialized handlers (Reservoir and friends) split out of the main header. |
| `impl/InvertedListScannerStats.h` | Per-scan counters that handlers carry (section 06). |

## How it works, step by step

### 1. The `Index` contract

`Index` stores:

| Field | Type | Meaning |
|---|---|---|
| `d` | `int` | Vector dimension. |
| `ntotal` | `idx_t` | Number of indexed vectors. |
| `verbose` | `bool` | Print progress. |
| `is_trained` | `bool` | True if the index needs no training, or training is done. |
| `metric_type` | `MetricType` | L2, inner product, or an extra metric. |
| `metric_arg` | `float` | Parameter for `METRIC_Lp`. |

`add()`, `search()` and `reset()` are pure virtual. Everything else has a default that either does the simple thing or throws. `train()` does nothing by default (flat indexes need no training). `assign(n, x, labels, k)` allocates distances and calls `search`. `reconstruct_batch` and `reconstruct_n` loop over `reconstruct` with `#pragma omp parallel for`. `add_with_ids`, `remove_ids`, `reconstruct`, `range_search`, `merge_from`, `sa_encode` throw "not implemented for this type of index" unless an index overrides them.

`search_ex` is new-style typed input. For `NumericType::Float32` it forwards to `search`. For `Float16` it widens queries to fp32 in blocks of at most 64 MiB and calls `search` per block. An index with a native fp16 path overrides it.

`SearchParameters` carries one pointer, `IDSelector* sel`, and a virtual destructor so subclasses (IVF, HNSW) can add fields.

### 2. Metrics: similarity versus distance

FAISS uses one number, `distance`, for both kinds of metric. `is_similarity_metric()` returns true for `METRIC_INNER_PRODUCT` and `METRIC_Jaccard`. For those, larger is better. For L2 and the rest, smaller is better.

Indexes encode this in the heap type they choose. `IndexFlat::search` is the clearest example:

```cpp
if (metric_type == METRIC_INNER_PRODUCT) {
    float_minheap_array_t res = {size_t(n), size_t(k), labels, distances};
    knn_inner_product(x, get_xb(), d, n, ntotal, &res, sel);
} else if (metric_type == METRIC_L2) {
    float_maxheap_array_t res = {size_t(n), size_t(k), labels, distances};
    knn_L2sqr(x, get_xb(), d, n, ntotal, &res, nullptr, sel);
} else {
    knn_extra_metrics(...);
}
```

Inner product keeps the k largest, so its heap is a min-heap (`CMin`, top is the smallest kept). L2 keeps the k smallest, so its heap is a max-heap (`CMax`, top is the largest kept). The output is sorted best-first in both cases. A caller must read `metric_type` to know whether bigger or smaller means better.

`MetricType` values: `METRIC_INNER_PRODUCT = 0`, `METRIC_L2 = 1`, `METRIC_L1`, `METRIC_Linf`, `METRIC_Lp`, then scipy metrics starting at 20: `METRIC_Canberra`, `METRIC_BrayCurtis`, `METRIC_JensenShannon`, `METRIC_Jaccard`, `METRIC_NaNEuclidean`, `METRIC_GOWER`. `metric_type_from_int()` validates a serialized value. Extra metrics are computed by `faiss/utils/extra_distances.cpp` (section 01).

### 3. Result handlers: how results are collected

A search loop has a hot inner loop "compute distance, maybe keep it". Result handlers pull that decision into a class so the loop can be compiled with the right policy.

- `ResultHandlerUnordered<T, TI>`: for one query. Fields `threshold` and `stats`. One virtual `bool add_result(T dis, TI idx)`, which returns true if the threshold changed.
- `ResultHandlerT<C>`: sets `threshold = C::neutral()` in its constructor.
- `BlockResultHandler<C, use_sel>`: for a batch of queries `[i0, i1)`. It has `nq`, `sel`, `begin_multiple(i0, i1)`, `add_results(j0, j1, distances)` and `end_multiple()`. `is_in_selection(i)` is a compile-time switch: with `use_sel = false` it is always true, with true it calls `sel->is_member(i)`.

Concrete block handlers:

| Class | Keeps |
|---|---|
| `TopkBlockResultHandler` | k best per query, via heaps. |
| `Top1BlockResultHandler` | Best result per query only. Its `add_results` is parallelized with OpenMP (a recent change). |
| `Top2BlockResultHandler` | Two best per query (used by some quantizer scans). |
| `HeapBlockResultHandler` | Generic heap-based handler; `SingleResultHandler` wraps one query's heap. |
| `ReservoirBlockResultHandler` | A reservoir sample of the results seen; `ReservoirTopN` holds the sample and the threshold. |
| `RangeSearchBlockResultHandler` | Every result below the radius, into a `RangeSearchResult`. |
| `SingleQueryBlockResultHandler` | Adapts a single-query `ResultHandler` to the block interface. |

Each block handler exposes `SingleResultHandler`, so the same policy serves one query (`Index::search1`) or many.

Templates on `C` and `use_sel` mean the selector branch disappears when no selector is given. This is the general FAISS pattern: move the branch out of the inner loop, into the type.

The call order for one batch of queries:

```mermaid
sequenceDiagram
    participant U as user
    participant I as Index
    participant H as TopkBlockResultHandler
    participant S as IDSelector
    participant D as DistanceComputer
    U->>I: search n, x, k
    I->>H: begin_multiple
    loop each block of the database
        I->>D: compute distances for the block
        D-->>I: distances
        I->>H: add_results j0, j1, distances
        H->>S: is_member id
        S-->>H: yes or no
        H->>H: update the heap
    end
    I->>H: end_multiple
    H-->>U: distances and labels
```

### 4. Range search and its buffers

Range search returns a variable number of results per query. `RangeSearchResult` stores `nq`, `lims[nq+1]`, `labels` and `distances`. The search code does not know the sizes in advance, so it fills `RangeSearchPartialResult`, a builder backed by `BufferList`:

1. `BufferList` holds fixed-size blocks of `(id, distance)` pairs and a write pointer `wp`. `add()` appends, `append_buffer()` allocates a new block.
2. `RangeSearchPartialResult` has one `RangeQueryResult` per query (query id, count, pointer back). `new_result(qno)` starts a query. `RangeQueryResult::add(dis, id)` appends to the shared buffers.
3. `finalize()` / `set_lims()` compute the per-query sizes and fill `lims`.
4. `copy_result()` copies the buffered entries into the final arrays.
5. `merge()` concatenates several partial results, for parallel search.

The block design avoids reallocating a growing array per query. Memory is bounded by the number of results, not by reallocation churn.

### 5. Selectors

`IDSelector` is one virtual method:

```cpp
struct IDSelector {
    virtual bool is_member(idx_t id) const = 0;
    virtual ~IDSelector() {}
};
```

The implementations compose:

| Selector | Keeps ids that... |
|---|---|
| `IDSelectorRange(imin, imax)` | Are in `[imin, imax)`. For sorted ids, `find_sorted_ids_bounds()` narrows a scan to a slice of an inverted list. |
| `IDSelectorArray(n, ids)` | Are in the given array. Slow membership test; meant for operations that consume the array directly. |
| `IDSelectorBatch` | Are in a hash set built from an array. |
| `IDSelectorBitmap` | Have their bit set in a bitmap. |
| `IDSelectorNot(a)` | Are not in `a`. |
| `IDSelectorAll` | Always. |
| `IDSelectorAnd(a,b)`, `IDSelectorOr(a,b)`, `IDSelectorXOr(a,b)` | Set combinations. |
| `IDSelectorWithContext` | Like `IDSelector`, but the test also gets `IDScanContext` (the current inverted list and position), so an implementation can prefetch. |

`IDSelectorContextDispatch` is built once per inverted-list scan. It `dynamic_cast`s the selector to `IDSelectorWithContext` if the scan exposes a real id array (`!store_pairs`). Each candidate then costs one predicted branch. `remove_ids` uses selectors too: an index decides which stored ids to drop.

### 6. Distance computers

`DistanceComputer` is the random-access counterpart of a scanner:

```cpp
struct DistanceComputer {
    virtual void set_query(const float* x) = 0;
    virtual float operator()(idx_t i) = 0;
    virtual void distances_batch_4(idx_t i0, idx_t i1, idx_t i2, idx_t i3,
                                   float& d0, float& d1, float& d2, float& d3);
    virtual float symmetric_dis(idx_t i, idx_t j) = 0;
};
```

- `NegativeDistanceComputer` wraps another one and negates distances, so inner-product code can reuse L2-style "smaller is better" logic.
- `FlatCodesDistanceComputer` is for indexes that store fixed-size codes: it has `codes`, `code_size`, `q`, and a `distance_to_code()` hook.
- `Index::get_distance_computer()` returns a generic one that reconstructs a vector and runs `fvec_L2sqr`; it throws for non-L2 metrics.

Graph indexes (HNSW, NSG, NNDescent) create one computer per thread and call `set_query` once per query.

### 7. Interrupts and timeouts

Long searches can be stopped without killing the process. `InterruptCallback` is a singleton with a mutex and a `want_interrupt()` hook. Search loops call `InterruptCallback::check()` every `get_period_hint(flops)` work units; it throws `FaissException` if the callback says stop. `TimeoutCallback` implements it with a steady-clock deadline and `reset(seconds)`.

### 8. VisitedTable

Graph traversal needs "have I seen node i in this search?". `VisitedTable` stores one byte per node plus a `visno` generation. `set(i)` writes the current generation. `get(i)` compares. Starting a new search increments the generation, so clearing is O(1) instead of O(n).

## Key data structures

| Name | Header | Main members |
|---|---|---|
| `Index` | `Index.h` | `d`, `ntotal`, `verbose`, `is_trained`, `metric_type`, `metric_arg`; virtual `train`, `add`, `search`, `search1`, `range_search`, `assign`, `remove_ids`, `reconstruct*`, `sa_encode`, `sa_decode`, `merge_from`. |
| `SearchParameters` | `Index.h` | `IDSelector* sel`. |
| `MetricType` | `MetricType.h` | Enum, plus `is_similarity_metric()`. |
| `ResultHandlerUnordered<T,TI>` | `ResultHandler.h` | `threshold`, `stats`, `add_result()`. |
| `BlockResultHandler<C,use_sel>` | `ResultHandler.h` | `nq`, `sel`, `i0`, `i1`, `begin_multiple`, `add_results`, `end_multiple`, `is_in_selection`. |
| `RangeSearchResult` | `AuxIndexStructures.h` | `nq`, `lims`, `labels`, `distances`, `buffer_size`, `do_allocation()`. |
| `RangeSearchPartialResult` | `AuxIndexStructures.h` | `res`, `queries`; `new_result`, `finalize`, `set_lims`, `copy_result`, static `merge`. |
| `IDSelectorRange` | `IDSelector.h` | `imin`, `imax`, `assume_sorted`; `find_sorted_ids_bounds`. |
| `DistanceComputer` | `DistanceComputer.h` | `set_query`, `operator()`, `distances_batch_4`, `symmetric_dis`. |
| `VisitedTable` | `VisitedTable.h` | `visited` bytes, `visno`. |

## Pseudocode

```text
# one query through a block handler, simplified
search_one_query(q, x, k, out_dist, out_ids):
    handler = HeapBlockResultHandler(k, out_dist, out_ids)
    handler.begin_multiple(q, q + 1)
    for j0 in 0 .. ntotal step block:
        dis[block] = distance(x, database[j0:j0+block])
        handler.add_results(j0, j1, dis)     # keeps top-k, updates threshold
    handler.end_multiple()

# heap add, simplified from TopkBlockResultHandler
add_results(j0, j1, dis):
    for j in j0 .. j1:
        if use_sel and not sel.is_member(j): continue
        if C::cmp(heap[0].value, dis[j - j0]):
            heap_replace_top(k, heap, dis[j - j0], j)

# range search, simplified
range_search(n, x, radius):
    result = RangeSearchResult(n)
    partial = RangeSearchPartialResult(result)
    parallel for q in 0 .. n:
        rq = partial.new_result(q)
        for each candidate id, dis:
            if dis < radius: rq.add(dis, id)
    partial.finalize(); partial.set_lims()
    result.do_allocation()
    partial.copy_result()
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `SearchParameters::sel` | `Index.h` | Filters search results by id. |
| `k` | `search()` | Number of results; padded with `-1` when fewer exist. |
| `radius` | `range_search()` | Maximum distance (or minimum similarity) to keep. |
| `metric_type`, `metric_arg` | `Index` | Distance and its parameter. |
| `InterruptCallback::instance` | `AuxIndexStructures.h` | Global stop hook. |
| `TimeoutCallback::reset(seconds)` | same | Sets a deadline for the next searches. |
| `use_sel` template flag | `ResultHandler.h` | Compile-time removal of selector checks. |
| `store_pairs` | IVF scan parameters | Disables the context-aware selector path (section 07). |

## How it connects

- **Upward:** every index class (03, 04, 07, 08, 09) derives from `Index` and uses block handlers and heaps.
- **Downward:** this layer uses the distance kernels and heaps of section 01, and the SIMD dispatch.
- **Sideways:** IVF scanners (06) implement the same collect-result idea with `InvertedListScanner`; graph indexes use `DistanceComputer` and `VisitedTable`; the GPU layer (12) mirrors the `Index` API with `GpuIndex`.
- Selectors cross-cut: search, remove, and IVF list pruning all accept the same `IDSelector`.

## Not confirmed

- `Top2BlockResultHandler`'s exact users were not traced end to end; it is a generic handler and some quantizer scans use it.
- The 64 MiB block size in `search_ex` is read from the code; its cache behavior on a specific CPU was not measured.
- `impl/result_handler/` contents were only listed, not read line by line.
