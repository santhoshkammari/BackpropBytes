# 08. HNSW: the graph index

> Scope: `faiss/IndexHNSW.*`, `faiss/IndexBinaryHNSW.*`, `faiss/impl/HNSW.*`, `faiss/impl/hnsw/` (all files). Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    A["add n vectors"] --> B["storage.add n vectors"]
    B --> C["random level per vector from assign_probas"]
    C --> D["greedy descent from entry_point on upper levels"]
    D --> E["at each level: search neighbors with efConstruction"]
    E --> F["prune to M neighbors, shrink_neighbor_list"]
    F --> G["write forward links of the new node"]
    G --> H["collect reverse edges"]
    H --> I["merge and re-prune each neighbor"]
    I --> J["entry_point and max_level update"]
    Q["search query x, k, efSearch"] --> R["greedy descent on upper levels"]
    R --> S["level 0 beam search"]
    S --> T["MinimaxHeap candidates"]
    T --> U["ResultHandler keeps top-k"]
    U --> V["distances and labels"]
```

HNSW is a layered proximity graph. Every vector is a node. On level 0 every node is connected to a few neighbors. Higher levels are sparser, and a search starts at the top level and descends, getting close to the query before it enters the dense bottom layer. The index stores the graph plus a normal random-access index for the vectors.

## What this part does

- **`HNSW`** (`impl/HNSW.h`): the graph itself. It stores levels, a flattened neighbor array, an entry point, and the construction/search parameters. It knows nothing about vector types.
- **`IndexHNSW`** (`IndexHNSW.h`): the `Index` wrapper. It owns a `storage` index (`IndexFlat`, `IndexPQ`, `IndexSQ`, `IndexRaBitQ`, ...) and an `HNSW hnsw` object. `add` fills storage and builds graph links; `search` walks the graph and uses storage for distances.
- **Variants**: `IndexHNSWFlat`, `IndexHNSWFlatPanorama`, `IndexHNSWPQ`, `IndexHNSWSQ`, `IndexHNSWRaBitQ`, `IndexHNSW2Level`, `IndexHNSWCagra`, and `IndexBinaryHNSW` for bit vectors.
- **Helpers** (`impl/hnsw/`): `MinimaxHeap` (the candidate set), `LockVector` (per-node locks for parallel build), and AVX2/AVX512 kernels.

Input: vectors or binary codes. Output: approximate nearest neighbors.

## File map

| Path | What it does |
|---|---|
| `impl/HNSW.h` / `.cpp` | `HNSW`, `SearchParametersHNSW`, `HNSWStats`, the deterministic build entry point, level-0 link repair, helper namespace `hnsw_detail`. |
| `impl/hnsw/MinimaxHeap.h` / `.cpp` | A bounded candidate heap that tracks the worst kept distance; used in `search_from_candidates`. |
| `impl/hnsw/LockVector.h` / `.cpp` | One lock per node for the parallel add path. |
| `impl/hnsw/avx2.cpp`, `avx512.cpp` | SIMD kernels for the hot distance/selection loops. |
| `IndexHNSW.h` / `.cpp` | `IndexHNSW` and all its variants; search loops, storage wiring, level-0 initialization from a kNN graph or entry points, link repair, reorder. |
| `IndexBinaryHNSW.h` / `.cpp` | HNSW over `IndexBinaryFlat` storage with Hamming distances. |

## How it works, step by step

### 1. The graph representation

`HNSW` stores the whole graph in four arrays:

| Field | Type | Meaning |
|---|---|---|
| `assign_probas` | `vector<double>` | Probability of a node reaching each level. |
| `cum_nneighbor_per_level` | `vector<int>` | Cumulative neighbor slots per level. Level 0 gets `2*M`, higher levels `M`. |
| `levels` | `MaybeOwnedVector<int>` | Level of each vector (base level = 1). |
| `offsets` | `MaybeOwnedVector<size_t>` | `offsets[i]` is where node i's neighbor slots start; size `ntotal + 1`. |
| `neighbors` | `MaybeOwnedVector<storage_idx_t>` | All neighbor lists, concatenated. `neighbors[offsets[i]:offsets[i+1]]` is node i at all its levels. |
| `entry_point` | `storage_idx_t` | One node with the maximum level. |
| `max_level` | `int` | Highest level currently in the graph. |

`storage_idx_t` is `int32_t`: HNSW addresses vectors by their sequential position, not by an arbitrary 64-bit id. `neighbor_range(no, level, &begin, &end)` turns a node and level into a slice. `set_default_probas(M, levelMult)` fills the geometric level distribution. `random_level()` draws from `rng`.

`MaybeOwnedVector` means the arrays can borrow external memory (for example after a GPU copy) or own it.

### 2. Adding a vector

`IndexHNSW::add(n, x)` first adds the vectors to `storage`, so ids are `n0 .. n0+n-1`. Then it calls `hnsw_add_vertices_deterministic(...)` with two callbacks: one that makes a `DistanceComputer` per thread, and one that points it at the new vector.

The build is deterministic and lock-free by design, in two phases:

**Phase A, forward links** (`compute_forward_links_deterministic`):
1. Draw a level for the new node (or use preset levels).
2. Starting at `entry_point`, greedily descend from `max_level` down to `pt_level + 1`: at each level move to the closest neighbor until no neighbor is closer.
3. At each level from `min(pt_level, max_level)` down to 0, run a neighbor search with `efConstruction` candidates (`search_neighbors_to_add`), then prune the collected candidates to the level's capacity with `shrink_neighbor_list`.
4. Write the chosen neighbors into the new node's own slots only. Collect reciprocal edges in `pt_reverse_edges` instead of applying them.

**Phase B, reverse links** (`merge_reverse_links_deterministic`):
1. For each node that received a reverse edge, merge the incoming ids with its current neighbors.
2. De-duplicate and sort by `(distance, id)`.
3. Re-prune with the same heuristic, in a total order, so the result does not depend on thread order.
4. Write only that node's slots, under its lock (`LockVector`).

`shrink_neighbor_list` is the diversity heuristic from the HNSW paper: sort candidates by distance, keep a candidate only if it is closer to the query than to every already-kept neighbor. `prune_headroom` (0.2) leaves room so a node is not re-pruned too often. `keep_max_size_level0` fills level 0 to `2*M` instead of pruning to diversity, used when the graph is handed to GPU CAGRA.

Finally, if the new node's level exceeds `max_level`, it becomes `entry_point`.

`IndexHNSW::train` trains the storage (HNSW itself needs no training). `reset` clears both.

### 3. Searching

`IndexHNSW::search(n, x, k, distances, labels, params)` builds a `HeapBlockResultHandler` (CMax for L2, CMin for inner product) and calls the shared `hnsw_search` template:

1. Per query: `dis->set_query(x + q*d)`.
2. `HNSW::search(qdis, index, res, vt, params)`:
   - `greedy_update_nearest` on levels `max_level .. 1`: move to the closest neighbor until no improvement.
   - On level 0, `search_from_candidates`: seed a `MinimaxHeap` with the entry node, then repeat: pop the nearest unvisited candidate, stop when it is worse than the worst result and the result set is full (when `check_relative_distance`), expand its neighbors, compute distances, and feed the result handler.
3. The result handler keeps the top-k per query; stats (`n1`, `n2`, `ndis`, `nhops`) accumulate into `hnsw_stats`.

`SearchParametersHNSW` overrides per query:

| Field | Default | Meaning |
|---|---|---|
| `efSearch` | 16 | Beam size at search time. Larger = better recall, slower. |
| `check_relative_distance` | true | Stop when the best candidate is worse than the worst kept result. |
| `bounded_queue` | true | Use the bounded `MinimaxHeap`; false uses an unbounded priority queue. |

`search_level_0(n, x, k, nearest, nearest_d, ..., nprobe, search_type)` runs only the bottom layer from given entry points, for use when HNSW is the coarse quantizer of an IVF index. `search_type` 1 means one search per entry point, 2 means all entry points are put in the queue together.

`VisitedTable::get_reusable(ntotal, use_visited_hashset)` gives each thread a visited set (array or hash set) that is cleared by generation, not by memset.

The search call order:

```mermaid
sequenceDiagram
    participant U as user
    participant I as IndexHNSW
    participant G as HNSW graph
    participant D as DistanceComputer
    participant R as HeapBlockResultHandler
    U->>I: search n, x, k, params
    I->>R: create handler with CMax or CMin
    loop each query q
        I->>D: set_query x
        I->>G: search from entry_point
        loop upper levels
            G->>D: distance to neighbors
            D-->>G: distances
            G->>G: greedy_update_nearest
        end
        G->>G: search_from_candidates on level 0
        G->>R: add results
    end
    R-->>U: distances and labels
```

### 4. Variants and storage

- **`IndexHNSWFlat`**: storage is `IndexFlat`. The full vectors are kept, distances are exact.
- **`IndexHNSWFlatPanorama`**: storage is a Panorama flat index. Search uses progressive refinement bounds: lower and upper bounds are tightened level by level, candidates are ordered by `(LB+UB)/2`, and only survivors get a full distance. Recall is not guaranteed to match vanilla HNSW, as the header says, because the search sees heterogeneous precision.
- **`IndexHNSWPQ`**: storage is an `IndexPQ`; distances are approximate, and `train` trains the PQ.
- **`IndexHNSWSQ`**: storage is an `IndexScalarQuantizer`.
- **`IndexHNSWRaBitQ`**: storage is RaBitQ codes. With `nb_bits >= 2`, search is staged: a 1-bit estimate for every neighbor, then the full multi-bit distance only when the error bound cannot rule a candidate out. `rabitq_stats` counts `n_1bit` vs `n_refine`.
- **`IndexHNSW2Level`**: a two-level code structure; `flip_to_ivf()` converts it.
- **`IndexHNSWCagra`**: supports copying a CAGRA kNN graph into level 0. `base_level_only` makes the index immutable and searches only the base layer, with `num_base_level_search_entrypoints` random entry points. `init_level0` and `keep_max_size_level0` support this.
- **`IndexBinaryHNSW`**: the same graph over `IndexBinaryFlat`, Hamming distances, `int32_t` distances.

### 5. Level-0 link repair

A graph built for top-1 can have "sinks": nodes where a search stops even though a nearer node exists elsewhere. As an IVF coarse quantizer, that overfills some lists. `IndexHNSW::add_level_0_links_from_sample(n, x, params)`:

1. Samples vectors, runs the HNSW search (k=1) and an exact search (k=1).
2. Finds nodes that receive many vectors (at least `min_mean_factor` times the mean) and where at least `min_closer_fraction` of those vectors have a nearer exact node.
3. Adds up to `max_links_per_sink` level-0 links per sink, for at most `max_rounds` rounds.
4. Returns `HNSWLevel0LinkStats { n_sinks_found, n_sinks_remaining, n_links_added, n_links_replaced, n_rounds, n_exact_searches }`.

`IndexIVF::train` calls it automatically after adding the centroids when the quantizer is an `IndexHNSW`, `level_0_link_samples_per_node` is non-zero (default 3) and `quantizer_trains_alone != 1`. `_ex` takes fp16, and `_encoded` takes codes decoded by a codec.

### 6. Other graph utilities

`init_level_0_from_knngraph(k, D, I)` and `init_level_0_from_entry_points(npt, points, nearests)` build level 0 from an existing kNN graph, for import paths. `reorder_links()` sorts each neighbor list nearest-first. `link_singletons()` connects isolated nodes. `permute_entries(map)` applies an id permutation to all graph arrays. `shrink_level_0_neighbors(size)` trims level 0.

`HNSW::prepare_level_tab(n, preset_levels)` allocates the levels/offsets for n new nodes. `clear_neighbor_tables(level)` and `print_neighbor_stats(level)` are debugging aids.

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `HNSW` | `impl/HNSW.h` | `assign_probas`, `cum_nneighbor_per_level`, `levels`, `offsets`, `neighbors`, `entry_point`, `rng`, `max_level`, `efConstruction`, `efSearch`, `prune_headroom`, `check_relative_distance`, `search_bounded_queue`, `search_method`, `is_similarity`. |
| `SearchParametersHNSW` | `impl/HNSW.h` | `efSearch`, `check_relative_distance`, `bounded_queue`. |
| `HNSWStats` | `impl/HNSW.h` | `n1`, `n2`, `ndis`, `nhops`. |
| `HNSWLevel0LinkParameters` | `impl/HNSW.h` | `search_params`, `min_mean_factor`, `min_closer_fraction`, `max_links_per_sink`, `max_rounds`. |
| `HNSWLevel0LinkStats` | `impl/HNSW.h` | `n_sinks_found`, `n_sinks_remaining`, `n_links_added`, `n_links_replaced`, `n_rounds`, `n_exact_searches`. |
| `IndexHNSW` | `IndexHNSW.h` | `hnsw`, `storage`, `own_fields`, `init_level0`, `keep_max_size_level0`, `level_0_link_samples_per_node`, `use_visited_hashset`. |
| `MinimaxHeap` | `impl/hnsw/MinimaxHeap.h` | Bounded candidate heap with the worst-kept distance. |
| `LockVector` | `impl/hnsw/LockVector.h` | Per-node locks. |

## Pseudocode

```text
# insert, simplified from the deterministic build
add_vertex(pt_id, pt_level):
    # phase A: forward links
    nearest = entry_point; d_nearest = dis(nearest)
    for level in max_level down to pt_level + 1:
        (nearest, d_nearest) = greedy_update_nearest(level, nearest, d_nearest)
    for level in min(pt_level, max_level) down to 0:
        candidates = search_neighbors_to_add(efConstruction, nearest, level)
        neighbors[pt_id][level] = shrink_neighbor_list(candidates, capacity(level))
        reverse_edges += (each chosen neighbor, level)
        nearest = best of candidates
    # phase B: reverse links
    for (node, level) in reverse_edges:
        with lock(node):
            merged = sort_unique(neighbors[node][level] + incoming[node][level])
            neighbors[node][level] = shrink_neighbor_list(merged, capacity(level))
    if pt_level > max_level: entry_point, max_level = pt_id, pt_level

# search, simplified from HNSW::search
search(qdis, index, res, vt, params):
    ef = params ? params.efSearch : efSearch
    nearest = entry_point; d = qdis(nearest)
    for level in max_level down to 1:
        repeat:
            best = nearest
            for each neighbor c of nearest at level:
                dc = qdis(c)
                if C.cmp(dc, d): best, d = c, dc
            if best == nearest: break
            nearest = best
    candidates = MinimaxHeap(ef); candidates.push(d, nearest)
    while candidates not empty:
        (d0, id0) = candidates.pop()
        if res.full and C.cmp(res.threshold, d0): break
        for each neighbor c of id0 at level 0:
            if vt.visited(c): continue
            vt.set(c)
            dc = qdis(c)
            if not res.full or C.cmp(dc, res.threshold):
                candidates.push(dc, c)
                res.add_result(dc, c)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `M` | `HNSW(M)` / `IndexHNSW` constructor | Neighbors per node: `2*M` at level 0, `M` above. Memory and quality. |
| `efConstruction` | `HNSW` | Candidate beam while building. Bigger = better graph, slower build. |
| `efSearch` | `HNSW` or `SearchParametersHNSW` | Query beam. The main recall/speed dial. |
| `prune_headroom` | `HNSW` | Slack kept when pruning. |
| `check_relative_distance`, `bounded_queue` | `HNSW` / params | Early-stop and queue strategy. |
| `init_level0`, `keep_max_size_level0` | `IndexHNSW` | Level-0 initialization and full base layer, for CAGRA interop. |
| `level_0_link_samples_per_node` | `IndexHNSW` | Sink-repair sample size; 0 disables. |
| `use_visited_hashset` | `IndexHNSW` / `HNSW` | Array or hash set for visited marks. |
| `min_mean_factor`, `min_closer_fraction`, `max_links_per_sink`, `max_rounds` | `HNSWLevel0LinkParameters` | Sink detection thresholds. |
| `base_level_only`, `num_base_level_search_entrypoints` | `IndexHNSWCagra` | Base-layer-only search. |
| `nb_bits` | `IndexHNSWRaBitQ` | RaBitQ code precision. |

## How it connects

- **Downward:** `Index` base and `DistanceComputer` (02), heaps and `VisitedTable` (02), `MaybeOwnedVector` (01), and the storage index (03 for flat, 04 for PQ/SQ/RaBitQ).
- **Upward:** HNSW can be the coarse quantizer of an IVF (`IndexHNSWFlat` as `quantizer`, with `search_level_0` and the link repair); the GPU layer (12) has `GpuIndexCagra` and HNSW copies; the factory (10) builds `HNSW32,Flat` style descriptors.
- **Sideways:** the deterministic build is shared with `IndexBinaryHNSW`; Panorama (03/07) has its own search variant; RaBitQ (04) provides staged distances.

## Not confirmed

- The exact geometric formula for `assign_probas` was not derived; it is set in `set_default_probas` from `M` and `levelMult`.
- The AVX2/AVX512 files in `impl/hnsw/` were only identified by name; their kernels are not described here.
- `IndexHNSW2Level` and `IndexHNSWCagra` were read at the header level.
- `check_relative_distance`'s precise stopping condition was read from the search pseudocode structure, not line by line.
