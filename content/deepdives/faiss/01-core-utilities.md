# 01. Core utilities and SIMD: the floor everything stands on

> Scope: `faiss/utils/` (all files), `faiss/impl/platform_macros.h`, `faiss/impl/FaissAssert.h`, `faiss/impl/FaissException.*`, `faiss/impl/simd_dispatch.h`, `faiss/impl/maybe_owned_vector.h`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    A["Index.search() in an index class"] --> B["DistanceComputer or InvertedListScanner"]
    B --> C["fvec_L2sqr / fvec_inner_product"]
    C --> D["distances_dispatch.h wrapper"]
    D --> E["with_selected_simd_levels"]
    E --> F["SIMDConfig::level"]
    F --> G["AVX2 kernel"]
    F --> H["AVX512 kernel"]
    F --> I["ARM NEON or SVE kernel"]
    F --> J["scalar NONE kernel"]
    B --> K["Heap CMax or CMin"]
    K --> L["heap_push / heap_replace_top"]
    B --> M["partition_fuzzy"]
    M --> N["simd_histogram_8 or 16"]
```

Everything that searches vectors ends in this layer. An index class does not compute distances itself. It asks for a distance function or a scanner, and that code calls the functions in `faiss/utils/`. The same layer also holds the small algorithms that every index reuses: top-k heaps, partitioning, sorting, popcount for binary vectors, random number generation and a thread pool.

## What this part does

`faiss/utils/` is a library inside the library. It has no index classes and no storage. It provides:

- **Distance kernels** for L2, inner product, L1 and Linf, for float32, float16, bfloat16 and integer codes. The public names are `fvec_L2sqr`, `fvec_inner_product`, `fvec_L1`, `fvec_Linf` and `fvec_norm_L2sqr` in `faiss/utils/distances.h`. There are also four-way batch versions (`fvec_L2sqr_batch_4`, `fvec_inner_product_batch_4`) used by IVF scanning.
- **Block distance functions** (`fvec_L2sqr_ny`, `fvec_inner_products_ny`) that compare one query against a block of database vectors.
- **Exhaustive search helpers** that compute a full distance matrix, sometimes with BLAS.
- **Heaps** (`faiss/utils/Heap.h`): `heap_push`, `heap_pop`, `heap_replace_top`, `heap_heapify`, `heap_addn`, with the `CMax`/`CMin` policy types from `ordered_key_value.h`.
- **Partitioning** (`faiss/utils/partitioning.h`): `partition_fuzzy`, and the SIMD histogram helpers it uses.
- **Binary distances** (`faiss/utils/hamming.h`, `hamming.cpp`): Hamming distance and popcount over packed bits.
- **Sorting and layout helpers** (`sorting.h`, `transpose/`, `ordered_key_value.h`).
- **Random numbers** (`random.h`, `random.cpp`), a thread pool (`WorkerThread.h`), small file and string helpers (`utils.h`).
- **SIMD abstraction** (`simd_levels.h`, `simd_impl/`, `hamming_distance/`, `distances_fused/`): a portable vector type and one implementation per instruction set.

Inputs are plain pointers to row-major matrices plus `d` and `n`. Outputs are float distances, integer ids, or sorted heaps. Nothing is allocated for an index; buffers come from the caller.

## File map

| Path | What it does |
|---|---|
| `utils/distances.h` / `distances.cpp` | Public distance API: L2, IP, L1, Linf, norms, batch-4, block and exhaustive variants. The `.cpp` holds the non-SIMD code and the BLAS path. |
| `utils/distances_simd.cpp` | One file that pulls in the per-ISA kernel files. |
| `utils/distances_dispatch.h` | Private inline `*_dispatch` wrappers used by `distances.cpp` and other internal callers. |
| `utils/simd_levels.h` / `simd_levels.cpp` | `SIMDLevel` enum, `SIMDConfig` (runtime level, detection, feature flags), compile-time `FAISS_SIMD_TU` macros. |
| `utils/simd_impl/` | Real kernels per ISA: AVX2, AVX512, ARM NEON, ARM SVE, RISCV RVV, scalar. |
| `utils/Heap.h` / `Heap.cpp` | Heap operations and the `HeapArray` helpers. |
| `utils/ordered_key_value.h` | `CMin` and `CMax`: comparison, tie-break, neutral value, `nextafter`. |
| `utils/partitioning.h` / `partitioning.cpp` | `partition_fuzzy`, SIMD histogramming, and the scalar fallback. |
| `utils/hamming.h` / `hamming.cpp` / `hamming-inl.h` / `hamming_distance/` | Hamming distance, popcount and binary distance kernels. |
| `utils/sorting.h` / `sorting.cpp` | Small-array sort and merge helpers used by clustering and k-selection. |
| `utils/random.h` / `random.cpp` | Random generators used for index initialization and tests. |
| `utils/WorkerThread.h` / `WorkerThread.cpp` | A small OpenMP-backed thread-pool wrapper used by parallel index operations. |
| `utils/utils.h` / `utils.cpp` | Misc: file IO helpers, `get_cycles`, `snprintf` helpers, index statistics hooks. |
| `utils/NeuralNet.h` / `NeuralNet.cpp` | A tiny MLP used by `IndexNeuralNetCodec` (section 09). |
| `utils/quantize_lut.h` / `quantize_lut.cpp` | Quantization of lookup tables for fast-scan kernels (section 04). |
| `utils/pq_code_distance.h` | Per-code PQ distance kernels (section 04). |
| `utils/rabitq_simd.h` | SIMD helpers for RaBitQ bit planes (section 04). |
| `utils/extra_distances.h` / `extra_distances.cpp` | Lp and other metric variants behind `MetricType` (section 02). |
| `utils/AlignedTable.h` | Aligned storage used by fast-scan and GPU code. |
| `utils/approx_topk_hamming/`, `utils/prefetch.h`, `utils/popcount.h`, `utils/fp16*.h`, `utils/bf16.h` | Small helpers: approximate top-k for binary, prefetch, popcount, half-precision conversion. |
| `impl/platform_macros.h` | `FAISS_API`, alignment, compiler and architecture macros. |
| `impl/simd_dispatch.h` | Dispatch masks and `with_selected_simd_levels`. |
| `impl/FaissAssert.h` | `FAISS_THROW_IF_NOT`, `FAISS_ASSERT` and friends, the error style of the whole library. |

## How it works, step by step

### 1. The distance API is a thin wrapper over a dispatch template

`distances.h` declares every distance twice: once as a normal function, once as a template over `SIMDLevel`:

```cpp
float fvec_L2sqr(const float* x, const float* y, size_t d);
template <SIMDLevel SL> float fvec_L2sqr(const float* x, const float* y, size_t d);
```

`distances.cpp` defines the plain function as one line:

```cpp
float fvec_L2sqr(const float* x, const float* y, size_t d) {
    return fvec_L2sqr_dispatch(x, y, d);
}
```

`fvec_L2sqr_dispatch` lives in `distances_dispatch.h` and calls `with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE>(...)`. That helper picks the best level the CPU and the binary both support, then calls the template with that `SIMDLevel`. The template specializations are the kernels in `simd_impl/`. A file that wants inlining includes `distances_dispatch.h` and calls the `_dispatch` name directly; user code includes only `distances.h`.

This design means one source tree builds kernels for many ISAs. Which kernels are compiled is set by `COMPILE_SIMD_*` macros. Which one runs is a runtime decision.

### 2. SIMD levels: compile-time set, runtime pick

`simd_levels.h` defines `enum class SIMDLevel { NONE, AVX2, AVX512, AVX512_SPR, ARM_NEON, ARM_SVE, RISCV_RVV, AVX512_VPOPCNT, ARM_SVE_BF16, COUNT }`. The numeric values are part of the public ABI, so new levels are appended.

For each level, `FAISS_SIMD_TU(level)` says whether this translation unit was compiled with that ISA. It is the AND of a library-wide `COMPILE_SIMD_<level>` macro and the compiler's own feature macro (`__AVX2__`, `__AVX512F__`, `__ARM_FEATURE_SVE`, ...). Headers that are included by many translation units guard level-specific code with it.

`SIMDConfig` is the runtime state:

| Field | Meaning |
|---|---|
| `level` | The active `SIMDLevel`. |
| `supported_simd_levels` | Bitmask `1 << level` of levels the CPU and binary can run. |
| `avx512_split` | True on AMD Zen 4-style CPUs that split 512-bit ops over a 256-bit datapath. |
| `scalar_gather` | True when scalar table lookups beat gathers (Zen 3/4/5). |
| `sq_avx512_4_accumulators` | True when the scalar-quantizer AVX-512 loops should keep four accumulators. |

`auto_detect_simd_level()` uses CPUID on x86 and `getauxval` on ARM Linux. On Apple Silicon, SVE is reported as absent. `set_level()` rejects a level that is not in the supported mask. In static builds (no dynamic dispatch) only the compiled-in level is accepted. In dynamic-dispatch builds (`FAISS_ENABLE_DD`) the level can change at runtime. The flags are heuristics: they do not change results, only which kernel path is faster.

### 3. Heaps: the top-k engine

A FAISS heap keeps the k best values seen so far, with the worst at the top so it can be replaced in O(log k). The comparison policy is a template parameter:

- `CMax<T, TI>`: "max heap". `cmp(a,b)` is `a > b`, so the top is the largest value. This is the heap for L2 distance, where you keep the k smallest and the largest kept value sits on top, ready to be replaced. `CMax::neutral()` is the largest representable value.
- `CMin<T, TI>`: the reverse. `cmp(a,b)` is `a < b`, the top is the smallest value. This is the heap for inner-product search, where you keep the k largest and the smallest kept value is on top. `CMin::neutral()` is the lowest value.
- `Crev` is the opposite policy, so a function written for one can be reused for the other.
- `cmp2(a1,b1,a2,b2)` adds a tie-break on ids, so equal distances still order deterministically.
- `nextafter(x)` gives the next value in the bad direction, used to initialize radius searches.

`Heap.h` implements the classic array-based binary heap with 1-based indexing internally (`bh_val--`). `heap_replace_top(k, vals, ids, val, id)` is the hot function: it sifts a new candidate down from the root. `heap_addn` loops over n candidates and calls `heap_replace_top` only when `C::cmp(vals[0], x[i])` says the candidate is better than the current worst. This is why top-k search is cheap: most candidates fail one comparison.

`HeapArray` (in the same header) is a small RAII array of `(value, id)` pairs used by result handlers.

The hot path of every scan is the heap update:

```mermaid
flowchart TD
    C["candidate: distance d, id"] --> R{"heap size below k?"}
    R -->|"yes"| P["heap_push: add at the end, sift up"]
    R -->|"no"| B{"better than the heap top?"}
    B -->|"no"| X["discard"]
    B -->|"yes"| T["heap_replace_top: overwrite the root, sift down"]
    P --> H["heap keeps the k best"]
    T --> H
```

For L2 the policy is CMax, so "better" means smaller and the top is the worst kept value. For inner product it is CMin, so "better" means larger.

### 4. Partitioning: k-selection without a full sort

Clustering and result collection often need only the k smallest values, not their order. `partition_fuzzy<C>(vals, ids, n, q_min, q_max, &q_out)` reorders `vals[0..n)` so that everything before q is at least as good as everything after q. It returns the threshold value. The range `q_min..q_max` allows "fuzzy" selection: any split in that range is accepted, which lets the algorithm stop early.

The implementation chooses the split by histogramming the high bits of the values. `simd_histogram_8` and `simd_histogram_16` build an 8- or 16-bin histogram of `(x - min) >> shift` with SIMD. Then it recurses on the bin that contains q. On the final bin it does a small insertion sort. This is a radix-select, and it runs in linear time on average. `partition()` is the simple wrapper with `q_min == q_max`.

### 5. Binary distances: popcount

For binary vectors, a vector is `ceil(d/8)` bytes and the distance is the Hamming distance: XOR, then popcount. `hamming.h` declares scalar and SIMD versions (`hamming`, `hamming_16_255`, `hamming_range`, `popcount64`). `hamming.cpp` and `hamming_distance/` implement them. On x86 the AVX-512 VPOPCNTDQ path is the fastest; on ARM it uses NEON's `vcnt`. `IndexBinaryFlat`, `IndexBinaryIVF` and `IndexBinaryHNSW` (sections 03, 07, 08) all sit on these kernels.

### 6. Sorting, layout and threads

`sorting.cpp` has small-array insertion sorts and merge helpers. They are used where k is small and `std::sort` overhead matters: clustering's per-point top lists and the heap repair code. `transpose/` converts between row-major and column-major blocks for kernels that want several vectors interleaved. `WorkerThread.h` wraps `#pragma omp parallel for` into a class with a thread count, used by indexes that parallelize add/search.

### 7. Assertions and platform macros

`FaissAssert.h` defines the error style: `FAISS_THROW_MSG`, `FAISS_THROW_IF_NOT`, `FAISS_THROW_IF_NOT_FMT`, `FAISS_ASSERT`. They throw `FaissException` with a file and line. Almost every function in this guide begins with a `FAISS_THROW_IF_NOT` guard. `platform_macros.h` defines `FAISS_API` (visibility), `FAISS_ALIGNED`, and architecture switches. These two headers are included everywhere.

## Key data structures

| Name | Header | Main fields / members |
|---|---|---|
| `SIMDLevel` | `utils/simd_levels.h` | Enum: `NONE`, `AVX2`, `AVX512`, `AVX512_SPR`, `ARM_NEON`, `ARM_SVE`, `RISCV_RVV`, `AVX512_VPOPCNT`, `ARM_SVE_BF16`. |
| `SIMDConfig` | `utils/simd_levels.h` | `level`, `supported_simd_levels`, `avx512_split`, `scalar_gather`, `sq_avx512_4_accumulators`. |
| `CMin<T,TI>` / `CMax<T,TI>` | `utils/ordered_key_value.h` | `T`, `TI`, `Crev`, `cmp()`, `cmp2()`, `neutral()`, `is_max`, `nextafter()`. |
| `HeapArray<C>` | `utils/Heap.h` | `vals`, `ids`, `k`, `n`. |
| `RangeSearchResult` | `impl/AuxIndexStructures.h` | `lims`, `labels`, `distances`, `nq`, `n` (section 02). |
| `WorkerThread` | `utils/WorkerThread.h` | Thread count and `run(func, n)` over an OpenMP loop. |
| `AlignedTable<T>` | `utils/AlignedTable.h` | `data()`, `size()`, aligned storage. |

## Pseudocode

```text
# top-k insertion, simplified from heap_replace_top<C>
replace_top(k, vals, ids, v, id):
    if not C::cmp(vals[0], v):        # v is not better than the worst kept
        return
    i = 1
    while 2*i <= k:
        child = 2*i
        if child+1 <= k and C::cmp2(vals[child], vals[child+1], ids[child], ids[child+1]):
            child += 1               # pick the worse child
        if C::cmp2(v, vals[child], id, ids[child]):
            break
        vals[i], ids[i] = vals[child], ids[child]
        i = child
    vals[i], ids[i] = v, id

# radix select, simplified from partition_fuzzy<C>
partition_fuzzy(vals, ids, n, q_min, q_max):
    if n <= small: insertion_sort(vals, ids); return vals[q]
    lo, hi = min(vals), max(vals)
    while hi - lo > 1:
        hist = simd_histogram_16((vals - lo) >> shift)
        bin = bin containing q
        keep the bin [lo + bin*step, lo + (bin+1)*step)
        n, q_min, q_max = size and rank inside the bin
    return threshold

# dispatch, simplified from distances_dispatch.h
fvec_L2sqr(x, y, d):
    return fvec_L2sqr_dispatch(x, y, d)

fvec_L2sqr_dispatch(x, y, d):
    return with_selected_simd_levels(BASE_WITH_SVE,
             lambda SL: fvec_L2sqr<SL>(x, y, d))
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `FAISS_ENABLE_DD` (CMake) | `simd_levels.h`, build | Turns on dynamic SIMD dispatch. Without it the binary runs the highest compiled level. |
| `SIMDConfig::set_level(level)` | `utils/simd_levels.cpp` | Forces a SIMD level at runtime (DD builds). |
| `SIMDConfig::get_level_name()` | same | Prints the active level, useful in bug reports. |
| `avx512_split`, `scalar_gather`, `sq_avx512_4_accumulators` | `SIMDConfig` | Micro-architecture hints set by detection. |
| `OMP_NUM_THREADS` | read by OpenMP | Number of threads in `WorkerThread` and `#pragma omp` loops. |
| `FAISS_ALIGNED` | `platform_macros.h` | Alignment of SIMD buffers. |

## How it connects

Every other subsystem depends on this one:

- **02 search machinery** uses heaps, result handlers and distance computers.
- **03 flat indexes** call `fvec_L2sqr`/`fvec_inner_product` directly, and the exhaustive BLAS path for large batches.
- **04 quantizers** use the 256-bit SIMD types, `pq_code_distance.h` and `quantize_lut.h`.
- **05 clustering** uses partitioning, sorting and the distance matrix functions.
- **06 inverted lists** and **07 IVF** use the scanner interfaces and batch-4 distance functions.
- **08 HNSW** uses heaps and distance computers.
- **12 GPU backends** have their own kernel layer, but share `AlignedTable` and the host-side utilities.

This layer gives upward: distance functions, heap operations, partitioning, popcount, SIMD types, assertions and threads. It gets downward: only compiler intrinsics and the C++ standard library.

## Not confirmed

- The exact CPU families behind `avx512_split`, `scalar_gather` and `sq_avx512_4_accumulators` come from comments in `simd_levels.cpp` and `simd_levels.h`; I did not run the detection code on those CPUs.
- The relative speed of the scalar versus gather PQ kernel is a tuning claim in comments, not measured here.
- `distances_fused/` (fused L2 + top-k) is only skimmed; it belongs to this layer but its kernels are not described in detail here.
