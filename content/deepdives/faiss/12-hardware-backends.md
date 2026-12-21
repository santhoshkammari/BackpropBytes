# 12. Hardware backends: CUDA/HIP GPU, Metal and SVS

> Scope: `faiss/gpu/` (all `.cu`, `.cuh`, `.h`, `.cpp`, subfolders `impl/`, `utils/`, `perf/`, `test/`, `hipify.sh`), `faiss/gpu_metal/` (Objective-C++ `.mm`, `.h`, `.metal`, `impl/`, `test/`), `faiss/svs/` (SVS wrappers). Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    CPU["CPU index (sections 03-10)"]
    CPU --> CL["ToGpuCloner / ToGpuClonerMultiple"]
    CL --> RES["StandardGpuResources: streams, handles, memory"]
    RES --> GI["GpuIndex (mirrors faiss::Index)"]
    GI --> GF["GpuIndexFlat"]
    GI --> GIVF["GpuIndexIVFFlat, IVFPQ, IVFScalarQuantizer"]
    GI --> GC["GpuIndexCagra, GpuIndexBinaryCagra (cuVS)"]
    GI --> GB["GpuIndexBinaryFlat"]
    GF --> K["CUDA kernels in gpu/impl"]
    GIVF --> K
    K --> SEL["warpselect / blockselect top-k"]
    CPU --> MC["MetalCloner"]
    MC --> MI["MetalIndex: MetalIndexFlat, MetalIndexBinaryFlat, MetalIVFFlat, MetalIVFPQ"]
    MI --> MS["Metal shaders in MetalDistance.metal"]
    CPU --> SV["IndexSVSFlat, IndexSVSVamana*, IndexSVSIVF*"]
    SV --> SVR["SVS runtime (Intel)"]
```

FAISS is a CPU library first. Three optional backends move all or part of the work to other hardware: CUDA (also AMD through HIP), Metal on Apple Silicon, and Intel's SVS runtime. Each backend keeps the same `faiss::Index` interface, so user code can keep using `add` and `search` after a cloning step.

## What this part does

- **GPU (CUDA/HIP)**: reimplements flat, IVF-flat, IVF-PQ, IVF-SQ, binary flat and CAGRA indexes with CUDA kernels, and owns device memory through `GpuResources`.
- **Metal**: an Objective-C++ backend for Apple Silicon that mirrors the GPU design with Metal buffers, command queues and shader functions.
- **SVS**: thin adapters that forward FAISS calls to Intel's Scalable Vector Search runtime (flat, IVF, Vamana graph, with LVQ and LeanVec compression).

Inputs are CPU indexes, vectors and queries. Outputs are the same search results, computed on the device, plus copies of the index back to the CPU.

## File map

### GPU

| Path | What it does |
|---|---|
| `gpu/GpuResources.h` / `.cpp` | Abstract resource provider: streams, cuBLAS handles, memory spaces, allocator. |
| `gpu/StandardGpuResources.h` / `.cpp` | Default implementation: per-device temporary memory stack, pinned memory, stream pool. |
| `gpu/GpuIndex.h` / `.cu` | Base class of all GPU indexes; paging, add/search dispatch. |
| `gpu/GpuIndexFlat.h` / `.cu` | Flat GPU index, float32 or float16 storage. |
| `gpu/GpuIndexIVF.h` / `.cu` | Base for GPU IVF indexes; coarse quantizer, list management. |
| `gpu/GpuIndexIVFFlat.*`, `GpuIndexIVFPQ.*`, `GpuIndexIVFScalarQuantizer.*` | IVF codecs on the GPU. |
| `gpu/GpuIndexBinaryFlat.*`, `GpuIndexCagra.*`, `GpuIndexBinaryCagra.*` | Binary flat and CAGRA graph indexes. |
| `gpu/GpuDistance.h` / `.cu` | Brute-force k-NN entry point (`bfKnn`, `distance`) for float, half, bf16 and binary data. |
| `gpu/GpuCloner.h` / `.cpp` | `ToGpuCloner`, `ToGpuClonerMultiple`, `ToCPUCloner`; `index_cpu_to_gpu`. |
| `gpu/GpuClonerOptions.h` | `GpuClonerOptions` and `GpuMultipleClonerOptions`. |
| `gpu/GpuAutoTune.h` / `.cpp` | `GpuParameterSpace` for auto-tuning GPU indexes. |
| `gpu/GpuIndicesOptions.h` | `IndicesOptions` for 32/64-bit id storage. |
| `gpu/hipify.sh` | Rewrites CUDA sources to HIP for ROCm builds. |
| `gpu/impl/FlatIndex.*` | Device storage for flat vectors, optional float16 copy and norms. |
| `gpu/impl/IVFBase.*`, `IVFFlat.*`, `IVFPQ.*`, `IVFUtils.*`, `IVFAppend.*` | Inverted lists on the device, scan preparation, list scanning, result selection. |
| `gpu/impl/InterleavedCodes.*`, `PQCodeDistances.cuh`, `PQScanMultiPass*` | Interleaved PQ layout and PQ distance kernels. |
| `gpu/impl/GeneralDistance.cuh`, `Distance.cu`, `BinaryDistance.cu` | Distance kernels for many metrics and codecs. |
| `gpu/impl/Cuvs*.cu`, `CuvsIVF*.cu`, `CuvsCagra.cu` | Optional cuVS/RAPIDS implementations behind `use_cuvs`. |
| `gpu/utils/Tensor.cuh`, `DeviceTensor.cuh`, `HostTensor.cuh`, `DeviceVector.cuh` | Typed multi-dimensional device containers. |
| `gpu/utils/StackDeviceMemory.*` | Stack-like temporary allocator over a device buffer. |
| `gpu/utils/warpselect/`, `blockselect/`, `WarpSelectFloat.cu`, `BlockSelectFloat.cu` | Warp- and block-level top-k selection kernels. |
| `gpu/utils/DeviceUtils.*`, `Float16.cuh`, `MatrixMult.cuh`, `Reductions.cuh`, ... | Device helpers, half/bf16 types, cuBLAS GEMM, reductions. |
| `gpu/perf/`, `gpu/test/` | GPU micro-benchmarks and tests (built only when enabled). |

### Metal

| Path | What it does |
|---|---|
| `gpu_metal/MetalIndex.h` / `.mm` | Base class, `MetalIndexConfig`. |
| `gpu_metal/MetalResources.h` / `.mm` | Owns `MTLDevice` and `MTLCommandQueue`; allocates `MTLBuffer`s. |
| `gpu_metal/StandardMetalResources.h` / `.mm` | Default resources. |
| `gpu_metal/MetalCloner.h` / `.mm` | CPU to Metal cloning. |
| `gpu_metal/MetalDistance.h` / `.mm`, `MetalDistance.metal` | Distance shaders and their host dispatch. |
| `gpu_metal/MetalFlatKernels.h` / `.mm`, `MetalKernels.h` / `.mm` | Flat search kernels. |
| `gpu_metal/MetalIndexFlat.*`, `MetalIndexBinaryFlat.*` | Flat float and binary indexes. |
| `gpu_metal/impl/MetalIVFFlat.*`, `MetalIVFPQ.*` | IVF list storage and scans on Metal. |
| `gpu_metal/MetalPythonBridge.h` / `.mm` | Python bridge for the Metal package. |
| `gpu_metal/test/` | Metal tests and wheel checks. |

### SVS

| Path | What it does |
|---|---|
| `svs/IndexSVSFlat.h` / `.cpp` | Flat SVS index. |
| `svs/IndexSVSVamana.h` / `.cpp` | Vamana graph index. |
| `svs/IndexSVSVamanaLVQ.*`, `IndexSVSVamanaLeanVec.*` | Vamana with LVQ or LeanVec compression. |
| `svs/IndexSVSIVF.*`, `IndexSVSIVFLVQ.*`, `IndexSVSIVFLeanVec.*` | IVF variants with the same codec choices. |
| `svs/IndexSVSFaissUtils.h` | Shared helpers, storage-kind conversion, mmap readers. |

## How it works, step by step

### 1. Resources: streams, handles and memory

A GPU index does not talk to CUDA directly. It asks a `GpuResources` object. The interface (`GpuResources.h`) provides `getBlasHandle(device)`, `getDefaultStream(device)`, `getAlternateStreams(device)`, allocator methods `allocMemory` / `deallocMemory`, and `initializeForDevice(device)`.

`MemorySpace` has three values:

| Value | Meaning |
|---|---|
| `Temporary` | Memory used only inside one index call, backed by the temporary stack. |
| `Device` | Normal device memory (`cudaMalloc`). |
| `Unified` | Managed memory (`cudaMallocManaged`), usable by CPU and GPU. |

`AllocType` labels each allocation (`FlatData`, `IVFLists`, `Quantizer`, `QuantizerPrecomputedCodes`, `TemporaryMemoryBuffer`, ...). Labels matter because the temporary buffer is a fixed-size stack, and large permanent data must not consume it.

`StandardGpuResources` allocates a temporary memory region per device at initialization (for example 1.5 GiB by default; `setTempMemory` changes it). Each temporary allocation is a slice of a stack, so it is cheap and must be returned before the call returns. If a request does not fit, it falls back to `cudaMalloc` and is marked `TemporaryMemoryOverflow`. The allocator also tracks which stream last used a block, and synchronizes with events before reuse (`AllocInfo`). This is why a search can run on many streams safely.

### 2. GpuIndex mirrors faiss::Index

`GpuIndex : public faiss::Index` stores a `std::shared_ptr<GpuResources>` and a `GpuIndexConfig`:

| Field | Meaning |
|---|---|
| `device` | CUDA device number. |
| `memorySpace` | `Device`, `Temporary` or `Unified` for primary storage. |
| `use_cuvs` | Opt in to the cuVS implementation. |

The comment on `use_cuvs` says why it is opt-in: cuVS has its own numerical behavior, so it must not be selected just because the binary was built with it. `should_use_cuvs(config)` also checks the architecture.

`add(n, x)` accepts CPU or GPU pointers. If the input is too large, it pages it through a host buffer (`setMinPagingSize`, `getMinPagingSize`). `search` does the same for queries and results. Subclasses implement `addImpl_` and `searchImpl_`. `copyFrom` and `copyTo` convert to and from the equivalent CPU index.

### 3. Flat GPU index

`GpuIndexFlat` wraps `impl::FlatIndex`, which stores the vectors on the device in row-major order. It can keep a float16 copy to halve memory and bandwidth (`useFloat16`), while keeping float32 where residual computation needs it. For L2, it also stores precomputed norms, so a distance is `||x||^2 + ||y||^2 - 2 x·y`.

Search runs in two stages:

1. Compute query-to-database distances with a kernel (or cuBLAS GEMM for the dot product).
2. Select the top k per query with `warpSelect` (one warp per query, using warp shuffles) or `blockSelect` (one block per query).

`GpuDistance.h` exposes the same machinery as a free function through `GpuDistanceParams`: metric, `metricArg`, `k`, dimension, vector and query pointers, their scalar types (`F32`, `F16`, `BF16`) and layouts (row-major or transposed), precomputed norms, output distances and indices. `bfKnn` is the dispatcher; passing `k = -1` returns all pairwise distances.

### 4. IVF on the GPU

`GpuIndexIVF` extends `GpuIndex`. It owns a coarse quantizer (GPU flat by default, or a CPU quantizer if `allowCpuCoarseQuantizer` is set), and `impl::IVFBase` owns the lists. Each list is a `DeviceVector` of codes and a `DeviceVector` of ids. The default layout is interleaved (`interleavedLayout = true` in `GpuIndexIVFFlatConfig`): each list entry keeps code and id together, so one memory access fetches both.

A search is:

1. Coarse assignment: the quantizer finds `nprobe` lists per query.
2. For each (query, list) pair, scan the list and compute distances into a per-pair buffer.
3. Select the best results from all pairs of that query.

`IVFUtils.cuh` prepares the list offsets and a "light" index structure. The scan kernels differ per codec: `IVFFlatScan` for raw vectors, `IVFInterleaved` and `PQCodeDistances` for PQ, `GpuScalarQuantizer.cuh` for SQ. The final selection reuses warp/block select.

`GpuIndexIVFPQ` adds precomputed tables (`usePrecomputed`) and can use float16 for intermediate calculations. `GpuIndexIVFScalarQuantizer` handles SQ codes. The `deterministic_tie_break` flag breaks distance ties on the smaller id so that repeated searches return the same result (honored only in some layouts and for bounded `k` / `nprobe`, as its comment states).

The GPU search path end to end:

```mermaid
sequenceDiagram
    participant U as user
    participant C as ToGpuCloner
    participant R as GpuResources
    participant G as GpuIndex
    participant K as CUDA kernels
    U->>C: index_cpu_to_gpu resources, index
    C->>R: allocate device storage
    C->>G: construct GpuIndexIVFFlat and copy lists
    U->>G: search n, x, k
    G->>R: temporary memory and stream
    G->>K: coarse assignment
    K-->>G: nprobe lists per query
    G->>K: scan the lists
    K-->>G: distances
    G->>K: warp or block select
    K-->>G: top-k
    G-->>U: distances and labels
```

### 5. cuVS: an alternative implementation

When `FAISS_ENABLE_CUVS` is on and the caller sets `use_cuvs`, some classes dispatch to RAPIDS cuVS instead of the native kernels: `CuvsFlatIndex`, `CuvsIVFFlat`, `CuvsIVFPQ`, `CuvsIVFSQ`, `CuvsCagra`, `BinaryCuvsCagra`. The bridges live in `gpu/impl/Cuvs*.cu`. CAGRA is a graph index from NVIDIA, and `GpuIndexCagra` builds it from an IVF-PQ or NN-descent graph (`graph_build_algo`). The Python package preloads the cuVS wheels with `RTLD_GLOBAL` (`__init__.py`) because pip installs them outside the loader's search path.

### 6. Cloning between CPU and GPU

`GpuCloner.cpp` defines a hierarchy of `Cloner` subclasses, reusing the visitor from `clone_index.h` (section 10):

| Cloner | Direction |
|---|---|
| `ToGpuCloner` | CPU to one GPU. |
| `ToGpuClonerMultiple` | CPU to many GPUs, replicated or sharded. |
| `ToCPUCloner` | GPU back to CPU. |

`index_cpu_to_gpu`, `index_cpu_to_gpu_multiple`, `index_gpu_to_cpu` are the public functions. `GpuClonerOptions` controls float16 use, precomputed tables, index id width, reserved vectors and cuVS. `GpuMultipleClonerOptions` adds `shard` and `common_ivf_quantizer`: with sharding, each GPU holds a subset of the lists; with a common quantizer, one `IndexShardsIVF` keeps a single coarse quantizer and shards only the lists.

The Python side is `faiss/python/gpu_wrappers.py` (`index_cpu_to_gpu`, `index_cpu_to_all_gpus`, `index_cpu_to_gpus_list`, `knn_gpu`, `pairwise_distance_gpu`), which builds the `GpuResourcesVector` and device vectors the C++ functions expect.

### 7. ROCm through hipify

`gpu/hipify.sh` copies the GPU sources to a temporary directory and runs `hipify-perl` (or the HIP tool) to translate CUDA names to HIP names, then applies small manual fixes for `__nv_bfloat16` conversions. CMake then compiles the translated sources as HIP. The FAISS code itself stays CUDA-flavored; the port is a build-time transformation.

### 8. Metal on Apple Silicon

Metal is Apple's GPU API. The backend is Objective-C++ (`.mm`) because `MetalResources` stores `id<MTLDevice>` and `id<MTLCommandQueue>`.

- `MetalResources` creates the device and command queue and hands out `MTLBuffer` objects (`allocBuffer`, `deallocBuffer`), tagged with `MetalAllocType` values that mirror the CUDA `AllocType`.
- `MetalIndex` mirrors `GpuIndex`: it holds `MetalResources`, `MetalIndexConfig` (`device`, `useFloat16CoarseQuantizer`, `useFloat16`, `indicesOptions`, `interleavedLayout`).
- `MetalDistance.h` declares host functions such as `runMetalIVFFlatScan` and `runMetalComputeNorms` that take Metal buffers and dispatch shader functions defined in `MetalDistance.metal`.
- `MetalIVFFlatImpl` stores all lists contiguously: `listOffset[list]` and `listLength[list]` describe each list, and the codes and ids live in two big buffers. It tracks re-layout statistics (`AppendDebugStats`) to show how often lists move.
- Available indexes: `MetalIndexFlat`, `MetalIndexBinaryFlat`, `MetalIndexIVFFlat`, `MetalIndexIVFPQ`.

CMake enables Metal by default only on Apple arm64 (Intel Macs are not supported, per the CMake comment). The shaders are compiled into a `MetalDistance.metallib` that `setup.py` copies into the Python package.

### 9. SVS: Intel's vector search runtime

The SVS integration is a set of adapters, not a new algorithm implementation:

- `IndexSVSFlat` forwards `add` and `search` to an SVS flat index.
- `IndexSVSVamana` wraps a dynamic Vamana graph; `IndexSVSVamanaLVQ` and `IndexSVSVamanaLeanVec` select compressed storage.
- `IndexSVSIVF` wraps an IVF index with `num_centroids`, `minibatch_size`, `num_iterations`; LVQ and LeanVec variants select compression.

`SVSStorageKind` enumerates the storage formats (`SVS_FP32`, `SVS_FP16`, `SVS_SQ8`, `SVS_LVQ4x0` ... `SVS_LeanVec8x8`). `IndexSVSFaissUtils.h` converts between FAISS and SVS types and provides mmap-backed readers. `SearchParametersSVSVamana` (`search_window_size`, `search_buffer_capacity`) and `SearchParametersSVSIVF` (`n_probes`, `k_reorder`) expose runtime tuning. The SVS runtime is an external dependency (`FAISS_ENABLE_SVS`, default `OFF`; `FAISS_SVS_RUNTIME_VERSION` defaults to `v0`).

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `GpuResources` | `gpu/GpuResources.h` | Virtual: streams, BLAS handles, allocator, device init. |
| `StandardGpuResources` | `gpu/StandardGpuResources.h` | Temporary memory size, pinned memory, default streams per device. |
| `AllocInfo` | `gpu/GpuResources.h` | `type`, `device`, `space`, `stream`. |
| `GpuIndexConfig` | `gpu/GpuIndex.h` | `device`, `memorySpace`, `use_cuvs`. |
| `GpuIndexFlatConfig` | `gpu/GpuIndexFlat.h` | `useFloat16`, deprecated `storeTransposed`. |
| `GpuIndexIVFConfig` | `gpu/GpuIndexIVF.h` | `indicesOptions`, `flatConfig`, `allowCpuCoarseQuantizer`, `deterministic_tie_break`. |
| `GpuIndexIVFFlatConfig` | `gpu/GpuIndexIVFFlat.h` | `interleavedLayout`. |
| `GpuDistanceParams` | `gpu/GpuDistance.h` | Metric, `k`, dims, vectors/queries pointers and types, norms, outputs. |
| `GpuClonerOptions` | `gpu/GpuClonerOptions.h` | `indicesOptions`, `useFloat16CoarseQuantizer`, `useFloat16`, `usePrecomputed`, `reserveVecs`, `storeTransposed`, `use_cuvs`, `deterministic_tie_break`, `allowCpuCoarseQuantizer`. |
| `GpuMultipleClonerOptions` | same | `shard`, `shard_type`, `common_ivf_quantizer`. |
| `FlatIndex` | `gpu/impl/FlatIndex.cuh` | Vectors, optional float16 copy, norms, size. |
| `IVFBase` | `gpu/impl/IVFBase.cuh` | `nlist`, lists, coarse quantizer, interleaved layout, tie-break flag. |
| `MetalIndexConfig` | `gpu_metal/MetalIndex.h` | `device`, `useFloat16CoarseQuantizer`, `useFloat16`, `indicesOptions`, `interleavedLayout`. |
| `MetalAllocType` | `gpu_metal/MetalResources.h` | Same categories as CUDA `AllocType`. |
| `SearchParametersSVSVamana` | `svs/IndexSVSVamana.h` | `search_window_size`, `search_buffer_capacity`. |
| `SearchParametersSVSIVF` | `svs/IndexSVSIVF.h` | `n_probes`, `k_reorder`. |

## Pseudocode

```text
# CPU to GPU and search, simplified from GpuCloner.cpp and GpuIndex.cu
index_cpu_to_gpu(resources, device, cpu_index, options):
    cloner = ToGpuCloner(resources, device, options)
    return cloner.clone_Index(cpu_index)

ToGpuCloner.clone_Index(index):
    if index is IndexFlat:  return GpuIndexFlat(resources, index, flatConfig)
    if index is IndexIVFFlat: return GpuIndexIVFFlat(resources, index, ivfConfig)
    if index is IndexIVFPQ:  return GpuIndexIVFPQ(resources, index, pqConfig)
    if index is IndexPreTransform: recurse into index, keep transforms on CPU
    if index is IndexIDMap: recurse and keep id mapping
    if not supported:
        if options.allowCpuCoarseQuantizer: fall back for the quantizer only
        else: throw

GpuIndex.search(n, x, k, D, I):
    page queries and outputs if they are larger than minPagingSize
    copy queries to device
    searchImpl_(n, deviceQueries, k, deviceDistances, deviceLabels)
    for each IVF: assign lists, scan lists, select top-k
    copy results back
    return

# Metal IVF scan, simplified from MetalDistance.metal
kernel ivfflat_scan(query, codes, ids, listOffset, listLength, nprobe, k):
    q = query id
    for probe in 0 .. nprobe-1:
        list = coarseAssign[q][probe]
        for i in listOffset[list] .. listOffset[list]+listLength[list]-1:
            d = distance(query[q], codes[i])
            keep in a per-query top-k buffer
    write top-k to outDistances and outIndices
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `GpuIndexConfig::device` | `gpu/GpuIndex.h` | Which GPU. |
| `GpuIndexConfig::memorySpace` | same | `Device`, `Temporary` or `Unified` storage. |
| `GpuIndexConfig::use_cuvs` | same | Opt in to cuVS kernels. |
| `GpuIndexFlatConfig::useFloat16` | `gpu/GpuIndexFlat.h` | Half-precision vector storage. |
| `GpuIndexIVFConfig::interleavedLayout` | `gpu/GpuIndexIVFFlat.h` | Code+id interleaved (default) or split lists. |
| `GpuIndexIVFConfig::allowCpuCoarseQuantizer` | `gpu/GpuIndexIVF.h` | Coarse quantizer may stay on CPU. |
| `GpuIndexIVFConfig::deterministic_tie_break` | same | Stable results on distance ties. |
| `GpuClonerOptions::indicesOptions` | `gpu/GpuClonerOptions.h` | 32-bit or 64-bit ids. |
| `GpuClonerOptions::usePrecomputed` | same | Precompute PQ distance tables. |
| `GpuMultipleClonerOptions::shard` | same | Shard lists across GPUs instead of replicating. |
| `GpuMultipleClonerOptions::common_ivf_quantizer` | same | One shared quantizer with sharded lists. |
| `StandardGpuResources::setTempMemory` | `gpu/StandardGpuResources.h` | Size of the temporary stack per device. |
| `MetalIndexConfig::interleavedLayout` | `gpu_metal/MetalIndex.h` | Metal list layout. |
| `FAISS_ENABLE_GPU`, `FAISS_ENABLE_ROCM`, `FAISS_ENABLE_CUVS` | `CMakeLists.txt` | Which GPU backends are built. |
| `FAISS_ENABLE_METAL` | `CMakeLists.txt` | Build the Metal backend (default on Apple arm64). |
| `FAISS_ENABLE_SVS`, `FAISS_SVS_RUNTIME_VERSION` | `CMakeLists.txt` | Build the SVS adapters and pick the runtime API version. |

## How it connects

- **Downward:** the GPU indexes reuse the CPU coarse quantizers, the `IndexIVF` parameters, the codec classes (04), the inverted list ideas (06), `IDSelector` (02), and the serialization format (10).
- **Upward:** `faiss/python/gpu_wrappers.py` (11) exposes the cloning functions; `c_api/gpu/` (11) exposes the resources and cloners to C; the GPU tests and benchmarks (13) use them.
- **Sideways:** the GPU and Metal backends mirror each other's class layout (`GpuIndex` / `MetalIndex`, `GpuResources` / `MetalResources`, `IVFBase` / `MetalIVFFlatImpl`). SVS plugs in at the `Index` level like any third-party index.

## Not confirmed

- The default temporary memory size (1.5 GiB) and the exact allocator policies were read from comments and field declarations, not measured.
- The internal flow of `IVFUtils` and the scan kernels was read from headers and signatures; the kernel implementations were not traced line by line.
- The cuVS dispatch conditions were read from `GpuIndexConfig` comments and the `Cuvs*` file names; NVIDIA's own behavior is not documented here.
- Metal's shader details were read from the `.metal` / `.mm` file structure; the shaders were not executed.
- The SVS runtime API calls were read from the adapters; the Intel runtime internals are outside this repo.
