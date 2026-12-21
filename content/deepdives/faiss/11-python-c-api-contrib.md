# 11. Language bindings and contrib: Python, C API, helper modules

> Scope: `faiss/python/` (`swigfaiss.swig`, `loader.py`, `__init__.py`, `class_wrappers.py`, `extra_wrappers.py`, `array_conversions.py`, `gpu_wrappers.py`, `python_callbacks.*`, `setup.py`, `__init__.pyi`), `c_api/` (all `*_c.h` / `*_c.cpp`, `macros_impl.h`, `error_impl.*`, subfolders `gpu/`, `impl/`, `invlists/`, `utils/`), `contrib/` (Python helpers, `torch/`, `e_means/`, `optimal_kmeans/`). Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    CPP["C++ core: faiss::Index, faiss::IndexIVF, ..."]
    CPP --> SW["SWIG interface: swigfaiss.swig"]
    SW --> SGA["_swigfaiss.so (generic)"]
    SW --> SGB["_swigfaiss_avx2.so, _avx512, _avx512_spr, _sve"]
    SGA --> LDR["loader.py: pick the best variant the CPU supports"]
    SGB --> LDR
    LDR --> CW["class_wrappers.py: numpy adapters"]
    LDR --> EW["extra_wrappers.py: knn, rand, bucket_sort, ..."]
    LDR --> AC["array_conversions.py: vector to ndarray"]
    LDR --> GW["gpu_wrappers.py: index_cpu_to_gpu"]
    CPP --> CB["python_callbacks.cpp: IOReader, IOWriter, IDSelector from Python"]
    CB --> PY["faiss Python package"]
    CPP --> CAPI["c_api: extern C opaque structs and faiss_* functions"]
    CAPI --> CUSER["C and C++ programs, no ABI on C++ classes"]
    PY --> CON["contrib/: torch_utils, ivf_tools, ondisk, evaluation, ..."]
```

FAISS has one C++ core and three ways to reach it from other languages: a SWIG-generated Python module, a hand-written C API, and a set of Python helper modules in `contrib/`. The Python path is what most users see. The C API exists so a program can link to FAISS without depending on the C++ ABI. `contrib/` adds conveniences on top of the Python package.

## What this part does

- **Python bindings** (`faiss/python/`): SWIG parses the FAISS headers and emits a C++ wrapper plus Python code. `loader.py` chooses which compiled SIMD variant to import. `class_wrappers.py` and the other Python files add numpy-friendly methods.
- **C API** (`c_api/`): a stable, `extern "C"` surface. Each C++ class becomes an opaque `FaissXxx` handle, and each method becomes `faiss_Xxx_method(...)` returning an error code.
- **Contrib helpers** (`contrib/`): pure-Python utilities for inspection, evaluation, on-disk merging, PyTorch interoperability, RPC, and new clustering algorithms.

Inputs are FAISS objects, numpy arrays or C handles. Outputs are the same objects seen from another language.

## File map

| Path | What it does |
|---|---|
| `faiss/python/swigfaiss.swig` | SWIG interface: includes FAISS headers, adds typemaps and `%extend` helpers. |
| `faiss/python/loader.py` | Detects CPU features and imports the best `swigfaiss_*` module. Honors `FAISS_OPT_LEVEL` and `FAISS_DISABLE_CPU_FEATURES`. |
| `faiss/python/__init__.py` | Package entry: preloads GPU libraries, imports the loader, applies wrappers, sets `__version__`. |
| `faiss/python/class_wrappers.py` | Replaces raw SWIG methods with numpy-aware versions (`replace_method`). |
| `faiss/python/extra_wrappers.py` | Free functions: `knn`, `rand`, `bucket_sort`, `normalize_L2`, `pairwise_distances`, `ResultHeap`, ... |
| `faiss/python/array_conversions.py` | `vector_to_array`, `copy_array_to_vector`, `AlignedTable` conversions. |
| `faiss/python/gpu_wrappers.py` | `index_cpu_to_gpu`, `index_cpu_to_all_gpus`, `knn_gpu`, `pairwise_distance_gpu`. |
| `faiss/python/python_callbacks.cpp` / `.h` | C++ subclasses that call back into Python: `PyCallbackIOWriter`, `PyCallbackIOReader`, `PyCallbackIDSelector`, `PyCallbackShardingFunction`. |
| `faiss/python/setup.py` | Assembles the `faiss` package from the SWIG outputs and the Python files. |
| `faiss/python/__init__.pyi` | Type stubs for the package. |
| `c_api/faiss_c.h` | Opaque type and macro declarations (`FAISS_DECLARE_CLASS`, getters, setters, destructors). |
| `c_api/macros_impl.h` | `CATCH_AND_HANDLE` and the `DEFINE_GETTER` / `DEFINE_SETTER` macro family. |
| `c_api/error_c.h`, `error_impl.*` | `FaissErrorCode` and `faiss_get_last_error()`. |
| `c_api/Index_c.cpp`, `IndexFlat_c.cpp`, `IndexIVF_c.cpp`, ... | One wrapper per C++ class. |
| `c_api/gpu/`, `c_api/invlists/`, `c_api/utils/`, `c_api/impl/` | C wrappers for GPU resources, `DirectMap`, distances, auxiliary structures, I/O. |
| `contrib/__init__.py` | Marks the helper package. |
| `contrib/torch_utils.py`, `contrib/torch/` | PyTorch tensor interoperability; replaces Faiss methods with tensor versions. |
| `contrib/ivf_tools.py` | Preassigned add/search, quantizer replacement, inverted-list permutation. |
| `contrib/inspect_tools.py` | Read fields out of SWIG objects as numpy arrays. |
| `contrib/ondisk.py` | Merge in-memory indexes into an on-disk index. |
| `contrib/evaluation.py`, `contrib/exhaustive_search.py` | Recall and ground-truth helpers. |
| `contrib/datasets.py`, `contrib/vecs_io.py` | Standard dataset access and vector file I/O. |
| `contrib/big_batch_search.py` | Search IVF one centroid at a time for huge query sets. |
| `contrib/client_server.py`, `contrib/rpc.py` | Remote index over a simple pickled RPC. |
| `contrib/clustering.py` | Pure-Python k-means and 2-level clustering. |
| `contrib/factory_tools.py` | Factory string helpers. |
| `contrib/e_means/`, `contrib/optimal_kmeans/` | New clustering algorithms in Python (plus Triton/CUTE kernels). |

## How it works, step by step

### 1. SWIG generates the Python module

`swigfaiss.swig` declares `%module swigfaiss` and includes the FAISS headers one by one. SWIG reads the C++ declarations and writes:

- `swigfaiss.py` (or `swigfaiss_avx2.py`, ...) with one Python class per C++ class.
- `swigfaiss_wrap.cxx`, the C++ glue that converts Python arguments into C++ calls.

Typemaps teach SWIG about FAISS types. For example, `std::vector<faiss::idx_t>` becomes a Python list, and pointers can be passed as integers. `%extend` blocks add methods that do not exist in C++ but are useful in Python.

The same interface is compiled several times, once per SIMD level (`faiss`, `faiss_avx2`, `faiss_avx512`, `faiss_avx512_spr`, `faiss_sve`, section 01). Each produces a separate Python extension such as `_swigfaiss_avx512.so`. This is why one machine can ship one wheel that runs well on many CPUs.

### 2. The loader picks a variant at import time

`loader.py` decides which extension to import:

1. `supported_instruction_sets()` reads numpy's `__cpu_features__` dictionary. On ARM it adds SVE if the kernel reports it. On old numpy it falls back to `sysctl` (macOS) or `numpy.distutils.cpuinfo` (Linux).
2. Names in `FAISS_DISABLE_CPU_FEATURES` are removed from that set.
3. If `FAISS_OPT_LEVEL` is set, it replaces the detected set entirely.
4. It tries, in order: AVX512_SPR, AVX512, AVX2, SVE, then the generic module. The first import that succeeds wins.

If the generic module is missing, the error message explains how to rebuild with a matching `FAISS_OPT_LEVEL`. The choice is a pure Python decision; the C++ library does not know which wrapper was loaded.

How the import chooses:

```mermaid
flowchart TD
    I["import faiss"] --> F["supported_instruction_sets from numpy"]
    F --> ENV{"FAISS_OPT_LEVEL set?"}
    ENV -->|"yes"| FORCE["use only that level"]
    ENV -->|"no"| DET["use the detected set minus FAISS_DISABLE_CPU_FEATURES"]
    FORCE --> TRY["try AVX512_SPR, AVX512, AVX2, SVE in order"]
    DET --> TRY
    TRY --> OK{"import succeeded?"}
    OK -->|"yes"| DONE["use this swigfaiss variant"]
    OK -->|"no"| NEXT["try the next level"]
    NEXT --> TRY
    TRY --> GEN["fall back to the generic swigfaiss"]
    GEN --> DONE
```

### 3. Wrappers make SWIG classes feel like numpy

Raw SWIG methods take integer pointers. `class_wrappers.py` replaces them:

```text
replace_method(the_class, name, replacement):
    orig = getattr(the_class, name)
    setattr(the_class, name + "_c", orig)   # keep the C version
    setattr(the_class, name, replacement)   # install the Python one
```

The replacements convert numpy arrays with `swig_ptr` and `rev_swig_ptr`, check dtypes (`_check_dtype_uint8`), and check that output arrays are writable (`_check_writable`). `handle_Index(the_class)` does this for every index class, so `index.search(xq, k)` accepts arrays and returns arrays. Because the loop runs over every class that subclasses `Index` at import time, new index classes are wrapped automatically.

`array_conversions.py` converts between C++ vectors and numpy: `vector_to_array(v)` returns a view of the vector's data, and `copy_array_to_vector(a, v)` fills a vector. Views are cheap but invalid after the vector grows.

`extra_wrappers.py` exposes functions that have no natural class: `knn`, `knn_hamming`, `pairwise_distances`, `rand`, `randint`, `randn`, `rand_smooth_vectors`, `normalize_L2`, `bucket_sort`, `matrix_bucket_sort_inplace`, `merge_knn_results`, `ResultHeap`, `pack_bitstrings`, `unpack_bitstrings`, `checksum`, `eval_intersection`.

### 4. Python callbacks cross back into Python

Some C++ interfaces must call Python. `python_callbacks.cpp` defines C++ classes that hold a `PyObject*` and acquire the GIL on every call:

| Class | Base | Use |
|---|---|---|
| `PyCallbackIOWriter` | `faiss::IOWriter` | Write an index to a Python file-like object. |
| `PyCallbackIOReader` | `faiss::IOReader` | Read an index from a Python file-like object. |
| `PyCallbackIDSelector` | `faiss::IDSelector` | Filter results with a Python predicate. |
| `PyCallbackShardingFunction` | `faiss::ivflib::ShardingFunction` | Choose a shard from Python. |

This is what lets `faiss.write_index(index, io.BytesIO())` work: the C++ writer sees a normal `IOWriter`, and the bytes end up in a Python buffer.

### 5. The C API is an opaque handle layer

`faiss_c.h` defines the style:

```c
#define FAISS_DECLARE_CLASS(clazz) typedef struct Faiss##clazz##_H Faiss##clazz;
#define FAISS_DECLARE_DESTRUCTOR(clazz) void faiss_##clazz##_free(Faiss##clazz* obj);
#define FAISS_DECLARE_GETTER_SETTER(clazz, ty, name) \
    ty faiss_##clazz##_##name(const Faiss##clazz*);  \
    void faiss_##clazz##_set_##name(Faiss##clazz*, ty);
```

`FaissIndex` is a pointer to an incomplete struct. The C user never sees the C++ layout. Each `*_c.cpp` file reinterprets the handle as the C++ type:

```c
int faiss_Index_search(const FaissIndex* idx, idx_t n, const float* x, idx_t k,
                       float* distances, idx_t* labels) {
    try {
        reinterpret_cast<const faiss::Index*>(idx)->search(n, x, k, distances, labels);
    } catch (...) { CATCH_AND_HANDLE }
    return 0;
}
```

`CATCH_AND_HANDLE` turns a `faiss::FaissException` into `-2`, a `std::exception` into `-4` and anything else into `-1`. The exception object is saved in `faiss_last_exception`, and `faiss_get_last_error()` returns its message. Every call returns 0 on success, so C code checks the return value. Downcasts (`faiss_IndexIVFFlat_cast`) return the same pointer or NULL, the C equivalent of `dynamic_cast`.

The C API covers indexes (`Index`, `IndexFlat`, `IndexIVF`, `IndexIVFFlat`, `IndexHNSW`, `IndexLSH`, `IndexScalarQuantizer`, `IndexPreTransform`, `IndexShards`, `IndexReplicas`, binary indexes and `MetaIndexes`), clustering, auto-tuning, factory and cloning tools, index I/O, `DirectMap`, distances, and, when built with GPU support, `GpuResources`, `StandardGpuResources`, `GpuIndex` and the GPU cloner options. It is off by default (`FAISS_ENABLE_C_API` is `OFF` in CMake).

### 6. Contrib modules extend the Python package

The `contrib` folder is copied into the wheel as `faiss.contrib`. It is plain Python; nothing there is required by the core.

- **Inspection and editing**: `inspect_tools.get_invlist(invlists, l)` copies one inverted list into numpy arrays; `get_flat_data(index)` returns the stored vectors; `print_object_fields(obj)` dumps SWIG fields. `ivf_tools` can replace the coarse quantizer (`replace_ivf_quantizer`), permute lists (`permute_invlists`) and sort them by size (`sort_invlists_by_size`).
- **Evaluation**: `evaluation.recall()` compares result ids to ground truth. `exhaustive_search.knn()` computes ground truth, with GPU support if available.
- **Large indexes**: `ondisk.merge_ondisk()` writes several in-memory indexes into one `OnDiskInvertedLists`. `big_batch_search` searches one centroid at a time.
- **Distributed**: `rpc.py` pickles function calls, and `client_server.py` runs the server side over a FAISS index.
- **PyTorch**: importing `torch_utils` replaces index methods so torch tensors are accepted. GPU tensors synchronize with the current torch stream (`using_stream`).
- **Clustering**: `clustering.py` has a pure-Python k-means (works with sparse matrices) and 2-level clustering. `e_means/` implements mini-batch k-means with FP32 centroid state and exponential moving averages, with numpy, torch, Triton and CUTE kernels. `optimal_kmeans/` implements optimal k-means variants on CPU, GPU and compressed data.

## Key data structures

| Name | Header | Main fields / members |
|---|---|---|
| `PyCallbackIOWriter` | `python_callbacks.h` | `callback`, `bs`; `operator()` writes to Python. |
| `PyCallbackIOReader` | `python_callbacks.h` | `callback`, `bs`; `operator()` reads from Python. |
| `PyCallbackIDSelector` | `python_callbacks.h` | `callback`; `is_member(id)`. |
| `PyCallbackShardingFunction` | `python_callbacks.h` | `callback`; `operator()`. |
| `FaissIndex` | `c_api/Index_c.h` | Opaque handle; getters/setters declared by macros. |
| `FaissErrorCode` | `c_api/error_c.h` | `OK = 0`, `UNKNOWN_EXCEPT = -1`, `FAISS_EXCEPT = -2`, `STD_EXCEPT = -4`. |
| `FaissMetricType` | `c_api/Index_c.h` | Mirrors `faiss::MetricType` plus scipy metrics. |
| `instruction_sets` | `loader.py` | Set of detected CPU features or the forced `FAISS_OPT_LEVEL`. |

## Pseudocode

```text
# Python import, simplified from loader.py and __init__.py
import faiss:
    _preload_gpu_libs()                 # dlopen CUDA / cuVS wheels if the marker files exist
    feats = cpu features from numpy   # minus FAISS_DISABLE_CPU_FEATURES
    if FAISS_OPT_LEVEL is set: feats = {FAISS_OPT_LEVEL}
    for level in [AVX512_SPR, AVX512, AVX2, SVE]:
        if level in feats:
            try: from .swigfaiss_<level> import *; loaded = True; break
            except ImportError: continue
    if not loaded: from .swigfaiss import *
    for every class in the module:
        if it is an Index: handle_Index(it)      # replace methods with numpy versions
        if it is an IndexBinary: handle_IndexBinary(it)
    import contrib, class_wrappers, extra_wrappers, gpu_wrappers

# C API call, simplified from Index_c.cpp and macros_impl.h
faiss_Index_search(handle, n, x, k, D, I):
    try:
        cpp = reinterpret_cast<faiss::Index*>(handle)
        cpp.search(n, x, k, D, I)
    except faiss::FaissException e: save(e); return -2
    except std::exception e:      save(e); return -4
    except ...:                   save(unknown); return -1
    return 0

# SWIG method replacement, simplified from class_wrappers.py
handle_Index(cls):
    replace_method(cls, "search", replacement_search)
    replace_method(cls, "add", replacement_add)
    replace_method(cls, "train", replacement_train)
    ...
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `FAISS_OPT_LEVEL` | `loader.py` | Force one SIMD wrapper (`generic`, `avx2`, `avx512`, `avx512_spr`, `sve`). |
| `FAISS_DISABLE_CPU_FEATURES` | `loader.py` | Remove detected features before the choice. |
| `FAISS_ENABLE_PYTHON` | `CMakeLists.txt` | Build the SWIG module (default `ON`). |
| `FAISS_ENABLE_C_API` | `CMakeLists.txt` | Build the C API (default `OFF`). |
| `FAISS_ENABLE_GPU` | `CMakeLists.txt` | Also expose GPU classes in Python and the C API. |
| `numpy` dtype | `class_wrappers.py` | Float32 is required for vectors; uint8 is required for codes. |

## How it connects

- **Downward:** the Python module wraps every class from sections 02–10; the callbacks use `IOWriter` / `IOReader` (10) and `IDSelector` (02); `gpu_wrappers` uses the GPU layer (12).
- **Upward:** the contrib modules and the C API examples are used by tests and benchmarks (13).
- **Sideways:** the loader depends on the SIMD variants built in section 01. The C API mirrors the class hierarchy, so a new index class needs a new `*_c.h` / `*_c.cpp` pair and a line in `c_api/CMakeLists.txt`.

## Not confirmed

- The exact typemaps in `swigfaiss.swig` were not enumerated; the description follows its header comment and the generated Python usage.
- The C API's coverage was read from the file list and a few implementations; some classes may have partial method sets.
- The `contrib` module list follows `contrib/README.md` plus the directory listing; each module's behavior was skimmed, not tested.
- `e_means` and `optimal_kmeans` have their own READMEs; only their role is described here.
