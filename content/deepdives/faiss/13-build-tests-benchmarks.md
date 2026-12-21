# 13. Building, testing and benchmarking

> Scope: `CMakeLists.txt`, `cmake/`, `faiss/CMakeLists.txt`, `faiss/python/CMakeLists.txt`, `c_api/CMakeLists.txt`, `tests/`, `benchs/`, `perf_tests/`, `demos/`, `tutorial/`, `conda/`, `pyproject.toml`, `.github/workflows/`, `.github/actions/`, `INSTALL.md`, `CONTRIBUTING.md`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    SRC["C++ sources in faiss/"] --> LIB["libfaiss (generic)"]
    SRC --> AVX2["libfaiss_avx2"]
    SRC --> AVX512["libfaiss_avx512"]
    SRC --> SPR["libfaiss_avx512_spr"]
    SRC --> SVE["libfaiss_sve"]
    LIB --> SW["swigfaiss targets"]
    AVX2 --> SW
    AVX512 --> SW
    SPR --> SW
    SVE --> SW
    SW --> WHL["Python wheel (scikit-build-core)"]
    LIB --> GT["faiss_test (gtest)"]
    LIB --> CAP["faiss_c (C API)"]
    LIB --> BM["benchs, demos, tutorial"]
    GT --> CT["ctest"]
    WHL --> PY["pytest tests/*.py"]
    BM --> PERF["perf_tests and gpu/perf"]
    CI["GitHub Actions"] --> WHL
    CI --> GT
    CI --> PY
```

FAISS uses CMake for the C++ build and scikit-build-core for the Python wheel. Tests are GoogleTest for C++ and pytest for Python. Benchmarks are separate executables and scripts, built only on demand. CI runs the same commands a user would.

## What this part does

- **Configure**: read `CMakeLists.txt` options to choose SIMD level, GPU, Metal, SVS, C API, Python, tests and extras.
- **Build**: compile the core library once per SIMD level, then the SWIG modules, the C API, tests and examples.
- **Test**: run C++ unit tests through `ctest` and Python tests through `pytest`.
- **Benchmark**: measure speed and accuracy for flat, IVF, PQ, HNSW, GPU and clustering code.

Inputs are the source tree plus a compiler, BLAS, OpenMP and (optionally) CUDA, Metal or SVS. Outputs are libraries, a Python wheel, test results and benchmark reports.

## File map

| Path | What it does |
|---|---|
| `CMakeLists.txt` | Top-level project: version, languages, options, subdirectories. |
| `faiss/CMakeLists.txt` | Core library: source lists, SIMD variants, install rules. |
| `cmake/` | `FindMKL.cmake`, `FindLibAIO.cmake`, `link_to_faiss_lib.cmake`, `faiss-config.cmake.in`, `thirdparty/fetch_rapids.cmake`, `toolchains/riscv64-linux-gnu.cmake`. |
| `faiss/python/CMakeLists.txt` | SWIG targets `swigfaiss`, `swigfaiss_avx2`, `swigfaiss_avx512`, `swigfaiss_avx512_spr`, `swigfaiss_sve` and the callbacks library. |
| `c_api/CMakeLists.txt` | `faiss_c` and its SIMD variants. |
| `pyproject.toml` | scikit-build-core metadata; the wheel build settings (for example `FAISS_OPT_LEVEL=dd`, `FAISS_ENABLE_GPU=OFF` for the CPU wheel). |
| `faiss/python/setup.py` | Stages the Python package from the built SWIG outputs. |
| `INSTALL.md` | Official build instructions: pip/conda install, CMake options, make targets, Python package. |
| `CONTRIBUTING.md` | Coding style, PR process, CLA. |
| `tests/` | C++ gtest files (54 `.cpp`) and Python tests (106 `.py`), plus `common_faiss_tests.py` helpers and `index_io_backward_compatibility/` data. |
| `tests/CMakeLists.txt` | Builds the single `faiss_test` executable and registers it with `gtest_discover_tests`. |
| `benchs/` | C++ and Python benchmarks: `bench_fw/` framework, `bench_all_ivf/`, `bench_polysemous_*.py`, `bench_hnsw.py`, `bench_gpu_*.py`, `distributed_ondisk/`. |
| `perf_tests/` | C++ micro-benchmarks for scalar quantizers and HNSW. |
| `demos/` | Small C++ demos and Python demos of index types and features. |
| `tutorial/` | `tutorial/cpp/` and `tutorial/python/` examples numbered from flat to GPU, PQFastScan and SVS. |
| `conda/` | Conda recipes for `faiss`, `faiss-gpu` and `faiss-gpu-cuvs`. |
| `.github/workflows/` | CI: `build-pull-request.yml`, `build.yml`, `build-pip.yml`, `build-pip-gpu.yml`, `build-release.yml`, `nightly.yml`, `index-io-backward-compatibility.yml`, and others. |
| `.github/actions/build_cmake/` | The reference CMake invocations and dependency versions. |

## How it works, step by step

### 1. Configure

The top-level `CMakeLists.txt` requires CMake 3.24 and C++20, sets the project version (1.16.1), and adds CUDA, HIP or Objective-C++ to the languages only when the matching backend is enabled. Metal is special: on Apple arm64 the option defaults to `ON`, so the file pre-seeds the cache before `project()` to get OBJCXX into the language list.

The main options:

| Option | Default | Effect |
|---|---|---|
| `FAISS_OPT_LEVEL` | `generic` | SIMD level of the default build: `generic`, `avx2`, `avx512`, `avx512_spr`, `sve`, `dd`. |
| `FAISS_ENABLE_GPU` | `ON` | Build the CUDA/HIP backend. |
| `FAISS_ENABLE_CUVS` | `OFF` | Use NVIDIA cuVS where selected. |
| `FAISS_ENABLE_ROCM` | `OFF` | Build for AMD GPUs with HIP. |
| `FAISS_ENABLE_MKL` | `ON` | Look for Intel MKL as the BLAS. |
| `FAISS_ENABLE_PYTHON` | `ON` | Build the SWIG module. |
| `FAISS_ENABLE_C_API` | `OFF` | Build the C API. |
| `FAISS_ENABLE_EXTRAS` | `ON` | Build demos, benchmarks and tutorials. |
| `FAISS_ENABLE_METAL` | Apple arm64 only | Build the Metal backend. |
| `FAISS_ENABLE_SVS` | `OFF` | Build the SVS adapters. |
| `FAISS_ENABLE_DISK_IVF` | `OFF` | Build `IndexIVFRaBitQSSD` (Linux, needs libaio). |
| `FAISS_USE_LTO` | `OFF` | Link-time optimization. |
| `FAISS_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings as errors. |
| `BUILD_TESTING` | from CTest | Build the tests. |

GPU builds need nvcc and the CUDA toolkit; ROCm builds need HIP and hipBLAS and run `gpu/hipify.sh`. cuVS needs RAPIDS packages, SVS needs `libsvs-runtime`, and `FAISS_ENABLE_DISK_IVF` needs libaio. `INSTALL.md` lists the exact conda packages CI uses.

### 2. Build the core library

`faiss/CMakeLists.txt` lists every source and header, then creates several libraries from the same list:

```text
add_library(faiss ${FAISS_SRC})
add_library(faiss_avx2 ${FAISS_SRC})        # + AVX2 SIMD sources
add_library(faiss_avx512 ${FAISS_SRC})      # + AVX2 and AVX512 sources
add_library(faiss_avx512_spr ${FAISS_SRC})  # + AVX512 VPOPCNT and SPR sources
add_library(faiss_sve ${FAISS_SRC})         # + NEON and SVE sources
```

Each variant compiles with its own flags (`-mavx2 -mfma -mf16c -mpopcnt`, `-mavx512f ...`, `-mavx512vnni -mavx512vpopcntdq ...`, or `-march=armv8-a+sve`) and defines the matching `COMPILE_SIMD_*` macros. Variants not selected by `FAISS_OPT_LEVEL` are marked `EXCLUDE_FROM_ALL`, so a plain build compiles only the chosen one. With `FAISS_OPT_LEVEL=dd` the main `faiss` library contains all levels and chooses at runtime (section 01).

The headers are installed with the library. `FAISS_ENABLE_GPU`, `FAISS_ENABLE_SVS` and `FAISS_ENABLE_DISK_IVF` append their headers and sources conditionally.

### 3. Build the bindings, tests and extras

- `faiss/python`: CMake runs SWIG for each SIMD variant and compiles the wrapper with the matching library. `libfaiss_python_callbacks` holds `python_callbacks.cpp` (section 11).
- `c_api`: the same pattern for the C wrappers, only when `FAISS_ENABLE_C_API=ON`.
- `tests`: one `faiss_test` executable from all C++ test files, linked to faiss and gtest, registered with `gtest_discover_tests` so each gtest case becomes a ctest entry.
- `benchs`, `demos`, `tutorial/cpp`: executables marked `EXCLUDE_FROM_ALL`, so they build only when asked for by name.
- `perf_tests` and `faiss/gpu/test`, `faiss/gpu_metal/test`: built when testing is on and the backend exists.

A typical sequence from `INSTALL.md`:

```shell
cmake -B build .
make -C build -j faiss
make -C build -j swigfaiss
(cd build/faiss/python && python setup.py install)
```

### 4. The Python wheel

`pyproject.toml` uses `scikit-build-core`. It declares dependencies (`numpy>=2.0` at build time, `numpy>=1.25` and `packaging` at runtime), takes the version from `CMakeLists.txt` with a regex, and sets the CMake defines for the PyPI CPU wheel:

```text
FAISS_OPT_LEVEL = "dd"
FAISS_ENABLE_GPU = "OFF"
FAISS_ENABLE_PYTHON = "ON"
FAISS_ENABLE_MKL = "OFF"
FAISS_ENABLE_C_API = "OFF"
FAISS_ENABLE_EXTRAS = "OFF"
BUILD_TESTING = "OFF"
BUILD_SHARED_LIBS = "ON"
```

Platform overrides add LTO and dead-code stripping on Linux and macOS. `faiss/python/setup.py` then copies the built `_swigfaiss*.so` modules, the Python sources and `contrib` into the `faiss` package. GPU and cuVS wheels (`pyproject-gpu.toml`, `pyproject-gpu-cuvs.toml`) change these defines and the dependencies.

### 5. Tests

There are two suites:

- **C++**: `tests/*.cpp` with GoogleTest, all linked into `faiss_test`. Files cover the low-level building blocks (`test_heap.cpp`, `test_hamming.cpp`, `test_partitioning.cpp`, `test_simdlib.cpp`, `test_distances_simd.cpp`), indexes (`test_ivf_index.cpp`, `test_hnsw.cpp`, `test_fast_scan*.cpp`, `test_graph_based.cpp`, `test_pq_encoding.cpp`, `test_rabitq_*.cpp`), I/O (`test_io_corrupted.cpp`, `test_mmap.py`'s C++ counterparts), the factory and cloning, and the new algorithms (`test_deterministic_nndescent.py`, `test_pipnn.cpp`, `test_super_kmeans_foundations.cpp`). `misc/test_blas.cpp` checks the BLAS configuration.
- **Python**: `tests/*.py` with pytest, using `common_faiss_tests.py` (for example `Randu10k`, which builds random unitary data and ground truth) and `unittest`. These test the bindings, the factory, I/O round trips, GPU classes, contrib modules, clustering, and the Python-only algorithms.

The `index_io_backward_compatibility/` folder stores old index files so that new code can still read them. The CI workflow `index-io-backward-compatibility.yml` runs that check.

Run them with:

```shell
ctest --test-dir build          # C++ tests
pytest tests                   # Python tests
```

### 6. Benchmarks

Benchmarks are organized by purpose:

| Folder | Examples | Measures |
|---|---|---|
| `benchs/bench_fw/` | `benchmark.py`, `benchmark_io.py`, `optimize.py`, `descriptors.py` | A framework: index descriptors, I/O, parameter optimization. |
| `benchs/bench_all_ivf/` | `bench_all_ivf.py`, `make_groundtruth.py`, `parse_bench_all_ivf.py` | Full IVF comparison on big datasets. |
| `benchs/` root | `bench_polysemous_sift1m.py`, `bench_hnsw.py`, `bench_gpu_sift1m.py`, `bench_pq_tables.py`, `bench_ivf_fastscan.py` | One question per script (from the polysemous-codes and billion-scale GPU papers). |
| `benchs/distributed_ondisk/` | `merge_to_ondisk.py`, `search_server.py`, `run_on_cluster.bash` | Distributed on-disk search. |
| `benchs/avx512_result_handlers/` | result handler variants | SIMD-specific handler cost. |
| `perf_tests/` | `bench_scalar_quantizer_*.cpp`, `bench_hnsw.py`, `bench_no_multithreading_rcq_search.cpp` | Micro-benchmarks without the test framework. |
| `faiss/gpu/perf/` | `PerfFlat.cu`, `PerfIVFFlat.cu`, `PerfIVFPQ.cu`, `PerfSelect.cu`, `PerfClustering.cpp` | GPU kernel and pipeline speed. |

Most benchmarks need external datasets (SIFT1M, Deep1B, ...) and print accuracy at a given speed, not just timing.

### 7. Demos and tutorials

`demos/` has small C++ programs (`demo_ivfpq_indexing.cpp`, `demo_sift1M.cpp`, `demo_residual_quantizer.cpp`, `demo_nndescent.cpp`, ...) and Python demos (`demo_auto_tune.py`, `demo_client_server_ivf.py`, `demo_ondisk_ivf.py`, `demo_qinco.py`, `demo_e_means*.py`). `tutorial/cpp/` and `tutorial/python/` are numbered lessons: flat, IVF-flat, IVF-PQ, GPU, multiple GPUs, HNSW, PQFastScan, PQFastScan with refine, refine comparison, SVS.

### 8. Conda and CI

`conda/` has recipes for the three packages (`faiss`, `faiss-gpu`, `faiss-gpu-cuvs`) with a shared `conda_build_config.yaml`. CI is in `.github/workflows/`, with reusable build steps in `.github/actions/build_cmake/` and `.github/actions/build_conda/`. `INSTALL.md` calls the workflows the reference for how FAISS is built, because the exact dependency versions live there and change often.

The CI shape, at the level `INSTALL.md` describes:

```mermaid
sequenceDiagram
    participant D as developer
    participant G as GitHub Actions
    participant B as CMake build
    participant T as ctest
    participant P as pytest
    participant W as wheel
    D->>G: push or pull request
    G->>B: configure with matrix options
    B->>B: compile faiss, swigfaiss, tests
    B->>T: run the C++ tests
    T-->>G: results
    G->>P: run the Python tests
    P-->>G: results
    G->>W: build and test the wheel
    W-->>D: green or failed checks
```

## Key data structures

There are no runtime data structures here; the important "structures" are the build graph and the test layout.

| Name | Where | Meaning |
|---|---|---|
| `FAISS_SRC`, `FAISS_HEADERS` | `faiss/CMakeLists.txt` | Every compiled source and installed header. |
| `FAISS_SIMD_AVX2_SRC`, `FAISS_SIMD_AVX512_SRC`, `FAISS_SIMD_AVX512_SPR_SRC`, `FAISS_SIMD_NEON_SRC`, `FAISS_SIMD_SVE_SRC` | `faiss/CMakeLists.txt` | Per-level SIMD sources added to each variant. |
| `FAISS_TEST_SRC` | `tests/CMakeLists.txt` | All C++ test files linked into `faiss_test`. |
| `FAISS_C_SRC` | `c_api/CMakeLists.txt` | All C API wrapper files. |
| `tool.scikit-build.cmake.define` | `pyproject.toml` | The CMake settings used for the wheel. |

## Pseudocode

```text
# What the build system does, simplified
configure:
    read options (SIMD level, GPU, Metal, SVS, C API, Python, tests, extras)
    check dependencies for each enabled backend
    for each x86/ARM SIMD level:
        declare a library from all sources + that level's SIMD sources
        if level != FAISS_OPT_LEVEL: mark it EXCLUDE_FROM_ALL
    if Python: declare one SWIG module per SIMD level
    if tests:  declare faiss_test and register each gtest case with ctest

build(target):
    if target == "faiss":     compile the default SIMD library
    if target == "swigfaiss": compile the SWIG wrapper and link the matching library
    if target == "test":      compile faiss_test and run ctest
    if target == "bench":     compile the requested benchmark executable

# CI, simplified from .github/workflows/build-pull-request.yml
ci:
    install dependencies (conda or apt)
    cmake -B build with the matrix options   # opt level, GPU on/off, backend
    make -C build -j
    ctest --test-dir build
    pytest tests
    if pip job: build the wheel and run the wheel tests
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `FAISS_OPT_LEVEL` | `CMakeLists.txt` | `generic`, `avx2`, `avx512`, `avx512_spr`, `sve` or `dd`. |
| `FAISS_ENABLE_GPU`, `FAISS_ENABLE_CUVS`, `FAISS_ENABLE_ROCM` | `CMakeLists.txt` | GPU backend selection. |
| `FAISS_ENABLE_METAL` | `CMakeLists.txt` | Metal backend (Apple arm64). |
| `FAISS_ENABLE_SVS`, `FAISS_SVS_RUNTIME_VERSION` | `CMakeLists.txt` | SVS adapters and runtime version. |
| `FAISS_ENABLE_DISK_IVF` | `CMakeLists.txt` | Disk-backed RaBitQ IVF (Linux). |
| `FAISS_ENABLE_PYTHON`, `Python_EXECUTABLE` | `CMakeLists.txt` | Python bindings and the interpreter used. |
| `FAISS_ENABLE_C_API` | `CMakeLists.txt` | C API. |
| `FAISS_ENABLE_EXTRAS` | `CMakeLists.txt` | Demos, benchmarks, tutorials. |
| `FAISS_ENABLE_MKL`, `BLA_VENDOR`, `MKL_LIBRARIES` | `CMakeLists.txt` | BLAS choice. |
| `FAISS_USE_LTO`, `FAISS_WARNINGS_AS_ERRORS` | `CMakeLists.txt` | Optimization and strictness. |
| `BUILD_TESTING`, `BUILD_SHARED_LIBS` | `CMakeLists.txt` | Tests and shared/static library. |
| `CUDAToolkit_ROOT`, `CMAKE_CUDA_ARCHITECTURES`, `CMAKE_HIP_ARCHITECTURES` | `CMakeLists.txt` | GPU toolchain and targets. |
| `CMAKE_BUILD_TYPE` | CMake | `Release` for normal use, `Debug` for symbols. |

## How it connects

- **Downward:** the build compiles every subsystem in sections 01–12, and the tests exercise them.
- **Upward:** `INSTALL.md`, `README.md` and the wiki describe the same options; the `pyproject.toml` wheel is what `pip install faiss-cpu` produces.
- **Sideways:** the CI workflows pin dependency versions, so the build options here and the versions in `.github/actions/build_cmake` must agree. The `dd` default for PyPI wheels is why `loader.py` (section 11) exists.

## Not confirmed

- The full CI matrix was read from the workflow file names and `INSTALL.md`; individual job definitions were not traced.
- The exact set of benchmark scripts and what each one needs was read from the directory listing and `benchs/README.md`; none were run.
- Test counts (54 C++ files, 106 Python files) are file counts at this commit, not the number of test cases.
- The conda recipes were listed but not read in detail.
