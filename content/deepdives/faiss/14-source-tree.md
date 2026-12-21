# 14. The full FAISS source tree

> Source: FAISS commit e280b7c. Counts are source files and lines, measured with find and wc.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §05` means section 05 of this guide explains that part in depth.
- `[N files, L lines]` gives the source files directly in that folder and their total lines (`.cpp`, `.h`, `.cu`, `.cuh`, `.py`, `.swig`, `.mm`, `.metal`, `.c`).
- Big folders show their subfolders by role, not every file. The per-section file maps (sections 01–13) list individual files.
- Read top to bottom: the library first, then bindings, helpers, tests and tooling.

## Repository top level

The `faiss/` package holds about 235,500 source lines at this commit.

```text
faiss/  (repo root, commit e280b7c, version 1.16.1)
├── faiss/                    # the C++ library  [~235.5k lines]
│   ├── Index.*               # Index, IndexBinary base classes, search parameters  → §02
│   ├── MetricType.h          # metrics and metric helpers  → §02
│   ├── IndexFlat.*           # exact flat L2/IP index  → §03
│   ├── IndexFlatCodes.*      # flat storage for encoded vectors  → §03
│   ├── IndexPreTransform.*   # apply transforms before a sub-index  → §03
│   ├── IndexIDMap.*          # add explicit ids  → §03
│   ├── IndexRefine.*         # refine coarse results with another index  → §03
│   ├── IndexShards.*         # split across sub-indexes  → §03
│   ├── IndexReplicas.*       # copy to sub-indexes  → §03
│   ├── IndexShardsIVF.*      # shared IVF quantizer, sharded lists  → §07
│   ├── ThreadedIndex.h       # thread-safe base for shards/replicas  → §03
│   ├── Index2Layer.*         # IVF1 + PQ storage  → §07
│   ├── VectorTransform.*     # PCA, OPQ, random rotation, normalization  → §03
│   ├── ProductQuantizer.*    # product quantizer  → §04
│   ├── ScalarQuantizer.*     # scalar quantizers (8/6/4/1 bit, fp16, bf16)  → §04
│   ├── AdditiveQuantizer.*   # additive quantization base  → §04
│   ├── ResidualQuantizer.*   # residual quantizer  → §04
│   ├── LocalSearchQuantizer.* # LSQ  → §04
│   ├── ProductAdditiveQuantizer.* # PRQ  → §04
│   ├── RaBitQuantizer.*, RaBitQUtils.* # RaBitQ  → §04
│   ├── IndexPQ.*, IndexPQFastScan.* # PQ indexes  → §04
│   ├── IndexScalarQuantizer.*, IndexSQFastScan.* # SQ indexes  → §04
│   ├── IndexAdditiveQuantizer*, IndexRaBitQ* # AQ and RaBitQ indexes  → §04
│   ├── IndexFastScan.*       # fast-scan base class  → §04
│   ├── Clustering.*          # k-means training  → §05
│   ├── SuperKMeans.*         # fast k-means  → §05
│   ├── Emeans.*              # mini-batch k-means  → §05
│   ├── AutoTune.*            # parameter search  → §05
│   ├── MatrixStats.*         # distance statistics  → §05
│   ├── invlists/             # inverted list storage  → §06
│   ├── IndexIVF.*            # IVF base  → §07
│   ├── IndexIVFFlat.*        # IVF with flat codes  → §07
│   ├── IndexIVFPQ.*, IndexIVFPQR.* # IVF with PQ / PQ + refine  → §07
│   ├── IndexIVFScalarQuantizer.* # IVF with SQ  → §07
│   ├── IndexIVFAdditiveQuantizer* # IVF with AQ  → §07
│   ├── IndexIVFFastScan.*, IndexIVFPQFastScan.*, IndexIVFSQFastScan.* # fast-scan IVF  → §07
│   ├── IndexIVFRaBitQ*, IndexIVFEDEN.* # RaBitQ and EDEN IVF variants  → §07
│   ├── IndexIVFSpectralHash.* # spectral hashing IVF  → §07
│   ├── IndexIVFIndependentQuantizer.* # separate quantizer for IVF  → §07
│   ├── IndexIVFFlatPanorama.* # Panorama-layout IVF flat  → §07
│   ├── IVFlib.*             # helpers on an IVF index  → §07
│   ├── IndexHNSW.*           # HNSW graph index  → §08
│   ├── IndexBinaryHNSW.*     # HNSW over binary codes  → §08
│   ├── IndexLSH.*            # sign random projection  → §09
│   ├── IndexNSG.*            # NSG graph  → §09
│   ├── IndexNNDescent.*      # NN-descent graph  → §09
│   ├── IndexPiPNN.*          # partition-based graph  → §09
│   ├── IndexBinaryHash.*     # binary hashing  → §09
│   ├── IndexLattice.*        # Zn lattice codec  → §09
│   ├── IndexRowwiseMinMax.*  # row scaling codec  → §09
│   ├── IndexNeuralNetCodec.* # neural codec / QINCo  → §09
│   ├── IndexEDEN.*          # EDEN scalar code  → §09
│   ├── IndexBinary*.         # binary index base, flat, IVF, from float  → §03, §07
│   ├── index_factory.*      # parse a factory string  → §10
│   ├── factory_tools.*      # reverse factory string  → §10
│   ├── clone_index.*        # deep copy any index  → §10
│   ├── index_io.h           # read/write API and flags  → §10
│   ├── build.*              # has_omp()  → §10
│   ├── impl/                # internals  [~67.8k lines]
│   │   ├── distances, DistanceComputer.*, AuxIndexStructures.* # search machinery  → §02
│   │   ├── IDSelector.*, ResultHandler.*, VisitedTable.* # filters and results  → §02
│   │   ├── HNSW.*, hnsw/     # HNSW internals  → §08
│   │   ├── fast_scan/       # fast-scan kernels and result handlers  → §04
│   │   ├── pq_code_distance/ # PQ distance kernels  → §04
│   │   ├── scalar_quantizer/ # SQ codecs, scanners, AVX2/AVX512/NEON variants  → §04
│   │   ├── simdlib/         # portable SIMD abstraction  → §01
│   │   ├── simd_dispatch.h, platform_macros.h # SIMD selection macros  → §01
│   │   ├── index_read.cpp, index_write.cpp, io.*, io_macros.h # serialization  → §10
│   │   ├── NSG.*, NNDescent.*, nndescent/, PiPNN.*, pipnn/, DeterministicNNDescent.* # graph builders  → §09
│   │   ├── GraphSinkRepair.h # shared sink repair  → §08, §09
│   │   ├── lattice_Zn.*     # lattice codec  → §09
│   │   ├── EDENQuantizer.h  # EDEN quantizer  → §09
│   │   ├── Panorama.*, PanoramaStats.* # Panorama layout  → §07
│   │   ├── InvertedListScannerStats.h # scanner counters  → §07
│   │   ├── CodePacker*, expanded_scanners.h # IVF code layout  → §06, §07
│   │   ├── ClusteringHelpers.*, ClusteringInitialization.*, kmeans1d.* # clustering internals  → §05
│   │   ├── optimal_kmeans/  # optimal k-means core  → §05
│   │   ├── approx_topk/, approx_topk_hamming # top-k approximations  → §02
│   │   ├── binary_hamming/  # binary distance dispatch  → §02
│   │   ├── polysemous_training/ # PQ polysemous training  → §04
│   │   ├── mapped_io.*, zerocopy_io.*, svs_io.* # mmap and zero-copy I/O  → §06, §12
│   │   ├── FaissAssert.h, FaissException.* # assertions and exceptions  → §01
│   │   ├── ThreadedIndex.h, maybe_owned_vector.h # small helpers  → §01
│   │   └── PdxLayout.*      # permutation layout helper  → §09
│   ├── utils/               # public utilities  [~26.3k lines]
│   │   ├── distances.*, distances_simd.cpp, distances_dispatch.h # L2/IP kernels  → §02
│   │   ├── simd_impl/       # per-ISA distance, partition, RaBitQ, SuperKMeans kernels  → §01, §02
│   │   ├── distances_fused/ # fused distance + top-k  → §02
│   │   ├── hamming.*, hamming_distance/ # binary distances  → §02
│   │   ├── Heap.*, ordered_key_value.h # heaps  → §01
│   │   ├── partitioning.*  # partition by threshold  → §02
│   │   ├── sorting.*       # argmin/argmax, merge  → §01
│   │   ├── random.*        # random data and rotations  → §05
│   │   ├── transpose/      # matrix transpose kernels  → §01
│   │   ├── quantize_lut.*  # PQ lookup table quantization  → §04
│   │   ├── fp16*.h, bf16.h, popcount.h, prefetch.h # low-level helpers  → §01
│   │   ├── simd_levels.*, simd_impl/ # runtime SIMD level  → §01
│   │   ├── WorkerThread.*  # thread pool  → §01
│   │   ├── NeuralNet.*     # MLP for the neural codec  → §09
│   │   └── AlignedTable.h, utils.* # alignment and misc  → §01
│   ├── cppcontrib/          # special codecs  [~11.3k lines]  → §04
│   ├── python/              # SWIG bindings and numpy wrappers  [~6.3k lines]  → §11
│   ├── gpu/                 # CUDA/HIP backend  [~60.6k lines]  → §12
│   ├── gpu_metal/           # Apple Metal backend  [~12.2k lines]  → §12
│   ├── svs/                 # Intel SVS adapters  [~2.4k lines]  → §12
│   └── docs/                # doxygen input files
├── c_api/                   # C API  [~7.1k lines]  → §11
│   ├── gpu/                 # GPU resources and cloners
│   ├── impl/                # auxiliary structures, I/O
│   ├── invlists/            # DirectMap
│   └── utils/               # distances, misc
├── contrib/                 # Python helper modules  [~24.6k lines]
│   ├── torch_utils.py, torch/ # PyTorch interoperability  → §11
│   ├── ivf_tools.py, inspect_tools.py, ondisk.py, evaluation.py, exhaustive_search.py #  → §11
│   ├── e_means/             # mini-batch k-means (numpy, torch, Triton, CUTE)  → §05, §11
│   └── optimal_kmeans/      # optimal k-means variants  → §05, §11
├── tests/                   # gtest C++ tests and pytest tests  [~59.8k lines]  → §13
│   └── index_io_backward_compatibility/ # old index files for the I/O check
├── benchs/                  # benchmarks  [~21k lines]  → §13
│   ├── bench_fw/            # benchmark framework
│   ├── bench_all_ivf/       # full IVF comparison pipeline
│   ├── distributed_ondisk/  # distributed on-disk search
│   └── avx512_result_handlers/ # result handler variants
├── demos/                   # small C++ and Python demos  [~5.1k lines]  → §13
├── tutorial/                # numbered cpp/ and python/ lessons  [~1.5k lines]  → §13
├── perf_tests/              # C++ micro-benchmarks  [631 lines]  → §13
├── conda/                   # conda recipes: faiss, faiss-gpu, faiss-gpu-cuvs  → §13
├── cmake/                   # FindMKL, FindLibAIO, link_to_faiss_lib, faiss-config, toolchains/  → §13
├── .github/                 # CI workflows and build actions  → §13
├── misc/                    # test_blas.cpp
├── CMakeLists.txt           # top-level build  → §13
├── pyproject.toml           # wheel build (scikit-build-core)  → §13
├── pyproject-gpu.toml, pyproject-gpu-cuvs.toml # GPU wheel variants  → §13
├── INSTALL.md               # build and install instructions  → §13
├── CONTRIBUTING.md          # style and PR rules  → §13
├── README.md, CHANGELOG.md, CODE_OF_CONDUCT.md
├── LICENSE, THIRD_PARTY_NOTICES # MIT and third-party licenses
├── Doxyfile                 # doxygen config
└── AGENTS.md                # notes for coding agents (content, not runtime)
```

## The faiss/ package, folder by folder

Sorted in the reading order of this guide.

| Folder | Lines (all levels) | What it does | Section |
|---|---:|---|---|
| `impl/` + `utils/` | ~94k | SIMD abstraction, distances, heaps, result handlers, scanners | §01, §02 |
| top level `Index*.h/.cpp` | ~44k | Index classes: flat, wrappers, codecs, IVF, HNSW, other families | §02, §03, §04, §07, §08, §09 |
| `impl/` distance and HNSW folders | part of above | `hnsw/`, `pq_code_distance/`, `scalar_quantizer/`, `fast_scan/` | §04, §08 |
| `Clustering.*`, `SuperKMeans.*`, `Emeans.*` | part of top level | Training and k-means | §05 |
| `invlists/` | ~4.7k | Inverted list storage, direct map, on-disk lists | §06 |
| `cppcontrib/` | ~11.3k | Specialized codecs (SIMD-friendly layouts) | §04 |
| `python/` | ~6.3k | SWIG bindings, loader, wrappers | §11 |
| `gpu/` | ~60.6k | CUDA/HIP backend | §12 |
| `gpu_metal/` | ~12.2k | Metal backend for Apple Silicon | §12 |
| `svs/` | ~2.4k | Intel SVS adapters | §12 |

## Counts by area

| Area | Files | Lines |
|---|---:|---:|
| `faiss/` package (all backends and bindings) | — | ~235,500 |
| `faiss/gpu/` | CUDA/HIP sources and headers | ~60,600 |
| `faiss/impl/` | 88 direct, more in subfolders | ~67,800 |
| `faiss/utils/` | 38 direct, more in subfolders | ~26,300 |
| `c_api/` | 47 direct, more in subfolders | ~7,100 |
| `contrib/` | 14 direct, more in subfolders | ~24,600 |
| `tests/` | 54 C++ + 106 Python + data | ~59,800 |
| `benchs/` | 49 direct, more in subfolders | ~21,000 |

## Not confirmed

- Counts are source-file line counts at this commit, not logical code size; generated or data files are excluded.
- The `faiss/docs/` folder contents are doxygen inputs and were not read.
- The exact split of lines between top-level `faiss/` files and its subfolders overlaps, because the top-level count only includes files directly in `faiss/`.
