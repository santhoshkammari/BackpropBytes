# FAISS from its source code

FAISS (Facebook AI Similarity Search) is a C++ library for similarity search and clustering of dense vectors, with Python, C and GPU bindings. This guide walks the whole repository at commit `e280b7c` (version 1.16.1), one subsystem per section, reading the code rather than the docs.

## The big ideas

1. **Everything is an `Index`.** One abstract class (`faiss/Index.h`) defines `add`, `search`, `train`, `reset`, `reconstruct` and a few dozen more methods. Flat search, IVF, HNSW, LSH, binary indexes, shards and replicas all implement the same interface. Wrappers (`IndexPreTransform`, `IndexIDMap`, `IndexRefine`, `IndexShards`) hold another index and modify its behavior.

2. **Two families of acceleration.** Quantization compresses vectors so more of them fit in memory and a distance is cheaper (PQ, SQ, additive quantizers, RaBitQ, fast scan). Index structures reduce the number of vectors examined (inverted lists in IVF, graphs in HNSW, hashing in LSH). Most real indexes combine both: an IVF-PQ index is a coarse partition plus a compressed code per vector.

3. **One portable core, many SIMD versions of it.** Distance kernels exist once in portable C++, then again for AVX2, AVX-512, AVX-512 with Sapphire Rapids extensions, NEON, SVE and RISC-V. The build can produce one library per level, or one `dd` (dynamic dispatch) library that picks the best level at runtime. → §01

4. **Search results are collected by handlers.** A distance kernel does not write to `distances` / `labels` directly. It feeds a result handler that keeps a heap of the top-k, a single best, a reservoir, or everything within a radius. The same handlers serve flat, IVF and graph search. → §02

5. **Storage is pluggable underneath IVF.** `InvertedLists` is an interface: in-memory arrays, blocks, on-disk mmap, RaBitQ on SSD. The IVF index logic does not know where the lists live. → §06

6. **The Python module is generated and chosen at import.** SWIG wraps the C++ classes; several compiled variants exist; `loader.py` imports the best one for the current CPU. → §11

7. **Serialization is a tagged object tree.** Each class writes a four-character tag and then its fields, parent fields first. Readers dispatch on the tag. → §10

8. **The GPU backend mirrors the CPU hierarchy.** `GpuIndex` mirrors `Index`, `GpuResources` owns streams and memory, and a cloner moves indexes between CPU and GPU. → §12

## System diagram

```mermaid
flowchart TD
    USER["user code: C++, Python, C"]
    USER --> WRAP["wrappers: PreTransform, IDMap, Refine, Shards, Replicas"]
    WRAP --> IDX["Index: add, search, train, reconstruct"]
    IDX --> FLAT["flat: exact scan"]
    IDX --> IVF["IVF: coarse quantizer + inverted lists"]
    IDX --> GRAPH["HNSW, NSG, NNDescent, PiPNN"]
    IDX --> HASH["LSH, binary hash"]
    IDX --> CODEC["codec indexes: PQ, SQ, AQ, RaBitQ, lattice, EDEN"]
    IVF --> QUANT["quantizers and codecs"]
    CODEC --> QUANT
    IVF --> IL["InvertedLists: memory, block, on-disk"]
    GRAPH --> FLAT
    FLAT --> UTIL["utils: distances, heaps, partitioning, SIMD"]
    IVF --> UTIL
    QUANT --> UTIL
    IDX --> IO["factory, clone, index_io"]
    IDX --> HW["GPU, Metal, SVS backends"]
    UTIL --> SIMD["AVX2, AVX-512, SPR, NEON, SVE, RVV or scalar"]
```

## Life of one request

A call to `index.search(xq, k)` on a trained IVF index:

1. **Argument handling.** The Python wrapper converts numpy arrays to pointers (§11). `Index::search` may widen fp16 queries to fp32 in `search_ex`.
2. **Coarse quantization.** `IndexIVF::search` asks the coarse quantizer for the `nprobe` nearest lists of each query, plus their distances. The default `nprobe` is 1.
3. **List scan.** For each query and each probed list, a scanner is created (`get_InvertedListScanner`), the query is set, and the list's codes are scanned. If `by_residual` is true (the default), codes encode the residual `x - centroid`, and the scanner adds the coarse distance back.
4. **Result collection.** Each candidate (distance, id) goes through the top-k heap, optionally filtered by an `IDSelector` (§02).
5. **Output.** The heap is sorted into the `distances` and `labels` arrays, one row per query.

On a graph index the same request becomes a walk: descend from the entry point through upper levels, then beam-search level 0 with `efSearch` candidates, using a `DistanceComputer` for distances and a `VisitedTable` to avoid repeats (§08).

## One main-loop step

```text
# one query through an IVF list scan, simplified (see §07)
scan_one_query(q, xq, k, nprobe):
    keys, coarse_dis = quantizer.search(xq, nprobe)   # nprobe list ids + distances
    heap = empty max-heap of size k                     # CMax for L2, CMin for IP
    scanner = get_InvertedListScanner(store_pairs, sel, params)
    scanner.set_query(xq)
    for j in 0 .. nprobe-1:
        list = keys[j]
        if invlists.list_size(list) == 0: continue
        scanner.set_list(list, coarse_dis[j])
        codes = invlists.get_codes(list)                # may mmap, read disk, or point to memory
        ids   = invlists.get_ids(list)
        for i in 0 .. list_size-1:
            if sel is not None and not sel.is_member(ids[i]): continue
            d = scanner.distance_to_code(codes + i * code_size)
            if heap.is_worse_than(d):
                heap.replace_top(d, ids[i])
        invlists.release_codes(list, codes)
    return sorted(heap)
```

## Section map

| Section | Subsystem | Read it if you want to know... |
|---|---|---|
| §01 | Core utilities and SIMD | How distances, heaps, partitioning and the SIMD abstraction work. |
| §02 | Search machinery | What an `Index` is, how results are collected and filtered. |
| §03 | Flat and composite indexes | The exact baseline and the wrappers around indexes. |
| §04 | Quantizers and codecs | How PQ, SQ, additive quantizers, RaBitQ and fast scan encode vectors. |
| §05 | Clustering and training | How k-means train codebooks and coarse quantizers. |
| §06 | Inverted lists | How IVF list storage, direct maps and on-disk lists work. |
| §07 | IVF indexes | Coarse quantization, residual encoding, scanners and all IVF variants. |
| §08 | HNSW | The layered graph: build, search, parameters. |
| §09 | Other index families | LSH, NSG, NNDescent, PiPNN, binary hash, lattice, neural codec, EDEN. |
| §10 | Factory, clone, I/O | How strings build indexes and how indexes are copied and saved. |
| §11 | Python, C API, contrib | The bindings and the helper modules. |
| §12 | Hardware backends | CUDA/HIP GPU, Metal and SVS. |
| §13 | Build, tests, benchmarks | CMake options, test suites, benchmark scripts. |
| §14 | Source tree | Every important folder and file with its section. |

## Facts older posts get wrong

- **"FAISS is IVF-PQ."** IVF-PQ is its most famous index, not its scope. The tree also has exact flat indexes, HNSW, NSG, NNDescent, PiPNN, LSH, binary hash indexes, lattice and neural codecs, shards and replicas. → §03, §08, §09
- **"Search is exact."** On IVF and graph indexes it is approximate. `IndexIVF` defaults to `nprobe = 1`, so only one list per query is scanned unless you raise it. → §07, §08
- **"There is one Python binary."** Up to five SWIG extension variants are built (generic, AVX2, AVX-512, AVX-512 SPR, SVE), and `loader.py` chooses at import time based on CPU features or `FAISS_OPT_LEVEL`. → §01, §11
- **"Saved indexes are raw structs."** The file is a tree of fourcc-tagged objects, parent fields first, with per-class tags. The reader also has loop and allocation limits for untrusted files. → §10
- **"The GPU code is a separate project."** It lives in the same tree and mirrors the CPU class hierarchy (`GpuIndex` / `Index`, `GpuResources`, IVF list implementations), with a cloner to move indexes across. → §12
- **"`index_factory` returns one class."** It returns a tree: transforms wrapped in `IndexPreTransform`, codecs inside IVF, and ID/refine wrappers outside. → §10

## Glossary

| Term | Meaning |
|---|---|
| **vector / embedding** | A fixed-length array of floats that represents an item. |
| **d** | Dimension of the vectors. |
| **ntotal** | Number of vectors stored in an index. |
| **k** | Number of nearest neighbors requested. |
| **nq / nprobe** | Number of queries / number of IVF lists probed per query. |
| **flat index** | An index that compares the query with every stored vector. Exact but slow. |
| **coarse quantizer** | The small index that assigns a vector to an IVF list (its centroid). |
| **inverted list** | The storage for one IVF cell: ids and codes of the vectors assigned to it. |
| **residual** | `x - centroid`, what is encoded when `by_residual` is true. |
| **PQ** | Product quantizer: split a vector into sub-vectors and encode each with its own codebook. |
| **SQ** | Scalar quantizer: encode each component independently (8, 6, 4 or 1 bit, fp16, bf16). |
| **AQ / RQ / LSQ / PRQ** | Additive quantizers: a code is a sum of codewords, from one or more codebooks. |
| **RaBitQ** | A 1-bit-per-dimension randomized quantizer with a rotation. |
| **fast scan** | A layout and kernel that compares 32 codes at once with SIMD lookup tables. |
| **HNSW** | Hierarchical Navigable Small World: a multi-level proximity graph. |
| **nprobe / efSearch / efConstruction** | Search effort for IVF / HNSW search / HNSW build. |
| **fourcc** | The four-character class tag in the serialized format. |
| **SIMD level** | Which instruction set a kernel uses: NONE, AVX2, AVX-512, AVX-512 SPR, NEON, SVE, RVV. |
| **dd** | Dynamic dispatch build: all SIMD levels in one library, chosen at runtime. |
