# 10. Factory strings, cloning and serialization

> Scope: `faiss/index_factory.*`, `faiss/factory_tools.*`, `faiss/clone_index.*`, `faiss/index_io.h`, `faiss/impl/index_read.cpp`, `faiss/impl/index_read_utils.h`, `faiss/impl/index_write.cpp`, `faiss/impl/io.h` / `io.cpp`, `faiss/impl/io_macros.h`, `faiss/build.*`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    S["string: OPQ16,IVF4096,PQ64"] --> F["index_factory(d, s, metric)"]
    F --> P["parse transform prefix"]
    P --> PT["IndexPreTransform chain"]
    F --> IV["IVF4096"]
    IV --> CQ["coarse quantizer: Flat by default"]
    IV --> CO["codec: PQ64"]
    PT --> IV
    IV --> IDX["IndexIVFPQ"]
    IDX --> W["write_index fname"]
    W --> IO["IOWriter: FileIOWriter or VectorIOWriter"]
    IO --> H["fourcc per class, parent fields first"]
    H --> R["read_index fname"]
    R --> RD["IOReader and fourcc dispatch"]
    RD --> IDX2["IndexIVFPQ"]
    IDX --> CL["clone_index"]
    CL --> IDX3["deep copy"]
```

FAISS indexes are built, copied and saved in three independent ways. A factory string describes an index in one line of text. `clone_index` copies an index in memory. `write_index` / `read_index` move it to disk. All three must know every index class, and all three are kept in sync by the same pattern: a long chain of type tests.

## What this part does

- **Factory** (`index_factory.h`, `index_factory.cpp`): parse a compact description such as `IVF256,PQ8` or `OPQ16,IVF4096,PQ64x4` and return a new `Index*`. `index_binary_factory` does the same for binary indexes.
- **Reverse factory** (`factory_tools.h`): `reverse_index_factory(index)` prints a description for an existing index, used in diagnostics and tests.
- **Cloning** (`clone_index.h` / `.cpp`): `clone_index(const Index*)` returns a deep copy, through a `Cloner` visitor with a `TRYCLONE` macro per class.
- **Serialization** (`index_io.h`, `impl/index_read.cpp`, `impl/index_write.cpp`): `write_index`, `read_index`, plus dedicated functions for `VectorTransform`, `ProductQuantizer` and `InvertedLists`. The format is a sequence of four-character class tags and raw fields.
- **I/O abstraction** (`impl/io.h`): `IOReader` / `IOWriter` with `FileIOReader`, `FileIOWriter`, `VectorIOReader`, `VectorIOWriter`. Serialization never assumes a real file, so it works on pipes and in-memory buffers.
- **I/O macros** (`impl/io_macros.h`): `READ1`, `READVECTOR`, `WRITE1`, `WRITEVECTOR`, each checking the transfer count and reporting the file name on error.
- **`build.h` / `build.cpp`**: `has_omp()` detects at runtime whether the library was compiled with OpenMP.

## File map

| Path | What it does |
|---|---|
| `index_factory.h` / `.cpp` | `index_factory`, `index_binary_factory`, `index_factory_verbose`; regex parsing of every component. |
| `factory_tools.h` / `.cpp` | `reverse_index_factory` for float and binary indexes. |
| `clone_index.h` / `.cpp` | `clone_index` and the `Cloner` class. |
| `index_io.h` | Public read/write API and the `IO_FLAG_*` constants. |
| `impl/io.h` / `io.cpp` | Reader/writer interfaces and the four concrete classes. |
| `impl/io_macros.h` | Checked read/write macros, `READVECTOR`, `WRITEVECTOR`. |
| `impl/index_write.cpp` | One `write_*` function per class, and the fourcc tags. |
| `impl/index_read.cpp` | One `read_*` function per class, and the fourcc dispatch. |
| `impl/index_read_utils.h` | Shared helpers for the read path. |
| `build.h` / `build.cpp` | `has_omp()`. |

## How it works, step by step

### 1. The factory grammar

A description is a comma-separated sequence. The parser handles it from left to right:

- **Transforms first.** While the first token names a `VectorTransform` (`PCA`, `OPQ`, `RR`, `LTR`, `ITQ`, `NormalizationTransform`, ...), it builds the transform and continues with the rest. Each transform changes `d` to its `d_out`. At the end the remaining sub-index is wrapped in an `IndexPreTransform` with the transforms in order.
- **Parentheses group sub-indexes.** `(IVF256,Flat)` becomes `Index0`, and the outer description can refer to it. This is how composite strings are written, for example `IDMap2,(IVF4096,PQ32)` or `Refine(IVF4096,PQ32),Flat`.
- **IVF.** `IVF<nlist>` creates an `IndexIVF` variant. The default coarse quantizer is `IndexFlat` (of the right metric). A following token can be a quantizer description, then a codec token (`Flat`, `PQ<M>x<nbits>`, `SQ8`, `RQ...`, `LSQ...`, `RaBitQ...`, `EDEN...`). `fix_ivf_fields` sets `quantizer_trains_alone` from the quantizer type: 0 for flat, 1 for `MultiIndexQuantizer`/`ResidualCoarseQuantizer`, 2 for HNSW-flat and complicated quantizers.
- **Codecs without IVF.** `Flat`, `PQ...`, `SQ...`, `RQ...`, `LSQ...`, `RaBitQ...`, `EDEN...` become flat code indexes.
- **Graph wrappers.** `HNSW<M>` (optionally `HNSW32,Flat` or `HNSW32_SQ8`), `NSG<R>`, `NNDescent`, `PiPNN`.
- **Refine wrappers.** `RFlat` wraps the previous index in `IndexRefineFlat`. `Refine(<sub>)` wraps it in `IndexRefine` with the given refine index.
- **ID wrappers.** `IDMap` and `IDMap2` wrap with an `IndexIDMapTemplate`.
- **Other.** `LSH`, `Lattice`, `MinMax` variants, `SVS...` when the SVS backend is compiled.

`index_binary_factory(d, s)` accepts `BinaryFlat`, `BinaryIVF`, `BinaryHNSW`, `BinaryHash` and combinations.

`index_factory_verbose > 0` prints every parse decision. The function returns a heap-allocated index; the caller owns it.

The parse order:

```mermaid
flowchart TD
    S["description string"] --> SP["strip spaces"]
    SP --> TR{"first token is a transform?"}
    TR -->|"yes"| VT["build the VectorTransform, update d, continue with the rest"]
    VT --> TR
    TR -->|"no"| PAR{"parentheses?"}
    PAR -->|"yes"| SUB["parse the inner description into Index n"]
    SUB --> PAR
    PAR -->|"no"| MAIN{"main token"}
    MAIN --> IVF["IVF nlist, optional quantizer and codec"]
    MAIN --> HN["HNSW M, optional codec"]
    MAIN --> FL["Flat, or a codec alone"]
    IVF --> WRAP["wrap in PreTransform, Refine, IDMap"]
    HN --> WRAP
    FL --> WRAP
    WRAP --> OUT["Index"]
```

### 2. Reverse factory

`reverse_index_factory(index)` is the inverse: it inspects the concrete type (and its fields) and builds the shortest description that would recreate it. For wrappers it recurses into the sub-index and prefixes the wrapper. This is how tests check that `factory(reverse(factory(s)))` is stable.

### 3. Cloning

`clone_index(const Index* index)` creates a `Cloner` and calls `clone_Index`. The cloner is a chain of `TRYCLONE(ClassName, obj)` macros: each does a `dynamic_cast`, and on success returns `new ClassName(*obj)`. It starts from the most specific class and ends at the most general. Composite indexes (`IndexIDMap`, `IndexPreTransform`, `IndexShards`, `IndexRefine`, ...) cannot be copied by the default copy constructor, because they own pointers, so their clones recurse into sub-indexes and set ownership flags.

The same macro pattern exists for `VectorTransform`, `ProductQuantizer`, `ScalarQuantizer`, `ResidualQuantizer`, `LocalSearchQuantizer` and `InvertedLists`. `clone_index` is used by the GPU wrappers, by `IndexShards` and by tests.

### 4. The on-disk format

`impl/index_write.cpp` begins with the format rule, quoted from the source comment: *"The I/O format is the content of the class. For objects that are inherited, like Index, a 4-character-code (fourcc) indicates which child class this is an instance of. In this case, the fields of the parent class are written first, then the ones for the child classes."* This requires every serializable class to have a no-argument constructor, so fields can be filled in later.

For example, writing an `IndexIVFPQ`:

1. `fourcc("IwFl")` for the base `IndexIVF` part (the exact tag depends on the class), then `d`, `ntotal`, `metric_type`, `is_trained`, `by_residual`, `code_size`, `nprobe`, ...
2. The coarse quantizer is written as a nested index (fourcc plus fields), then `nlist`, `quantizer_trains_alone`, `own_fields`, clustering parameters.
3. The inverted lists are written through `write_InvertedLists`, which uses `InvertedListsIOHook` (section 06): a type tag, then the list sizes and data.
4. `fourcc("IwPQ")` and the `ProductQuantizer` fields, then the IVF-PQ-specific fields.

A file is therefore a tree of tagged objects. Unknown tags throw with the tag printed.

`impl/index_write.cpp` has one `write_*` function per class, and `impl/index_read.cpp` has the matching `read_*`. Both files are thousands of lines because they enumerate every index type. The dispatch is a chain of `if (h == fourcc("..."))` for the class tag.

### 5. The I/O macros

Every field transfer goes through a checked macro:

```cpp
#define READANDCHECK(ptr, n) { size_t ret = (*f)(ptr, sizeof(*(ptr)), n); \
    FAISS_THROW_IF_NOT_FMT(ret == (n), "read error in %s: %zd != %zd (%s)", ...); }
#define READ1(x) READANDCHECK(&(x), 1)
#define READVECTOR(vec) { size_t size; READANDCHECK(&size, 1); \
    FAISS_THROW_IF_NOT(size < get_deserialization_vector_byte_limit() / sizeof(*vec.data())); \
    vec.resize(size); READANDCHECK(vec.data(), size); }
#define WRITE1(x) WRITEANDCHECK(&(x), 1)
#define WRITEVECTOR(vec) { size_t size = vec.size(); WRITEANDCHECK(&size, 1); \
    WRITEANDCHECK(vec.data(), size); }
```

Two defenses matter when reading untrusted files:

- `get_deserialization_loop_limit()` / `set_deserialization_loop_limit()` bound loop-driving fields such as `nlist`, `nsplits`, transform chain length or `nhash`. A corrupt file cannot ask for billions of iterations.
- `get_deserialization_vector_byte_limit()` / `set_deserialization_vector_byte_limit()` bound a single `READVECTOR` allocation (default 1 TB) and check for overflow.

`READ1_BOOL` rejects non-canonical bool bytes, since loading an arbitrary byte into a `bool` is undefined behavior.

### 6. Readers and writers

`IOReader` and `IOWriter` are function objects: `operator()(ptr, size, nitems)` returns the number of items transferred. Implementations:

| Class | Medium |
|---|---|
| `FileIOReader` / `FileIOWriter` | A `FILE*`, opened by name or given. |
| `VectorIOReader` / `VectorIOWriter` | A `std::vector<uint8_t>` in memory. |

`filedescriptor()` exposes the underlying file number so mmap-based readers (section 06) can map the same file. This is why serialization can read from a pipe or write to a socket without changes.

### 7. IO flags

`index_io.h` defines the read flags:

| Flag | Value | Meaning |
|---|---|---|
| `IO_FLAG_SKIP_STORAGE` | 1 | Skip the vector storage of graph indexes. |
| `IO_FLAG_READ_ONLY` | 2 | Load lists read-only. |
| `IO_FLAG_ONDISK_SAME_DIR` | 4 | Strip the directory of on-disk filenames; assume the index's directory. |
| `IO_FLAG_SKIP_IVF_DATA` | 8 | Load only list sizes, not the data. |
| `IO_FLAG_SKIP_PRECOMPUTE_TABLE` | 16 | Do not rebuild the IVF-PQ precomputed table. |
| `IO_FLAG_PQ_SKIP_SDC_TABLE` | 32 | Skip the PQ symmetric distance table. |
| `IO_FLAG_MMAP` | `8 | 0x646f0000` | Memory-map IVF data instead of loading it. |
| `IO_FLAG_MMAP_IFC` | `1 << 9` | mmap codes for flat-code and HNSW indexes. |

`index_read_warn_on_null_invlists` controls a warning when a file has no inverted lists.

### 8. What is not serialized

Some fields are runtime-only by design and must be set after loading: the SIMD level (section 01), `HNSW::is_similarity` and `search_method`, the RaBitQ centroid pointer, and `IndexHNSW::level_0_link_samples_per_node` (the header says the format does not store it). Reading a file therefore restores the data, not the whole runtime configuration.

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `IOReader` | `impl/io.h` | `name`; `operator()`, `filedescriptor()`. |
| `IOWriter` | `impl/io.h` | `name`; `operator()`, `filedescriptor()`. |
| `VectorIOReader` / `VectorIOWriter` | `impl/io.h` | `data`, `rp`. |
| `FileIOReader` / `FileIOWriter` | `impl/io.h` | `f`, `need_close`. |
| `Cloner` | `clone_index.h` | Methods `clone_Index`, `clone_VectorTransform`, `clone_ProductQuantizer`, ... |
| `index_factory_verbose` | `index_factory.h` | Global log level. |

## Pseudocode

```text
# factory, simplified from index_factory_sub
index_factory(d, description, metric):
    description = strip spaces
    # 1. transforms
    vts = []; while first token is a transform:
        vt = parse_VectorTransform(token, d)
        vts.append(vt); d = vt.d_out; description = rest
    # 2. parenthesized sub-indexes
    while '(' in description:
        inner = match to ')'
        sub = index_factory(d, inner, metric)
        description = replace inner with "Index<n>"
    # 3. the rest
    if description matches "IVF<n>[,<quantizer>][,<codec>]":
        idx = make_ivf(n, quantizer or flat(d), codec or flat)
    elif description matches "HNSW<M>[,<codec>]":
        idx = make_hnsw(M, codec)
    elif ... other families ...
    else: idx = make_flat/codec(description)
    # 4. wrap
    if vts: idx = IndexPreTransform(idx, vts)
    if refine: idx = IndexRefine(idx, refine)
    if idmap: idx = IndexIDMap2(idx)
    return idx

# write, simplified
write_Index(idx, f):
    if idx is IndexIVFPQ:
        write_fourcc("IwPQ"); write_IndexIVF_fields(idx); write_PQ(idx.pq); write_ivfpq_fields(idx)
    elif idx is IndexHNSW:
        write_fourcc("IHNf"); write_HNSW(idx.hnsw); write_Index(idx.storage)
    elif ... every class ...
    else:
        write_fourcc("IxFI"); write_Index_fields(idx)   # plain flat fallback

# read, simplified
read_Index(f):
    h = read_fourcc()
    if h == "IwPQ": return read_IndexIVFPQ(f)
    elif h == "IHNf": return read_IndexHNSW(f)
    elif ... every class ...
    elif h == "IxFI": return read_IndexFlat(f)
    else: throw "fourcc not recognized"
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| Factory string | `index_factory()` | Chooses every component and wrapper. |
| `index_factory_verbose` | `index_factory.h` | Print parse decisions. |
| `io_flags` | `index_io.h` | Skip data, mmap, read-only, keep precomputed tables. |
| `set_deserialization_loop_limit(n)` | `index_io.h` | Cap loop-driving fields when reading untrusted files. |
| `set_deserialization_vector_byte_limit(n)` | `index_io.h` | Cap one vector allocation. |
| `index_read_warn_on_null_invlists` | `index_io.h` | Warn when a file lacks inverted lists. |
| `has_omp()` | `build.h` | Query whether OpenMP was compiled in. |

## How it connects

- **Downward:** every index class (03, 04, 07, 08, 09), vector transforms (03), quantizers (04), inverted lists and their IO hooks (06), the `IO_FLAG_*` contract with on-disk storage (06).
- **Upward:** the Python wrapper (11) exposes `index_factory`, `write_index`, `read_index`, `clone_index`; the GPU layer (12) serializes through the same format; the CLI tools and tests (13) use the factory strings.
- **Sideways:** `InvertedListsIOHook` is the extension point that keeps `index_io` from knowing every list type; `README`/docs and the wiki use factory strings as the primary way to describe indexes.

## Not confirmed

- The exact fourcc tags per class were not enumerated; the examples above follow the format comment and the dispatch pattern.
- The `IVF` factory quantizer defaults were read from the parsing code; some combinations may be rejected at runtime.
- `reverse_index_factory` was skimmed; it covers the classes it knows and may return a less specific string for exotic wrappers.
- `mmap` flag behavior is described from `index_io.h` comments and the on-disk list section, not traced through every index type.
