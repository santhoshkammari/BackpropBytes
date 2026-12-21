# 04. Quantizers and codecs: PQ, SQ, additive quantizers, RaBitQ, fast scan

> Scope: `faiss/impl/Quantizer.h`, `ProductQuantizer.*`, `ScalarQuantizer.*`, `AdditiveQuantizer.*`, `ResidualQuantizer.*`, `residual_quantizer_encode_steps.*`, `LocalSearchQuantizer.*`, `ProductAdditiveQuantizer.*`, `RaBitQ*`, `CodePacker*`, `fast_scan/`, `scalar_quantizer/`, `pq_code_distance.h`, `PolysemousTraining.*`, `Quantizer.h`, and the index wrappers `IndexPQ*`, `IndexScalarQuantizer*`, `IndexSQFastScan*`, `IndexAdditiveQuantizer*`, `IndexResidualQuantizer*`, `IndexLocalSearchQuantizer*`, `IndexRaBitQ*`, `IndexFastScan*`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    Q["Quantizer: train, compute_codes, decode"]
    Q --> PQ["ProductQuantizer: M sub-quantizers, ksub centroids each"]
    Q --> SQ["ScalarQuantizer: per-dimension scalar code"]
    Q --> AQ["AdditiveQuantizer: sum of M codebooks"]
    AQ --> RQ["ResidualQuantizer: each level codes the residual"]
    AQ --> LSQ["LocalSearchQuantizer: ICM local search"]
    AQ --> PAQ["ProductAdditiveQuantizer: several AQs, summed"]
    Q --> RBQ["RaBitQuantizer: 1 to 9 bits per dim plus factors"]
    PQ --> PK["CodePacker: flat codes to SIMD blocks"]
    SQ --> PK
    AQ --> PK
    RBQ --> PK
    PK --> FS["fast_scan kernels: pq4, bbs blocks"]
    FS --> IDX["IndexFastScan family"]
    PQ --> IPQ["IndexPQ"]
    SQ --> ISQ["IndexScalarQuantizer"]
    AQ --> IAQ["IndexAdditiveQuantizer"]
    RBQ --> IRBQ["IndexRaBitQ"]
```

A quantizer turns a float vector into a short code and back. FAISS has four families, and most compressed indexes are a quantizer plus a storage structure. The fast-scan path adds one more idea: pack codes in a SIMD-friendly block layout and compute many distances with lookup tables.

## What this part does

The quantizer is the lossy compressor of FAISS. It has three jobs, declared in `Quantizer`:

```cpp
struct Quantizer {
    size_t d, code_size;
    virtual void train(size_t n, const float* x) = 0;
    virtual void compute_codes(const float* x, uint8_t* codes, size_t n) const = 0;
    virtual void decode(const uint8_t* code, float* x, size_t n) const = 0;
};
```

The four families:

- **Product quantizer (PQ)**: split the vector into M sub-vectors of `dsub = d/M` dimensions, cluster each subspace into `ksub = 2^nbits` centroids with k-means. A code is M indices, one per subspace, stored in `M * nbits` bits.
- **Scalar quantizer (SQ)**: quantize each coordinate independently with a scalar (uniform) quantizer. Code sizes range from 0 bits (centroid only) to 16 bits (fp16) per coordinate, with TurboQuant and EDEN variants.
- **Additive quantizer (AQ)**: the decoded vector is the *sum* of M codebook entries, not a concatenation. Residual quantization (RQ) and local search quantization (LSQ) are two ways to train and encode an AQ.
- **RaBitQ**: a random-rotation-friendly 1-bit-per-dimension code (sign bits) plus a few fp32 factors, with multi-bit extensions.

The index wrappers store the codes and use the quantizer's distance tables or distance computers to search.

## File map

| Path | What it does |
|---|---|
| `impl/Quantizer.h` | The base interface above. |
| `impl/ProductQuantizer.h` / `.cpp` / `-inl.h` | PQ fields, training, encode/decode, distance tables, ADC search, SDC search, bit encoder/decoder classes. |
| `impl/ScalarQuantizer.h` / `.cpp` | `ScalarQuantizer`, `QuantizerType` enum, `RangeStat`, `SQuantizer`, `SQDistanceComputer`. |
| `impl/scalar_quantizer/` | Codecs, distance computers, scanners, training, and per-ISA SQ kernels (`sq-avx2.cpp`, `sq-avx512.cpp`, `sq-neon.cpp`, `sq-rvv.cpp`, `sq-sve-bf16.cpp`). |
| `impl/AdditiveQuantizer.h` / `.cpp` | Codebooks, offsets, norm handling, `Search_type_t`, pack/unpack, distance tables. |
| `impl/ResidualQuantizer.h` / `.cpp` | Beam-search residual encoding, progressive-dim training, codebook refinement. |
| `impl/residual_quantizer_encode_steps.*` | The encode steps split into their own file. |
| `impl/LocalSearchQuantizer.h` / `.cpp` | LSQ/LSQ++ training and ICM encoding. |
| `impl/ProductAdditiveQuantizer.h` / `.cpp` | Cartesian product of additive quantizers, a bridge between PQ and AQ. |
| `impl/RaBitQuantizer.h` / `.cpp`, `RaBitQUtils.*`, `RaBitQuantizerMultiBit.*` | RaBitQ code layout, factors, multi-bit extension, statistics. |
| `impl/CodePacker.h` / `.cpp`, `CodePackerRaBitQ.*` | Flat code to block packing interface and implementations. |
| `impl/fast_scan/` | PQ4/AQ4 SIMD kernels, lookup-table handling, result handlers, per-ISA implementations. |
| `impl/pq_code_distance.h` | Per-code PQ distance kernels used by scanners. |
| `impl/PolysemousTraining.*` | Refinement of PQ centroids for better code-to-code distances. |
| `IndexPQ*`, `IndexScalarQuantizer*`, `IndexSQFastScan*`, `IndexAdditiveQuantizer*`, `IndexResidualQuantizer*`, `IndexLocalSearchQuantizer*`, `IndexRaBitQ*`, `IndexFastScan*` | Index wrappers that store codes and search them. |

## How it works, step by step

### 1. Product quantization

A `ProductQuantizer(d, M, nbits)` has:

| Field | Meaning |
|---|---|
| `M` | Number of sub-quantizers. |
| `nbits` | Bits per sub-quantizer index. |
| `dsub` | `d / M`, dimensions per sub-vector. |
| `ksub` | `1 << nbits`, centroids per sub-quantizer. |
| `centroids` | `M * ksub * dsub` floats, layout `(M, ksub, dsub)`. |
| `transposed_centroids` | Same data as `(dsub, M, ksub)`, for SIMD distance tables. |
| `centroids_sq_lengths` | Squared norm of each centroid, `(M, ksub)`. |
| `cp` | `ClusteringParameters` for training. |
| `assign_index` | Optional index used to assign points during encoding. |
| `train_type` | `Train_default`, `Train_hot_start`, `Train_shared`, `Train_hypercube`, `Train_hypercube_pca`. |

`train(n, x)` runs one k-means per sub-space: for m in 0..M-1, cluster the `n × dsub` sub-vectors with `ksub` centroids, using `Clustering`. `Train_shared` reuses one dictionary for all m. `Train_hot_start` keeps the current centroids as initialization. The hypercube modes initialize centroids on the vertices of a hypercube (optionally after PCA), which is a classic trick to make PQ codes more balanced.

`compute_codes(x, codes, n)` encodes in blocks (`product_quantizer_compute_codes_bs`): for each vector, for each m, find the nearest centroid in subspace m and write its index with `PQEncoder8`/`16`/`Generic`. `compute_codes_with_assign_index` does the same nearest-neighbor search with an `Index` instead of a brute-force loop.

The search side is where PQ pays off. `compute_distance_table(x, tab)` builds an `M × ksub` table of squared distances from the query to every centroid. Then the distance to a database code is a sum of M table lookups:

```text
dis(q, code) = sum_m tab[m][code[m]]
```

`search(x, nx, codes, ncodes, res)` loops over database codes and accumulates these M lookups, updating a max-heap. `search_ip` does the same with an inner-product table and a min-heap. `compute_sdc_table()` builds centroid-to-centroid distances so `search_sdc(qcodes, bcodes, ...)` can compare two *codes* without decoding either one. This is the symmetric distance computation (SDC).

The training and encoding path of a PQ:

```mermaid
flowchart TD
    X["training vectors n x d"] --> SP["split each vector into M sub-vectors"]
    SP --> KM["k-means in each subspace with ksub centroids"]
    KM --> CB["codebook: M x ksub x dsub"]
    Q["new vector"] --> QS["split the same way"]
    QS --> AS["assign each sub-vector to its nearest centroid"]
    CB --> AS
    AS --> CD["code: M indices, nbits each"]
    CD --> DC["decode: concatenate the M centroids"]
```

### 2. Scalar quantization

`ScalarQuantizer(d, qtype)` quantizes each coordinate with `QT_*`:

| Group | Types |
|---|---|
| Plain | `QT_8bit`, `QT_4bit`, `QT_8bit_uniform`, `QT_4bit_uniform`, `QT_6bit`, `QT_fp16`, `QT_bf16`, `QT_8bit_direct`, `QT_8bit_direct_signed`, `QT_0bit` |
| TurboQuant | `QT_1bit_tqmse` ... `QT_8bit_tqmse`, `QT_2bit_tq` ... `QT_5bit_tq` |
| EDEN Lloyd-Max | `QT_1bit_eden` ... `QT_8bit_eden` |

`train` estimates the value range per dimension with one of the `RangeStat` strategies: `RS_minmax`, `RS_meanstd`, `RS_quantiles`, `RS_optim` (alternating optimization of reconstruction error). The result is stored in `trained`.

`select_quantizer()` returns an `SQuantizer` object that encodes and decodes one vector. `get_distance_computer()` returns an `SQDistanceComputer`, which is a `FlatCodesDistanceComputer` with `query_to_code(code)` and a batched `distances_batch_4`. The SQ scanners for IVF implement the same math inside inverted-list scanning.

The `scalar_quantizer/` folder separates codecs (`codecs.h`), distance computers, scanners, training and similarities, with one SIMD file per ISA. The dispatch is the same pattern as section 01.

### 3. Additive quantization

An `AdditiveQuantizer(d, nbits, search_type)` has M codebooks with `nbits[m]` bits each. `codebooks` is one big table; `codebook_offsets[m]` says where codebook m starts. The decoded vector is:

```text
x_hat = sum_{m=0..M-1} codebook[m][code[m]]
```

This is more expressive than PQ for the same number of bits, because every codebook sees the full vector.

The class handles the boring but important parts: bit packing of codes, norm storage, and distance tables. `Search_type_t` decides what is stored and how search works:

| Value | Meaning |
|---|---|
| `ST_decompress` | Decode the database vector, then compute the distance. |
| `ST_LUT_nonorm` | Lookup-table distance, no norm stored (inner product or normalized vectors). |
| `ST_norm_from_LUT` | Compute norms from the tables, cost O(M^2). |
| `ST_norm_float`, `ST_norm_qint8`, `ST_norm_qint4`, `ST_norm_cqint8`, `ST_norm_cqint4` | Store the vector norm with different precision. |
| `ST_norm_lsq2x4`, `ST_norm_rq2x4` | A 2×4-bit quantizer for the norm, used by fast scan. |

`compute_codebook_tables()` precomputes centroid norms and cross products between codebooks, so a distance can be expanded without touching the vectors. `pack_codes()` converts an `(n, M)` table of int codes into the compact bit layout, adding norms or centroids when asked.

### 4. Residual quantization

`ResidualQuantizer` is an AQ whose codebooks are trained level by level on the residual:

```text
r_0 = x
for m in 0 .. M-1:
    code[m] = nearest(codebook[m], r_m)
    r_{m+1} = r_m - codebook[m][code[m]]
```

The naive encoder is greedy. FAISS uses **beam search**: keep the `max_beam_size` best partial codes (default 5), expand each with several candidates, and prune by the residual norm. `use_beam_LUT` switches the beam cost from residual norms to precomputed lookup tables. `train` uses progressive-dimension clustering (`Train_progressive_dim` is the default) and optional codebook refinement (`Train_refine_codebook`, `niter_codebook_refine`). `retrain_AQ_codebook(n, x)` re-estimates the codebooks from already-encoded vectors.

Encoding returns both codes and residuals. `compute_codes_add_centroids` handles the optional centroid offset (used by IVF, where the quantizer encodes residuals after the coarse centroid).

### 5. Local search quantization

`LocalSearchQuantizer` trains an AQ with an ICM (iterated conditional modes) encoder instead of beam search. Its knobs are `train_iters` (25), `encode_ils_iters` (16), `train_ils_iters` (8), `icm_iters` (4), `p` (temperature), `lambd` (regularization), `chunk_size`, `nperts` (perturbations per code) and `random_seed`. It alternates between updating codes (local search with perturbations) and updating codebooks. The algorithm comes from the LSQ/LSQ++ papers, and the header credits the Julia implementations it was translated from.

### 6. RaBitQ

`RaBitQuantizer(d, metric, nb_bits)` encodes a vector relative to a centroid:

- 1-bit mode: sign bits of the rotated residual, one bit per dimension, plus 8 bytes of factors (the residual norm and the dot-product factor).
- Multi-bit mode (`nb_bits` 2..9): the sign bits plus `ex_bits = nb_bits - 1` extra bits per dimension, plus extra factors.

`code_size` is `(d + 7) / 8 + 8` for 1-bit and `(d + 7) / 8 + 8 + d * ex_bits / 8 + 8` for multi-bit. `centroid` is an external pointer, not serialized: IVF sets it to the current coarse centroid. The estimator is unbiased and comes with an error bound, which is the point of the paper cited in the header. `RaBitQStats` counts 1-bit evaluations versus refinements.

### 7. Code packing and fast scan

The fast-scan indexes do not store codes one after another. They store blocks of `bbs` codes, where `bbs` is a multiple of 32. `CodePacker` is the interface that moves between the two layouts:

```cpp
struct CodePacker {
    size_t code_size, nvec, block_size;
    virtual void pack_1(const uint8_t* flat_code, size_t offset, uint8_t* block) const = 0;
    virtual void unpack_1(const uint8_t* block, size_t offset, uint8_t* flat_code) const = 0;
    virtual void pack_all(const uint8_t* flat_codes, uint8_t* block) const;
    virtual void unpack_all(const uint8_t* block, uint8_t* flat_codes) const;
};
```

`CodePackerFlat` is the trivial one. `CodePackerRaBitQ` handles RaBitQ's mixed layout. For PQ4, `pq4_pack_codes(codes, ntotal, M, nb, bbs, nsq, blocks)` interleaves pairs of 4-bit codes so a 16-byte SIMD register holds 32 codes of one sub-quantizer. `IndexFastScan::init_fastscan(d, M, nbits, metric, bbs)` sets `bbs`, `ksub`, `M2` (M rounded up to even) and `ntotal2` (ntotal rounded up to `bbs`), then allocates the packed `codes` as `AlignedTable<uint8_t>`.

At search time the kernel builds a lookup table (`quantize_lut` in section 01 reduces its precision), accumulates distances for a whole block with SIMD, and hands results to a `SIMDResultHandler`. `IndexFastScan` has `implem` (kernel variant), `qbs` (query block size), `skip` (timing knobs) and `bbs`.

### 8. The index wrappers

- `IndexPQ` stores PQ codes in an `IndexFlatCodes` and searches with `ProductQuantizer::search`.
- `IndexScalarQuantizer` stores SQ codes and uses the SQ distance computer.
- `IndexResidualQuantizer`, `IndexAdditiveQuantizer`, `IndexLocalSearchQuantizer` store AQ codes and search by lookup tables or decompression.
- `IndexRaBitQ` stores RaBitQ codes and uses the RaBitQ estimator.
- `IndexFastScan` and its children (`IndexPQFastScan`, `IndexAdditiveQuantizerFastScan`, `IndexSQFastScan`, `IndexRaBitQFastScan`) store packed blocks and run the SIMD kernels.

The IVF versions of these wrappers are in section 07.

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `Quantizer` | `Quantizer.h` | `d`, `code_size`, `train`, `compute_codes`, `decode`. |
| `ProductQuantizer` | `ProductQuantizer.h` | `M`, `nbits`, `dsub`, `ksub`, `centroids`, `transposed_centroids`, `centroids_sq_lengths`, `cp`, `assign_index`, `train_type`, `sdc_table`. |
| `ScalarQuantizer` | `ScalarQuantizer.h` | `qtype`, `rangestat`, `rangestat_arg`, `bits`, `trained`. |
| `AdditiveQuantizer` | `AdditiveQuantizer.h` | `M`, `nbits`, `codebooks`, `codebook_offsets`, `tot_bits`, `norm_bits`, `search_type`, `centroid_norms`, `codebook_cross_products`. |
| `ResidualQuantizer` | `ResidualQuantizer.h` | `train_type`, `max_beam_size`, `use_beam_LUT`, `cp`, `assign_index_factory`. |
| `LocalSearchQuantizer` | `LocalSearchQuantizer.h` | `K`, `train_iters`, `encode_ils_iters`, `train_ils_iters`, `icm_iters`, `p`, `lambd`, `nperts`. |
| `RaBitQuantizer` | `RaBitQuantizer.h` | `centroid`, `metric_type`, `nb_bits`. |
| `CodePacker` | `CodePacker.h` | `code_size`, `nvec`, `block_size`, `pack_1`, `unpack_1`, `pack_all`, `unpack_all`. |
| `IndexFastScan` | `IndexFastScan.h` | `implem`, `skip`, `bbs`, `qbs`, `M`, `nbits`, `ksub`, `code_size`, `ntotal2`, `M2`, `codes`. |

## Pseudocode

```text
# PQ training, simplified from ProductQuantizer::train
train(n, x):
    for m in 0 .. M-1:
        xm = x[:, m*dsub : (m+1)*dsub]
        clustering.train(xm, ksub)                  # k-means, section 05
        centroids[m] = clustering.centroids
    sync_transposed_centroids()

# PQ encoding, simplified
compute_code(x, code):
    for m in 0 .. M-1:
        j = argmin_j || x[m*dsub:(m+1)*dsub] - centroids[m][j] ||^2
        code[m] = j

# PQ search with distance tables, simplified
compute_distance_table(x, tab):
    for m in 0 .. M-1:
        for j in 0 .. ksub-1:
            tab[m*ksub + j] = || x_m - centroid[m][j] ||^2

search(x, codes, ncodes, heap):
    compute_distance_table(x, tab)
    for i in 0 .. ncodes-1:
        dis = 0
        for m in 0 .. M-1:
            dis += tab[m*ksub + code[i][m]]
        heap.replace_top(dis, i)

# Residual quantizer beam encoding, simplified
encode(x):
    beam = [ {code: [], residual: x, cost: 0} ]
    for m in 0 .. M-1:
        candidates = []
        for b in beam:
            for c in nearest(codebook[m], b.residual, max_beam_size):
                r = b.residual - codebook[m][c]
                candidates.append({code: b.code + [c], residual: r, cost: ||r||^2})
        beam = smallest max_beam_size by cost
    return best code
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `M`, `nbits` | PQ/AQ constructors | Number of codebooks and bits each. `code_size` follows. |
| `ProductQuantizer::train_type` | `ProductQuantizer.h` | Initialization of PQ training. |
| `ProductQuantizer::cp` | `ClusteringParameters` | k-means iterations, seed, sample size. |
| `ScalarQuantizer::qtype`, `rangestat`, `rangestat_arg` | `ScalarQuantizer.h` | Scalar code type and range estimation. |
| `AdditiveQuantizer::search_type` | `AdditiveQuantizer.h` | How norms are stored and how search is done. |
| `ResidualQuantizer::max_beam_size`, `use_beam_LUT` | `ResidualQuantizer.h` | Encoding accuracy and speed. |
| `ResidualQuantizer::train_type`, `niter_codebook_refine` | same | Training strategy. |
| `LocalSearchQuantizer::train_iters`, `encode_ils_iters`, `icm_iters`, `nperts` | `LocalSearchQuantizer.h` | LSQ training and encoding effort. |
| `RaBitQuantizer::nb_bits` | `RaBitQuantizer.h` | 1 (sign only) to 9 bits per dimension. |
| `IndexFastScan::bbs`, `qbs`, `implem` | `IndexFastScan.h` | Kernel block size, query block size, implementation. |

## How it connects

- **Downward:** all quantizers use `Clustering` (05) for k-means, the distance kernels and SIMD types (01), and code packing utilities.
- **Upward:** flat code indexes (03) store the codes; IVF (07) uses PQ/RQ/SQ/RaBitQ as per-list codecs and `InvertedListScanner`; HNSW (08) can use SQ/PQ/RaBitQ as storage; fast-scan variants pair with IVF fast scan; the GPU layer (12) has its own PQ kernels mirroring these.
- **Sideways:** `CodePacker` is shared with the GPU code, and `pq_code_distance.h` is used by both the CPU scanners and IVF.

## Not confirmed

- The exact code sizes of TurboQuant and EDEN modes are read from the `ScalarQuantizer` code paths; their math is only summarized here, and the papers are not reproduced.
- The fast-scan kernel selection heuristics (`implem`, `bbs`, `qbs`) were read at the header level, not traced through every dispatch.
- `ProductAdditiveQuantizer` is only summarized; its training details are in its own file.
- I did not verify the bit layout of every `Search_type_t` variant byte by byte.
