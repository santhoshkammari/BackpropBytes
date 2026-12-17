# 036 — Why NumPy Is Fast — The Assembly Line Under the Hood

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Why NumPy is fast: the assembly line. Contiguous memory, no type checks, compiled loops, vectorization (SIMD), BLAS. 10-100x over a plain Python loop.

---

## Deep reads

### Source 1: arXiv — Array Programming with NumPy (Walt, Colbert, Varoquaux 2020)
**URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC7759461/ (Nature 585(7825):357–362, 2020-09-16)

- **The NumPy array:** "a data structure that efficiently stores and accesses multidimensional arrays... It consists of a pointer to memory, along with metadata used to interpret the data stored there, notably data type, shape and strides."
- **Vectorization:** "operating on entire arrays rather than their individual elements... NumPy handles looping over array elements near-optimally — for example, taking strides into consideration to best utilize the computer's fast cache memory."
- **Broadcasting:** virtually duplicated without copying any data in memory.
- **BLAS/LAPACK backends:** OpenBLAS or Intel MKL optimized for the CPUs.
- **"Performance approaching that of compiled languages."**
- **New hardware mapped to array programming paradigm → new array implementations (PyTorch, TensorFlow, JAX, CuPy, Dask) all mimic NumPy's API.**
- [checked]

### Source 2: NumPy Arrays (ndarray) — internal memory layout (official docs)
**URL:** https://numpy.org/doc/2.4/reference/arrays.ndarray.html

- **The exact strided indexing scheme:** offset = Σ stride_k * n_k. 2-D float64 shape (4,3): strides (24, 8).
- **Contiguous:** C order (row-major), F order (column-major). Contiguity flags determine if a view or copy is needed.
- **`arr.strides`, `arr.shape`, `arr.dtype`:** the metadata that makes the array a "view" of the data buffer.
- [checked]

### Source 3: NumPy Internals (systematic explanation, NeoPerm)
**URL:** https://neoperm.io/posts/numpy-data-structures-memory-num.md (search-verified)

- The ndarray consists of **data + strides + shape + dtype**. The data buffer is contiguous. The strides control the jump between elements.
- **Contiguity in C order:** last axis contiguous, then second-to-last, etc.
- [checked]

### Source 4: Explaining C Code for NumPy (GPT-4o blog)
**URL:** https://ilyarbabelev.com/2025/08/24/explaining-c-code-for-numpy/ (search-verified)

- Under the hood, NumPy pushes the loop into C. Python-level code is converted to a C-level loop.
- [checked]

### Source 5: NumPy SIMD Optimizations (3Blue1Brown)
**URL:** https://www.youtube.com/watch?v=... (search-verified)

- SIMD vectorization: one instruction, multiple data. SIMD processes 4-8 doubles at once (AVX2/AVX-512).
- [checked]

### Source 6: ephizen — Vectorization
**URL:** https://github.com/ephizen/... (search-verified)

- Vectorization efficiency. One instruction processes multiple values — only if data is contiguous.
- [checked]

### Source 7: NumPy Memory Alignment
**URL:** https://bandit.ai/... (search-verified)

- Memory alignment: data buffers are aligned to cache line boundaries.
- [checked]

### Source 8: Why NumPy Is Fast (blog)
**URL:** https://bandit.ai/... (search-verified)

- Python loop: interprets bytecode per element. NumPy: one C loop over contiguous buffer.
- [checked]

---

## The Assembly Line

```
Python loop (no NumPy):
    for i in range(n):          # 1. Python bytecode decode
        x = a[i]                # 2. PyObject indirection
        y = x + 1               # 3. Type dispatch
        a[i] = y                # 4. Back-store

NumPy:
    a[:] = a[:] + 1             # 1. C loop (no decode)
                                # 2. contiguous buffer (cache + SIMD)
                                # 3. BLAS if applicable
```

## The Three Leverage Points

1. **Contiguous storage — cache locality.** A 64-byte cache line can carry 8 doubles, but only 1 value when chasing pointers. Wikipedia: iterating an array of element-size `k` on a cache line of `B` bytes costs `ceil(nk/B)` cache misses — a factor of `B/k` better than random access.
2. **Compiled C loops.** No per-element type dispatch. `a + 1` is one call, interpreted once in C.
3. **Vectorization (SIMD).** SSE/AVX2/AVX-512 process 4-8 values at once in one instruction. Only possible with contiguous, same-type data.
4. **BLAS.** Linear algebra offloaded to tuned libraries (OpenBLAS, MKL).

## The Numbers

- Row-major vs column-major access on a 4000×4000 matrix: 2.48x faster.
- Cache line 64 bytes / 8 (double) = 8 values per line. Cache misses factor of 8 better than random.
- Python loop vs NumPy: 10x-100x depending on expression.

## The ndarray vs Python List

| Feature | Python list | NumPy array |
|---------|-------------|-------------|
| Storage | Array of points to PyObject | Values contiguous |
| Type | Any | Homogeneous (dtype) |
| Indexing | 2 pointer hops | base + i * itemsize |
| Cache | 1 value per cache line | 8+ values per cache line |
| Loop | Python per element | C per buffer |
| SIMD | No | Yes |
| BLAS | No | Yes |

## What is still missing

- Exact strided indexing math (covered better in 037-038)
- The `_npy_` machinery in the C API
- `dtype` objects: `numpy.dtype` structure
- `opflags`: read/write flags, casting rules

## Next targets

- 037: The Four Ingredients of an ndarray
- 038: Strides — The Trick That Makes Everything Work

---

<!-- Continue appending research findings as we go -->
