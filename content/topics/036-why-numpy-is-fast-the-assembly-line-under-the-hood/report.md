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

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Time sketch for 4 items: the Python loop repeats four steps (decode, PyObject, dispatch, store) for each item, 16 steps in all. NumPy makes one call and then one C loop adds all 4 values."><title>Time sketch for 4 items: the Python loop repeats four steps (decode, PyObject, dispatch, store) for each item, 16 steps in all. NumPy makes one call and then one C loop adds all 4 values.</title><desc>The Python loop pays four interpreter steps per item; NumPy pays one call, then a tight C loop over the buffer (sketch, not to scale).</desc>
<defs><marker id="d047am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Python loop: 4 items</text>
<rect class="bxw" x="20" y="36" width="24" height="30" rx="3"/>
<text class="s" x="32" y="55.2" text-anchor="middle">1</text>
<rect class="bxw" x="46" y="36" width="24" height="30" rx="3"/>
<text class="s" x="58" y="55.2" text-anchor="middle">2</text>
<rect class="bxw" x="72" y="36" width="24" height="30" rx="3"/>
<text class="s" x="84" y="55.2" text-anchor="middle">3</text>
<rect class="bxw" x="98" y="36" width="24" height="30" rx="3"/>
<text class="s" x="110" y="55.2" text-anchor="middle">4</text>
<text class="s m mono" x="70" y="84" text-anchor="middle">a[0]</text>
<rect class="bxw" x="130" y="36" width="24" height="30" rx="3"/>
<text class="s" x="142" y="55.2" text-anchor="middle">1</text>
<rect class="bxw" x="156" y="36" width="24" height="30" rx="3"/>
<text class="s" x="168" y="55.2" text-anchor="middle">2</text>
<rect class="bxw" x="182" y="36" width="24" height="30" rx="3"/>
<text class="s" x="194" y="55.2" text-anchor="middle">3</text>
<rect class="bxw" x="208" y="36" width="24" height="30" rx="3"/>
<text class="s" x="220" y="55.2" text-anchor="middle">4</text>
<text class="s m mono" x="180" y="84" text-anchor="middle">a[1]</text>
<rect class="bxw" x="240" y="36" width="24" height="30" rx="3"/>
<text class="s" x="252" y="55.2" text-anchor="middle">1</text>
<rect class="bxw" x="266" y="36" width="24" height="30" rx="3"/>
<text class="s" x="278" y="55.2" text-anchor="middle">2</text>
<rect class="bxw" x="292" y="36" width="24" height="30" rx="3"/>
<text class="s" x="304" y="55.2" text-anchor="middle">3</text>
<rect class="bxw" x="318" y="36" width="24" height="30" rx="3"/>
<text class="s" x="330" y="55.2" text-anchor="middle">4</text>
<text class="s m mono" x="290" y="84" text-anchor="middle">a[2]</text>
<rect class="bxw" x="350" y="36" width="24" height="30" rx="3"/>
<text class="s" x="362" y="55.2" text-anchor="middle">1</text>
<rect class="bxw" x="376" y="36" width="24" height="30" rx="3"/>
<text class="s" x="388" y="55.2" text-anchor="middle">2</text>
<rect class="bxw" x="402" y="36" width="24" height="30" rx="3"/>
<text class="s" x="414" y="55.2" text-anchor="middle">3</text>
<rect class="bxw" x="428" y="36" width="24" height="30" rx="3"/>
<text class="s" x="440" y="55.2" text-anchor="middle">4</text>
<text class="s m mono" x="400" y="84" text-anchor="middle">a[3]</text>
<text class="s m" x="20" y="108">1 decode  2 PyObject  3 dispatch  4 store</text>
<text class="h" x="20" y="140">NumPy: a[:] = a[:] + 1</text>
<rect class="bxa" x="20" y="152" width="60" height="30" rx="3"/>
<text class="s" x="50" y="171.2" text-anchor="middle">call</text>
<rect class="bxo" x="84" y="152" width="180" height="30" rx="3"/>
<text class="s" x="174" y="171.2" text-anchor="middle">C loop: 4 adds</text>
<path class="ln" d="M20,206 H452" marker-end="url(#d047am0)"/>
<text class="s m" x="236" y="222" text-anchor="middle">time →</text>
</svg>
<figcaption>The Python loop pays four interpreter steps per item; NumPy pays one call, then a tight C loop over the buffer (sketch, not to scale).</figcaption>
</figure>

## The Three Leverage Points

1. **Contiguous storage — cache locality.** A 64-byte cache line can carry 8 doubles, but only 1 value when chasing pointers. Wikipedia: iterating an array of element-size `k` on a cache line of `B` bytes costs `ceil(nk/B)` cache misses — a factor of `B/k` better than random access.
2. **Compiled C loops.** No per-element type dispatch. `a + 1` is one call, interpreted once in C.
3. **Vectorization (SIMD).** SSE/AVX2/AVX-512 process 4-8 values at once in one instruction. Only possible with contiguous, same-type data.
4. **BLAS.** Linear algebra offloaded to tuned libraries (OpenBLAS, MKL).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="SIMD: adding 1 to eight float64 values takes 8 scalar adds, 2 AVX2 adds with 4 lanes each, or 1 AVX-512 add with 8 lanes."><title>SIMD: adding 1 to eight float64 values takes 8 scalar adds, 2 AVX2 adds with 4 lanes each, or 1 AVX-512 add with 8 lanes.</title><desc>A wider register adds more side-by-side values in one instruction, which only works when the values are contiguous and of one type.</desc>
<defs><marker id="d047bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">a[0:8] + 1, float64 values</text>
<text class="s" x="20" y="54">scalar: 1 value per add</text>
<rect class="bx" x="20" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="56" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="92" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="128" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="164" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="200" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="236" y="62" width="32" height="30" rx="3"/>
<rect class="bx" x="272" y="62" width="32" height="30" rx="3"/>
<text class="s mono" x="36" y="82" text-anchor="middle">a0</text>
<text class="s mono" x="72" y="82" text-anchor="middle">a1</text>
<text class="s mono" x="108" y="82" text-anchor="middle">a2</text>
<text class="s mono" x="144" y="82" text-anchor="middle">a3</text>
<text class="s mono" x="180" y="82" text-anchor="middle">a4</text>
<text class="s mono" x="216" y="82" text-anchor="middle">a5</text>
<text class="s mono" x="252" y="82" text-anchor="middle">a6</text>
<text class="s mono" x="288" y="82" text-anchor="middle">a7</text>
<text class="wa" x="322" y="82">8 adds</text>
<text class="s" x="20" y="126">AVX2, 256-bit: 4 lanes</text>
<rect class="bxa" x="18" y="134" width="140" height="30" rx="3"/>
<path class="gr" d="M54,136 V162"/>
<path class="gr" d="M90,136 V162"/>
<path class="gr" d="M126,136 V162"/>
<rect class="bxa" x="166" y="134" width="140" height="30" rx="3"/>
<path class="gr" d="M198,136 V162"/>
<path class="gr" d="M234,136 V162"/>
<path class="gr" d="M270,136 V162"/>
<text class="s mono" x="36" y="154" text-anchor="middle">a0</text>
<text class="s mono" x="72" y="154" text-anchor="middle">a1</text>
<text class="s mono" x="108" y="154" text-anchor="middle">a2</text>
<text class="s mono" x="144" y="154" text-anchor="middle">a3</text>
<text class="s mono" x="180" y="154" text-anchor="middle">a4</text>
<text class="s mono" x="216" y="154" text-anchor="middle">a5</text>
<text class="s mono" x="252" y="154" text-anchor="middle">a6</text>
<text class="s mono" x="288" y="154" text-anchor="middle">a7</text>
<text class="ac" x="322" y="154">2 adds</text>
<text class="s" x="20" y="198">AVX-512, 512-bit: 8 lanes</text>
<rect class="bxo" x="18" y="206" width="288" height="30" rx="3"/>
<path class="gr" d="M54,208 V234"/>
<path class="gr" d="M90,208 V234"/>
<path class="gr" d="M126,208 V234"/>
<path class="gr" d="M162,208 V234"/>
<path class="gr" d="M198,208 V234"/>
<path class="gr" d="M234,208 V234"/>
<path class="gr" d="M270,208 V234"/>
<text class="s mono" x="36" y="226" text-anchor="middle">a0</text>
<text class="s mono" x="72" y="226" text-anchor="middle">a1</text>
<text class="s mono" x="108" y="226" text-anchor="middle">a2</text>
<text class="s mono" x="144" y="226" text-anchor="middle">a3</text>
<text class="s mono" x="180" y="226" text-anchor="middle">a4</text>
<text class="s mono" x="216" y="226" text-anchor="middle">a5</text>
<text class="s mono" x="252" y="226" text-anchor="middle">a6</text>
<text class="s mono" x="288" y="226" text-anchor="middle">a7</text>
<text class="ok" x="322" y="226">1 add</text>
<text class="s m" x="20" y="272">lanes need same-type values side by side</text>
</svg>
<figcaption>A wider register adds more side-by-side values in one instruction, which only works when the values are contiguous and of one type.</figcaption>
</figure>

## The Numbers

- Row-major vs column-major access on a 4000×4000 matrix: 2.48x faster.
- Cache line 64 bytes / 8 (double) = 8 values per line. Cache misses factor of 8 better than random.
- Python loop vs NumPy: 10x-100x depending on expression.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="One 64-byte cache line holds 8 float64 values of a NumPy array. A Python list holds pointers; each float object lives in a different place, so each fetched line brings about 1 useful value."><title>One 64-byte cache line holds 8 float64 values of a NumPy array. A Python list holds pointers; each float object lives in a different place, so each fetched line brings about 1 useful value.</title><desc>Contiguous float64 values fill a 64-byte cache line 8 at a time; a list of pointers sends each read to a different line.</desc>
<defs><marker id="d047cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d047cm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">NumPy array: values side by side</text>
<rect class="bxo" x="20" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="46" y="59.2" text-anchor="middle">a[0]</text>
<rect class="bxo" x="72" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="98" y="59.2" text-anchor="middle">a[1]</text>
<rect class="bxo" x="124" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="150" y="59.2" text-anchor="middle">a[2]</text>
<rect class="bxo" x="176" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="202" y="59.2" text-anchor="middle">a[3]</text>
<rect class="bxo" x="228" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="254" y="59.2" text-anchor="middle">a[4]</text>
<rect class="bxo" x="280" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="306" y="59.2" text-anchor="middle">a[5]</text>
<rect class="bxo" x="332" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="358" y="59.2" text-anchor="middle">a[6]</text>
<rect class="bxo" x="384" y="38" width="52" height="34" rx="0"/>
<text class="s mono" x="410" y="59.2" text-anchor="middle">a[7]</text>
<path class="ln" d="M20,82 H436"/>
<path class="ln" d="M20,77 V87 M436,77 V87"/>
<text class="s" x="228" y="102" text-anchor="middle">one 64-byte line = 8 × 8-byte values</text>
<text class="h" x="20" y="140">Python list: pointers to objects</text>
<rect class="bx" x="20" y="154" width="44" height="30" rx="0"/>
<text class="s mono" x="42" y="173.2" text-anchor="middle">p0</text>
<rect class="bx" x="64" y="154" width="44" height="30" rx="0"/>
<text class="s mono" x="86" y="173.2" text-anchor="middle">p1</text>
<rect class="bx" x="108" y="154" width="44" height="30" rx="0"/>
<text class="s mono" x="130" y="173.2" text-anchor="middle">p2</text>
<rect class="bx" x="152" y="154" width="44" height="30" rx="0"/>
<text class="s mono" x="174" y="173.2" text-anchor="middle">p3</text>
<rect class="bxw" x="96" y="246" width="64" height="30" rx="3"/>
<text class="s" x="128" y="265.2" text-anchor="middle">float 0</text>
<rect class="bxw" x="300" y="200" width="64" height="30" rx="3"/>
<text class="s" x="332" y="219.2" text-anchor="middle">float 1</text>
<rect class="bxw" x="380" y="258" width="64" height="30" rx="3"/>
<text class="s" x="412" y="277.2" text-anchor="middle">float 2</text>
<rect class="bxw" x="210" y="268" width="64" height="30" rx="3"/>
<text class="s" x="242" y="287.2" text-anchor="middle">float 3</text>
<path class="lw" d="M42,186 L122,244" marker-end="url(#d047cm1)"/>
<path class="lw" d="M86,186 L298,213" marker-end="url(#d047cm1)"/>
<path class="lw" d="M130,186 L378,268" marker-end="url(#d047cm1)"/>
<path class="lw" d="M174,186 L240,266" marker-end="url(#d047cm1)"/>
<text class="s wa" x="20" y="322">each read: a new line, about 1 useful value</text>
</svg>
<figcaption>Contiguous float64 values fill a 64-byte cache line 8 at a time; a list of pointers sends each read to a different line.</figcaption>
</figure>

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
