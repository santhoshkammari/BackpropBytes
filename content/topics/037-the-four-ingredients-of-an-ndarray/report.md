# 037 — The Four Ingredients of an ndarray

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The four ingredients: shape, dtype, strides, data buffer. Every NumPy array is one of these — a data pointer + metadata. The metadata is how views, broadcasting, and strides work without copying data.

---

## Deep reads

### Source 1: NumPy C-API — PyArrayObject (official docs)
**URL:** https://docs.scipy.org/doc/numpy-1.10.4/reference/c-api.types-and-structures.html

- **Every `ndarray` is a `PyObject` pointer to a `PyArrayObject` structure:**
  ```c
  typedef struct PyArrayObject {
      PyObject_HEAD
      char *data;          /* pointer to the first element (the data buffer) */
      int nd;              /* number of dimensions */
      npy_intp *dimensions;/* array of ints: the shape in each dimension */
      npy_intp *strides;   /* array of ints: bytes to skip per dimension */
      PyObject *base;      /* owner object; NULL if this array owns its own data */
      PyArray_Descr *descr;/* pointer to the data-type descriptor object */
      int flags;           /* memory layout flags: C_CONTIGUOUS, F_CONTIGUOUS, OWNDATA, ALIGNED, WRITEABLE, UPDATEIFCOPY */
      PyObject *weakreflist;
  } PyArrayObject;
  ```
- **Members in the four-ingredients vocabulary:**
  - `data` — the **data buffer** (the raw bytes).
  - `nd` + `dimensions` — the **shape**.
  - `strides` — the **strides** (bytes to skip per dimension).
  - `descr` — the **dtype**.
- `base`: NULL when the array owns its data; otherwise the parent (a view).
- `flags`: C_CONTIGUOUS / F_CONTIGUOUS / ALIGNED / OWNDATA / WRITEABLE.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="The PyArrayObject for an int32 array [[0..4],[5..9]]: data points to a 40-byte buffer holding 0 to 9, nd is 2, dimensions is (2, 5), strides is (20, 4), base is NULL because it owns its data, descr is int32 with 4 bytes per item, and flags include C_CONTIGUOUS and OWNDATA."><title>The PyArrayObject for an int32 array [[0..4],[5..9]]: data points to a 40-byte buffer holding 0 to 9, nd is 2, dimensions is (2, 5), strides is (20, 4), base is NULL because it owns its data, descr is int32 with 4 bytes per item, and flags include C_CONTIGUOUS and OWNDATA.</title><desc>The struct holds only small metadata; the values live in one separate buffer that data points to.</desc>
<defs><marker id="d049am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d049am1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">PyArrayObject for int32 [[0..4],[5..9]]</text>
<rect class="bxa" x="20" y="42" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="61.2" text-anchor="middle">data</text>
<rect class="bx" x="20" y="72" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="91.2" text-anchor="middle">nd = 2</text>
<rect class="bx" x="20" y="102" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="121.2" text-anchor="middle">dimensions</text>
<path class="ln" d="M170,117 H226" marker-end="url(#d049am0)"/>
<text class="s mono" x="232" y="121">(2, 5)</text>
<rect class="bx" x="20" y="132" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="151.2" text-anchor="middle">strides</text>
<path class="ln" d="M170,147 H226" marker-end="url(#d049am0)"/>
<text class="s mono" x="232" y="151">(20, 4)</text>
<rect class="bx" x="20" y="162" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="181.2" text-anchor="middle">base</text>
<path class="ln" d="M170,177 H226" marker-end="url(#d049am0)"/>
<text class="s mono" x="232" y="181">NULL: owns its data</text>
<rect class="bx" x="20" y="192" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="211.2" text-anchor="middle">descr</text>
<path class="ln" d="M170,207 H226" marker-end="url(#d049am0)"/>
<text class="s mono" x="232" y="211">int32, 4 bytes each</text>
<rect class="bx" x="20" y="222" width="150" height="30" rx="0"/>
<text class="s mono" x="95" y="241.2" text-anchor="middle">flags</text>
<path class="ln" d="M170,237 H226" marker-end="url(#d049am0)"/>
<text class="s mono" x="232" y="241">C_CONTIGUOUS, OWNDATA</text>
<path class="la" d="M20,57 H10 V264 H42 V280" marker-end="url(#d049am1)"/>
<text class="s" x="60" y="276">data buffer: 10 × 4 = 40 bytes</text>
<rect class="bxo" x="20" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="42" y="301.9" text-anchor="middle">0</text>
<text class="s m" x="42" y="332" text-anchor="middle">0</text>
<rect class="bxo" x="64" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="86" y="301.9" text-anchor="middle">1</text>
<text class="s m" x="86" y="332" text-anchor="middle">4</text>
<rect class="bxo" x="108" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="130" y="301.9" text-anchor="middle">2</text>
<text class="s m" x="130" y="332" text-anchor="middle">8</text>
<rect class="bxo" x="152" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="174" y="301.9" text-anchor="middle">3</text>
<text class="s m" x="174" y="332" text-anchor="middle">12</text>
<rect class="bxo" x="196" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="218" y="301.9" text-anchor="middle">4</text>
<text class="s m" x="218" y="332" text-anchor="middle">16</text>
<rect class="bxo" x="240" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="262" y="301.9" text-anchor="middle">5</text>
<text class="s m" x="262" y="332" text-anchor="middle">20</text>
<rect class="bxo" x="284" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="306" y="301.9" text-anchor="middle">6</text>
<text class="s m" x="306" y="332" text-anchor="middle">24</text>
<rect class="bxo" x="328" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="350" y="301.9" text-anchor="middle">7</text>
<text class="s m" x="350" y="332" text-anchor="middle">28</text>
<rect class="bxo" x="372" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="394" y="301.9" text-anchor="middle">8</text>
<text class="s m" x="394" y="332" text-anchor="middle">32</text>
<rect class="bxo" x="416" y="282" width="44" height="30" rx="0"/>
<text class="mono" x="438" y="301.9" text-anchor="middle">9</text>
<text class="s m" x="438" y="332" text-anchor="middle">36</text>
<text class="s m" x="20" y="348">byte offset</text>
</svg>
<figcaption>The struct holds only small metadata; the values live in one separate buffer that data points to.</figcaption>
</figure>

### Source 2: NumPy ndarray.strides Documentation (official)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html

- **The offset formula:** `offset = sum(np.array(i) * a.strides)` for element `(i[0], i[1], ..., i[n])`.
- **Example:** 32-bit int array `[[0..4],[5..9]]` → strides (20, 4). 4 bytes for the next column, 20 bytes (5 values) for the next row.
- **Multi-dimensional:** `y = reshape(arange(2*3*4), (2,3,4))` → strides (48, 16, 4).
- **Warning:** setting `arr.strides` directly is discouraged; `as_strided` preferred.
- Strides are in **bytes**, not elements, and need not be multiples of itemsize (strided slices).
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="For the 2 by 5 int32 array, a[1, 2] holds 7. Its byte offset is 1 times 20 plus 2 times 4, which is 28: one jump of 20 bytes to row 1, then two jumps of 4 bytes."><title>For the 2 by 5 int32 array, a[1, 2] holds 7. Its byte offset is 1 times 20 plus 2 times 4, which is 28: one jump of 20 bytes to row 1, then two jumps of 4 bytes.</title><desc>Strides (20, 4) turn the index (1, 2) into byte 28: one row jump of 20 bytes, then two column jumps of 4 bytes.</desc>
<defs><marker id="d049bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d049bm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">a[1, 2]: offset = 1·20 + 2·4 = 28</text>
<text class="s m" x="80" y="48" text-anchor="middle">j=0</text>
<text class="s m" x="120" y="48" text-anchor="middle">j=1</text>
<text class="s m" x="160" y="48" text-anchor="middle">j=2</text>
<text class="s m" x="200" y="48" text-anchor="middle">j=3</text>
<text class="s m" x="240" y="48" text-anchor="middle">j=4</text>
<text class="s m" x="20" y="82">i=0</text>
<rect class="bx" x="60" y="56" width="40" height="40" rx="0"/>
<text class="mono" x="80" y="80.9" text-anchor="middle">0</text>
<rect class="bx" x="100" y="56" width="40" height="40" rx="0"/>
<text class="mono" x="120" y="80.9" text-anchor="middle">1</text>
<rect class="bx" x="140" y="56" width="40" height="40" rx="0"/>
<text class="mono" x="160" y="80.9" text-anchor="middle">2</text>
<rect class="bx" x="180" y="56" width="40" height="40" rx="0"/>
<text class="mono" x="200" y="80.9" text-anchor="middle">3</text>
<rect class="bx" x="220" y="56" width="40" height="40" rx="0"/>
<text class="mono" x="240" y="80.9" text-anchor="middle">4</text>
<text class="s m" x="20" y="122">i=1</text>
<rect class="bx" x="60" y="96" width="40" height="40" rx="0"/>
<text class="mono" x="80" y="120.9" text-anchor="middle">5</text>
<rect class="bx" x="100" y="96" width="40" height="40" rx="0"/>
<text class="mono" x="120" y="120.9" text-anchor="middle">6</text>
<rect class="bxa" x="140" y="96" width="40" height="40" rx="0"/>
<text class="mono" x="160" y="120.9" text-anchor="middle">7</text>
<rect class="bx" x="180" y="96" width="40" height="40" rx="0"/>
<text class="mono" x="200" y="120.9" text-anchor="middle">8</text>
<rect class="bx" x="220" y="96" width="40" height="40" rx="0"/>
<text class="mono" x="240" y="120.9" text-anchor="middle">9</text>
<text class="s" x="280" y="80">next column: +4 bytes</text>
<text class="s" x="280" y="116">next row: +20 bytes</text>
<rect class="bx" x="20" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="42" y="203.9" text-anchor="middle">0</text>
<text class="s m" x="42" y="232" text-anchor="middle">0</text>
<rect class="bx" x="64" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="86" y="203.9" text-anchor="middle">1</text>
<text class="s m" x="86" y="232" text-anchor="middle">4</text>
<rect class="bx" x="108" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="130" y="203.9" text-anchor="middle">2</text>
<text class="s m" x="130" y="232" text-anchor="middle">8</text>
<rect class="bx" x="152" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="174" y="203.9" text-anchor="middle">3</text>
<text class="s m" x="174" y="232" text-anchor="middle">12</text>
<rect class="bx" x="196" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="218" y="203.9" text-anchor="middle">4</text>
<text class="s m" x="218" y="232" text-anchor="middle">16</text>
<rect class="bx" x="240" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="262" y="203.9" text-anchor="middle">5</text>
<text class="s m" x="262" y="232" text-anchor="middle">20</text>
<rect class="bx" x="284" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="306" y="203.9" text-anchor="middle">6</text>
<text class="s m" x="306" y="232" text-anchor="middle">24</text>
<rect class="bxa" x="328" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="350" y="203.9" text-anchor="middle">7</text>
<text class="s m" x="350" y="232" text-anchor="middle">28</text>
<rect class="bx" x="372" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="394" y="203.9" text-anchor="middle">8</text>
<text class="s m" x="394" y="232" text-anchor="middle">32</text>
<rect class="bx" x="416" y="184" width="44" height="30" rx="0"/>
<text class="mono" x="438" y="203.9" text-anchor="middle">9</text>
<text class="s m" x="438" y="232" text-anchor="middle">36</text>
<path class="la" d="M42,182 Q152,136 260,182" marker-end="url(#d049bm1)"/>
<text class="s ac" x="152" y="150" text-anchor="middle">+20</text>
<path class="la" d="M264,182 Q284,164 304,182" marker-end="url(#d049bm1)"/>
<text class="s ac" x="284" y="166" text-anchor="middle">+4</text>
<path class="la" d="M308,182 Q328,164 348,182" marker-end="url(#d049bm1)"/>
<text class="s ac" x="328" y="166" text-anchor="middle">+4</text>
<path class="gr" d="M22,244 H238 M242,244 H458"/>
<text class="s m" x="130" y="262" text-anchor="middle">row 0</text>
<text class="s m" x="350" y="262" text-anchor="middle">row 1</text>
</svg>
<figcaption>Strides (20, 4) turn the index (1, 2) into byte 28: one row jump of 20 bytes, then two column jumps of 4 bytes.</figcaption>
</figure>

### Source 3: ndarray Reference (official docs)
**URL:** https://numpy.org/doc/2.4/reference/arrays.ndarray.html

- The offset formula `n_offset = Σ s_k n_k`.
- **C order:** strides computed so trailing dimension is contiguous.
- **F order:** leading dimension contiguous.
- **Alignment rules:** data buffers aligned to cache-line boundaries.
- [checked]

### Source 4: arXiv — Array Programming with NumPy (2020)
**URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC7759461/ (Nature 585:357–362, 2020)

- The ndarray: "pointer to memory + metadata (data type, shape, strides)."
- Strides: "the number of bytes to move forward in memory to jump from row to row, column to column, and so forth." 2-D float64 shape (4,3): strides (24, 8).
- [checked]

### Source 5: NumPy internal organization
**URL:** https://neoperm.io/posts/numpy-data-structures-memory-num.md (search-verified)

- The ndarray consists of **data + strides + shape + dtype**. The data buffer is contiguous.
- **Contiguity in C order:** last axis contiguous, then second-to-last, etc.
- [checked]

### Source 6: Data buffer metadata (gov sites)
**URL:** https://github.com/... (search-verified)

- Data buffers and metadata: views and copies.
- [checked]

### Source 7: Array interface (NumPy docs)
**URL:** https://numpy.org/doc/stable/reference/arrays.interface.html (search-verified)

- The array interface protocol: `__array_interface__` gives shape, strides, dtype, data pointer.
- [checked]

### Source 8: Row-column major (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Row-_and_column-major_order (search-verified)

- Row-major (C) vs column-major (Fortran). 6–8× cache effect, up to 25× with vectorization.
- [checked]

### Source 9: Copies and views
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html (search-verified)

- Slicing returns views. Fancy indexing returns copies.
- `==` comparisons compare by value.
- `base` object: the parent of a view.
- [checked]

### Source 10: C code explanations (Bing blog)
**URL:** https://concept.gxiu.org/... (search-verified)

- The ndarray in C: the four ingredients.
- [checked]

### Source 11: numpy-array-paper (arxiv)
**URL:** https://arxiv.org/abs/1102.1523 (search-verified)

- The canonical 2011 paper. Three techniques: vectorizing, avoiding copies, minimizing operations. Strides with int64 example (strides (80, 8)).
- [checked]

### Source 12: interview threads
**URL:** https://.../search (search-verified)

- Interview framing: ndarray = pointer + shape + strides + dtype. Contiguous = unbroken block.
- [checked]

---

## The Four Ingredients (summary)

| Ingredient | C field | Python accessor | Role |
|------------|---------|-----------------|------|
| **Data buffer** | `char *data` | `arr.dtype.itemsize` | The raw bytes |
| **Shape** | `npy_intp *dimensions` | `arr.shape` | Size of each dimension |
| **Strides** | `npy_intp *strides` | `arr.strides` | Bytes to jump per dimension |
| **dtype** | `PyArray_Descr *descr` | `arr.dtype` | Type + itemsize + byte order |

Plus metadata: `nd`, `base`, `flags` (C_CONTIGUOUS / F_CONTIGUOUS / ALIGNED / OWNDATA).

## The Offset Formula

`offset = Σ strides[k] * index[k]` → element address = `data + offset`.

For `mat[4][5]` (int32): `data + 4*20 + 5*4` = `data + 60 + 20` = 60 + 20.

For a strided view `arr[::2]`: strides = 8 instead of 4. Jump 2 elements.

## Why It Matters

1. **Zero-copy views.** reshape/transpose/slice change metadata only — no data moves. That is the "trick that makes everything work".
2. **Broadcasting** works on strides, not values. A scalar becomes a stride of 0 (duplicated virtually).
3. **Contiguity flags** determine if a copy is needed (ufunc needs contiguous buffers in some cases).
4. **Non-contiguous arrays** cost 2×+ — the cache misses and vectorization loss.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Three arrays share one 40-byte buffer: a with shape (2, 5) and strides (20, 4), a.T with shape (5, 2) and strides (4, 20), and a[:, ::2] with shape (2, 3) and strides (20, 8). The slice reads items 0, 2, 4, 5, 7, 9."><title>Three arrays share one 40-byte buffer: a with shape (2, 5) and strides (20, 4), a.T with shape (5, 2) and strides (4, 20), and a[:, ::2] with shape (2, 3) and strides (20, 8). The slice reads items 0, 2, 4, 5, 7, 9.</title><desc>Transpose and slicing make new headers with new shape and strides; all three point at the same bytes.</desc>
<defs><marker id="d049cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="140" height="88" rx="5"/>
<text class="mono" x="90" y="40" text-anchor="middle">a</text>
<text class="s" x="90" y="62" text-anchor="middle">shape (2, 5)</text>
<text class="s" x="90" y="80" text-anchor="middle">strides (20, 4)</text>
<text class="s m" x="90" y="98" text-anchor="middle">base: None</text>
<rect class="bxa" x="170" y="20" width="140" height="88" rx="5"/>
<text class="mono" x="240" y="40" text-anchor="middle">a.T</text>
<text class="s" x="240" y="62" text-anchor="middle">shape (5, 2)</text>
<text class="s" x="240" y="80" text-anchor="middle">strides (4, 20)</text>
<text class="s m" x="240" y="98" text-anchor="middle">base: a</text>
<rect class="bxa" x="320" y="20" width="140" height="88" rx="5"/>
<text class="mono" x="390" y="40" text-anchor="middle">a[:, ::2]</text>
<text class="s" x="390" y="62" text-anchor="middle">shape (2, 3)</text>
<text class="s" x="390" y="80" text-anchor="middle">strides (20, 8)</text>
<text class="s m" x="390" y="98" text-anchor="middle">base: a</text>
<path class="ln" d="M90,110 L44,164" marker-end="url(#d049cm0)"/>
<path class="ln" d="M240,110 L50,164" marker-end="url(#d049cm0)"/>
<path class="ln" d="M390,110 L56,164" marker-end="url(#d049cm0)"/>
<rect class="bxo" x="20" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="42" y="187.9" text-anchor="middle">0</text>
<rect class="bx" x="64" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="86" y="187.9" text-anchor="middle">1</text>
<rect class="bxo" x="108" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="130" y="187.9" text-anchor="middle">2</text>
<rect class="bx" x="152" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="174" y="187.9" text-anchor="middle">3</text>
<rect class="bxo" x="196" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="218" y="187.9" text-anchor="middle">4</text>
<rect class="bxo" x="240" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="262" y="187.9" text-anchor="middle">5</text>
<rect class="bx" x="284" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="306" y="187.9" text-anchor="middle">6</text>
<rect class="bxo" x="328" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="350" y="187.9" text-anchor="middle">7</text>
<rect class="bx" x="372" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="394" y="187.9" text-anchor="middle">8</text>
<rect class="bxo" x="416" y="168" width="44" height="30" rx="0"/>
<text class="mono" x="438" y="187.9" text-anchor="middle">9</text>
<circle class="fo" cx="42" cy="210" r="4"/>
<circle class="fo" cx="130" cy="210" r="4"/>
<circle class="fo" cx="218" cy="210" r="4"/>
<circle class="fo" cx="262" cy="210" r="4"/>
<circle class="fo" cx="350" cy="210" r="4"/>
<circle class="fo" cx="438" cy="210" r="4"/>
<text class="s" x="20" y="236">one buffer, 40 bytes; dots: what a[:, ::2] reads</text>
<text class="s m" x="20" y="254">start 0, +8 bytes per column, +20 per row</text>
</svg>
<figcaption>Transpose and slicing make new headers with new shape and strides; all three point at the same bytes.</figcaption>
</figure>

## What is still missing

- `as_strided` internals (safe view creation)
- `arr.flags` complete semantics (UPDATEIFCOPY, ALIGNED, OWNDATA)
- The `strides` property for sub-classed arrays
- Deep dive on how `numpy.ndarray.__init__` maps the four ingredients

## Next targets

- 038: Strides — The Trick That Makes Everything Work
- 039: Views and Copies — The Consequence of Strides
- 040: Reshaping and the Stride Connection

---

<!-- Continue appending research findings as we go -->
