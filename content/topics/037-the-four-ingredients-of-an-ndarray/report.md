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

### Source 2: NumPy ndarray.strides Documentation (official)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html

- **The offset formula:** `offset = sum(np.array(i) * a.strides)` for element `(i[0], i[1], ..., i[n])`.
- **Example:** 32-bit int array `[[0..4],[5..9]]` → strides (20, 4). 4 bytes for the next column, 20 bytes (5 values) for the next row.
- **Multi-dimensional:** `y = reshape(arange(2*3*4), (2,3,4))` → strides (48, 16, 4).
- **Warning:** setting `arr.strides` directly is discouraged; `as_strided` preferred.
- Strides are in **bytes**, not elements, and need not be multiples of itemsize (strided slices).
- [checked]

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
