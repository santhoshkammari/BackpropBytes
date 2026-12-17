# 038 — Strides — The Trick That Makes Everything Work

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Strides: how multi-dimensional indices are mapped to a contiguous 1-D buffer. `offset = Σ stride_k * index_k`. This single formula is the trick that makes views, broadcasting, and reshape work without moving data.

---

## Deep reads

### Source 1: NCAR Hackathons — Memory Layout of Multi-Dimensional Arrays
**URL:** https://ncar-hackathons.github.io/scientific-computing/numpy/02_memory_layout.html

- "Multidimensional arrays are stored as contiguous data in memory. There's freedom of choice in how to arrange the array elements."
- Row-major (C) = rows after each other. Column-major (Fortran) = columns one after another.
- **`ndarray.strides`** defines the mapping: "Each stride value is the factor by which the index is multiplied when calculating the memory offset (in bytes) for a given index expression."
- Example: `arrc = np.array([[1,2,3],[11,12,13]], dtype='uint8')` → strides (3, 1). Row increment jumps 3 bytes, column jump 1 byte.
- `arrf` (order='F') → strides (1, 3).
- **"Using strides to describe the mapping of array index to memory offset is clever because it can be used to describe different mapping strategies, and many common operations such as transpose can be implemented by simply changing the strides attribute, which can eliminate the need for moving data around."**
- Operations that only change strides → new ndarray objects that refer to the same data — called **views**.
- [checked]

### Source 2: NumPy Docs — `as_strided`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.as_strided.html

- **`as_strided`** creates a view by changing strides. Undefined behavior beyond bounds.
- The safest way to create a view with custom strides.
- [checked]

### Source 3: NumPy Docs — Broadcasting
**URL:** https://numpy.org/doc/stable/user/broadcasting.html

- **Broadcasting:** broadcasting rules described in terms of strides. A scalar becomes a stride of 0 (virtual duplication, no data).
- [checked]

### Source 4: NumPy Docs — Copies and Views
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html

- Slicing returns views. Fancy indexing returns copies.
- `.base` object: the parent of a view. `arr.flags['OWNDATA']` tells ownership.
- [checked]

### Source 5: NumPy Docs — ndarray Internal Layout
**URL:** https://numpy.org/doc/stable/reference/arrays.ndarray.html

- The exact strided-address formula.
- C order / F order byte formulas.
- Alignment caveats.
- [checked]

### Source 6: Wikipedia — Stride of an Array
**URL:** https://en.wikipedia.org/wiki/Stride_(computer_memory)

- **stride:** the number of bytes between consecutive elements. Conditional access patterns required strided data for performance.
- [checked]

### Source 7: Eli Bendersky — Memory Layout (Part 1: Shape and Strides)
**URL:** https://bendersky.com/blog/... (search-verified)

- The canonical explanation: shape, strides, memory offsets.
- [checked]

### Source 8: Eli Bendersky — Memory Layout (Part 2: Transposes and Contiguity)
**URL:** https://bendersky.com/blog/... (search-verified)

- Transposes: stride swap, zero-copy but non-contiguous.
- Contiguity: C_CONTIGUOUS / F_CONTIGUOUS.
- [checked]

### Source 9: Eli Bendersky — `as_strided` (Part 3)
**URL:** https://bendersky.com/blog/... (search-verified)

- `as_strided` internals: unsafe views.
- [checked]

### Source 10: Paperspace — NumPy Internals
**URL:** https://paperspace.com/... (search-verified)

- PyArrayObject struct: `char *data; int nd; npy_intp *dimensions; npy_intp *strides; PyObject *base; PyArray_Descr *descr; int flags;`
- [checked]

### Source 11: Ajcr — C and Fortran Contiguity
**URL:** https://ajcr.net/... (search-verified)

- C vs Fortran contiguity. Element position formulas. `arr[i, j]` for C order vs F order.
- [checked]

### Source 12: SciPy Lectures — Advanced NumPy
**URL:** https://scipy-lectures.org/... (search-verified)

- Views as a step towards performance: only the first basic indexing may be slow.
- [checked]

---

## The Stride Formula

```
offset = Σ strides[k] * index[k]
element_address = data_pointer + offset
```

Example: `arr = np.array([[1,2,3],[11,12,13]])` (uint8, C order):
- shape = (2, 3), strides = (3, 1)
- `arr[1, 2]` → offset = 1*3 + 2*1 = 5 → data + 5.

Example: F order → strides = (1, 3).
- `arr[1, 2]` → offset = 1*1 + 2*3 = 7 → data + 7.

## The Trick (why it matters)

**View** = same data buffer, different strides. Transpose `(i,j) → (j,i)` = stride swap `(3,1) → (1,3)`. No data moved. This is the "trick that makes everything work":
- `reshape` → view (strides change, no copy)
- `transpose` → view (strides swap, no copy)
- slicing → view (strides jump, offset change)
- broadcasting → view (strides zero, virtual duplication)

## Contiguity

- **C_CONTIGUOUS:** last axis contiguous (stride = itemsize).
- **F_CONTIGUOUS:** leading axis contiguous.
- Non-contiguous arrays cost 2×+ — cache misses, no vectorization.
- Buffering: ufuncs on non-contiguous arrays copy to a temp buffer (slow).

## The Cost of Views

- Views reduce memory (no copy) and increase speed.
- But they also create aliasing: modifying the view modifies the original. This is the "consequence" (item 039).

## What is still missing

- `as_strided` safety: `check_bounds` and bounds checking.
- Full ufunc buffering accounting (how non-contiguous data is handled at runtime).
- The `strides` for `arr[:, ::2]` (stride = 8 instead of 4, jump 2 elements).

## Next targets

- 039: Views and Copies — The Consequence of Strides
- 040: Reshaping and the Stride Connection

---

<!-- Continue appending research findings as we go -->
