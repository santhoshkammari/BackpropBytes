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

<figure class="dg">
<svg viewBox="0 0 480 208" role="img" aria-label="The uint8 array [[1,2,3],[11,12,13]] in C order is six bytes 1, 2, 3, 11, 12, 13. Element [1,2] sits at offset 1 times 3 plus 2 times 1, which is 5, and holds 13."><title>The uint8 array [[1,2,3],[11,12,13]] in C order is six bytes 1, 2, 3, 11, 12, 13. Element [1,2] sits at offset 1 times 3 plus 2 times 1, which is 5, and holds 13.</title><desc>In C order with strides (3, 1), one row step jumps 3 bytes and one column step jumps 1 byte, so [1, 2] lands on byte 5.</desc>
<defs><marker id="d050am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d050am1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">arr[1, 2]: offset = 1·3 + 2·1 = 5</text>
<rect class="bx" x="60" y="96" width="60" height="34" rx="0"/>
<text class="mono" x="90" y="117.9" text-anchor="middle">1</text>
<text class="s mono" x="90" y="148" text-anchor="middle">[0,0]</text>
<text class="s m" x="90" y="168" text-anchor="middle">0</text>
<rect class="bx" x="120" y="96" width="60" height="34" rx="0"/>
<text class="mono" x="150" y="117.9" text-anchor="middle">2</text>
<text class="s mono" x="150" y="148" text-anchor="middle">[0,1]</text>
<text class="s m" x="150" y="168" text-anchor="middle">1</text>
<rect class="bx" x="180" y="96" width="60" height="34" rx="0"/>
<text class="mono" x="210" y="117.9" text-anchor="middle">3</text>
<text class="s mono" x="210" y="148" text-anchor="middle">[0,2]</text>
<text class="s m" x="210" y="168" text-anchor="middle">2</text>
<rect class="bx" x="240" y="96" width="60" height="34" rx="0"/>
<text class="mono" x="270" y="117.9" text-anchor="middle">11</text>
<text class="s mono" x="270" y="148" text-anchor="middle">[1,0]</text>
<text class="s m" x="270" y="168" text-anchor="middle">3</text>
<rect class="bx" x="300" y="96" width="60" height="34" rx="0"/>
<text class="mono" x="330" y="117.9" text-anchor="middle">12</text>
<text class="s mono" x="330" y="148" text-anchor="middle">[1,1]</text>
<text class="s m" x="330" y="168" text-anchor="middle">4</text>
<rect class="bxa" x="360" y="96" width="60" height="34" rx="0"/>
<text class="mono" x="390" y="117.9" text-anchor="middle">13</text>
<text class="s mono" x="390" y="148" text-anchor="middle">[1,2]</text>
<text class="s m" x="390" y="168" text-anchor="middle">5</text>
<text class="s m" x="20" y="168">byte</text>
<text class="s m" x="20" y="148">index</text>
<path class="la" d="M90,94 Q180,38 268,94" marker-end="url(#d050am1)"/>
<text class="s ac" x="180" y="56" text-anchor="middle">+3: next row</text>
<path class="la" d="M272,94 Q300,72 328,94" marker-end="url(#d050am1)"/>
<text class="s ac" x="300" y="72" text-anchor="middle">+1</text>
<path class="la" d="M332,94 Q360,72 388,94" marker-end="url(#d050am1)"/>
<text class="s ac" x="360" y="72" text-anchor="middle">+1</text>
<text class="s m" x="20" y="198">shape (2, 3), strides (3, 1), 1 byte per item</text>
</svg>
<figcaption>In C order with strides (3, 1), one row step jumps 3 bytes and one column step jumps 1 byte, so [1, 2] lands on byte 5.</figcaption>
</figure>

Example: F order → strides = (1, 3).
- `arr[1, 2]` → offset = 1*1 + 2*3 = 7 → data + 7.

## The Trick (why it matters)

**View** = same data buffer, different strides. Transpose `(i,j) → (j,i)` = stride swap `(3,1) → (1,3)`. No data moved. This is the "trick that makes everything work":
- `reshape` → view (strides change, no copy)
- `transpose` → view (strides swap, no copy)
- slicing → view (strides jump, offset change)
- broadcasting → view (strides zero, virtual duplication)

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="One six-byte buffer 1, 2, 3, 11, 12, 13 seen three ways: arr.T has shape (3, 2) and strides (1, 3); arr[:, ::2] has shape (2, 2) and strides (3, 2) and shows 1, 3, 11, 13; broadcast_to of row 0 to shape (2, 3) has strides (0, 1) and shows 1, 2, 3 twice."><title>One six-byte buffer 1, 2, 3, 11, 12, 13 seen three ways: arr.T has shape (3, 2) and strides (1, 3); arr[:, ::2] has shape (2, 2) and strides (3, 2) and shows 1, 3, 11, 13; broadcast_to of row 0 to shape (2, 3) has strides (0, 1) and shows 1, 2, 3 twice.</title><desc>Each view only changes shape and strides; a stride of 0 repeats the same bytes, so broadcasting copies nothing.</desc>
<defs><marker id="d050bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one 6-byte buffer (uint8)</text>
<rect class="bxo" x="90" y="34" width="50" height="30" rx="0"/>
<text class="mono" x="115" y="53.9" text-anchor="middle">1</text>
<text class="s m" x="115" y="80" text-anchor="middle">0</text>
<rect class="bxo" x="140" y="34" width="50" height="30" rx="0"/>
<text class="mono" x="165" y="53.9" text-anchor="middle">2</text>
<text class="s m" x="165" y="80" text-anchor="middle">1</text>
<rect class="bxo" x="190" y="34" width="50" height="30" rx="0"/>
<text class="mono" x="215" y="53.9" text-anchor="middle">3</text>
<text class="s m" x="215" y="80" text-anchor="middle">2</text>
<rect class="bxo" x="240" y="34" width="50" height="30" rx="0"/>
<text class="mono" x="265" y="53.9" text-anchor="middle">11</text>
<text class="s m" x="265" y="80" text-anchor="middle">3</text>
<rect class="bxo" x="290" y="34" width="50" height="30" rx="0"/>
<text class="mono" x="315" y="53.9" text-anchor="middle">12</text>
<text class="s m" x="315" y="80" text-anchor="middle">4</text>
<rect class="bxo" x="340" y="34" width="50" height="30" rx="0"/>
<text class="mono" x="365" y="53.9" text-anchor="middle">13</text>
<text class="s m" x="365" y="80" text-anchor="middle">5</text>
<text class="s m" x="20" y="80">byte</text>
<text class="s mono" x="90" y="110" text-anchor="middle">arr.T</text>
<rect class="bx" x="56" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="73" y="141.2" text-anchor="middle">1</text>
<rect class="bx" x="90" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="107" y="141.2" text-anchor="middle">11</text>
<rect class="bx" x="56" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="73" y="175.2" text-anchor="middle">2</text>
<rect class="bx" x="90" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="107" y="175.2" text-anchor="middle">12</text>
<rect class="bx" x="56" y="188" width="34" height="34" rx="0"/>
<text class="s mono" x="73" y="209.2" text-anchor="middle">3</text>
<rect class="bx" x="90" y="188" width="34" height="34" rx="0"/>
<text class="s mono" x="107" y="209.2" text-anchor="middle">13</text>
<text class="s" x="90" y="238" text-anchor="middle">shape (3, 2)</text>
<text class="s" x="90" y="256" text-anchor="middle">strides (1, 3)</text>
<text class="s mono" x="240" y="110" text-anchor="middle">arr[:, ::2]</text>
<rect class="bxa" x="206" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="223" y="141.2" text-anchor="middle">1</text>
<rect class="bxa" x="240" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="257" y="141.2" text-anchor="middle">3</text>
<rect class="bxa" x="206" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="223" y="175.2" text-anchor="middle">11</text>
<rect class="bxa" x="240" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="257" y="175.2" text-anchor="middle">13</text>
<text class="s" x="240" y="238" text-anchor="middle">shape (2, 2)</text>
<text class="s ac" x="240" y="256" text-anchor="middle">strides (3, 2)</text>
<text class="s mono" x="390" y="110" text-anchor="middle">broadcast_to</text>
<rect class="bxw" x="339" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="356" y="141.2" text-anchor="middle">1</text>
<rect class="bxw" x="373" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="390" y="141.2" text-anchor="middle">2</text>
<rect class="bxw" x="407" y="120" width="34" height="34" rx="0"/>
<text class="s mono" x="424" y="141.2" text-anchor="middle">3</text>
<rect class="bxw" x="339" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="356" y="175.2" text-anchor="middle">1</text>
<rect class="bxw" x="373" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="390" y="175.2" text-anchor="middle">2</text>
<rect class="bxw" x="407" y="154" width="34" height="34" rx="0"/>
<text class="s mono" x="424" y="175.2" text-anchor="middle">3</text>
<text class="s" x="390" y="238" text-anchor="middle">shape (2, 3)</text>
<text class="s ac" x="390" y="256" text-anchor="middle">strides (0, 1)</text>
</svg>
<figcaption>Each view only changes shape and strides; a stride of 0 repeats the same bytes, so broadcasting copies nothing.</figcaption>
</figure>

## Contiguity

- **C_CONTIGUOUS:** last axis contiguous (stride = itemsize).
- **F_CONTIGUOUS:** leading axis contiguous.
- Non-contiguous arrays cost 2×+ — cache misses, no vectorization.
- Buffering: ufuncs on non-contiguous arrays copy to a temp buffer (slow).

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="The same 2 by 3 uint8 matrix stored two ways. C order stores 1, 2, 3, 11, 12, 13 with strides (3, 1). F order stores 1, 11, 2, 12, 3, 13 with strides (1, 2). Element [0,1], value 2, is at byte 1 in C order and byte 2 in F order."><title>The same 2 by 3 uint8 matrix stored two ways. C order stores 1, 2, 3, 11, 12, 13 with strides (3, 1). F order stores 1, 11, 2, 12, 3, 13 with strides (1, 2). Element [0,1], value 2, is at byte 1 in C order and byte 2 in F order.</title><desc>C order keeps each row together (last axis contiguous); F order keeps each column together (first axis contiguous), so the strides differ.</desc>
<defs><marker id="d050cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">C order: strides (3, 1)</text>
<rect class="bx" x="60" y="36" width="60" height="34" rx="0"/>
<text class="mono" x="90" y="57.9" text-anchor="middle">1</text>
<text class="s mono" x="90" y="88" text-anchor="middle">[0,0]</text>
<text class="s m" x="90" y="108" text-anchor="middle">0</text>
<rect class="bxa" x="120" y="36" width="60" height="34" rx="0"/>
<text class="mono" x="150" y="57.9" text-anchor="middle">2</text>
<text class="s mono" x="150" y="88" text-anchor="middle">[0,1]</text>
<text class="s m" x="150" y="108" text-anchor="middle">1</text>
<rect class="bx" x="180" y="36" width="60" height="34" rx="0"/>
<text class="mono" x="210" y="57.9" text-anchor="middle">3</text>
<text class="s mono" x="210" y="88" text-anchor="middle">[0,2]</text>
<text class="s m" x="210" y="108" text-anchor="middle">2</text>
<rect class="bx" x="240" y="36" width="60" height="34" rx="0"/>
<text class="mono" x="270" y="57.9" text-anchor="middle">11</text>
<text class="s mono" x="270" y="88" text-anchor="middle">[1,0]</text>
<text class="s m" x="270" y="108" text-anchor="middle">3</text>
<rect class="bx" x="300" y="36" width="60" height="34" rx="0"/>
<text class="mono" x="330" y="57.9" text-anchor="middle">12</text>
<text class="s mono" x="330" y="88" text-anchor="middle">[1,1]</text>
<text class="s m" x="330" y="108" text-anchor="middle">4</text>
<rect class="bx" x="360" y="36" width="60" height="34" rx="0"/>
<text class="mono" x="390" y="57.9" text-anchor="middle">13</text>
<text class="s mono" x="390" y="88" text-anchor="middle">[1,2]</text>
<text class="s m" x="390" y="108" text-anchor="middle">5</text>
<text class="s m" x="20" y="88">index</text>
<text class="s m" x="20" y="108">byte</text>
<text class="h" x="20" y="140">F order: strides (1, 2)</text>
<rect class="bx" x="60" y="152" width="60" height="34" rx="0"/>
<text class="mono" x="90" y="173.9" text-anchor="middle">1</text>
<text class="s mono" x="90" y="204" text-anchor="middle">[0,0]</text>
<text class="s m" x="90" y="224" text-anchor="middle">0</text>
<rect class="bx" x="120" y="152" width="60" height="34" rx="0"/>
<text class="mono" x="150" y="173.9" text-anchor="middle">11</text>
<text class="s mono" x="150" y="204" text-anchor="middle">[1,0]</text>
<text class="s m" x="150" y="224" text-anchor="middle">1</text>
<rect class="bxa" x="180" y="152" width="60" height="34" rx="0"/>
<text class="mono" x="210" y="173.9" text-anchor="middle">2</text>
<text class="s mono" x="210" y="204" text-anchor="middle">[0,1]</text>
<text class="s m" x="210" y="224" text-anchor="middle">2</text>
<rect class="bx" x="240" y="152" width="60" height="34" rx="0"/>
<text class="mono" x="270" y="173.9" text-anchor="middle">12</text>
<text class="s mono" x="270" y="204" text-anchor="middle">[1,1]</text>
<text class="s m" x="270" y="224" text-anchor="middle">3</text>
<rect class="bx" x="300" y="152" width="60" height="34" rx="0"/>
<text class="mono" x="330" y="173.9" text-anchor="middle">3</text>
<text class="s mono" x="330" y="204" text-anchor="middle">[0,2]</text>
<text class="s m" x="330" y="224" text-anchor="middle">4</text>
<rect class="bx" x="360" y="152" width="60" height="34" rx="0"/>
<text class="mono" x="390" y="173.9" text-anchor="middle">13</text>
<text class="s mono" x="390" y="204" text-anchor="middle">[1,2]</text>
<text class="s m" x="390" y="224" text-anchor="middle">5</text>
<text class="s m" x="20" y="204">index</text>
<text class="s m" x="20" y="224">byte</text>
<text class="s" x="20" y="258">[0, 1] = 2: C byte 0·3+1·1 = 1, F byte 0·1+1·2 = 2</text>
</svg>
<figcaption>C order keeps each row together (last axis contiguous); F order keeps each column together (first axis contiguous), so the strides differ.</figcaption>
</figure>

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
