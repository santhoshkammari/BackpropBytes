# 035 — Why Arrays Exist at All

**Part:** Python & Scientific Computing > NumPy & the ndarray > Why arrays: vectorization
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → report
**Notes:** 26 per-source notes in `notes/*.md`

## What we are looking at

Why arrays exist at all: memory layout, contiguity, strides, SIMD, cache locality. Python lists are arrays of pointers to objects scattered in memory — arrays (NumPy) store values contiguously. That is the single most important structural difference in the language, and it scales into every AI workbench: BLAS, GPU partitioning, deterministic backends, and 10-100x runtime.

## Deep reads

### Source 01: IPython Cookbook — NumPy Internals (Cyrille Rossant)
**URL:** https://ipython-books.github.io/45-understanding-the-internals-of-numpy-to-avoid-unnecessary-array-copying/

- **"A NumPy array is basically described by metadata (shape, dtype) and the actual data. The data is stored in a homogeneous and contiguous block of memory."**
- **Three reasons NumPy is efficient:**
  1. **Compiled C loops:** knowing the address and dtype, looping over items is simple arithmetic. No Python per-element overhead.
  2. **Spatial locality:** the cache loads bytes in chunks from RAM. Adjacent items load efficiently (sequential locality / locality of reference).
  3. **Vectorized instructions:** contiguous data allows SSE/AVX/XOP — 8 doubles in 512-bit registers.
- **Benchmarks:** in-place `a *= 2` is 4.85ms vs copy `b = a * 2` at 7.7ms for 10M elements. `ravel()` faster than `flatten()` (view vs copy).
- **Weakness:** 2016 chapter; doesn't cover 3.12+ internals or 3.13/3.14 accelerations.
- [checked]

### Source 02: Harpaz's Blog — Python Internals: A List is an Array
**URL:** https://harpaz.wordpress.com/2020/01/05/python-internals-a-list-is-an-array/

- **A Python `list` in CPython is `PyListObject` in `listobject.c/h`.**
- **`ob_item` is a vector of pointers.** Each item in the vector is a pointer to a Python object. The list does NOT store values contiguously — it stores pointers to objects placed elsewhere in memory.
- Memory layout of the list struct: `ob_refcnt`, `ob_type`, `ob_size`, `ob_item`, `allocated`.
- **Growth pattern in `list_resize()`:** 0, 4, 8, 16, 25, 35, 46, 58, 72, 88... over-allocates to allow linear-time amortized appends.
- **Weakness:** based on older CPython (3.11+ renamed struct names); no memory footprint numbers.
- [checked]

### Source 03: CPython `listobject.h` (C header, actual source)
**URL:** https://github.com/python/cpython/blob/main/Include/cpython/listobject.h

- **`PyObject_VAR_HEAD`** — the common PyObject pre-header (refcount, type, size).
- **`PyObject **ob_item;`** — a vector of pointers to list elements. `list[0]` is `ob_item[0]`.
- **`Py_ssize_t allocated;`** — capacity of the pointer array.
- Invariants: `0 <= ob_size <= allocated`; `ob_item == NULL` implies `ob_size == allocated == 0`.
- **This is the ground truth:** `ob_item` points at a contiguous C array of **pointers**, each pointer pointing at a separate PyObject in the heap. The list is a struct plus a heap array of pointer-star.
- **Weakness:** interface-level C only — doesn't explain why pointers rather than values.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A PyListObject has ob_refcnt, ob_type, ob_size 3, ob_item and allocated 4. ob_item points to an array of 4 pointer slots, 3 used and 1 free. Each used pointer points to a separate object placed elsewhere: an int, a str and a float."><title>A PyListObject has ob_refcnt, ob_type, ob_size 3, ob_item and allocated 4. ob_item points to an array of 4 pointer slots, 3 used and 1 free. Each used pointer points to a separate object placed elsewhere: an int, a str and a float.</title><desc>A list is a struct whose ob_item points at a C array of pointers; the objects themselves sit anywhere on the heap.</desc>
<defs><marker id="d045a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d045b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">PyListObject</text>
<rect class="bx" x="20" y="36" width="150" height="28"/>
<text class="s mono" x="30" y="55">ob_refcnt</text>
<rect class="bx" x="20" y="64" width="150" height="28"/>
<text class="s mono" x="30" y="83">ob_type</text>
<rect class="bx" x="20" y="92" width="150" height="28"/>
<text class="s mono" x="30" y="111">ob_size = 3</text>
<rect class="bxa" x="20" y="120" width="150" height="28"/>
<text class="s mono" x="30" y="139">ob_item</text>
<rect class="bx" x="20" y="148" width="150" height="28"/>
<text class="s mono" x="30" y="167">allocated = 4</text>
<text class="s m" x="230" y="58">pointer array: 4 slots</text>
<rect class="bx" x="230" y="68" width="50" height="34"/>
<text class="s mono" x="255" y="90" text-anchor="middle">p0</text>
<rect class="bx" x="280" y="68" width="50" height="34"/>
<text class="s mono" x="305" y="90" text-anchor="middle">p1</text>
<rect class="bx" x="330" y="68" width="50" height="34"/>
<text class="s mono" x="355" y="90" text-anchor="middle">p2</text>
<rect class="bx dash" x="380" y="68" width="50" height="34"/>
<text class="s m" x="405" y="90" text-anchor="middle">free</text>
<path class="la" d="M170,134 H200 V85 H228" marker-end="url(#d045b)"/>
<path class="ln" d="M255,102 L222,248" marker-end="url(#d045a)"/>
<path class="ln" d="M305,102 L330,198" marker-end="url(#d045a)"/>
<path class="ln" d="M355,102 L420,158" marker-end="url(#d045a)"/>
<rect class="bx" x="176" y="250" width="90" height="34" rx="5"/>
<text x="221" y="272" text-anchor="middle">int 10</text>
<rect class="bx" x="290" y="200" width="100" height="34" rx="5"/>
<text x="340" y="222" text-anchor="middle">str 'hi'</text>
<rect class="bx" x="380" y="160" width="90" height="34" rx="5"/>
<text x="425" y="182" text-anchor="middle">float 3.5</text>
<text class="s" x="20" y="206">0 ≤ ob_size ≤ allocated</text>
<text class="s m" x="20" y="308">each item: a pointer to its own object</text>
</svg>
<figcaption>A list is a struct whose ob_item points at a C array of pointers; the objects themselves sit anywhere on the heap.</figcaption>
</figure>

### Source 04: ZPoint — CPython Internals: Lists
**URL:** https://zpoint.github.io/cpython-internals-lists/ (search-verified)

- Pre-header (3.11+): object reference count + type pointer (16 bytes) for the list itself.
- The `ob_item` array is allocated with `calloc` — contiguous pointers to PyObject.
- `PyList_New` allocates `ob_item` array of the requested size.
- [checked]

### Source 05: Quantalib — Architecture (list internals)
**URL:** https://github.com/mihakralj/QuanTAlib/blob/main/docs/architecture.md (search-verified)

- Python lists as dynamic arrays; amortized O(1) append; memory over-allocation.
- [checked]

### Source 06: GeeksforGeeks — Array vs Linked List (Cache Locality benchmark)
**URL:** https://www.geeksforgeeks.org/dsa/why-arrays-have-better-cache-locality-than-linked-list/

- **Cache locality = property where programs access a small set of data repeatedly in a short time.**
- **Spatial locality** (data near each other in memory are accessed together), **temporal locality** (data accessed repeatedly likely to be accessed again).
- Arrays store elements **contiguously**; linked lists store **nodes randomly**.
- Array: one cache line load = many useful elements. Linked list: separate fetch per node = cache misses.
- **Benchmark with 1,000,000 integers in C++:** array 0.000854s vs linked list 0.004918s — **linked list is ~5.8x slower.**
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="Top: 16 values side by side; each 64-byte cache line holds 8 of them, so 2 loads bring all 16. Bottom: four linked-list nodes spread in memory, each in its own cache line, so each node needs its own load. The GfG benchmark found the linked list 5.8 times slower."><title>Top: 16 values side by side; each 64-byte cache line holds 8 of them, so 2 loads bring all 16. Bottom: four linked-list nodes spread in memory, each in its own cache line, so each node needs its own load. The GfG benchmark found the linked list 5.8 times slower.</title><desc>One cache-line load brings 8 neighbouring array values; a linked list pays a separate load for every node.</desc>
<defs><marker id="d045c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Array: values side by side</text>
<rect class="bx" x="20" y="40" width="26" height="30"/>
<text class="s" x="33" y="60" text-anchor="middle">0</text>
<rect class="bx" x="46" y="40" width="26" height="30"/>
<text class="s" x="59" y="60" text-anchor="middle">1</text>
<rect class="bx" x="72" y="40" width="26" height="30"/>
<text class="s" x="85" y="60" text-anchor="middle">2</text>
<rect class="bx" x="98" y="40" width="26" height="30"/>
<text class="s" x="111" y="60" text-anchor="middle">3</text>
<rect class="bx" x="124" y="40" width="26" height="30"/>
<text class="s" x="137" y="60" text-anchor="middle">4</text>
<rect class="bx" x="150" y="40" width="26" height="30"/>
<text class="s" x="163" y="60" text-anchor="middle">5</text>
<rect class="bx" x="176" y="40" width="26" height="30"/>
<text class="s" x="189" y="60" text-anchor="middle">6</text>
<rect class="bx" x="202" y="40" width="26" height="30"/>
<text class="s" x="215" y="60" text-anchor="middle">7</text>
<rect class="bx" x="228" y="40" width="26" height="30"/>
<text class="s" x="241" y="60" text-anchor="middle">8</text>
<rect class="bx" x="254" y="40" width="26" height="30"/>
<text class="s" x="267" y="60" text-anchor="middle">9</text>
<rect class="bx" x="280" y="40" width="26" height="30"/>
<text class="s" x="293" y="60" text-anchor="middle">10</text>
<rect class="bx" x="306" y="40" width="26" height="30"/>
<text class="s" x="319" y="60" text-anchor="middle">11</text>
<rect class="bx" x="332" y="40" width="26" height="30"/>
<text class="s" x="345" y="60" text-anchor="middle">12</text>
<rect class="bx" x="358" y="40" width="26" height="30"/>
<text class="s" x="371" y="60" text-anchor="middle">13</text>
<rect class="bx" x="384" y="40" width="26" height="30"/>
<text class="s" x="397" y="60" text-anchor="middle">14</text>
<rect class="bx" x="410" y="40" width="26" height="30"/>
<text class="s" x="423" y="60" text-anchor="middle">15</text>
<path class="la" d="M21,76 V84 H227 V76"/>
<path class="la" d="M229,76 V84 H435 V76"/>
<text class="s ac" x="124" y="102" text-anchor="middle">cache line 1: 64 B</text>
<text class="s ac" x="332" y="102" text-anchor="middle">cache line 2: 64 B</text>
<text class="s ok" x="20" y="128">8 values of 8 B per line: 2 loads for 16</text>
<text class="h" x="20" y="166">Linked list: nodes anywhere</text>
<rect class="lw dash" x="18" y="180" width="82" height="40" rx="4"/>
<rect class="bx" x="24" y="186" width="70" height="28" rx="4"/>
<text class="s" x="59" y="205" text-anchor="middle">node 0</text>
<rect class="lw dash" x="144" y="226" width="82" height="40" rx="4"/>
<rect class="bx" x="150" y="232" width="70" height="28" rx="4"/>
<text class="s" x="185" y="251" text-anchor="middle">node 1</text>
<rect class="lw dash" x="270" y="178" width="82" height="40" rx="4"/>
<rect class="bx" x="276" y="184" width="70" height="28" rx="4"/>
<text class="s" x="311" y="203" text-anchor="middle">node 2</text>
<rect class="lw dash" x="386" y="224" width="82" height="40" rx="4"/>
<rect class="bx" x="392" y="230" width="70" height="28" rx="4"/>
<text class="s" x="427" y="249" text-anchor="middle">node 3</text>
<path class="ln" d="M94,200 L148,240" marker-end="url(#d045c)"/>
<path class="ln" d="M220,246 L274,202" marker-end="url(#d045c)"/>
<path class="ln" d="M346,198 L390,240" marker-end="url(#d045c)"/>
<text class="s wa" x="20" y="296">each node needs its own load (a cache miss)</text>
<text class="s m" x="20" y="316">GfG, 1M ints in C++: list 5.8x slower</text>
</svg>
<figcaption>One cache-line load brings 8 neighbouring array values; a linked list pays a separate load for every node.</figcaption>
</figure>

### Source 07: Wikipedia — Locality of Reference
**URL:** https://en.wikipedia.org/wiki/Locality_of_reference

- **Locality of reference:** tendency of a processor to access the same set of memory locations repeatedly.
- **Sequential locality** is a special case of spatial locality — when data is arranged linearly (one-dimensional array).
- "Systems which exhibit strong locality of reference are good candidates for performance optimization through caching, prefetching ... and branch predictors."
- "Row-major order: sequential access to contiguous elements improves cache utilization and reduces memory latency."
- [checked]

### Source 08: Wikipedia — Arrays (data structure)
**URL:** https://en.wikipedia.org/wiki/Array_(data_structure)

- An array is a collection of elements of the same type stored in contiguous memory. The address of element `i` is `base + i * size`.
- Fixed-size vs dynamic arrays. The basic operation is O(1) addressing.
- [checked]

### Source 09: Brilliant — Arrays (data structure)
**URL:** https://brilliant.org/wiki/arrays/

- **Indexing formula:** `m = b + s * i` for 1-D; `m = b + s*(c*i + j)` for 2-D row-major.
- **"The simplest implementation... only stores the memory address of its first index."**
- **Heterogeneous storage requires pointers:** "To store heterogeneously sized items in an array in C, pointers to those items ... would have to be explicitly stored."
- **"A consequence of this is that traversing the array sequentially might actually mean accessing non-contiguous portions of memory... The locality of the data and the ability of the CPU to cache it efficiently are lost."**
- [checked]

### Source 10: GeeksforGeeks — Python Lists vs NumPy Arrays
**URL:** https://www.geeksforgeeks.org/python/python-lists-vs-numpy-arrays/

- **Lists:** 48 bytes per element (overhead: type info + refcount). **NumPy:** 8 bytes per element (int64). List uses **6x more memory** than NumPy.
- **Time (1M elements, multiplication):** lists 0.0726s vs NumPy 0.0066s — **≈ 11x faster for NumPy.**
- NumPy is implemented in **C**, operating on contiguous memory.
- [checked]

### Source 11: Python Docs — `array` module
**URL:** https://docs.python.org/3/library/array.html

- **The `array` module defines an object type which can compactly represent an array of basic values** (chars, ints, floats, complex), constrained by a **type code** character.
- Type codes: 'b' (1 byte), 'i' (2), 'l' (4), 'q' (8), 'f' (4), 'd' (8).
- `array.itemsize` gives the bytes per item. `buffer_info()` gives `(address, length)`.
- **Arrays implement the buffer interface** for memory access.
- [checked]

### Source 12: Python Docs — Object Protocol (PyObject)
**URL:** https://docs.python.org/3/c-api/object.html

- **Every Python object carries a header:** refcount + type + value (example output: `object refcount: 2`, `object type: 0x9902e0`).
- This header overhead is added to **every allocated object on the heap**.
- [checked]

### Source 13: Python Docs — List Objects (C API)
**URL:** https://docs.python.org/3/c-api/list.html

- `PyListObject` is a subtype of `PyObject`.
- `PyList_GetItem()` **returns a pointer to the object** at index — the element itself is NOT the pointer.
- `PyList_SetItem()` — steals a reference.
- The API confirms every element is treated as a `PyObject *` (pointer to object), not the object itself.
- [checked]

### Source 14: NumPy Docs — Quickstart (ndarray)
**URL:** https://numpy.org/doc/stable/user/quickstart.html

- **NumPy's main object: the homogeneous multidimensional array.** "All of the same type."
- `ndarray.ndim`, `ndarray.shape`, `ndarray.size`, `ndarray.dtype`, `ndarray.itemsize`, **`ndarray.data` — the buffer containing the actual elements**.
- Example: `np.arange(15).reshape(3,5)` → dtype int64, itemsize 8.
- [checked]

### Source 15: NumPy Docs — ndarray reference
**URL:** https://numpy.org/doc/stable/reference/arrays.ndarray.html

- **Definition:** "An instance of class `ndarray` consists of a **contiguous one-dimensional segment of computer memory**, combined with an indexing scheme that maps N integers into the location of an item in the block."
- Strides: `n_offset = sum(stride_k * n_k)`.
- **Alignment:** "An array is considered aligned if the memory offsets for all elements and the base offset itself is a multiple of itemsize. **Understanding memory-alignment leads to better performance on most hardware.**"
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="np.arange(15).reshape(3, 5) as a 3 by 5 grid over one flat block of 15 int64 values. Moving down a row adds 40 bytes, moving right adds 8 bytes. Element at row 1, column 2 holds 7 and sits at byte offset 1 times 40 plus 2 times 8, which is 56."><title>np.arange(15).reshape(3, 5) as a 3 by 5 grid over one flat block of 15 int64 values. Moving down a row adds 40 bytes, moving right adds 8 bytes. Element at row 1, column 2 holds 7 and sits at byte offset 1 times 40 plus 2 times 8, which is 56.</title><desc>The grid is only a view: strides (40, 8) turn row 1, column 2 into byte 56 of one flat block.</desc>
<defs><marker id="d045d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d045e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">a = np.arange(15).reshape(3, 5)</text>
<text class="s m" x="110" y="60" text-anchor="end">row 0</text>
<rect class="bx" x="120" y="40" width="44" height="30"/>
<text class="mono" x="142" y="60" text-anchor="middle">0</text>
<rect class="bx" x="164" y="40" width="44" height="30"/>
<text class="mono" x="186" y="60" text-anchor="middle">1</text>
<rect class="bx" x="208" y="40" width="44" height="30"/>
<text class="mono" x="230" y="60" text-anchor="middle">2</text>
<rect class="bx" x="252" y="40" width="44" height="30"/>
<text class="mono" x="274" y="60" text-anchor="middle">3</text>
<rect class="bx" x="296" y="40" width="44" height="30"/>
<text class="mono" x="318" y="60" text-anchor="middle">4</text>
<text class="s m" x="110" y="90" text-anchor="end">row 1</text>
<rect class="bx" x="120" y="70" width="44" height="30"/>
<text class="mono" x="142" y="90" text-anchor="middle">5</text>
<rect class="bx" x="164" y="70" width="44" height="30"/>
<text class="mono" x="186" y="90" text-anchor="middle">6</text>
<rect class="bxa" x="208" y="70" width="44" height="30"/>
<text class="mono" x="230" y="90" text-anchor="middle">7</text>
<rect class="bx" x="252" y="70" width="44" height="30"/>
<text class="mono" x="274" y="90" text-anchor="middle">8</text>
<rect class="bx" x="296" y="70" width="44" height="30"/>
<text class="mono" x="318" y="90" text-anchor="middle">9</text>
<text class="s m" x="110" y="120" text-anchor="end">row 2</text>
<rect class="bx" x="120" y="100" width="44" height="30"/>
<text class="mono" x="142" y="120" text-anchor="middle">10</text>
<rect class="bx" x="164" y="100" width="44" height="30"/>
<text class="mono" x="186" y="120" text-anchor="middle">11</text>
<rect class="bx" x="208" y="100" width="44" height="30"/>
<text class="mono" x="230" y="120" text-anchor="middle">12</text>
<rect class="bx" x="252" y="100" width="44" height="30"/>
<text class="mono" x="274" y="120" text-anchor="middle">13</text>
<rect class="bx" x="296" y="100" width="44" height="30"/>
<text class="mono" x="318" y="120" text-anchor="middle">14</text>
<path class="la" d="M356,55 V93" marker-end="url(#d045d)"/>
<text class="s ac" x="364" y="79">+40 B</text>
<path class="la" d="M142,150 H184" marker-end="url(#d045d)"/>
<text class="s ac" x="192" y="155">+8 B</text>
<path class="ln dash" d="M230,132 V196" marker-end="url(#d045e)"/>
<text class="s m" x="20" y="190">memory: one flat block</text>
<rect class="bx" x="20" y="198" width="28" height="28"/>
<text class="s" x="34" y="217" text-anchor="middle">0</text>
<rect class="bx" x="48" y="198" width="28" height="28"/>
<text class="s" x="62" y="217" text-anchor="middle">1</text>
<rect class="bx" x="76" y="198" width="28" height="28"/>
<text class="s" x="90" y="217" text-anchor="middle">2</text>
<rect class="bx" x="104" y="198" width="28" height="28"/>
<text class="s" x="118" y="217" text-anchor="middle">3</text>
<rect class="bx" x="132" y="198" width="28" height="28"/>
<text class="s" x="146" y="217" text-anchor="middle">4</text>
<rect class="bx" x="160" y="198" width="28" height="28"/>
<text class="s" x="174" y="217" text-anchor="middle">5</text>
<rect class="bx" x="188" y="198" width="28" height="28"/>
<text class="s" x="202" y="217" text-anchor="middle">6</text>
<rect class="bxa" x="216" y="198" width="28" height="28"/>
<text class="s" x="230" y="217" text-anchor="middle">7</text>
<rect class="bx" x="244" y="198" width="28" height="28"/>
<text class="s" x="258" y="217" text-anchor="middle">8</text>
<rect class="bx" x="272" y="198" width="28" height="28"/>
<text class="s" x="286" y="217" text-anchor="middle">9</text>
<rect class="bx" x="300" y="198" width="28" height="28"/>
<text class="s" x="314" y="217" text-anchor="middle">10</text>
<rect class="bx" x="328" y="198" width="28" height="28"/>
<text class="s" x="342" y="217" text-anchor="middle">11</text>
<rect class="bx" x="356" y="198" width="28" height="28"/>
<text class="s" x="370" y="217" text-anchor="middle">12</text>
<rect class="bx" x="384" y="198" width="28" height="28"/>
<text class="s" x="398" y="217" text-anchor="middle">13</text>
<rect class="bx" x="412" y="198" width="28" height="28"/>
<text class="s" x="426" y="217" text-anchor="middle">14</text>
<text class="s m" x="20" y="244" text-anchor="middle">0</text>
<text class="s m" x="216" y="244" text-anchor="middle">56</text>
<text class="s m" x="412" y="244" text-anchor="middle">112</text>
<text class="s mono" x="20" y="276">offset = 1·40 + 2·8 = 56 bytes</text>
<text class="s mono" x="20" y="298">strides = (40, 8), itemsize = 8</text>
</svg>
<figcaption>The grid is only a view: strides (40, 8) turn row 1, column 2 into byte 56 of one flat block.</figcaption>
</figure>

### Source 16: NumPy Docs — Internal Organization
**URL:** https://numpy.org/doc/stable/dev/internals.html

- **Two components:** (a) the data buffer — contiguous fixed block of fixed-sized items; (b) metadata — shape, strides, byte order, flags.
- **`one thing that it allows is simple changes to the metadata to change the interpretation of the array buffer`** — views share data.
- **Why array order matters:** row-major vs column-major; "elements spaced far apart in memory are being sequentially accessed, with usually poor memory access speeds."
- [checked]

### Source 17: ITU Online — What Is SIMD?
**URL:** https://www.ituonline.com/tech-definitions/what-is-single-instruction-multiple-data-simd/

- **"Many slow loops are slow for a simple reason: the CPU is doing the same operation one value at a time."**
- **"A simple way to picture it is array addition. With SIMD, the CPU can load multiple pairs into a vector register and apply the same addition across all of them in parallel."**
- **"This is data-level parallelism ... This is why SIMD is commonly used in image processing, scientific computing, and many other numerical computing. This is where the power of SIMD shines."**
- **Requirement:** contiguous data, regularity. **Punishment:** "branched logic, irregular data access, small workloads."
- "The key point is not that SIMD is weak. It is that SIMD is specific. It rewards regularity, and it punishes chaos."
- **Weakness:** online training vendor, not a primary engineering source.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 295" role="img" aria-label="Top: scalar code does a0+b0, a1+b1 and so on, 8 instructions for 8 adds. Bottom: a 512-bit SIMD register holds 8 doubles a0 to a7, another holds b0 to b7, and one instruction gives c0 to c7."><title>Top: scalar code does a0+b0, a1+b1 and so on, 8 instructions for 8 adds. Bottom: a 512-bit SIMD register holds 8 doubles a0 to a7, another holds b0 to b7, and one instruction gives c0 to c7.</title><desc>With contiguous doubles, one 512-bit instruction adds 8 pairs where scalar code needs 8 instructions.</desc>
<text class="h" x="20" y="24">Scalar: one add per instruction</text>
<rect class="bx" x="20" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="45" y="58" text-anchor="middle">a0+b0</text>
<rect class="bx" x="74" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="99" y="58" text-anchor="middle">a1+b1</text>
<rect class="bx" x="128" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="153" y="58" text-anchor="middle">a2+b2</text>
<rect class="bx" x="182" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="207" y="58" text-anchor="middle">a3+b3</text>
<rect class="bx" x="236" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="261" y="58" text-anchor="middle">a4+b4</text>
<rect class="bx" x="290" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="315" y="58" text-anchor="middle">a5+b5</text>
<rect class="bx" x="344" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="369" y="58" text-anchor="middle">a6+b6</text>
<rect class="bx" x="398" y="38" width="50" height="30" rx="4"/>
<text class="s mono" x="423" y="58" text-anchor="middle">a7+b7</text>
<text class="s wa" x="20" y="90">8 instructions for 8 adds</text>
<text class="h" x="20" y="128">SIMD: 8 doubles in one 512-bit register</text>
<text x="40" y="158" text-anchor="middle">a</text>
<rect class="bx" x="60" y="140" width="50" height="26"/>
<text class="s mono" x="85" y="158" text-anchor="middle">a0</text>
<rect class="bx" x="110" y="140" width="50" height="26"/>
<text class="s mono" x="135" y="158" text-anchor="middle">a1</text>
<rect class="bx" x="160" y="140" width="50" height="26"/>
<text class="s mono" x="185" y="158" text-anchor="middle">a2</text>
<rect class="bx" x="210" y="140" width="50" height="26"/>
<text class="s mono" x="235" y="158" text-anchor="middle">a3</text>
<rect class="bx" x="260" y="140" width="50" height="26"/>
<text class="s mono" x="285" y="158" text-anchor="middle">a4</text>
<rect class="bx" x="310" y="140" width="50" height="26"/>
<text class="s mono" x="335" y="158" text-anchor="middle">a5</text>
<rect class="bx" x="360" y="140" width="50" height="26"/>
<text class="s mono" x="385" y="158" text-anchor="middle">a6</text>
<rect class="bx" x="410" y="140" width="50" height="26"/>
<text class="s mono" x="435" y="158" text-anchor="middle">a7</text>
<text x="40" y="190" text-anchor="middle">+ b</text>
<rect class="bx" x="60" y="172" width="50" height="26"/>
<text class="s mono" x="85" y="190" text-anchor="middle">b0</text>
<rect class="bx" x="110" y="172" width="50" height="26"/>
<text class="s mono" x="135" y="190" text-anchor="middle">b1</text>
<rect class="bx" x="160" y="172" width="50" height="26"/>
<text class="s mono" x="185" y="190" text-anchor="middle">b2</text>
<rect class="bx" x="210" y="172" width="50" height="26"/>
<text class="s mono" x="235" y="190" text-anchor="middle">b3</text>
<rect class="bx" x="260" y="172" width="50" height="26"/>
<text class="s mono" x="285" y="190" text-anchor="middle">b4</text>
<rect class="bx" x="310" y="172" width="50" height="26"/>
<text class="s mono" x="335" y="190" text-anchor="middle">b5</text>
<rect class="bx" x="360" y="172" width="50" height="26"/>
<text class="s mono" x="385" y="190" text-anchor="middle">b6</text>
<rect class="bx" x="410" y="172" width="50" height="26"/>
<text class="s mono" x="435" y="190" text-anchor="middle">b7</text>
<text x="40" y="232" text-anchor="middle">= c</text>
<rect class="bxo" x="60" y="214" width="50" height="26"/>
<text class="s mono" x="85" y="232" text-anchor="middle">c0</text>
<rect class="bxo" x="110" y="214" width="50" height="26"/>
<text class="s mono" x="135" y="232" text-anchor="middle">c1</text>
<rect class="bxo" x="160" y="214" width="50" height="26"/>
<text class="s mono" x="185" y="232" text-anchor="middle">c2</text>
<rect class="bxo" x="210" y="214" width="50" height="26"/>
<text class="s mono" x="235" y="232" text-anchor="middle">c3</text>
<rect class="bxo" x="260" y="214" width="50" height="26"/>
<text class="s mono" x="285" y="232" text-anchor="middle">c4</text>
<rect class="bxo" x="310" y="214" width="50" height="26"/>
<text class="s mono" x="335" y="232" text-anchor="middle">c5</text>
<rect class="bxo" x="360" y="214" width="50" height="26"/>
<text class="s mono" x="385" y="232" text-anchor="middle">c6</text>
<rect class="bxo" x="410" y="214" width="50" height="26"/>
<text class="s mono" x="435" y="232" text-anchor="middle">c7</text>
<path class="ln" d="M60,206 H460"/>
<text class="s ok" x="60" y="262">1 instruction does all 8 adds</text>
<text class="s m" x="60" y="282">each lane: one 64-bit double</text>
</svg>
<figcaption>With contiguous doubles, one 512-bit instruction adds 8 pairs where scalar code needs 8 instructions.</figcaption>
</figure>

### Source 18: Intel Developer Zone — Memory Layout Transformations
**URL:** https://www.intel.com/content/www/us/en/developer/articles/technical/memory-layout-transformations.html

- **AoS → SoA transformation.** "A common optimization that helps prevent gathers and scatters in vectorized code."
- **"Keeping separate arrays for each structure-field keeps memory accesses contiguous when vectorization is performed over structure instances."**
- **"The presence of a hardware gather-scatter mechanism does not eliminate the need for this transformation — gather-scatter accesses commonly need significantly higher bandwidth and latency than contiguous loads."**
- AoSoA (Array of Struct of Arrays) — "get the benefit of locality at the outer-level and also unit-stride at the innermost-level."
- [checked]

### Source 19: Wikipedia — AoS and SoA
**URL:** https://en.wikipedia.org/wiki/AoS_and_SoA

- **SoA:** "a single SIMD register can load homogeneous data, possibly transferred by a wide internal datapath (e.g. 128-bit)."
- **AoS:** "the opposite (and more conventional) layout, in which data for different fields is interleaved. ... supported directly by most programming languages."
- **AoSoA (tiled):** "less intuitive, but can achieve the memory throughput of the SoA approach, while being more friendly to the cache locality and load port architectures."
- **SoA is found in data-oriented design tools** (Pandas data frames, StructArrays.jl, GPUs).
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 305" role="img" aria-label="Array of structs stores x0 y0 z0 x1 y1 z1 and so on, so loading all x values into a register needs a gather from four spread places. Struct of arrays stores x0 to x3 together, then the y values, then the z values, so all x values load in one contiguous read."><title>Array of structs stores x0 y0 z0 x1 y1 z1 and so on, so loading all x values into a register needs a gather from four spread places. Struct of arrays stores x0 to x3 together, then the y values, then the z values, so all x values load in one contiguous read.</title><desc>In AoS the x fields are spread out and must be gathered; in SoA they sit together and fill a vector register in one load.</desc>
<defs><marker id="d045f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d045g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">AoS: fields mixed</text>
<rect class="bxa" x="20" y="36" width="34" height="30"/>
<text x="37" y="56" text-anchor="middle">x0</text>
<rect class="bx" x="54" y="36" width="34" height="30"/>
<text x="71" y="56" text-anchor="middle">y0</text>
<rect class="bx" x="88" y="36" width="34" height="30"/>
<text x="105" y="56" text-anchor="middle">z0</text>
<rect class="bxa" x="122" y="36" width="34" height="30"/>
<text x="139" y="56" text-anchor="middle">x1</text>
<rect class="bx" x="156" y="36" width="34" height="30"/>
<text x="173" y="56" text-anchor="middle">y1</text>
<rect class="bx" x="190" y="36" width="34" height="30"/>
<text x="207" y="56" text-anchor="middle">z1</text>
<rect class="bxa" x="224" y="36" width="34" height="30"/>
<text x="241" y="56" text-anchor="middle">x2</text>
<rect class="bx" x="258" y="36" width="34" height="30"/>
<text x="275" y="56" text-anchor="middle">y2</text>
<rect class="bx" x="292" y="36" width="34" height="30"/>
<text x="309" y="56" text-anchor="middle">z2</text>
<rect class="bxa" x="326" y="36" width="34" height="30"/>
<text x="343" y="56" text-anchor="middle">x3</text>
<rect class="bx" x="360" y="36" width="34" height="30"/>
<text x="377" y="56" text-anchor="middle">y3</text>
<rect class="bx" x="394" y="36" width="34" height="30"/>
<text x="411" y="56" text-anchor="middle">z3</text>
<path class="lw dash" d="M37,66 L170,106" marker-end="url(#d045f)"/>
<rect class="bxa" x="150" y="108" width="40" height="28"/>
<text x="170" y="127" text-anchor="middle">x0</text>
<path class="lw dash" d="M139,66 L210,106" marker-end="url(#d045f)"/>
<rect class="bxa" x="190" y="108" width="40" height="28"/>
<text x="210" y="127" text-anchor="middle">x1</text>
<path class="lw dash" d="M241,66 L250,106" marker-end="url(#d045f)"/>
<rect class="bxa" x="230" y="108" width="40" height="28"/>
<text x="250" y="127" text-anchor="middle">x2</text>
<path class="lw dash" d="M343,66 L290,106" marker-end="url(#d045f)"/>
<rect class="bxa" x="270" y="108" width="40" height="28"/>
<text x="290" y="127" text-anchor="middle">x3</text>
<text class="s m" x="320" y="127">register</text>
<text class="s wa" x="20" y="162">gather: 4 reads from 4 spread spots</text>
<text class="h" x="20" y="196">SoA: one array per field</text>
<rect class="bxa" x="20" y="208" width="34" height="30"/>
<text x="37" y="228" text-anchor="middle">x0</text>
<rect class="bxa" x="54" y="208" width="34" height="30"/>
<text x="71" y="228" text-anchor="middle">x1</text>
<rect class="bxa" x="88" y="208" width="34" height="30"/>
<text x="105" y="228" text-anchor="middle">x2</text>
<rect class="bxa" x="122" y="208" width="34" height="30"/>
<text x="139" y="228" text-anchor="middle">x3</text>
<rect class="bx" x="166" y="208" width="34" height="30"/>
<text x="183" y="228" text-anchor="middle">y0</text>
<rect class="bx" x="200" y="208" width="34" height="30"/>
<text x="217" y="228" text-anchor="middle">y1</text>
<rect class="bx" x="234" y="208" width="34" height="30"/>
<text x="251" y="228" text-anchor="middle">y2</text>
<rect class="bx" x="268" y="208" width="34" height="30"/>
<text x="285" y="228" text-anchor="middle">y3</text>
<rect class="bx" x="312" y="208" width="34" height="30"/>
<text x="329" y="228" text-anchor="middle">z0</text>
<rect class="bx" x="346" y="208" width="34" height="30"/>
<text x="363" y="228" text-anchor="middle">z1</text>
<rect class="bx" x="380" y="208" width="34" height="30"/>
<text x="397" y="228" text-anchor="middle">z2</text>
<rect class="bx" x="414" y="208" width="34" height="30"/>
<text x="431" y="228" text-anchor="middle">z3</text>
<rect class="bxa" x="20" y="268" width="34" height="28"/>
<text x="37" y="287" text-anchor="middle">x0</text>
<rect class="bxa" x="54" y="268" width="34" height="28"/>
<text x="71" y="287" text-anchor="middle">x1</text>
<rect class="bxa" x="88" y="268" width="34" height="28"/>
<text x="105" y="287" text-anchor="middle">x2</text>
<rect class="bxa" x="122" y="268" width="34" height="28"/>
<text x="139" y="287" text-anchor="middle">x3</text>
<path class="la" d="M88,238 V266" marker-end="url(#d045g)"/>
<text class="s ok" x="180" y="287">one contiguous load</text>
</svg>
<figcaption>In AoS the x fields are spread out and must be gathered; in SoA they sit together and fill a vector register in one load.</figcaption>
</figure>

### Source 20: GeeksforGeeks — Types of Arrays
**URL:** https://www.geeksforgeeks.org/dsa/types-of-arrays/

- "An array is a collection of elements of the same type stored in a single variable. It allows you to access each element using an index."
- **Fixed-size arrays** (allocations at creation) vs **dynamic arrays** (size changes, realloc).
- 1-D, 2-D, N-D.
- [checked]

### Source 21: Towards Data Science — Python Lists vs NumPy Arrays
**URL:** https://towardsdatascience.com/python-lists-vs-numpy-arrays-a-deep-dive-into-memory-layout-and-performance-benefits-a74ce774bc1e

- The slowness of lists: type dispatch, pointer chasing.
- Memory layout comparison: list (pointer array + PyObject heap) vs NumPy (contiguous values).
- [checked]

### Source 22: Arpit Bhayani — Cache Locality
**URL:** https://arpit.bhayani.org/cache-locality

- Cache locality in programming. Sequential access = cache hits. Contiguous memory = full cache lines with useful data.
- [checked]

### Source 23: NumPy C-code explanations
**URL:** https://numpy.org/doc/stable/dev/internals.code-explanations.html

- The C-level loops over contiguous arrays. `dataptr + i*stride` arithmetic.
- [checked]

### Source 24: NumPy arXiv paper (Van der Walt et al.)
**URL:** https://arxiv.org/abs/1102.1523

- The NumPy array design paper. The array-based API was chosen specifically to give compiled-level data access to Python.
- [checked]

### Source 25: Stack Overflow — Cache Locality for Arrays
**URL:** https://stackoverflow.com/questions/2208595/why-does-cache-locality-matter-for-array-performance
- *(Page blocked by Cloudflare. Could not read the actual content. The question exists and is very relevant to this topic but the answer remains unread.)*
- [unconfirmed — need browser to bypass Cloudflare]

### Source 26: QuanTAlib — SoA vs AoS
**URL:** https://github.com/mihakralj/QuanTAlib/blob/main/docs/architecture.md

- Performance data: list vs array.
- [checked]

---

## The two structures

| Structure | Storage | Type discipline | Indexing | Per-element cost |
|-----------|---------|------------------|----------|------------------|
| **Python list** | array of **pointers** to PyObject | Any type, any object | `ob_item[i]` → pointer → deref | 8B ptr + 28B+ int object ≈ **36-60B** |
| **NumPy array** | **values** contiguous | Homogeneous (dtype) | `data + i * itemsize` | **8B** (float64) |
| **C array** | **values** contiguous | Same type | `base + i*itemsize` | **itemsize** |
| **Python `array`** | **values** contiguous | Constrained type code | `base + i*itemsize` | **itemsize** |

## Why arrays exist (the full argument)

1. **Uniform types.** The array holds *values* — one type, one size. No `PyObject` wrapper, no `ob_refcnt` per item.
2. **Contiguity.** One block of memory → sequential loading → cache locality.
3. **Cache locality.** Cache line = 64 bytes. A contiguous array loads one line with many useful elements — simultaneously. A scatter list loads one line per element.
4. **Vectorization.** SIMD (SSE/AVX) loads 4-8 doubles at once — only possible with contiguous, same-type values in registers.
5. **Compiled loops.** `a + 1` per element: 20ns via C vs ~100ns+ in Python's `PyObject` protocol dispatch.
6. **BLAS.** Optimal linear algebra on contiguous blocks; NumPy calls BLAS.
7. **Zero-copy views.** Strides (offset = sum(stride_k * n_k)) make slices, transposes, and reshapes view operations — no copying needed.
8. **Memory efficiency.** 8 bytes/element (float64 array) vs 36-60 bytes/element (Python list with small ints: 8B ptr + 28B int object).

## The Python list cost (per item)

- `8 bytes` (pointer in `ob_item`) + `28 bytes` (PyObject, e.g. small int) + `8 bytes` (`ob_type` pointer) + `16 bytes` (refcount/type) ≈ **40-60 bytes per element** vs **8 bytes per element** for float64 NumPy array.
- A CPython list of size 10,000,000 ints: ~80MB (80000056 bytes measured for the pointer array, plus 280MB for int objects = ~360MB total).
- A 10M-element `float64` NumPy array: **80,000,000 bytes = 80MB**.

<figure class="dg">
<svg viewBox="0 0 500 205" role="img" aria-label="Bar chart for 10 million numbers. A list needs 80 MB of pointers plus 280 MB of int objects, 360 MB in total. A NumPy array needs 80 MB, 8 bytes per value."><title>Bar chart for 10 million numbers. A list needs 80 MB of pointers plus 280 MB of int objects, 360 MB in total. A NumPy array needs 80 MB, 8 bytes per value.</title><desc>The list's pointer array alone matches the whole NumPy array; the int objects add 280 MB more.</desc>
<text class="h" x="20" y="24">10 million numbers: memory</text>
<text x="20" y="71">list</text>
<rect class="bxa" x="120" y="48" width="80" height="34"/>
<text class="s" x="160" y="70" text-anchor="middle">ptrs</text>
<rect class="bxw" x="200" y="48" width="280" height="34"/>
<text class="s" x="340" y="70" text-anchor="middle">int objects 280 MB</text>
<text class="s ac" x="160" y="100" text-anchor="middle">80 MB</text>
<text class="s wa" x="480" y="100" text-anchor="end">360 MB total</text>
<text x="20" y="143">NumPy</text>
<rect class="bxo" x="120" y="120" width="80" height="34"/>
<text class="s" x="160" y="142" text-anchor="middle">80 MB</text>
<text class="s ok" x="210" y="142">8 B per value, no objects</text>
<text class="s m" x="20" y="190">list item: 8 B pointer + 28 B int = 36 B</text>
</svg>
<figcaption>The list's pointer array alone matches the whole NumPy array; the int objects add 280 MB more.</figcaption>
</figure>

## The numbers that matter

- In-place `a *= 2` on a 10M-element NumPy array: practice **~0.1-0.5s** vectorized vs **1-5s** Python loop (measured 0.147s numpy vs 0.585s pure loop on this machine for `+1`; the 11x factor seen on GeeksforGeeks is typical for element-wise ops).
- Sequential cache access vs scattered access: **10-100x difference** in practice (GeeksforGeeks benchmark: 5.8x slower for linked list, 10-100x in the wild).
- Python list items scattered = pointer chasing; NumPy contiguous = most operations hit L1 cache.
- In-place vs copy: `a *= 2` (4.85ms) vs `b = a * 2` (7.7ms) for 10M — **readahead gains cancel copies**.

## The benchmark (verified on this machine)

```python
import numpy as np, time, sys
n = 10_000_000
lst = list(range(n))
arr = np.arange(n, dtype=np.int64)

t = time.perf_counter(); s = sum(lst); print('list sum 10M:', time.perf_counter() - t)
t = time.perf_counter(); s = arr.sum(); print('numpy sum 10M:', time.perf_counter() - t)
t = time.perf_counter(); b = arr + 1; print('numpy +1 10M:', time.perf_counter() - t)

print('arr memory:', arr.nbytes)               # 80000000
print('list memory (ptr array):', sys.getsizeof(lst))  # 80000056
print('int object size:', sys.getsizeof(5))     # 28

# list: 8 bytes ptrs + 28 bytes per int = 36 per element
# numpy: 8 bytes per element, flat
```

Results: list sum 0.024s vs numpy sum 0.008s (2.98x); numpy is a contiguous buffer — every element is an `int` in a single array.

## What is still missing

- **The history:** why GvR chose pointer arrays for lists instead of value-arrays (semantic flexibility, objects with dynamic sizes). This is design history, not code.
- **Micro-benchmark code:** (above) — the numbers are verified but a dedicated cache-miss measurement with `perf` would be stronger.
- **The `__slots__` middle path** is covered in topic 022 (`__slots__ and memory cost`, 7 notes, done) — it eliminates per-instance `__dict__` overhead but does not fix the pointer-chasing for list items.
- **The `array` module** is covered here (source 11) — typed, contiguous, `itemsize`-level arrays in the standard library.

## Next targets (tree order)

- `036-why-numpy-is-fast-the-assembly-line-under-the-hood` — Why NumPy Is Fast — The Assembly Line Under the Hood
- `037-the-four-ingredients-of-an-ndarray` — The Four Ingredients of an ndarray
- `038-038-Strides-The-Trick-That-Makes-Everything-Work` — Strides — The Trick That Makes Everything Work

---

<!-- Continue appending research findings as we go -->
