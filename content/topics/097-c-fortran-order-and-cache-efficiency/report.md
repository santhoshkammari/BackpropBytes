# 097 — C/Fortran order and cache efficiency

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

C-order and Fortran-order arrays store the same data differently: C-order (row-major, the NumPy default) keeps the last index contiguous in memory; Fortran-order keeps the first index contiguous. The stride teaches which axis is the fastest in traversal — for a float64 (3,4) C-order array the strides are (32,8), so `A[i,j+1]` is 8 bytes away while `A[i+1,j]` is 32 bytes away. Cache efficiency measures this physically: loading the first element loads a 64-byte cache line, the next fifteen elements are served from L1 at near-light speed, and a loop that jumps rows every read misses the cache on every element. The measured benefit of contiguous traversal over strided is 3.6x for 2D, 43x for 3D, 24x for 4D, 20x for 5D and 5.5x for 6D (C-order) — roughly reversed for Fortran. A transpose is a cheap view that changes the layout; a contiguous copy trades one-time cost for faster repeated work. Both are O(N²) but with very different runtime.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A is a 3 by 4 float64 array in C order with strides 32 and 8. Its 12 items sit in one buffer, 8 bytes each; a 64-byte cache line holds 8 items. Walking a row steps 8 bytes, so items 0 to 3 come from one line. Walking a column steps 32 bytes, so items 0, 4 and 8 reach into a second line."><title>A is a 3 by 4 float64 array in C order with strides 32 and 8. Its 12 items sit in one buffer, 8 bytes each; a 64-byte cache line holds 8 items. Walking a row steps 8 bytes, so items 0 to 3 come from one line. Walking a column steps 32 bytes, so items 0, 4 and 8 reach into a second line.</title><desc>A row walk stays inside one 64-byte cache line; a column walk jumps 32 bytes each step and soon needs another line.</desc>
<text class="h" x="20" y="22">A: (3,4) float64, C order</text>
<rect class="bx" x="20" y="36" width="28" height="28"/><text class="s mono" x="34" y="55" text-anchor="middle">0</text><rect class="bx" x="48" y="36" width="28" height="28"/><text class="s mono" x="62" y="55" text-anchor="middle">1</text><rect class="bx" x="76" y="36" width="28" height="28"/><text class="s mono" x="90" y="55" text-anchor="middle">2</text><rect class="bx" x="104" y="36" width="28" height="28"/><text class="s mono" x="118" y="55" text-anchor="middle">3</text><rect class="bx" x="20" y="64" width="28" height="28"/><text class="s mono" x="34" y="83" text-anchor="middle">4</text><rect class="bx" x="48" y="64" width="28" height="28"/><text class="s mono" x="62" y="83" text-anchor="middle">5</text><rect class="bx" x="76" y="64" width="28" height="28"/><text class="s mono" x="90" y="83" text-anchor="middle">6</text><rect class="bx" x="104" y="64" width="28" height="28"/><text class="s mono" x="118" y="83" text-anchor="middle">7</text><rect class="bx" x="20" y="92" width="28" height="28"/><text class="s mono" x="34" y="111" text-anchor="middle">8</text><rect class="bx" x="48" y="92" width="28" height="28"/><text class="s mono" x="62" y="111" text-anchor="middle">9</text><rect class="bx" x="76" y="92" width="28" height="28"/><text class="s mono" x="90" y="111" text-anchor="middle">10</text><rect class="bx" x="104" y="92" width="28" height="28"/><text class="s mono" x="118" y="111" text-anchor="middle">11</text>
<text class="s mono" x="160" y="54">strides (32, 8)</text>
<text class="s ok" x="160" y="78">A[i, j+1] is 8 B away</text>
<text class="s wa" x="160" y="102">A[i+1, j] is 32 B away</text>
<text class="s m" x="160" y="126">item k sits at byte 8·k</text>
<text class="s ok" x="20" y="154">row walk A[0, 0..3]: steps of 8 B</text>
<rect class="bxo" x="20" y="162" width="36" height="28"/><text class="s mono" x="38" y="181" text-anchor="middle">0</text>
<rect class="bxo" x="56" y="162" width="36" height="28"/><text class="s mono" x="74" y="181" text-anchor="middle">1</text>
<rect class="bxo" x="92" y="162" width="36" height="28"/><text class="s mono" x="110" y="181" text-anchor="middle">2</text>
<rect class="bxo" x="128" y="162" width="36" height="28"/><text class="s mono" x="146" y="181" text-anchor="middle">3</text>
<rect class="bx" x="164" y="162" width="36" height="28"/><text class="s mono" x="182" y="181" text-anchor="middle">4</text>
<rect class="bx" x="200" y="162" width="36" height="28"/><text class="s mono" x="218" y="181" text-anchor="middle">5</text>
<rect class="bx" x="236" y="162" width="36" height="28"/><text class="s mono" x="254" y="181" text-anchor="middle">6</text>
<rect class="bx" x="272" y="162" width="36" height="28"/><text class="s mono" x="290" y="181" text-anchor="middle">7</text>
<rect class="bx" x="308" y="162" width="36" height="28"/><text class="s mono" x="326" y="181" text-anchor="middle">8</text>
<rect class="bx" x="344" y="162" width="36" height="28"/><text class="s mono" x="362" y="181" text-anchor="middle">9</text>
<rect class="bx" x="380" y="162" width="36" height="28"/><text class="s mono" x="398" y="181" text-anchor="middle">10</text>
<rect class="bx" x="416" y="162" width="36" height="28"/><text class="s mono" x="434" y="181" text-anchor="middle">11</text>
<path class="la" d="M20,196 V202 H308 V196 M308,202 H452"/>
<path class="gr" d="M308,196 V208"/>
<text class="s ac" x="164" y="218" text-anchor="middle">cache line 1: 64 B = 8 items</text>
<text class="s m" x="380" y="218" text-anchor="middle">line 2</text>
<text class="s wa" x="20" y="250">column walk A[0..2, 0]: steps of 32 B</text>
<rect class="bxw" x="20" y="258" width="36" height="28"/><text class="s mono" x="38" y="277" text-anchor="middle">0</text>
<rect class="bx" x="56" y="258" width="36" height="28"/><text class="s mono" x="74" y="277" text-anchor="middle">1</text>
<rect class="bx" x="92" y="258" width="36" height="28"/><text class="s mono" x="110" y="277" text-anchor="middle">2</text>
<rect class="bx" x="128" y="258" width="36" height="28"/><text class="s mono" x="146" y="277" text-anchor="middle">3</text>
<rect class="bxw" x="164" y="258" width="36" height="28"/><text class="s mono" x="182" y="277" text-anchor="middle">4</text>
<rect class="bx" x="200" y="258" width="36" height="28"/><text class="s mono" x="218" y="277" text-anchor="middle">5</text>
<rect class="bx" x="236" y="258" width="36" height="28"/><text class="s mono" x="254" y="277" text-anchor="middle">6</text>
<rect class="bx" x="272" y="258" width="36" height="28"/><text class="s mono" x="290" y="277" text-anchor="middle">7</text>
<rect class="bxw" x="308" y="258" width="36" height="28"/><text class="s mono" x="326" y="277" text-anchor="middle">8</text>
<rect class="bx" x="344" y="258" width="36" height="28"/><text class="s mono" x="362" y="277" text-anchor="middle">9</text>
<rect class="bx" x="380" y="258" width="36" height="28"/><text class="s mono" x="398" y="277" text-anchor="middle">10</text>
<rect class="bx" x="416" y="258" width="36" height="28"/><text class="s mono" x="434" y="277" text-anchor="middle">11</text>
<path class="la" d="M20,292 V298 H308 V292 M308,298 H452"/>
<path class="gr" d="M308,292 V304"/>
<text class="s m" x="164" y="314" text-anchor="middle">line 1</text>
<text class="s wa" x="380" y="314" text-anchor="middle">item 8: line 2</text>
</svg>
<figcaption>A row walk stays inside one 64-byte cache line; a column walk jumps 32 bytes each step and soon needs another line.</figcaption>
</figure>

## Deep reads

### Source 1: Agile Scientific — what is the fastest axis of an array?
**URL:** https://agilescientific.com/blog/2018/12/28/what-is-the-fastest-axis-of-an-array
**Author:** David Morawsy, Agile Scientific

- "The main practical difference is in the time it takes to access elements in different orientations. It's faster for the computer to take a contiguous chunk of neighbours from the memory 'boxes' than it is to have to 'stride' across the memory taking elements from here and there."
- 2D data: axis 0: 24.4 µs, axis 1: 88.1 µs (relative 1, 3.6).
- 3D data: 229 µs, 714 µs, 9750 µs (relatively 1, 3.1, 43).
- 4D data: 1.27 ms, 1.36 ms, 4.77 ms, 30 ms (relatively 1, 1.07, 3.75, 23.6).
- 5D data: 3.02 ms, 3.07 ms, 5.42 ms, 11.1 ms, 61.3 ms (relatively 1, 1.02, 1.79, 3.67, 20.3).
- 6D data: 24.4 ms, 23.9 ms, 24.1 ms, 37.8 ms, 55.3 ms, 136 ms (relatively 1, 0.98, 0.99, 1.55, 2.27, 5.57).
- "These figures are more or less simply reversed for Fortran-ordered arrays."
- "Lots of programming languages and libraries use row-major memory layout, including C, C++, Torch and NumPy. Most others use column-major ordering, including MATLAB, R, Julia, and Fortran."

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Bar chart of time on the slowest axis divided by time on the fastest axis for C-order arrays: 2D 3.6x, 3D 43x, 4D 23.6x, 5D 20.3x, 6D 5.57x."><title>Bar chart of time on the slowest axis divided by time on the fastest axis for C-order arrays: 2D 3.6x, 3D 43x, 4D 23.6x, 5D 20.3x, 6D 5.57x.</title><desc>Reading along the strided axis costs up to 43 times more than along the contiguous one; the gap peaks at 3D in this test.</desc>
<text class="h" x="20" y="22">slowest axis ÷ fastest axis (C order)</text>
<text x="50" y="58" text-anchor="end">2D</text><rect class="bxa" x="60" y="40" width="28" height="26"/><text class="s" x="94" y="58">3.6x</text><text x="50" y="92" text-anchor="end">3D</text><rect class="bxw" x="60" y="74" width="337" height="26"/><text class="s" x="403" y="92">43x</text><text x="50" y="126" text-anchor="end">4D</text><rect class="bxa" x="60" y="108" width="186" height="26"/><text class="s" x="252" y="126">23.6x</text><text x="50" y="160" text-anchor="end">5D</text><rect class="bxa" x="60" y="142" width="160" height="26"/><text class="s" x="226" y="160">20.3x</text><text x="50" y="194" text-anchor="end">6D</text><rect class="bxa" x="60" y="176" width="44" height="26"/><text class="s" x="110" y="194">5.57x</text>
<path class="ln" d="M60,34 V212"/>
<text class="s m" x="20" y="230">same array; only the axis of access changes</text>
</svg>
<figcaption>Reading along the strided axis costs up to 43 times more than along the contiguous one; the gap peaks at 3D in this test.</figcaption>
</figure>

### Source 2: JYU notebook — NumPy strides, views, memory order, and cache efficiency
**URL:** https://users.jyu.fi/~veapaja/Python_C++_Numerics/notebooks/NumPy_strides_cache.ipynb
**Author:** JYU FYSS5120 course notebook

- "A NumPy array can be viewed as: buffer + dtype + shape + strides."
- "For a float64 array with shape (3,4), typical strides are (32,8) bytes. Thus A[i,j+1] is 8 bytes away, while A[i+1,j] is 32 bytes away. In C order, the last index varies fastest in memory."
- "`A.T` usually creates a view, not a copy. It changes the shape and strides used to interpret the same memory buffer."
- "A copy costs time and memory once, but can make later traversal more cache-friendly."
- "A transpose may be almost free to create, yet change the performance of later calculations because its strides are different."
- The tradeoff: "one-time copy cost vs faster repeated access."
- "Same O(N^2) complexity does not imply same runtime."
- Main conclusions: "A.NumPy array can be viewed as buffer + dtype + shape + strides", "B.A.T usually creates a view", "C.Memory access order affects cache efficiency", "D.A copy is not automatically bad; it can improve repeated later work".

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="A with shape 3 by 4 and strides 32 and 8, and A.T with shape 4 by 3 and strides 8 and 32, read the same buffer: the transpose is a view. np.ascontiguousarray of A.T makes a new buffer 0 4 8 1 5 9 2 6 10 3 7 11 with strides 24 and 8, at a one-time cost."><title>A with shape 3 by 4 and strides 32 and 8, and A.T with shape 4 by 3 and strides 8 and 32, read the same buffer: the transpose is a view. np.ascontiguousarray of A.T makes a new buffer 0 4 8 1 5 9 2 6 10 3 7 11 with strides 24 and 8, at a one-time cost.</title><desc>A.T only swaps the strides over the same bytes; a contiguous copy pays once to reorder the bytes for faster later reads.</desc>
<text class="h" x="20" y="22">transpose: view now, copy if needed</text>
<text class="s mono" x="20" y="46">A   shape (3,4) strides (32,8)</text>
<text class="s mono ac" x="20" y="66">A.T shape (4,3) strides (8,32)</text>
<rect class="bx" x="20" y="78" width="36" height="28"/><text class="s mono" x="38" y="97" text-anchor="middle">0</text>
<rect class="bx" x="56" y="78" width="36" height="28"/><text class="s mono" x="74" y="97" text-anchor="middle">1</text>
<rect class="bx" x="92" y="78" width="36" height="28"/><text class="s mono" x="110" y="97" text-anchor="middle">2</text>
<rect class="bx" x="128" y="78" width="36" height="28"/><text class="s mono" x="146" y="97" text-anchor="middle">3</text>
<rect class="bx" x="164" y="78" width="36" height="28"/><text class="s mono" x="182" y="97" text-anchor="middle">4</text>
<rect class="bx" x="200" y="78" width="36" height="28"/><text class="s mono" x="218" y="97" text-anchor="middle">5</text>
<rect class="bx" x="236" y="78" width="36" height="28"/><text class="s mono" x="254" y="97" text-anchor="middle">6</text>
<rect class="bx" x="272" y="78" width="36" height="28"/><text class="s mono" x="290" y="97" text-anchor="middle">7</text>
<rect class="bx" x="308" y="78" width="36" height="28"/><text class="s mono" x="326" y="97" text-anchor="middle">8</text>
<rect class="bx" x="344" y="78" width="36" height="28"/><text class="s mono" x="362" y="97" text-anchor="middle">9</text>
<rect class="bx" x="380" y="78" width="36" height="28"/><text class="s mono" x="398" y="97" text-anchor="middle">10</text>
<rect class="bx" x="416" y="78" width="36" height="28"/><text class="s mono" x="434" y="97" text-anchor="middle">11</text>
<text class="s ok" x="20" y="126">both read this one buffer: no copy</text>
<path class="gr" d="M20,146 H460"/>
<text class="s mono" x="20" y="172">B = np.ascontiguousarray(A.T)</text>
<text class="s mono ac" x="20" y="192">B   shape (4,3) strides (24,8)</text>
<rect class="bxo" x="20" y="204" width="36" height="28"/><text class="s mono" x="38" y="223" text-anchor="middle">0</text>
<rect class="bxo" x="56" y="204" width="36" height="28"/><text class="s mono" x="74" y="223" text-anchor="middle">4</text>
<rect class="bxo" x="92" y="204" width="36" height="28"/><text class="s mono" x="110" y="223" text-anchor="middle">8</text>
<rect class="bxo" x="128" y="204" width="36" height="28"/><text class="s mono" x="146" y="223" text-anchor="middle">1</text>
<rect class="bxo" x="164" y="204" width="36" height="28"/><text class="s mono" x="182" y="223" text-anchor="middle">5</text>
<rect class="bxo" x="200" y="204" width="36" height="28"/><text class="s mono" x="218" y="223" text-anchor="middle">9</text>
<rect class="bxo" x="236" y="204" width="36" height="28"/><text class="s mono" x="254" y="223" text-anchor="middle">2</text>
<rect class="bxo" x="272" y="204" width="36" height="28"/><text class="s mono" x="290" y="223" text-anchor="middle">6</text>
<rect class="bxo" x="308" y="204" width="36" height="28"/><text class="s mono" x="326" y="223" text-anchor="middle">10</text>
<rect class="bxo" x="344" y="204" width="36" height="28"/><text class="s mono" x="362" y="223" text-anchor="middle">3</text>
<rect class="bxo" x="380" y="204" width="36" height="28"/><text class="s mono" x="398" y="223" text-anchor="middle">7</text>
<rect class="bxo" x="416" y="204" width="36" height="28"/><text class="s mono" x="434" y="223" text-anchor="middle">11</text>
<text class="s ok" x="20" y="252">new buffer: each row of A.T is now contiguous</text>
<text class="s wa" x="20" y="274">costs time and memory once</text>
</svg>
<figcaption>A.T only swaps the strides over the same bytes; a contiguous copy pays once to reorder the bytes for faster later reads.</figcaption>
</figure>

### Source 3: Modular — row-major vs. column-major matrices
**URL:** https://www.modular.com/blog/row-major-vs-column-major-matrices-a-performance-analysis-in-mojo-and-numpy
**Author:** Modular

- "Row-major and column major are different approaches for storing matrices (and higher order tensors) in memory. In row-major order, row-vectors or elements in a row are stored in contiguous memory locations. And in column-major order, column-vectors or elements in a column are stored in contiguous memory locations. Since it's faster to read and write data that's stored in contiguous memory, algorithms that need to frequently access elements in rows run faster on row-major order matrices, and algorithms that need to frequently access elements in columns run faster on column-major order matrices."
- "NumPy implementation exploits the fact that the row values are still contiguous in memory and is able to reduce multiple columns at the same time using SIMD instructions."
- "Mean of 1000 random columns... NumPy's column-major order matrix is about 6x faster than NumPy's row-major order matrix."

## The single fact

Memory order: C-state keeps the last index contiguous and the first axis fastest; strided jumps miss the cache on every read — contiguous traversal beats strided by up to 43x at 3D, which is a cache-line property of the layout, not an algorithm property.

## Source list

1. `agile-fastest-axis.md` — measured fast-axis speedups: 2D–6D, 43x at 3D
2. `jyu-strides-cache.md` — stride mechanics, transpose view, copy-vs-contiguity tradeoff
3. `modular-row-col.md` — row-major vs column-major, SIMD, the 6x random access gap
