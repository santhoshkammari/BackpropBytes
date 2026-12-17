# 097 — C/Fortran order and cache efficiency

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

C-order and Fortran-order arrays store the same data differently: C-order (row-major, the NumPy default) keeps the last index contiguous in memory; Fortran-order keeps the first index contiguous. The stride teaches which axis is the fastest in traversal — for a float64 (3,4) C-order array the strides are (32,8), so `A[i,j+1]` is 8 bytes away while `A[i+1,j]` is 32 bytes away. Cache efficiency measures this physically: loading the first element loads a 64-byte cache line, the next fifteen elements are served from L1 at near-light speed, and a loop that jumps rows every read misses the cache on every element. The measured benefit of contiguous traversal over strided is 3.6x for 2D, 43x for 3D, 24x for 4D, 20x for 5D and 5.5x for 6D (C-order) — roughly reversed for Fortran. A transpose is a cheap view that changes the layout; a contiguous copy trades one-time cost for faster repeated work. Both are O(N²) but with very different runtime.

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
