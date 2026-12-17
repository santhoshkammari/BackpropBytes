# 095 — Shape, strides, Dtype and byte interpretation

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The ndarray consists of a contiguous one-dimensional segment of computer memory combined with an indexing scheme: the shape defines the N-dimensional bounds, the dtype defines how many bytes each element takes and how the bytes are interpreted, and the strides define how far to step each axis: the offset of an N-index (n0, n1, ..., nN-1) is noffset = sum(s_k * n_k) in bytes from the start of the buffer. C row-major order strides last = itemsize * prod(d_j for j > k); Fortran column-major order strides first = itemsize * prod(d_j for j < k); both are contiguous single-segment layouts. The memory layout attributes report this: shape, strides, ndim, itemsize, nbytes (= itemsize * size) and data. An array is aligned if the memory offsets for all elements and the base offset are multiples of itemsize, which matters for performance. The byte interpretation is explicit at the buffer level: `byteswap` exchanges byte order, `tobytes` returns the raw data bytes, and `ctypes.data` exposes a pointer that may be padded, misaligned or byte-swapped.

## Deep reads

### Source 1: NumPy docs — internal memory layout: the strided offset formula, C/Fortran order, contiguity and alignment
**URL:** https://numpy.org/doc/stable/reference/arrays.ndarray.html
**Author:** NumPy Documentation

- "An instance of class ndarray consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block."
- "In a strided scheme, the N-dimensional index (n0, n1, ..., nN-1) corresponds to the offset (in bytes): noffset = sum(s_k * n_k) from the beginning of the memory block associated with the array."
- "The column-major order (used, for example, in the Fortran language and in Matlab) and row-major order (used in C) schemes are just specific kinds of strided scheme... scolumn k = itemsize * prod(d_j, j=0..k-1), srow k = itemsize * prod(d_j, j=k+1..N-1)."
- "Both the C and Fortran orders are contiguous, i.e., single-segment, memory layouts, in which every part of the memory block can be accessed by some combination of the indices."
- "An array is considered aligned if the memory offsets for all elements and the base offset itself is a multiple of self.itemsize. Understanding memory-alignment leads to better performance on most hardware."
- "Data in new ndarrays is in the row-major (C) order, unless otherwise specified, but, for example, basic array slicing often produces views in a different scheme."
- "It does not generally hold that self.strides[-1] == self.itemsize for C-style contiguous arrays or self.strides[0] == self.itemsize for Fortran-style contiguous arrays is true."

### Source 2: NumPy 1.23 reference — itemsize, nbytes, dtype byte order, and the memory-location contract
**URL:** https://numpy.org/doc/1.23/numpy-ref.pdf
**Author:** NumPy Documentation

- "An associated data-type object describes the format of each element in the array (its byte-order, how many bytes it occupies in memory, whether it is an integer, a floating point number, or something else, etc.)"
- "`ndarray.itemsize`: Length of one array element in bytes. `x = np.array([1,2,3], dtype=np.float64)`, `x.itemsize` = 8. `x = np.array([1,2,3], dtype=np.complex128)`, `x.itemsize` = 16."
- "`ndarray.nbytes`: Total bytes consumed by the elements of the array. Notes: Does not include memory consumed by non-element attributes. `x = np.zeros((3,5,2), dtype=np.complex128)`, `x.nbytes` = 480."
- "`ndarray.base`: Base object if memory is from some other object. `y = x[2:]`, `y.base is x` = True."

### Source 3: NumPy 1.22 reference — byteswap, tobytes, and buffered reinterpretation of raw bytes
**URL:** https://numpy.org/doc/1.22/numpy-ref.pdf
**Author:** NumPy Documentation

- "`ndarray.byteswap` (inplace): Swap the bytes of the array elements."
- "`ndarray.tobytes` (order): Construct Python bytes containing the raw data bytes in the array."
- "An ndarray consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block."
- "The type of items in the array is specified by a separate data-type object (dtype)... How many bytes each item takes and how the bytes are interpreted is defined by the data-type object associated with the array."

## The single fact

Shape/strides/byte-interpretation: the N-index maps to the 1D buffer via noffset = sum(s_k * n_k), C and Fortran orders are both contiguous, and the dtype says how the bytes are interpreted — `byteswap`, `tobytes`, `itemsize` and alignment complete the picture.

## Source list

1. `numpy-docs-layout.md` — the strided offset formula, C/Fortran strides, contiguity, alignment
2. `numpy123-bytes.md` — itemsize, nbytes, dtype byte order, buffer contract
3. `numpy122-bytes.md` — byteswap and tobytes, the raw-byte contract
