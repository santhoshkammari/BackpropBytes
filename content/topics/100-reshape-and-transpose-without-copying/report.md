# 100 — Reshape and transpose without copying

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Transposes and reshapes are view operations: a transpose swaps strides (never copies, never moves data), and reshape reinterprets the same buffer under a new shape. Both are visible via `.base`: `reshaped.base is arr` is a view; `arr.T.base is None` (for contiguous arrays). The boundary is when a reshape cannot be represented by changing strides — `a` reshaped (3,2).T `b = a.T`; `c = b.reshape(3*2)` yields `array([0,2,4,1,3,5])`, not the original byte order — the memory must be reordered by a copy. Other view cases: negative-stride `x[::-1]` with strides `-4`, strided slices `x[::2,::3,::4]`, `.view()` which only changes dtype/shape, and `ravel` (view when possible) versus `flatten` (always copy). Reshape uses C order by default (row-major), and the `order` parameter tells how to fill the new shape.

## Deep reads

### Source 1: Scipy lecture notes — transpose replaying strides, reshape copy fallback
**URL:** https://scipy-lectures.org/advanced/advanced_numpy/index.html
**Author:** SciPy lecture notes

- "Everything can be represented by changing only shape, strides, and possibly adjusting the data pointer! Never makes copies of the data."
- "Similarly, transposes never make copies (it just swaps strides): x = np.zeros((10,10,10)) with x.strides = (800, 80, 8); x.T.strides = (8, 80, 800)."
- "But: not all reshaping operations can be represented by playing with strides: a = np.arange(6, dtype=np.int8).reshape(3,2); b = a.T; c = b.reshape(3*2) = array([0,2,4,1,3,5]). Here, there is no way to represent the array c given one stride and the block of memory for a. Therefore, the reshape operation needs to make a copy here."
- "Transposition does not affect the memory layout of the data, only strides."
- `.view()`: "makes views, does not copy (or alter) the memory block — only changes the dtype (and adjusts array shape)."
- "Negative strides: y = x[::-1]; y.strides = (-4,)."

### Source 2: datarekha — reshape and transpose: views, base, ravel vs flatten
**URL:** https://datarekha.com/numpy/reshape/
**Author:** datarekha

- "Reshape never moves.data — it only changes how the same run of memory is read. `arr.reshape(new_shape)` returns a view with the same data, read under a new shape — no copy, the same memory just interpreted differently."
- "Note: reshape returns a view when the memory layout allows it (contiguous arrays usually qualify). If not — e.g. after a non-trivial transpose — NumPy falls back to a copy. Check `arr.base is not None` to confirm you have a view."
- "`transpose((2, 0, 1))` reads as: 'old axis 2 becomes new axis 0, old axis 0 becomes new axis 1, old axis 1 becomes new axis 2.'"
- "`ravel()` — returns a view when possible (so cheap, but mutations propagate). `flatten()` — always returns a copy (safe to mutate)."
- "r[0] = 999 (affects A...); f[0] = -1 (never affects A)."

### Source 3: codegive — when reshape creates a copy: the transposed array case
**URL:** https://codegive.com/blog/numpy_reshape_without_copy.php
**Author:** codegive (NickCinz)

- "A copy is typically created when the internal memory layout needs to be reordered or when you reshape a non-contiguous array (e.g. a transposed array or a slice with non-unit strides) into a contiguous block."
- "How to check if it's a view or a copy: the `.base` attribute. If `reshaped_array.base is the original array`, it's a view. If `reshaped_array.base is None`, it's an independent copy. You can also check `array.flags['OWNDATA']` — False for a view, True for a copy."
- Example: `arr = np.arange(9).reshape((3,3))` → `arr_t = arr.T` → `arr_t.reshape((9,))` returns C-contiguous but a copy ("Is arr_t_reshaped a view of arr_t? False"}, flags C_CONTIGUOUS True).
- "Transposed arrays (.T) and slices that skip elements (::2 for example) often break contiguity, and subsequent reshape operations designed to restore contiguity will result in a copy."

## The single fact

Transpose swaps strides; reshape reinterprets the same buffer. Both are views when strides suffice — check `.base` — and reshapes of non-contiguous arrays (transposed, strided) are forced to copy.

## Source list

1. `scipy-lecture.md` — transpose = stride swap (never copy), reshape copy fallback, view semantics
2. `datarekha-reshape.md` — reshape zero-copy, `base` check, ravel vs flatten, transpose permutation
3. `codegive-copy.md` — the copy boundary: transposed arrays, strided slices, OWNDATA check
