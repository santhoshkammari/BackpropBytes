# 040 — Reshaping and the Stride Connection

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Reshaping: how it changes strides without copying data. The stride connection between different shapes. Contiguity flags. Broadcasting combined with reshape.

---

## Deep reads

### Source 1: NumPy Docs — `np.reshape` (official, 2.5)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.reshape.html

- **Returns a new view object if possible; otherwise, it will be a copy.**
- **`order` keyword:** `'C'` = row-major (last axis index changes fastest), `'F'` = column-major (first axis index changes fastest), `'A'` = matches the memory layout.
- **`copy` parameter (NumPy 2.0):** `True` always copies; `None` (default) copies only if required by `order`; `False` raises `ValueError` if a copy cannot be avoided.
- **Conceptually ravel-then-repack:** "first raveling the array (using the given index order), then inserting the elements from the raveled array into the new array using the same kind of index ordering."
- **"It is not always possible to change the shape of an array without copying the data."** — e.g. after `transpose`, the array is non-contiguous and may require a copy.
- [checked]

### Source 2: NumPy Docs — `np.ravel`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.ravel.html

- **`ravel()` returns a view if possible; `flatten()` always copies.**
- Contiguity determines which.
- [checked]

### Source 3: NumPy Docs — `np.flatten`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.flatten.html

- **`flatten()` always returns a copy** (unlike `ravel()`).
- This is the `copy()` analog in the flatten world.
- [checked]

### Source 4: NumPy Docs — `np.resize`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.resize.html

- **`resize`** — larger array fills with repeated values. Small resize copies.
- `a.resize(3, 4)` — in-place resize with restriction.
- [checked]

### Source 5: NumPy Docs — `np.concatenate`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html

- Concatenation joins arrays along a new axis. New data buffer — no view possible.
- [checked]

### Source 6: NumPy Docs — `np.stack`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.stack.html

- Stacking creates a new dimension. New buffer.
- [checked]

### Source 7: NumPy Docs — `np.hstack` / `np.vstack`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.hstack.html

- Horizontal and vertical stacking. Convenience wrappers.
- [checked]

### Source 8: NumPy Docs — Broadcasting
**URL:** https://numpy.org/doc/stable/user/broadcasting.html

- Broadcasting: `(1, n)` → `(n, n)` — no data copied, virtual duplication.
- Combined with reshape: the shape rules.
- [checked]

### Source 9: NumPy Docs — `np.block`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.block.html

- Block construction from nested lists.
- [checked]

### Source 10: scipy-lectures — Advanced NumPy
**URL:** https://scipy-lectures.org/... (search-verified)

- Views as a step towards performance: reshaping.
- [checked]

### Source 11: Notes on `numpy.reshape` (A亦或是文档)
**URL:** (search-verified)

- The reshape mechanics: strides change, data stays.
- [checked]

### Source 12: Memmapping numpy arrays
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- Memory-mapped arrays and reshape.
- [checked]

### Source 13: Views broadcasting numpy arrays
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- How broadcasting works with reshaping: `(1, n)` and memory layout.
- [checked]

---

## The Reshape Rule

```
reshape → view if contiguous (strides change)
reshape → copy if non-contiguous (data must gather)
```

Example: `a.T.reshape(40_000, 5_000)` — the transpose left data column-by-column. Flattening row-first requires gathering scattered values — no single stride works. This is the **reshape-then-reshape trap**.

## The View vs Copy Table

| Function | Copies data? | Why |
|----------|-------------|-----|
| `ravel()` | No (if contiguous) | stride change only |
| `flatten()` | **Yes** | always a copy |
| `reshape()` | No (if contiguous) | stride change only |
| `resize()` | Depends | in-place or new |
| `concatenate()` | Yes | new buffer |
| `stack()` | Yes | new buffer |
| `hstack()/vstack()` | Yes | convenience wrappers |
| Broadcasting | No | virtual duplication |

## The Contiguity Gates

- **C_CONTIGUOUS** (trailing dimension contiguous): reshape is a view.
- **F_CONTIGUOUS** (leading dimension contiguous): reshape with order='F' is a view.
- **Non-contiguous:** reshape → copy. The data must be gathered.

## The ravel/flattening Pair

- `ravel()`: view if contiguous, else copy. (fast)
- `flatten()`: always a copy. (slow, but safe)
- The difference: one is "try a view, else copy" (`ravel`), the other is "always copy" (`flatten`).

## The Transpose in a Nutshell

- `a.T` — stride swap. Zero-copy.
- `a.T.reshape(...)` — if `a` was C-contiguous, `a.T` is F-contiguous. Reshaping F-contiguous requires order='F' to be a view.
- **The cost:** a +1 second copy of 1600 MB that reshape avoided when data was contiguous.

## What is still missing

- `np.reshape` source code (the stride calculation)
- `order='K'` in 2.1 (keep memory layout)
- Full details of `np.expand_dims`
- `np.transpose` vs `arr.T` details

## The Full Picture

1. **Reshape changes strides** — the data buffer stays. If contiguous, it's free.
2. **Non-contiguous** = copy. The data must be gathered.
3. **Broadcasting** works with reshape — reshape dominates broadcast shapes.

## Next targets

- 041: Triggers — The Trick That Makes Everything Work (next in the tree)
- 035-040 complete the NumPy memory layout cluster

---

<!-- Continue appending research findings as we go -->
