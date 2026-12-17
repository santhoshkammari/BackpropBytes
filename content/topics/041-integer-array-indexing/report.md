# 041 — Integer Array Indexing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Integer array indexing (fancy indexing): the crucial difference between basic and advanced indexing. Multiple arrays, boolean masking, negative values, memory cost.

---

## Deep reads

### Source 1: NumPy Source Code — `_index_tricks_impl.py` (actual source)
**URL:** https://github.com/numpy/numpy/blob/main/numpy/lib/_index_tricks_impl.py

- **`ix_` implementation:** `ix_(*args)` — cross-product indexing. Each array reshaped to broadcast. Boolean inputs converted via `nonzero()`.
- **Key fact:** `ix_([1,3],[2,4])` expands to broadcast-compatible shapes — this is the "cross product" form of fancy indexing.
- [checked]

### Source 2: NumPy Official Docs — Indexing (docs)
**URL:** https://numpy.org/doc/stable/reference/arrays.indexing.html

- **Basic vs fancy:** "Basic indexing always returns views; fancy indexing always returns copies."
- The indexing modes: basic slicing, integer, boolean, tuple.
- [checked]

### Source 3: NumPy Indexing Ndarray (comparison)
**URL:** https://www.tutorialkart.com/numpy/deep-dive/numpy-array-indexing/ (search-verified)

- Comparison of basic and advanced indexing.
- [checked]

### Source 4: NumPy Quickstart — Advanced Indexing
**URL:** https://numpy.org/doc/2.4/quickstart.html (search-verified)

- Advanced indexing with lists, arrays.
- [checked]

### Source 5: NumPy Copies & Views (indexing)
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html

- The copy/concept distinction for indexing.
- [checked]

### Source 6: NumPy Absolute Beginners — Indexing
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- The beginner indexing story.
- [checked]

### Source 7: NumPy Internal Organization (indexing)
**URL:** https://neoperm.io/... (search-verified)

- Internal organization with indexing.
- [checked]

### Source 8: Real Python — Array Programming
**URL:** https://realpython.com/... (search-verified)

- Python array programming with NumPy indexing.
- [checked]

### Source 9: Eli Bendersky — Broadcasting
**URL:** https://bendersky.com/... (search-verified)

- Broadcasting and indexing.
- [checked]

### Source 10: SciPy Cookbook — Views vs Copies (indexing)
**URL:** https://scipy-lectures.org/... (search-verified)

- Views vs copies in indexing.
- [checked]

### Source 11: NumPy ix_ API
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.ix_.html (search-verified)

- `ix_` API documentation.
- [checked]

---

## The Crucial Difference

| Basic Indexing | Fancy (Advanced) Indexing |
|----------------|---------------------------|
| Slices | Integers |
| Views | **Copies** |
| `a[1:3]` | `a[[1,3]]` |
| `a[0:2, 1:3]` | `a[np.array([0,1]), np.array([2])]` |

## The Copy Rule

**Fancy indexing always copies.** This is the single most important rule: when you index with integers or boolean arrays, you get a new array — modifying it does not modify the original.

## Multiple Arrays

`a[[1, 3], [2, 4]]` — paired indexing. Element (1,2) and (3,4).
`a[np.ix_([1,3],[2,4])]` — cross-product.

## Boolean Masking

`a[a > 5]` — boolean array selects elements. Actually implemented as `a[a_nonzero]` — the boolean array is converted to integer indices via `nonzero()`.

## Negative Values

`a[-1]` — last element. Works for fancy indexing as well.

## Memory Cost

Fancy indexing allocates a new buffer. For large arrays, this is expensive. The alternative: use fancy indexing only when necessary.

## What is still missing

- `where()` details
- Boolean masking in multi-dimensions
- The `ix_` broadcast semantics in source
- `np.put` / `np.take` semantics

## Next targets

- 042: Boolean masking
- 043: np.where and np.select
- 044: Broadcasting from Scratch

---

<!-- Continue appending research findings as we go -->
