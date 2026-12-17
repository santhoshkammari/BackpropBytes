# 044 — Broadcasting from Scratch

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Broadcasting: how NumPy treats arrays with different shapes during arithmetic. Trailing-dimensions equal or one → compatible. 0-strides under the hood. The memory caveat (VQ).

---

## Deep reads

### Source 1: NumPy Official — Broadcasting (docs)
**URL:** https://numpy.org/doc/stable/user/basics.broadcasting.html

- **Definition:** "Broadcasting describes how NumPy treats arrays with different shapes during arithmetic operations. Subject to certain constraints, the smaller array is 'broadcast' across the larger array so that they have compatible shapes."
- **The rule:** two dimensions are compatible when equal or one is 1. NumPy compares shapes from the right (trailing) to the left.
- Missing dims = size 1. Result has the same number of dims as the largest input.
- **A scalar is conceptually stretched** — but NumPy uses the value directly without copying. "The stretching analogy is only conceptual."
- **Memory warning:** "There are cases where broadcasting is a bad idea because it leads to inefficient use of memory that slows computation." The VQ example: 5x1x3 codes × 10x3 obs → large 5x10x3 intermediate. Real Python loop around 2D op is better.
- [checked]

### Source 2: NumPy Official — Copies and Views
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html

- Broadcasting does not copy operands (stretching is conceptual). The output array is new; operands are not copied.
- [checked]

### Source 3: NumPy Official — ufuncs Broadcasting
**URL:** https://numpy.org/doc/stable/reference/ufuncs.html

- 0-strides mechanism: ufunc steps "do not step" on the size-1 dimension.
- [checked]

### Source 4: NumPy Official — Indexing Broadcasting
**URL:** https://numpy.org/doc/stable/reference/arrays.indexing.html

- Index-array broadcasting; `np.ix_` diagonal vs cross-product.
- [checked]

### Source 5: SciPy Lectures — Advanced NumPy Broadcasting
**URL:** https://scipy-lectures.org/...

- Broadcasting via `as_strided` and 0-strides.
- [checked]

### Source 6: Paperspace — NumPy Internals: Strides
**URL:** https://blog.paperspace.com/

- Strides, reshape/transpose views, fancy-index copies, benchmarks.
- [checked]

### Source 7: Fabien Maussion — Indexing, ufuncs, Broadcasting
**URL:** https://... (university course, CC BY 4.0)

- ufuncs + broadcasting, row-major layout, views/copies table.
- [checked]

### Source 8: Heinzelmensch — Vectorization and Broadcasting
**URL:** https://... (personal blog)

- ML examples, confusion matrix from interview, softmax gradient.
- [checked]

### Source 9: Coverage Index
**URL:** cross-reference

- Topic-coverage matrix, 5 canonical facts.
- [checked]

---

## The Broadcasting Rule

```
Two dims are compatible when:
  1. They are equal, OR
  2. One of them is 1

Compare right-to-left (trailing dims first).
Missing dims are assumed 1.
```

Example: (5, 3) + (3,) → (5, 3).
Example: (5, 3) + (5, 1) → (5, 3).
Example: (3,) + (5,) → **ValueError**.

## The Mechanism

**0-strides.** The ufunc step machinery does not step on the size-1 dimension. The value is reused without copying (data buffer stays). This is why broadcasting doesn't copy operands.

## The Output

The output array of a broadcast op is new; operands are not copied. This is the key performance story: no memory allocation for the expanded operand.

## The Memory Caveat

**Broadcasting is not free.** The VQ example: a 5x1x3 array and a 10x3 array → 5x10x3 intermediate (150 values) where 15 would suffice. A Python loop around the 2D op is better.

## Broadcasting + Indexing

- Index-array broadcasting: advanced indexing with arrays of different shapes.
- `np.ix_`: cross-product. Multiple boolean masks → diagonal pairing only (via nonzero).
- 043 will cover `np.where`.

## The Three Forms of Indexing

1. Basic slicing → view
2. Integer array indexing → copy
3. Boolean mask → copy (≡ integer via nonzero)

Broadcasting lives across all three.

## What is still missing

- The VQ example full walk-through
- Broadcasting in `np.einsum`
- Broadcasting in JAX/TensorFlow (XLA)
- Broadcast in `np.where`

## Next targets

- 045: np.where from Scratch (if in tree)
- 046: Next NumPy subtopic

---

<!-- Continue appending research findings as we go -->
