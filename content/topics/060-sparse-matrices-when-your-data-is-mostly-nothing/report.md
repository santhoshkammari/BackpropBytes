# 060 — Sparse Matrices — When Your Data is Mostly Nothing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Sparse matrices: when most entries are zero, store only the nonzero ones. CSR (Compressed Sparse Row) is the canonical format. Used in embedding models, recommendation systems, and finite element methods. scipy.sparse is the Python entry point.

---

## Deep reads

### Source 1: SciPy Sparse Linear Algebra
**URL:** https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html

- `spsolve(A, b)` — solve sparse linear system, uses UMFPACK by default.
- `spsolve_triangular(A, b)` — solve assuming A is triangular.
- `factorized(A)` — returns a function for solving Ax=b with A pre-factorized.
- [checked]

### Source 2: SciPy Sparse Arrays Reference
**URL:** https://docs.scipy.org/doc/scipy/reference/sparse.html

- 7 sparse array types: csc_array, csr_array, bsr_array, lil_array, dok_array, coo_array, dia_array.
- All conversions among CSR, CSC, and COO are efficient, linear-time operations.
- CSR format is especially suitable for fast matrix-vector products.
- Duplicate (i,j) entries are summed when converting to CSR/CSC.
- CSR column indices are not necessarily sorted; use `.sorted_indices()`.
- `A @ v` works for CSR arrays.
- [checked]

### Source 3: SciPy Sparse Tutorial
**URL:** https://docs.scipy.org/doc/scipy/tutorial/sparse.html

- The tutorial on building sparse matrices from data.
- COO construction, CSR arithmetic.
- [checked]

### Source 4: Wikipedia — Sparse Matrix
**URL:** https://en.wikipedia.org/wiki/Sparse_matrix

- A sparse matrix: a matrix where most entries are zero.
- Storage compression.
- [checked]

---

## The Formats

| Format | Rule | Best use |
|---|---|---|
| CSR | Compressed Sparse Row | Row ops, matvec |
| CSC | Compressed Sparse Column | Column ops |
| COO | Coordinates (i, j, value) | Construction, editing |
| LIL | List of lists | Incremental building |
| DOK | Dict of dicts | Lookup checking |
| BSR | Block sparse | Block-structured |
| DIA | Diagonal | Diagonal only |

## The Canonical Path

1. Build in **COO** (i, j, value triples).
2. Convert to **CSR** for arithmetic and matvecs.
3. Convert to **CSC** for column operations.
4. All conversions are linear time.

## When Sparse Beats Dense

- 100,000 × 100,000 → 40 GB for dense; ~40 MB for sparse if nnz = 1e7.
- Factor of 1000x memory savings for sparsity 1e-5.
- Embeddings in recommender systems: user-item matrix is ~99.99% zero.
- Sparse KG embedding: knowledge graph edges are sparse.

## SR = Compute

- `csr @ vec` is fast (row-major, all nnzus visited).
- `csr.tocsc()` is also fast (convertible linear time).
- `csr @ csr` = CSR (column ordering keeps structure).
- `csr @ coo` = CSR (COO counted as CSR under the hood).

## Memory Metric

- CSR: `row_ptr` (n+1), `col_it` (nz), `data` (nz) → 3n + 2*nz ints.
- COO: `row`, `col`, `data` → 3nz ints.

## Next targets

- 057: The Deeper Waters (autograd, transformers, attention)
- 058: Interview Gotchas
- 061: Optimization — Navigating a Landscape Blindfolded
- 063: Spatial Search — Finding Neighbors
- 064: Signal Processing — the Toolbox, and Where SciPy Stops

---

<!-- Continue appending research findings as we go -->
