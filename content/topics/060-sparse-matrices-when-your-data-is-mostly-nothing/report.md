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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A 4 by 4 matrix with 5 nonzeros. COO stores row 0 0 1 2 2, col 0 3 2 1 3, data 5 1 2 3 4. CSR stores indptr 0 2 3 5 5, indices 0 3 2 1 3, data 5 1 2 3 4. Row 2 is highlighted: indptr 3 and 5 mark its entries at k 3 and 4."><title>A 4 by 4 matrix with 5 nonzeros. COO stores row 0 0 1 2 2, col 0 3 2 1 3, data 5 1 2 3 4. CSR stores indptr 0 2 3 5 5, indices 0 3 2 1 3, data 5 1 2 3 4. Row 2 is highlighted: indptr 3 and 5 mark its entries at k 3 and 4.</title><desc>COO keeps one (row, col, value) triple per nonzero; CSR replaces the row list with indptr, so row i is the slice from indptr[i] to indptr[i+1]. Highlighted: row 2.</desc>
<text class="h" x="20" y="22">One matrix, two formats</text>
<text class="s m" x="96" y="52" text-anchor="middle">dense 4×4</text>
<text class="s m" x="28" y="84" text-anchor="middle">0</text>
<rect class="bxa" x="36" y="64" width="30" height="30"/>
<text class="s mono" x="51" y="82.6" text-anchor="middle">5</text>
<rect class="bx" x="66" y="64" width="30" height="30"/>
<text class="s m" x="81" y="82.6" text-anchor="middle">·</text>
<rect class="bx" x="96" y="64" width="30" height="30"/>
<text class="s m" x="111" y="82.6" text-anchor="middle">·</text>
<rect class="bxa" x="126" y="64" width="30" height="30"/>
<text class="s mono" x="141" y="82.6" text-anchor="middle">1</text>
<text class="s m" x="28" y="114" text-anchor="middle">1</text>
<rect class="bx" x="36" y="94" width="30" height="30"/>
<text class="s m" x="51" y="112.6" text-anchor="middle">·</text>
<rect class="bx" x="66" y="94" width="30" height="30"/>
<text class="s m" x="81" y="112.6" text-anchor="middle">·</text>
<rect class="bxa" x="96" y="94" width="30" height="30"/>
<text class="s mono" x="111" y="112.6" text-anchor="middle">2</text>
<rect class="bx" x="126" y="94" width="30" height="30"/>
<text class="s m" x="141" y="112.6" text-anchor="middle">·</text>
<text class="s m" x="28" y="144" text-anchor="middle">2</text>
<rect class="bx" x="36" y="124" width="30" height="30"/>
<text class="s m" x="51" y="142.6" text-anchor="middle">·</text>
<rect class="bxo" x="66" y="124" width="30" height="30"/>
<text class="s mono" x="81" y="142.6" text-anchor="middle">3</text>
<rect class="bx" x="96" y="124" width="30" height="30"/>
<text class="s m" x="111" y="142.6" text-anchor="middle">·</text>
<rect class="bxo" x="126" y="124" width="30" height="30"/>
<text class="s mono" x="141" y="142.6" text-anchor="middle">4</text>
<text class="s m" x="28" y="174" text-anchor="middle">3</text>
<rect class="bx" x="36" y="154" width="30" height="30"/>
<text class="s m" x="51" y="172.6" text-anchor="middle">·</text>
<rect class="bx" x="66" y="154" width="30" height="30"/>
<text class="s m" x="81" y="172.6" text-anchor="middle">·</text>
<rect class="bx" x="96" y="154" width="30" height="30"/>
<text class="s m" x="111" y="172.6" text-anchor="middle">·</text>
<rect class="bx" x="126" y="154" width="30" height="30"/>
<text class="s m" x="141" y="172.6" text-anchor="middle">·</text>
<text class="s m" x="186" y="52">k:</text>
<text class="s m" x="270" y="52" text-anchor="middle">0</text>
<text class="s m" x="300" y="52" text-anchor="middle">1</text>
<text class="s m" x="330" y="52" text-anchor="middle">2</text>
<text class="s m" x="360" y="52" text-anchor="middle">3</text>
<text class="s m" x="390" y="52" text-anchor="middle">4</text>
<text class="s mono" x="247" y="77" text-anchor="end">row</text>
<rect class="bx" x="255" y="60" width="30" height="24"/>
<text class="s mono" x="270" y="75.6" text-anchor="middle">0</text>
<rect class="bx" x="285" y="60" width="30" height="24"/>
<text class="s mono" x="300" y="75.6" text-anchor="middle">0</text>
<rect class="bx" x="315" y="60" width="30" height="24"/>
<text class="s mono" x="330" y="75.6" text-anchor="middle">1</text>
<rect class="bxo" x="345" y="60" width="30" height="24"/>
<text class="s mono" x="360" y="75.6" text-anchor="middle">2</text>
<rect class="bxo" x="375" y="60" width="30" height="24"/>
<text class="s mono" x="390" y="75.6" text-anchor="middle">2</text>
<text class="s mono" x="247" y="103" text-anchor="end">col</text>
<rect class="bx" x="255" y="86" width="30" height="24"/>
<text class="s mono" x="270" y="101.6" text-anchor="middle">0</text>
<rect class="bx" x="285" y="86" width="30" height="24"/>
<text class="s mono" x="300" y="101.6" text-anchor="middle">3</text>
<rect class="bx" x="315" y="86" width="30" height="24"/>
<text class="s mono" x="330" y="101.6" text-anchor="middle">2</text>
<rect class="bxo" x="345" y="86" width="30" height="24"/>
<text class="s mono" x="360" y="101.6" text-anchor="middle">1</text>
<rect class="bxo" x="375" y="86" width="30" height="24"/>
<text class="s mono" x="390" y="101.6" text-anchor="middle">3</text>
<text class="s mono" x="247" y="129" text-anchor="end">data</text>
<rect class="bx" x="255" y="112" width="30" height="24"/>
<text class="s mono" x="270" y="127.6" text-anchor="middle">5</text>
<rect class="bx" x="285" y="112" width="30" height="24"/>
<text class="s mono" x="300" y="127.6" text-anchor="middle">1</text>
<rect class="bx" x="315" y="112" width="30" height="24"/>
<text class="s mono" x="330" y="127.6" text-anchor="middle">2</text>
<rect class="bxo" x="345" y="112" width="30" height="24"/>
<text class="s mono" x="360" y="127.6" text-anchor="middle">3</text>
<rect class="bxo" x="375" y="112" width="30" height="24"/>
<text class="s mono" x="390" y="127.6" text-anchor="middle">4</text>
<text class="s ac" x="412" y="128">COO</text>
<path class="gr" d="M180,140 H460"/>
<text class="s mono" x="247" y="171" text-anchor="end">indptr</text>
<rect class="bx" x="255" y="154" width="30" height="24"/>
<text class="s mono" x="270" y="169.6" text-anchor="middle">0</text>
<rect class="bx" x="285" y="154" width="30" height="24"/>
<text class="s mono" x="300" y="169.6" text-anchor="middle">2</text>
<rect class="bxo" x="315" y="154" width="30" height="24"/>
<text class="s mono" x="330" y="169.6" text-anchor="middle">3</text>
<rect class="bxo" x="345" y="154" width="30" height="24"/>
<text class="s mono" x="360" y="169.6" text-anchor="middle">5</text>
<rect class="bx" x="375" y="154" width="30" height="24"/>
<text class="s mono" x="390" y="169.6" text-anchor="middle">5</text>
<text class="s mono" x="247" y="203" text-anchor="end">indices</text>
<rect class="bx" x="255" y="186" width="30" height="24"/>
<text class="s mono" x="270" y="201.6" text-anchor="middle">0</text>
<rect class="bx" x="285" y="186" width="30" height="24"/>
<text class="s mono" x="300" y="201.6" text-anchor="middle">3</text>
<rect class="bx" x="315" y="186" width="30" height="24"/>
<text class="s mono" x="330" y="201.6" text-anchor="middle">2</text>
<rect class="bxo" x="345" y="186" width="30" height="24"/>
<text class="s mono" x="360" y="201.6" text-anchor="middle">1</text>
<rect class="bxo" x="375" y="186" width="30" height="24"/>
<text class="s mono" x="390" y="201.6" text-anchor="middle">3</text>
<text class="s mono" x="247" y="229" text-anchor="end">data</text>
<rect class="bx" x="255" y="212" width="30" height="24"/>
<text class="s mono" x="270" y="227.6" text-anchor="middle">5</text>
<rect class="bx" x="285" y="212" width="30" height="24"/>
<text class="s mono" x="300" y="227.6" text-anchor="middle">1</text>
<rect class="bx" x="315" y="212" width="30" height="24"/>
<text class="s mono" x="330" y="227.6" text-anchor="middle">2</text>
<rect class="bxo" x="345" y="212" width="30" height="24"/>
<text class="s mono" x="360" y="227.6" text-anchor="middle">3</text>
<rect class="bxo" x="375" y="212" width="30" height="24"/>
<text class="s mono" x="390" y="227.6" text-anchor="middle">4</text>
<text class="s ac" x="412" y="170">CSR</text>
<text class="s m" x="20" y="262">indptr has n+1 = 5 entries; row i = k from</text>
<text class="s m" x="20" y="280">indptr[i] to indptr[i+1]−1  (row 2: k = 3, 4)</text>
</svg>
<figcaption>COO keeps one (row, col, value) triple per nonzero; CSR replaces the row list with indptr, so row i is the slice from indptr[i] to indptr[i+1]. Highlighted: row 2.</figcaption>
</figure>

## When Sparse Beats Dense

- 100,000 × 100,000 → 40 GB for dense; ~40 MB for sparse if nnz = 1e7.
- Factor of 1000x memory savings for sparsity 1e-5.
- Embeddings in recommender systems: user-item matrix is ~99.99% zero.
- Sparse KG embedding: knowledge graph edges are sparse.


<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Squares drawn to scale by area: a dense 100,000 by 100,000 float32 matrix needs 40 GB; the CSR form with 10 million nonzeros needs about 80 MB: 40 MB data, 40 MB column indices, 0.4 MB indptr."><title>Squares drawn to scale by area: a dense 100,000 by 100,000 float32 matrix needs 40 GB; the CSR form with 10 million nonzeros needs about 80 MB: 40 MB data, 40 MB column indices, 0.4 MB indptr.</title><desc>Drawn to scale by area: the dense matrix is about 500 times bigger than its CSR form, and the values are only half of the CSR bytes.</desc>
<text class="h" x="20" y="22">100,000 × 100,000, nnz = 1e7</text>
<rect class="bxw" x="20" y="40" width="200" height="200"/>
<text x="120" y="130" text-anchor="middle">dense</text>
<text class="s" x="120" y="150" text-anchor="middle">1e10 × 4 B</text>
<text class="s wa" x="120" y="168" text-anchor="middle">= 40 GB</text>
<rect class="bxo" x="250" y="40" width="9" height="9"/>
<text class="s ok" x="268" y="50">CSR, to scale</text>
<text class="s mono" x="250" y="90">data</text>
<text class="s mono" x="316" y="90">1e7 × 4 B = 40 MB</text>
<text class="s mono" x="250" y="112">indices</text>
<text class="s mono" x="316" y="112">1e7 × 4 B = 40 MB</text>
<text class="s mono" x="250" y="134">indptr</text>
<text class="s mono" x="316" y="134">1e5+1 × 4 B ≈ 0.4 MB</text>
<text class="s mono ok" x="250" y="156">total</text>
<text class="s mono ok" x="316" y="156">≈ 80 MB</text>
<text class="s mono m" x="250" y="200">density</text>
<text class="s mono m" x="316" y="200">= 1e7 / 1e10</text>
<text class="s mono m" x="316" y="220">= 0.1%</text>
<text class="s m" x="20" y="272">float32 values, int32 indices</text>
</svg>
<figcaption>Drawn to scale by area: the dense matrix is about 500 times bigger than its CSR form, and the values are only half of the CSR bytes.</figcaption>
</figure>

## SR = Compute

- `csr @ vec` is fast (row-major, all nnzus visited).
- `csr.tocsc()` is also fast (convertible linear time).
- `csr @ csr` = CSR (column ordering keeps structure).
- `csr @ coo` = CSR (COO counted as CSR under the hood).

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="CSR times x with x = 1 2 3 4, row 2. indptr gives k from 3 to 4. k 3: data 3 times x at index 1, which is 2, gives 6. k 4: data 4 times x at index 3, which is 4, gives 16. y at row 2 is 22; full y is 9 6 22 0."><title>CSR times x with x = 1 2 3 4, row 2. indptr gives k from 3 to 4. k 3: data 3 times x at index 1, which is 2, gives 6. k 4: data 4 times x at index 3, which is 4, gives 16. y at row 2 is 22; full y is 9 6 22 0.</title><desc>The row loop reads only the nonzeros of row 2: two multiplies, not four.</desc>
<defs><marker id="d088cam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">csr @ x, row 2 (x = [1, 2, 3, 4])</text>
<text class="s mono m" x="20" y="46">for k in indptr[i] .. indptr[i+1]−1:</text>
<text class="s mono m" x="48.8" y="64">y[i] += data[k] * x[indices[k]]</text>
<text class="s mono" x="88" y="99" text-anchor="end">indptr</text>
<rect class="bx" x="96" y="82" width="30" height="24"/>
<text class="s mono" x="111" y="97.6" text-anchor="middle">0</text>
<rect class="bx" x="126" y="82" width="30" height="24"/>
<text class="s mono" x="141" y="97.6" text-anchor="middle">2</text>
<rect class="bxa" x="156" y="82" width="30" height="24"/>
<text class="s mono" x="171" y="97.6" text-anchor="middle">3</text>
<rect class="bxa" x="186" y="82" width="30" height="24"/>
<text class="s mono" x="201" y="97.6" text-anchor="middle">5</text>
<rect class="bx" x="216" y="82" width="30" height="24"/>
<text class="s mono" x="231" y="97.6" text-anchor="middle">5</text>
<text class="s m" x="111" y="124" text-anchor="middle">0</text>
<text class="s m" x="141" y="124" text-anchor="middle">1</text>
<text class="s m" x="171" y="124" text-anchor="middle">2</text>
<text class="s m" x="201" y="124" text-anchor="middle">3</text>
<text class="s m" x="231" y="124" text-anchor="middle">4</text>
<text class="s m" x="88" y="124" text-anchor="end">k</text>
<text class="s mono" x="88" y="149" text-anchor="end">data</text>
<rect class="bx" x="96" y="132" width="30" height="24"/>
<text class="s mono" x="111" y="147.6" text-anchor="middle">5</text>
<rect class="bx" x="126" y="132" width="30" height="24"/>
<text class="s mono" x="141" y="147.6" text-anchor="middle">1</text>
<rect class="bx" x="156" y="132" width="30" height="24"/>
<text class="s mono" x="171" y="147.6" text-anchor="middle">2</text>
<rect class="bxo" x="186" y="132" width="30" height="24"/>
<text class="s mono" x="201" y="147.6" text-anchor="middle">3</text>
<rect class="bxo" x="216" y="132" width="30" height="24"/>
<text class="s mono" x="231" y="147.6" text-anchor="middle">4</text>
<text class="s mono" x="88" y="175" text-anchor="end">indices</text>
<rect class="bx" x="96" y="158" width="30" height="24"/>
<text class="s mono" x="111" y="173.6" text-anchor="middle">0</text>
<rect class="bx" x="126" y="158" width="30" height="24"/>
<text class="s mono" x="141" y="173.6" text-anchor="middle">3</text>
<rect class="bx" x="156" y="158" width="30" height="24"/>
<text class="s mono" x="171" y="173.6" text-anchor="middle">2</text>
<rect class="bxa" x="186" y="158" width="30" height="24"/>
<text class="s mono" x="201" y="173.6" text-anchor="middle">1</text>
<rect class="bxa" x="216" y="158" width="30" height="24"/>
<text class="s mono" x="231" y="173.6" text-anchor="middle">3</text>
<text class="s mono" x="88" y="231" text-anchor="end">x</text>
<rect class="bx" x="96" y="214" width="30" height="24"/>
<text class="s mono" x="111" y="229.6" text-anchor="middle">1</text>
<rect class="bxo" x="126" y="214" width="30" height="24"/>
<text class="s mono" x="141" y="229.6" text-anchor="middle">2</text>
<rect class="bx" x="156" y="214" width="30" height="24"/>
<text class="s mono" x="171" y="229.6" text-anchor="middle">3</text>
<rect class="bxo" x="186" y="214" width="30" height="24"/>
<text class="s mono" x="201" y="229.6" text-anchor="middle">4</text>
<path class="la" d="M201,182 L141,212" marker-end="url(#d088cam)"/>
<path class="la" d="M231,182 L201,212" marker-end="url(#d088cam)"/>
<text class="s" x="282" y="150">k=3: 3 × x[1] = 3 × 2 = 6</text>
<text class="s" x="282" y="170">k=4: 4 × x[3] = 4 × 4 = 16</text>
<text class="s ok" x="282" y="196">y[2] = 6 + 16 = 22</text>
<text class="s mono" x="88" y="279" text-anchor="end">y</text>
<rect class="bx" x="96" y="262" width="30" height="24"/>
<text class="s mono" x="111" y="277.6" text-anchor="middle">9</text>
<rect class="bx" x="126" y="262" width="30" height="24"/>
<text class="s mono" x="141" y="277.6" text-anchor="middle">6</text>
<rect class="bxo" x="156" y="262" width="30" height="24"/>
<text class="s mono" x="171" y="277.6" text-anchor="middle">22</text>
<rect class="bx" x="186" y="262" width="30" height="24"/>
<text class="s mono" x="201" y="277.6" text-anchor="middle">0</text>
<text class="s m" x="226" y="279">all rows: [9, 6, 22, 0]</text>
</svg>
<figcaption>The row loop reads only the nonzeros of row 2: two multiplies, not four.</figcaption>
</figure>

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
