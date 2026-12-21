# 137 — Inside CSR — How Three Arrays Replace a Giant Matrix

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A giant matrix lives in dense form as one flat array, where almost every entry is zero. Storing it that way wastes space. The dense counterpart needs one slot per element. The CSR sparse matrix replaces the giant matrix with three arrays: data (the nonzero values), indices (the column index of each nonzero entry), and indptr (the pointers into indices: row i is indices[indptr[i]:indptr[i+1]] and the values data[indptr[i]:indptr[i+1]]). These three arrays together hold everything — all the zeros are implied. COO starts there first (row, col, data triplets, duplicates summed). CSR then compresses by dropping the repeated row index of COO: indptr replaces it and its length is 1 greater than the number of rows, with the last entry being nnz. The CSR matvec is a straightforward double loop — for each row, iterate the column pointers — that parallelizes naturally on multithreaded CPUs. The memory tradeoff is real: storing three pointers plus one value per nonzero — if more than a third of the array has nonzero values, the dense representation is actually smaller in allocation spots. The C++ rebuild (`csr_todense`) iterates the indptr boundaries and goes `Bx_row[Aj[jj]] += Ax[jj]`. SciPy marks ordering state with `has_sorted_indices` and `has_canonical_format`; duplicates are summed when a user creates a CSR from (data, indices, indptr).

<figure class="dg">
<svg viewBox="0 0 480 314" role="img" aria-label="A 4 by 4 matrix with 6 nonzeros. COO stores a row index for each value: 0, 0, 1, 1, 3, 3. CSR replaces it with indptr 0, 2, 4, 4, 6, whose entries point to where each row starts in indices and data. indices is 0, 3, 1, 3, 0, 2 and data is 5, 2, 3, 7, 1, 4."><title>A 4 by 4 matrix with 6 nonzeros. COO stores a row index for each value: 0, 0, 1, 1, 3, 3. CSR replaces it with indptr 0, 2, 4, 4, 6, whose entries point to where each row starts in indices and data. indices is 0, 3, 1, 3, 0, 2 and data is 5, 2, 3, 7, 1, 4.</title><desc>CSR swaps the repeated COO row index for indptr: 5 numbers (4 rows + 1) that mark where each row starts; the last one is nnz = 6.</desc>
<defs><marker id="d138a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d138b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="84" y="22" text-anchor="middle">A (4 × 4)</text>
<text class="s m" x="42" y="40" text-anchor="middle">0</text>
<text class="s m" x="70" y="40" text-anchor="middle">1</text>
<text class="s m" x="98" y="40" text-anchor="middle">2</text>
<text class="s m" x="126" y="40" text-anchor="middle">3</text>
<text class="s m" x="20" y="62" text-anchor="end">0</text>
<rect class="bxa" x="28" y="44" width="28" height="28"/>
<text x="42" y="63" text-anchor="middle">5</text>
<rect class="bx" x="56" y="44" width="28" height="28"/>
<text class="s m" x="70" y="63" text-anchor="middle">0</text>
<rect class="bx" x="84" y="44" width="28" height="28"/>
<text class="s m" x="98" y="63" text-anchor="middle">0</text>
<rect class="bxa" x="112" y="44" width="28" height="28"/>
<text x="126" y="63" text-anchor="middle">2</text>
<text class="s m" x="20" y="90" text-anchor="end">1</text>
<rect class="bx" x="28" y="72" width="28" height="28"/>
<text class="s m" x="42" y="91" text-anchor="middle">0</text>
<rect class="bxa" x="56" y="72" width="28" height="28"/>
<text x="70" y="91" text-anchor="middle">3</text>
<rect class="bx" x="84" y="72" width="28" height="28"/>
<text class="s m" x="98" y="91" text-anchor="middle">0</text>
<rect class="bxa" x="112" y="72" width="28" height="28"/>
<text x="126" y="91" text-anchor="middle">7</text>
<text class="s m" x="20" y="118" text-anchor="end">2</text>
<rect class="bx" x="28" y="100" width="28" height="28"/>
<text class="s m" x="42" y="119" text-anchor="middle">0</text>
<rect class="bx" x="56" y="100" width="28" height="28"/>
<text class="s m" x="70" y="119" text-anchor="middle">0</text>
<rect class="bx" x="84" y="100" width="28" height="28"/>
<text class="s m" x="98" y="119" text-anchor="middle">0</text>
<rect class="bx" x="112" y="100" width="28" height="28"/>
<text class="s m" x="126" y="119" text-anchor="middle">0</text>
<text class="s m" x="20" y="146" text-anchor="end">3</text>
<rect class="bxa" x="28" y="128" width="28" height="28"/>
<text x="42" y="147" text-anchor="middle">1</text>
<rect class="bx" x="56" y="128" width="28" height="28"/>
<text class="s m" x="70" y="147" text-anchor="middle">0</text>
<rect class="bxa" x="84" y="128" width="28" height="28"/>
<text x="98" y="147" text-anchor="middle">4</text>
<rect class="bx" x="112" y="128" width="28" height="28"/>
<text class="s m" x="126" y="147" text-anchor="middle">0</text>
<text x="232" y="50" text-anchor="end">COO row</text>
<rect class="bxw" x="240" y="32" width="28" height="26"/>
<text class="mono" x="254" y="50" text-anchor="middle">0</text>
<rect class="bxw" x="268" y="32" width="28" height="26"/>
<text class="mono" x="282" y="50" text-anchor="middle">0</text>
<rect class="bxw" x="296" y="32" width="28" height="26"/>
<text class="mono" x="310" y="50" text-anchor="middle">1</text>
<rect class="bxw" x="324" y="32" width="28" height="26"/>
<text class="mono" x="338" y="50" text-anchor="middle">1</text>
<rect class="bxw" x="352" y="32" width="28" height="26"/>
<text class="mono" x="366" y="50" text-anchor="middle">3</text>
<rect class="bxw" x="380" y="32" width="28" height="26"/>
<text class="mono" x="394" y="50" text-anchor="middle">3</text>
<path class="ln" d="M324,60 V100" marker-end="url(#d138a)"/>
<text class="s m" x="332" y="86">count per row</text>
<text x="232" y="122" text-anchor="end">indptr</text>
<rect class="bxa" x="240" y="104" width="28" height="26"/>
<text class="mono" x="254" y="122" text-anchor="middle">0</text>
<rect class="bxa" x="268" y="104" width="28" height="26"/>
<text class="mono" x="282" y="122" text-anchor="middle">2</text>
<rect class="bxa" x="296" y="104" width="28" height="26"/>
<text class="mono" x="310" y="122" text-anchor="middle">4</text>
<rect class="bxa" x="324" y="104" width="28" height="26"/>
<text class="mono" x="338" y="122" text-anchor="middle">4</text>
<rect class="bxa" x="352" y="104" width="28" height="26"/>
<text class="mono" x="366" y="122" text-anchor="middle">6</text>
<text class="s" x="388" y="122">4 rows + 1</text>
<path class="la" d="M254,132 L243,166" marker-end="url(#d138b)"/>
<path class="la" d="M282,132 L299,166" marker-end="url(#d138b)"/>
<path class="la" d="M310,132 L355,166" marker-end="url(#d138b)"/>
<path class="la" d="M338,132 L355,166" marker-end="url(#d138b)"/>
<path class="la" d="M366,132 L407,166" marker-end="url(#d138b)"/>
<text x="232" y="186" text-anchor="end">indices</text>
<rect class="bx" x="240" y="168" width="28" height="26"/>
<text class="mono" x="254" y="186" text-anchor="middle">0</text>
<rect class="bx" x="268" y="168" width="28" height="26"/>
<text class="mono" x="282" y="186" text-anchor="middle">3</text>
<rect class="bx" x="296" y="168" width="28" height="26"/>
<text class="mono" x="310" y="186" text-anchor="middle">1</text>
<rect class="bx" x="324" y="168" width="28" height="26"/>
<text class="mono" x="338" y="186" text-anchor="middle">3</text>
<rect class="bx" x="352" y="168" width="28" height="26"/>
<text class="mono" x="366" y="186" text-anchor="middle">0</text>
<rect class="bx" x="380" y="168" width="28" height="26"/>
<text class="mono" x="394" y="186" text-anchor="middle">2</text>
<text x="232" y="216" text-anchor="end">data</text>
<rect class="bx" x="240" y="198" width="28" height="26"/>
<text class="mono" x="254" y="216" text-anchor="middle">5</text>
<rect class="bx" x="268" y="198" width="28" height="26"/>
<text class="mono" x="282" y="216" text-anchor="middle">2</text>
<rect class="bx" x="296" y="198" width="28" height="26"/>
<text class="mono" x="310" y="216" text-anchor="middle">3</text>
<rect class="bx" x="324" y="198" width="28" height="26"/>
<text class="mono" x="338" y="216" text-anchor="middle">7</text>
<rect class="bx" x="352" y="198" width="28" height="26"/>
<text class="mono" x="366" y="216" text-anchor="middle">1</text>
<rect class="bx" x="380" y="198" width="28" height="26"/>
<text class="mono" x="394" y="216" text-anchor="middle">4</text>
<path class="ln" d="M242,228 V234 H294 V228"/>
<text class="s" x="268" y="250" text-anchor="middle">row 0</text>
<path class="ln" d="M298,228 V234 H350 V228"/>
<text class="s" x="324" y="250" text-anchor="middle">row 1</text>
<path class="ln" d="M354,228 V234 H406 V228"/>
<text class="s" x="380" y="250" text-anchor="middle">row 3</text>
<text class="s mono" x="20" y="282">row i = indices[indptr[i] : indptr[i+1]]</text>
<text class="s m" x="20" y="302">row 2: indptr 4 → 4, so it is empty</text>
</svg>
<figcaption>CSR swaps the repeated COO row index for indptr: 5 numbers (4 rows + 1) that mark where each row starts; the last one is nnz = 6.</figcaption>
</figure>

## Deep reads

### Source 1: https://tbetcke.github.io/hpc_lecture_notes/sparse_data_structures.html — Sparse Matrix data structures (Betcke & Scroggs)
**URL:** https://tbetcke.github.io/hpc_lecture_notes/sparse_data_structures.html
- "The coo format... is a very simple format that explicitly stores the row entries. It consists of three arrays, the row indices, the column indicies and the data entries."
- "The coo format in Scipy is most frequently used for the generation of sparse matrices... we can repeat indices... all data entries associated with the same matrix entry is just summed up."
- "Instead of the row array we store an array of index pointers that give the starting position of the row within the column array."
- "We have three arrays. A_csr.data - The data array containing the nonzero entries. A_csr.indices - The column indices for the nonzero entries. A_csr.indptr - Pointers into the column indices to store which indices belong to which row."
- "the column indices for the ith row are located in indices[indptr[i] : indptr[i + 1]]"
- "The indptr array is always 1 element larger than the number of rows in the matrix. The last entry of the indptr array is the total number of nonzero elements."
- "The CSR format has a very simple implementation for the matrix-vector product that naturally parallelises on multithreaded CPUs."
- Csr matvec: "for row_index in numba.prange(m): col_start = indptr[row_index]; col_end = indptr[row_index + 1]; for col_index in range(col_start, col_end): y[row_index] += data[col_index] * x[indices[col_index]]"

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="For row 3, indptr gives jj from 4 to 6. data at 4 and 5 is 1 and 4; indices at 4 and 5 is 0 and 2, which pick x 0 and x 2. So y 3 equals 1 times 1 plus 4 times 3, which is 13."><title>For row 3, indptr gives jj from 4 to 6. data at 4 and 5 is 1 and 4; indices at 4 and 5 is 0 and 2, which pick x 0 and x 2. So y 3 equals 1 times 1 plus 4 times 3, which is 13.</title><desc>One row of the CSR matvec: indptr gives the slice, indices picks entries of x, data gives the weights.</desc>
<defs><marker id="d138c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">y[3] when x = [1, 2, 3, 4]</text>
<text x="112" y="54" text-anchor="end">indptr</text>
<rect class="bx" x="120" y="36" width="30" height="26"/>
<text class="mono" x="135" y="54" text-anchor="middle">0</text>
<rect class="bx" x="150" y="36" width="30" height="26"/>
<text class="mono" x="165" y="54" text-anchor="middle">2</text>
<rect class="bx" x="180" y="36" width="30" height="26"/>
<text class="mono" x="195" y="54" text-anchor="middle">4</text>
<rect class="bxa" x="210" y="36" width="30" height="26"/>
<text class="mono" x="225" y="54" text-anchor="middle">4</text>
<rect class="bxa" x="240" y="36" width="30" height="26"/>
<text class="mono" x="255" y="54" text-anchor="middle">6</text>
<text class="s ac" x="282" y="54">jj from 4 to 6</text>
<path class="la" d="M225,64 L241,96" marker-end="url(#d138c)"/>
<path class="la" d="M255,64 L299,96" marker-end="url(#d138c)"/>
<text x="112" y="116" text-anchor="end">data</text>
<rect class="bx" x="120" y="98" width="30" height="26"/>
<text class="mono" x="135" y="116" text-anchor="middle">5</text>
<rect class="bx" x="150" y="98" width="30" height="26"/>
<text class="mono" x="165" y="116" text-anchor="middle">2</text>
<rect class="bx" x="180" y="98" width="30" height="26"/>
<text class="mono" x="195" y="116" text-anchor="middle">3</text>
<rect class="bx" x="210" y="98" width="30" height="26"/>
<text class="mono" x="225" y="116" text-anchor="middle">7</text>
<rect class="bxa" x="240" y="98" width="30" height="26"/>
<text class="mono" x="255" y="116" text-anchor="middle">1</text>
<rect class="bxa" x="270" y="98" width="30" height="26"/>
<text class="mono" x="285" y="116" text-anchor="middle">4</text>
<text x="112" y="146" text-anchor="end">indices</text>
<rect class="bx" x="120" y="128" width="30" height="26"/>
<text class="mono" x="135" y="146" text-anchor="middle">0</text>
<rect class="bx" x="150" y="128" width="30" height="26"/>
<text class="mono" x="165" y="146" text-anchor="middle">3</text>
<rect class="bx" x="180" y="128" width="30" height="26"/>
<text class="mono" x="195" y="146" text-anchor="middle">1</text>
<rect class="bx" x="210" y="128" width="30" height="26"/>
<text class="mono" x="225" y="146" text-anchor="middle">3</text>
<rect class="bxa" x="240" y="128" width="30" height="26"/>
<text class="mono" x="255" y="146" text-anchor="middle">0</text>
<rect class="bxa" x="270" y="128" width="30" height="26"/>
<text class="mono" x="285" y="146" text-anchor="middle">2</text>
<text x="112" y="222" text-anchor="end">x</text>
<rect class="bxa" x="120" y="204" width="30" height="26"/>
<text class="mono" x="135" y="222" text-anchor="middle">1</text>
<rect class="bx" x="150" y="204" width="30" height="26"/>
<text class="mono" x="165" y="222" text-anchor="middle">2</text>
<rect class="bxa" x="180" y="204" width="30" height="26"/>
<text class="mono" x="195" y="222" text-anchor="middle">3</text>
<rect class="bx" x="210" y="204" width="30" height="26"/>
<text class="mono" x="225" y="222" text-anchor="middle">4</text>
<path class="la" d="M255,156 L137,202" marker-end="url(#d138c)"/>
<path class="la" d="M285,156 L197,202" marker-end="url(#d138c)"/>
<text class="mono ok" x="20" y="262">y[3] = 1·x[0] + 4·x[2] = 1·1 + 4·3 = 13</text>
</svg>
<figcaption>One row of the CSR matvec: indptr gives the slice, indices picks entries of x, data gives the weights.</figcaption>
</figure>

### Source 2: https://chelseatroy.com/2018/10/01/code-mechanic-the-scipy-csr-sparse-matrix — Code Mechanic: The Scipy CSR Sparse Matrix (Chelsea Troy)
**URL:** https://chelseatroy.com/2018/10/01/code-mechanic-the-scipy-csr-sparse-matrix
- "CSR stands for 'compressed sparse row'... a data type implemented in Scipy specifically to store sparse matrices as much smaller objects than an array with a crapload of zeros."
- "We store three things for each nonzero item: x coordinate, y coordinate, value. If one third of the array has nonzero values, this implementation of the sparse matrix requires the same number of memory allocation spots for the data as the dense matrix. If *more* than a third of the array has nonzero values, the *dense* representation takes fewer memory allocation spots!"
- "If every word of the largest sample were also part of either a bigram or trigram (unlikely), it would still only have 2,000 values filled in this 40,000 item collection, translating to 6,000 memory allocation spots for this data. That's 24 kilobytes... which is 15% of the 160 kilobytes it would take to store a dense representation."
- ".toarray(): 'That happens in line 17... when we call `_sparsetools.csr_todense(M, N, x.indptr, x.indices, x.data, y)`. That method is written in C++.' The `csr_todense` C++ kernel: 'for(i = 0; i < n_row; i++){ for(jj = Ap[i]; jj < Ap[i+1]; jj++){ Bx_row[Aj[jj]] += Ax[jj]; } Bx_row += (npy_intp)n_col; }'"

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Memory against the fraction of nonzero entries. Dense storage is a flat line at 1. Storing 3 spots per nonzero is a line from 0 that crosses the dense line at one third. At 5 percent nonzero it needs only 15 percent of the dense memory."><title>Memory against the fraction of nonzero entries. Dense storage is a flat line at 1. Storing 3 spots per nonzero is a line from 0 that crosses the dense line at one third. At 5 percent nonzero it needs only 15 percent of the dense memory.</title><desc>Counting 3 spots per nonzero, the sparse line crosses the dense line at 1/3 full; the 5%-full example needs only 15% of the dense memory.</desc>
<text class="s" x="20" y="24">memory spots (dense = 1)</text>
<path class="gr" d="M60,220 H420"/>
<text class="s" x="54" y="224" text-anchor="end">0</text>
<path class="gr" d="M60,100 H420"/>
<text class="s" x="54" y="104" text-anchor="end">1</text>
<path class="gr" d="M60,40 H420"/>
<text class="s" x="54" y="44.0" text-anchor="end">1.5</text>
<path class="ln" d="M60,34 V220 H424"/>
<path class="lw" d="M60,100 H420"/>
<path class="la" d="M60,220 L420,40"/>
<text class="s wa" x="66" y="92">dense: N spots</text>
<text class="s ac" x="336" y="130">3 spots per nonzero</text>
<text class="s m" x="336" y="146">(row, col, value)</text>
<path class="ln dash" d="M300,100 V220"/>
<circle class="fo" cx="300" cy="100" r="5"/>
<text class="s ok" x="292.0" y="88" text-anchor="end">break-even</text>
<circle class="fa" cx="96" cy="202" r="4"/>
<text class="s" x="108.0" y="212">5% full → 15%</text>
<text class="s" x="60" y="238" text-anchor="middle">0</text>
<text class="s" x="300.0" y="238" text-anchor="middle">1/3</text>
<text class="s" x="420.0" y="238" text-anchor="middle">1/2</text>
<text class="s" x="240" y="258" text-anchor="middle">fraction of entries that are nonzero</text>
</svg>
<figcaption>Counting 3 spots per nonzero, the sparse line crosses the dense line at 1/3 full; the 5%-full example needs only 15% of the dense memory.</figcaption>
</figure>

### Source 3: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html — SciPy csr_matrix
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html
- "`csr_matrix((data, indices, indptr), [shape=(M,N)])` — the standard CSR representation where the column indices for row i are stored in `indices[indptr[i]:indptr[i+1]]` and their corresponding values are stored in `data[indptr[i]:indptr[i+1]]`."
- "Duplicate entries are summed together."
- "Properties: `has_sorted_indices` — Whether the indices are sorted. `has_canonical_format` — Whether the array/matrix has sorted indices and no duplicates. `shape`, `dtype`."

## The single fact

**CSR stores a giant matrix with three arrays — data, indices (where), indptr (which row) — and the zeros are implied. The tradeoff: one third of the array nonzero is the break-even; above that, dense wins.**

## Source list

1. `tbetcke-data-structures.md` — COO triplets, CSR indptr pointers, CSR matvec
2. `chelseatroy-csr.md` — class hierarchy, toarray C++ rebuild, memory tradeoff
3. `scipy-csr-matrix.md` — canonical CSR definition, duplicates summed, ordering properties
