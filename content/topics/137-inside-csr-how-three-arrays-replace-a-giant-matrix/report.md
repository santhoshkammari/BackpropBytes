# 137 — Inside CSR — How Three Arrays Replace a Giant Matrix

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A giant matrix lives in dense form as one flat array, where almost every entry is zero. Storing it that way wastes space. The dense counterpart needs one slot per element. The CSR sparse matrix replaces the giant matrix with three arrays: data (the nonzero values), indices (the column index of each nonzero entry), and indptr (the pointers into indices: row i is indices[indptr[i]:indptr[i+1]] and the values data[indptr[i]:indptr[i+1]]). These three arrays together hold everything — all the zeros are implied. COO starts there first (row, col, data triplets, duplicates summed). CSR then compresses by dropping the repeated row index of COO: indptr replaces it and its length is 1 greater than the number of rows, with the last entry being nnz. The CSR matvec is a straightforward double loop — for each row, iterate the column pointers — that parallelizes naturally on multithreaded CPUs. The memory tradeoff is real: storing three pointers plus one value per nonzero — if more than a third of the array has nonzero values, the dense representation is actually smaller in allocation spots. The C++ rebuild (`csr_todense`) iterates the indptr boundaries and goes `Bx_row[Aj[jj]] += Ax[jj]`. SciPy marks ordering state with `has_sorted_indices` and `has_canonical_format`; duplicates are summed when a user creates a CSR from (data, indices, indptr).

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

### Source 2: https://chelseatroy.com/2018/10/01/code-mechanic-the-scipy-csr-sparse-matrix — Code Mechanic: The Scipy CSR Sparse Matrix (Chelsea Troy)
**URL:** https://chelseatroy.com/2018/10/01/code-mechanic-the-scipy-csr-sparse-matrix
- "CSR stands for 'compressed sparse row'... a data type implemented in Scipy specifically to store sparse matrices as much smaller objects than an array with a crapload of zeros."
- "We store three things for each nonzero item: x coordinate, y coordinate, value. If one third of the array has nonzero values, this implementation of the sparse matrix requires the same number of memory allocation spots for the data as the dense matrix. If *more* than a third of the array has nonzero values, the *dense* representation takes fewer memory allocation spots!"
- "If every word of the largest sample were also part of either a bigram or trigram (unlikely), it would still only have 2,000 values filled in this 40,000 item collection, translating to 6,000 memory allocation spots for this data. That's 24 kilobytes... which is 15% of the 160 kilobytes it would take to store a dense representation."
- ".toarray(): 'That happens in line 17... when we call `_sparsetools.csr_todense(M, N, x.indptr, x.indices, x.data, y)`. That method is written in C++.' The `csr_todense` C++ kernel: 'for(i = 0; i < n_row; i++){ for(jj = Ap[i]; jj < Ap[i+1]; jj++){ Bx_row[Aj[jj]] += Ax[jj]; } Bx_row += (npy_intp)n_col; }'"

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
