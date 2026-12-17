# 138 — Truncated SVD — Extracting Signal from Sparse Chaos

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Truncated SVD is the estimator that computes the best low-rank approximation of a matrix: sklearn's TruncatedSVD works on sparse or dense input, and unlike PCA it does not center the data (which keeps it sparse-able and avoids blowing up the memory). There are two solver paths for the truncated SVD: "randomized" (Halko 2009, controlled by n_iter and n_oversamples — sparse matrices with a slowly decaying spectrum need more iterations and oversamples) and "arpack" (ARPACK's augmented Lanczos bidiagonalization in scipy.sparse.linalg.svds, the partial SVD of a sparse matrix, which never builds the transposed matrix and accepts a LinearOperator for matrix-free computation). In text TF-IDF spaces this is known as latent semantic analysis (LSA). At scale, the two main solvers share the same linear-algebra building blocks and GPU kernels: randomized SVD and the blocked Lanczos variant. Experiments on sparse matrices from real-world applications and synthetic dense test matrices show a performance advantage of the block Lanczos algorithm when targeting the same approximation accuracy. The tradeoff: randomized SVD is the lazy general-purpose one; ARPACK block Lanczos is the more accurate one for sparse matrices.

## Deep reads

### Source 1: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html — TruncatedSVD
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- "This estimator performs linear dimensionality reduction by means of truncated singular value decomposition (SVD)."
- "Contrary to PCA, this estimator does not center the data before computing the SVD. This means it can work with sparse matrices efficiently."
- "In particular, truncated SVD works on term count/tf-idf matrices as returned by the vectorizers in sklearn.feature_extraction.text. In that context, it is known as latent semantic analysis (LSA)."
- "algorithm: {arpack} for the ARPACK wrapper in SciPy (scipy.sparse.linalg.svds), or 'randomized' for the randomized algorithm due to Halko (2009)."
- "n_iter: Number of iterations for randomized SVD solver. Not used by ARPACK. The default is larger than the default in randomized_svd to handle sparse matrices that may have large slowly decaying spectrum."
- "n_oversamples: Number of oversamples for randomized SVD solver."
- Example: working with a csr_array and TruncatedSVD(n_components=5, n_iter=7, random_state=42) → explained_variance_ratio_.

### Source 2: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.svds.html — SciPy svds
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.svds.html
- "Partial singular value decomposition of a sparse matrix."
- "| svds(A, k=6, ncv=None, tol=0, which='LM', v0=None, maxiter=None, return_singular_vectors=True, solver='arpack', rng=None, options=None, random_state=None) |"
- "The function can be called without the transpose of the input matrix ever explicitly constructed."
- Example: `_, singular_values, _ = svds(X, k=5, rng=rng)` → `[4.3221... 4.4043... 4.4907... 4.5858... 35.4549...]`.
- Matrix-free support: `Glo = aslinearoperator(G)` → `svds(Glo, k=5)`.

### Source 3: https://www.osti.gov/pages/biblio/1984302 — Fast truncated SVD of sparse and dense matrices on graphics processors
**URL:** https://www.osti.gov/pages/biblio/1984302
- "We investigate the solution of low-rank matrix approximation problems using the truncated singular value decomposition (SVD)."
- "we develop and optimize graphics processing unit (GPU) implementations for the randomized SVD and a blocked variant of the Lanczos approach."
- "Our work takes advantage of the fact that the two methods are composed of very similar linear algebra building blocks, which can be assembled using numerical kernels from existing high-performance linear algebra libraries."
- "the experiments with several sparse matrices arising in representative real-world applications and synthetic dense test matrices reveal a performance advantage of the block Lanczos algorithm when targeting the same approximation accuracy."

## The single fact

**Truncated SVD finds the signal in a sparse matrix via two solver paths — the lazy randomized SVD (Halko 2009) and the accurate ARPACK augmented Lanczos bidiagonalization — and at GPU scale block Lanczos beats randomized SVD for the same accuracy.**

## Source list

1. `sklearn-truncated-svd.md` — estimator API, randomized vs arpack, n_iter/n_oversamples, LSA use case
2. `scipy-svds.md` — partial SVD of sparse matrix, ARPACK augmented Lanczos bidiagonalization, matrix-free LinearOperator
3. `osti-truncated-svd.md` — GPU-side truncated SVD comparison: randomized SVD vs blocked Lanczos
