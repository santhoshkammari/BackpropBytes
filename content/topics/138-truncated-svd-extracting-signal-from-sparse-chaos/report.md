# 138 — Truncated SVD — Extracting Signal from Sparse Chaos

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Truncated SVD is the estimator that computes the best low-rank approximation of a matrix: sklearn's TruncatedSVD works on sparse or dense input, and unlike PCA it does not center the data (which keeps it sparse-able and avoids blowing up the memory). There are two solver paths for the truncated SVD: "randomized" (Halko 2009, controlled by n_iter and n_oversamples — sparse matrices with a slowly decaying spectrum need more iterations and oversamples) and "arpack" (ARPACK's augmented Lanczos bidiagonalization in scipy.sparse.linalg.svds, the partial SVD of a sparse matrix, which never builds the transposed matrix and accepts a LinearOperator for matrix-free computation). In text TF-IDF spaces this is known as latent semantic analysis (LSA). At scale, the two main solvers share the same linear-algebra building blocks and GPU kernels: randomized SVD and the blocked Lanczos variant. Experiments on sparse matrices from real-world applications and synthetic dense test matrices show a performance advantage of the block Lanczos algorithm when targeting the same approximation accuracy. The tradeoff: randomized SVD is the lazy general-purpose one; ARPACK block Lanczos is the more accurate one for sparse matrices.

<figure class="dg">
<svg viewBox="0 0 420 172" role="img" aria-label="The sparse matrix X of shape n by d is approximated by U of shape n by k, Sigma of shape k by k and V transposed of shape k by d. The transform X times V equals U times Sigma and has shape n by k."><title>The sparse matrix X of shape n by d is approximated by U of shape n by k, Sigma of shape k by k and V transposed of shape k by d. The transform X times V equals U times Sigma and has shape n by k.</title><desc>Truncated SVD keeps k singular directions: X (n, d) ≈ U·Σ·Vᵀ, and each row of X becomes k numbers.</desc>
<text class="h" x="20" y="22">Keep only the top k directions</text>
<rect class="bx" x="20" y="40" width="140" height="100"/>
<circle class="fm" cx="34" cy="52" r="3"/>
<circle class="fm" cx="62" cy="70" r="3"/>
<circle class="fm" cx="118" cy="48" r="3"/>
<circle class="fm" cx="146" cy="62" r="3"/>
<circle class="fm" cx="40" cy="104" r="3"/>
<circle class="fm" cx="88" cy="124" r="3"/>
<circle class="fm" cx="130" cy="96" r="3"/>
<circle class="fm" cx="150" cy="130" r="3"/>
<circle class="fm" cx="70" cy="58" r="3"/>
<circle class="fm" cx="104" cy="82" r="3"/>
<circle class="fm" cx="28" cy="132" r="3"/>
<circle class="fm" cx="140" cy="112" r="3"/>
<text class="l" x="90" y="96" text-anchor="middle">X</text>
<text class="s mono" x="90" y="158" text-anchor="middle">(n, d) sparse</text>
<text class="l" x="176" y="96" text-anchor="middle">≈</text>
<rect class="bxa" x="192" y="40" width="24" height="100"/>
<text class="s" x="204" y="95" text-anchor="middle">U</text>
<rect class="bxa" x="226" y="40" width="24" height="24"/>
<text class="s" x="238" y="57" text-anchor="middle">Σ</text>
<rect class="bxa" x="260" y="40" width="140" height="24"/>
<text class="s" x="330" y="57" text-anchor="middle">Vᵀ</text>
<text class="s mono" x="204" y="158" text-anchor="middle">(n, k)</text>
<text class="s mono" x="238" y="82" text-anchor="middle">(k, k)</text>
<text class="s mono" x="330" y="82" text-anchor="middle">(k, d)</text>
<text class="s mono" x="262" y="112">transform(X) = X·V</text>
<text class="s mono" x="356" y="132">= U·Σ</text>
<text class="s ok" x="262" y="152">output: (n, k)</text>
</svg>
<figcaption>Truncated SVD keeps k singular directions: X (n, d) ≈ U·Σ·Vᵀ, and each row of X becomes k numbers.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 172" role="img" aria-label="Left: a 4 by 5 sparse matrix with 5 nonzeros, used as is by TruncatedSVD. Right: the same matrix minus its column means, as PCA does: all 20 entries become nonzero."><title>Left: a 4 by 5 sparse matrix with 5 nonzeros, used as is by TruncatedSVD. Right: the same matrix minus its column means, as PCA does: all 20 entries become nonzero.</title><desc>Centering subtracts each column mean, so every zero turns into a nonzero; TruncatedSVD skips it and the matrix stays sparse.</desc>
<text class="h" x="20" y="22">TruncatedSVD: X</text>
<text class="h" x="250" y="22">PCA: X − column mean</text>
<rect class="bxa" x="20" y="34" width="42" height="26"/>
<text class="s mono" x="41" y="52" text-anchor="middle">3</text>
<rect class="bxw" x="250" y="34" width="42" height="26"/>
<text class="s mono" x="271" y="52" text-anchor="middle">2.25</text>
<rect class="bx" x="62" y="34" width="42" height="26"/>
<text class="s m" x="83" y="52" text-anchor="middle">0</text>
<rect class="bxw" x="292" y="34" width="42" height="26"/>
<text class="s mono" x="313" y="52" text-anchor="middle">-1</text>
<rect class="bx" x="104" y="34" width="42" height="26"/>
<text class="s m" x="125" y="52" text-anchor="middle">0</text>
<rect class="bxw" x="334" y="34" width="42" height="26"/>
<text class="s mono" x="355" y="52" text-anchor="middle">-0.5</text>
<rect class="bxa" x="146" y="34" width="42" height="26"/>
<text class="s mono" x="167" y="52" text-anchor="middle">1</text>
<rect class="bxw" x="376" y="34" width="42" height="26"/>
<text class="s mono" x="397" y="52" text-anchor="middle">0.75</text>
<rect class="bx" x="188" y="34" width="42" height="26"/>
<text class="s m" x="209" y="52" text-anchor="middle">0</text>
<rect class="bxw" x="418" y="34" width="42" height="26"/>
<text class="s mono" x="439" y="52" text-anchor="middle">-1.25</text>
<rect class="bx" x="20" y="60" width="42" height="26"/>
<text class="s m" x="41" y="78" text-anchor="middle">0</text>
<rect class="bxw" x="250" y="60" width="42" height="26"/>
<text class="s mono" x="271" y="78" text-anchor="middle">-0.75</text>
<rect class="bx" x="62" y="60" width="42" height="26"/>
<text class="s m" x="83" y="78" text-anchor="middle">0</text>
<rect class="bxw" x="292" y="60" width="42" height="26"/>
<text class="s mono" x="313" y="78" text-anchor="middle">-1</text>
<rect class="bxa" x="104" y="60" width="42" height="26"/>
<text class="s mono" x="125" y="78" text-anchor="middle">2</text>
<rect class="bxw" x="334" y="60" width="42" height="26"/>
<text class="s mono" x="355" y="78" text-anchor="middle">1.5</text>
<rect class="bx" x="146" y="60" width="42" height="26"/>
<text class="s m" x="167" y="78" text-anchor="middle">0</text>
<rect class="bxw" x="376" y="60" width="42" height="26"/>
<text class="s mono" x="397" y="78" text-anchor="middle">-0.25</text>
<rect class="bx" x="188" y="60" width="42" height="26"/>
<text class="s m" x="209" y="78" text-anchor="middle">0</text>
<rect class="bxw" x="418" y="60" width="42" height="26"/>
<text class="s mono" x="439" y="78" text-anchor="middle">-1.25</text>
<rect class="bx" x="20" y="86" width="42" height="26"/>
<text class="s m" x="41" y="104" text-anchor="middle">0</text>
<rect class="bxw" x="250" y="86" width="42" height="26"/>
<text class="s mono" x="271" y="104" text-anchor="middle">-0.75</text>
<rect class="bxa" x="62" y="86" width="42" height="26"/>
<text class="s mono" x="83" y="104" text-anchor="middle">4</text>
<rect class="bxw" x="292" y="86" width="42" height="26"/>
<text class="s mono" x="313" y="104" text-anchor="middle">3</text>
<rect class="bx" x="104" y="86" width="42" height="26"/>
<text class="s m" x="125" y="104" text-anchor="middle">0</text>
<rect class="bxw" x="334" y="86" width="42" height="26"/>
<text class="s mono" x="355" y="104" text-anchor="middle">-0.5</text>
<rect class="bx" x="146" y="86" width="42" height="26"/>
<text class="s m" x="167" y="104" text-anchor="middle">0</text>
<rect class="bxw" x="376" y="86" width="42" height="26"/>
<text class="s mono" x="397" y="104" text-anchor="middle">-0.25</text>
<rect class="bx" x="188" y="86" width="42" height="26"/>
<text class="s m" x="209" y="104" text-anchor="middle">0</text>
<rect class="bxw" x="418" y="86" width="42" height="26"/>
<text class="s mono" x="439" y="104" text-anchor="middle">-1.25</text>
<rect class="bx" x="20" y="112" width="42" height="26"/>
<text class="s m" x="41" y="130" text-anchor="middle">0</text>
<rect class="bxw" x="250" y="112" width="42" height="26"/>
<text class="s mono" x="271" y="130" text-anchor="middle">-0.75</text>
<rect class="bx" x="62" y="112" width="42" height="26"/>
<text class="s m" x="83" y="130" text-anchor="middle">0</text>
<rect class="bxw" x="292" y="112" width="42" height="26"/>
<text class="s mono" x="313" y="130" text-anchor="middle">-1</text>
<rect class="bx" x="104" y="112" width="42" height="26"/>
<text class="s m" x="125" y="130" text-anchor="middle">0</text>
<rect class="bxw" x="334" y="112" width="42" height="26"/>
<text class="s mono" x="355" y="130" text-anchor="middle">-0.5</text>
<rect class="bx" x="146" y="112" width="42" height="26"/>
<text class="s m" x="167" y="130" text-anchor="middle">0</text>
<rect class="bxw" x="376" y="112" width="42" height="26"/>
<text class="s mono" x="397" y="130" text-anchor="middle">-0.25</text>
<rect class="bxa" x="188" y="112" width="42" height="26"/>
<text class="s mono" x="209" y="130" text-anchor="middle">5</text>
<rect class="bxw" x="418" y="112" width="42" height="26"/>
<text class="s mono" x="439" y="130" text-anchor="middle">3.75</text>
<text class="s ac" x="125" y="158" text-anchor="middle">5 of 20 nonzero</text>
<text class="s wa" x="355" y="158" text-anchor="middle">20 of 20 nonzero</text>
</svg>
<figcaption>Centering subtracts each column mean, so every zero turns into a nonzero; TruncatedSVD skips it and the matrix stays sparse.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 314" role="img" aria-label="Randomized SVD steps: a random matrix Omega of shape d by m, where m is k plus the oversamples, Y equals X times Omega, repeated power steps Y equals X times X transposed times Y, Q from a QR of Y, the small matrix B equals Q transposed times X of shape m by d, then an SVD of B and U equals Q times U tilde, keeping k columns."><title>Randomized SVD steps: a random matrix Omega of shape d by m, where m is k plus the oversamples, Y equals X times Omega, repeated power steps Y equals X times X transposed times Y, Q from a QR of Y, the small matrix B equals Q transposed times X of shape m by d, then an SVD of B and U equals Q times U tilde, keeping k columns.</title><desc>Randomized SVD squeezes X into a thin (n, m) basis Q, then does an exact SVD of the small (m, d) matrix B.</desc>
<defs><marker id="d139a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d139b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Randomized SVD: m = k + n_oversamples</text>
<rect class="bx" x="20" y="36" width="260" height="30" rx="5"/>
<text class="s mono" x="150" y="56" text-anchor="middle">Ω = random</text>
<text class="s mono" x="360" y="56">(d, m)</text>
<path class="ln" d="M150,66 V76" marker-end="url(#d139a)"/>
<rect class="bxa" x="20" y="78" width="260" height="30" rx="5"/>
<text class="s mono" x="150" y="98" text-anchor="middle">Y = X·Ω</text>
<text class="s mono" x="360" y="98">(n, m)</text>
<path class="ln" d="M150,108 V118" marker-end="url(#d139a)"/>
<rect class="bxa" x="20" y="120" width="260" height="30" rx="5"/>
<text class="s mono" x="150" y="140" text-anchor="middle">Y = X·(Xᵀ·Y), n_iter times</text>
<text class="s mono" x="360" y="140">(n, m)</text>
<path class="ln" d="M150,150 V160" marker-end="url(#d139a)"/>
<rect class="bxa" x="20" y="162" width="260" height="30" rx="5"/>
<text class="s mono" x="150" y="182" text-anchor="middle">Q = qr(Y)</text>
<text class="s mono" x="360" y="182">(n, m)</text>
<path class="ln" d="M150,192 V202" marker-end="url(#d139a)"/>
<rect class="bxa" x="20" y="204" width="260" height="30" rx="5"/>
<text class="s mono" x="150" y="224" text-anchor="middle">B = Qᵀ·X</text>
<text class="s mono" x="360" y="224">(m, d)</text>
<path class="ln" d="M150,234 V244" marker-end="url(#d139a)"/>
<rect class="bxo" x="20" y="246" width="260" height="30" rx="5"/>
<text class="s mono" x="150" y="266" text-anchor="middle">svd(B), U = Q·Ũ, keep k</text>
<text class="s mono" x="360" y="266">small</text>
<path class="la dash" d="M280,127 H336 V143 H284" marker-end="url(#d139b)"/>
<text class="s m" x="20" y="302">only matmul, QR and one small SVD</text>
</svg>
<figcaption>Randomized SVD squeezes X into a thin (n, m) basis Q, then does an exact SVD of the small (m, d) matrix B.</figcaption>
</figure>

## The single fact

**Truncated SVD finds the signal in a sparse matrix via two solver paths — the lazy randomized SVD (Halko 2009) and the accurate ARPACK augmented Lanczos bidiagonalization — and at GPU scale block Lanczos beats randomized SVD for the same accuracy.**

## Source list

1. `sklearn-truncated-svd.md` — estimator API, randomized vs arpack, n_iter/n_oversamples, LSA use case
2. `scipy-svds.md` — partial SVD of sparse matrix, ARPACK augmented Lanczos bidiagonalization, matrix-free LinearOperator
3. `osti-truncated-svd.md` — GPU-side truncated SVD comparison: randomized SVD vs blocked Lanczos
