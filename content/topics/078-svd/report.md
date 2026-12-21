# 078 — SVD: The Swiss Army Knife

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The singular value decomposition (SVD) is the factorization that works on every matrix, square or rectangular, real or complex, invertible or not. It writes `A = UΣVᵀ` as one orthogonal change of basis, a non-negative diagonal scaling, and a second orthogonal change of basis. Strang calls it the "fundamental theorem of linear algebra" for that reason: it organizes the four fundamental subspaces, the rank, the norm, and the closest low-rank approximation in one object.

Eigendecomposition is the special case for square, diagonalizable matrices. The SVD exists for all of them. That extra generality is why it shows up in least squares, PCA, latent semantic analysis, recommender systems, image compression, condition-number estimates, control theory, and the low-rank adapters (LoRA) used to fine-tune language models.

## The statement

**Theorem (SVD).** Every real `A ∈ R^(m×n)` can be written

```
A = U Σ Vᵀ
```

with `U ∈ R^(m×m)` orthogonal, `V ∈ R^(n×n)` orthogonal, and `Σ ∈ R^(m×n)` diagonal: `Σ_ii = σ_i ≥ 0`, every off-diagonal entry zero. By convention `σ_1 ≥ σ_2 ≥ … ≥ σ_min(m,n) ≥ 0`.

- The columns `u_i` of `U` are the **left singular vectors**; the columns `v_j` of `V` are the **right singular vectors**.
- The `σ_i` are the **singular values**. There are `min(m, n)` of them in the full form, and exactly `r = rank(A)` are nonzero.
- For complex matrices, replace transpose by conjugate transpose: `A = UΣV*`, with `U` and `V` unitary.
- **Compact form:** drop the zero singular values and the corresponding columns: `A = U_r Σ_r V_rᵀ`, with `U_r` of shape `m×r`, `Σ_r` `r×r`, `V_r` `n×r`.
- **Truncated form:** keep only the first `k < r`: `A_k = U_k Σ_k V_kᵀ`.
- **Uniqueness:** the singular values are unique (up to order). The vectors are not: you can flip the sign of a pair `u_i, v_i`, and when a singular value repeats, you can rotate any orthonormal basis inside its subspace. Never compare `U` or `V` across libraries; compare `UΣVᵀ` or the singular values.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The matrix A of shape m by n leads two ways: A transpose A is n by n and gives V and sigma squared; A A transpose is m by m and gives U and sigma squared. The equation A v i equals sigma i u i links the two.">
<defs><marker id="r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two routes to the same σ</text>
<rect class="bxa" x="190" y="36" width="100" height="30" rx="4"/>
<text class="s mono" x="240" y="55" text-anchor="middle">A (m×n)</text>
<path class="ln" d="M210,66 L130,106" marker-end="url(#r1a)"/>
<path class="ln" d="M270,66 L350,106" marker-end="url(#r1a)"/>
<rect class="bx" x="40" y="108" width="140" height="30" rx="4"/>
<text class="s mono" x="110" y="127" text-anchor="middle">AᵀA (n×n)</text>
<rect class="bx" x="300" y="108" width="140" height="30" rx="4"/>
<text class="s mono" x="370" y="127" text-anchor="middle">AAᵀ (m×m)</text>
<text class="s m" x="110" y="158" text-anchor="middle">symmetric, PSD</text>
<text class="s m" x="370" y="158" text-anchor="middle">symmetric, PSD</text>
<path class="ln" d="M110,138 V178" marker-end="url(#r1a)"/>
<path class="ln" d="M370,138 V178" marker-end="url(#r1a)"/>
<rect class="bxo" x="40" y="180" width="140" height="30" rx="4"/>
<text class="s mono" x="110" y="199" text-anchor="middle">V Σ² Vᵀ</text>
<rect class="bxo" x="300" y="180" width="140" height="30" rx="4"/>
<text class="s mono" x="370" y="199" text-anchor="middle">U Σ² Uᵀ</text>
<text class="s" x="110" y="230" text-anchor="middle">right singular vectors</text>
<text class="s" x="370" y="230" text-anchor="middle">left singular vectors</text>
<text class="s mono" x="240" y="264" text-anchor="middle">A vᵢ = σᵢ uᵢ links them</text>
<text class="s m" x="240" y="286" text-anchor="middle">σᵢ = √λᵢ, for i = 1..r</text>
</svg>
<figcaption>Both Gram matrices are symmetric and positive semidefinite, so the spectral theorem gives V and U; their shared nonzero eigenvalues are the squared singular values.</figcaption>
</figure>

## Why SVD for rectangular matrices

Eigendecomposition asks for `A v = λ v`: the same vector on both sides, so `A` must be square (and diagonalizable). A rectangular `A` maps `R^n` to `R^m`, two different spaces. There is no single basis in which such a map is diagonal, because the input and the output live in different places. The SVD fixes this by allowing **two** bases: `V` for the input, `U` for the output. In those bases the map is diagonal, with entries `σ_i`.

The standard construction runs through the Gram matrices:

```
AᵀA = (UΣVᵀ)ᵀ(UΣVᵀ) = V ΣᵀΣ Vᵀ = V Σ̂² Vᵀ
AAᵀ = (UΣVᵀ)(UΣVᵀ)ᵀ = U ΣΣᵀ Uᵀ = U Σ̂² Uᵀ
```

`AᵀA` is `n×n` and `AAᵀ` is `m×m`. Both are symmetric and positive semidefinite, so the spectral theorem gives orthonormal eigenbases `V` and `U`. Their nonzero eigenvalues are the same, and `σ_i = √λ_i`. For each `i ≤ r`, normalize the image: `u_i = A v_i / σ_i`, i.e. `A v_i = σ_i u_i`. The remaining `v_i` span the null space of `A`; the remaining `u_i` span the null space of `Aᵀ`.

Two special cases worth knowing:

- If `A` is symmetric positive semidefinite, its SVD is its eigendecomposition (`U = V`).
- If `A` is normal but has negative eigenvalues, the singular values are the absolute values of the eigenvalues, and `U` differs from `V` by carrying those signs.

Do not compute the SVD this way in floating point. Forming `AᵀA` squares the condition number, so small singular values are lost. Production codes bidiagonalize first (see "Computing it" below).

## Left and right singular vectors

The singular vectors are not decoration: they are bases for the four fundamental subspaces.

| Subspace | Basis | Dimension |
|---|---|---|
| Column space (range) | `u_1, …, u_r` | `r` |
| Left null space | `u_(r+1), …, u_m` | `m − r` |
| Row space | `v_1, …, v_r` | `r` |
| Null space | `v_(r+1), …, v_n` | `n − r` |

The equations behind the table:

```
A v_i = σ_i u_i      (i ≤ r)        A v_i = 0        (i > r)
Aᵀ u_i = σ_i v_i      (i ≤ r)        Aᵀ u_i = 0       (i > r)
```

Rank–nullity is visible: `r + (n − r) = n`. The SVD also gives the rank-1 expansion

```
A = Σᵢ σ_i u_i v_iᵀ
```

which is the "layers" view: each term adds one outer product, and the singular value says how much of `A` that layer carries.

A tiny example, `A = [[2, 2], [−1, 1]]`:

```
σ₁ = 2√2 ≈ 2.83   u₁ = (1, 0)     v₁ = (1, 1)/√2
σ₂ = √2  ≈ 1.41   u₂ = (0, −1)    v₂ = (1, −1)/√2
A v₁ = (2√2, 0) = σ₁u₁        A v₂ = (0, −√2) = σ₂u₂
```

The two inputs are orthonormal, the two outputs are orthonormal, and `A` is exactly "diagonal" in this pair of bases.

## Rotate–scale–rotate geometry

Take the unit sphere in `R^n`. Any linear map sends it to an ellipsoid in `R^m` (possibly flat, possibly a lower-dimensional ellipsoid). The SVD says the ellipsoid's semiaxes are `σ_i u_i`, and the directions in the input that produce them are the `v_i`.

Read right to left in `A = UΣVᵀ`:

1. `Vᵀ` rotates/reflects the input (an isometry: lengths and angles unchanged).
2. `Σ` stretches or shrinks along each coordinate by `σ_i`, and adds or deletes dimensions when `m ≠ n`.
3. `U` rotates/reflects in the output space.

So every matrix is, up to a choice of bases, a diagonal scaling. In 2D this is the familiar picture: circle → ellipse, with semiaxes `σ_1 ≥ σ_2`. If `σ_2 = 0`, the ellipse collapses to a segment: the map has rank 1 and loses one direction.

Consequences:

- `|det A| = σ_1 ⋯ σ_n` for square `A` (the orthogonal factors have determinant ±1; their signs tell orientation).
- `σ_max = ‖A‖₂` is the largest stretch; `σ_min` the smallest.
- `κ(A) = σ_max / σ_min` is the 2-norm condition number. Large `κ` means some directions are stretched far more than others, so inversion has to undo a huge stretch.

## Singular values and rank

The **rank** of `A` is the number of nonzero singular values. This is the cleanest rank definition in practice, because it also suggests what to do about noise: in floating point, exact zeros rarely survive, so "numerical rank" counts `σ_i > tol`.

The common default tolerance (NumPy `matrix_rank`) is

```
tol = σ_max · max(m, n) · eps
```

and any `σ_i` below it is treated as zero. Looking for a gap in the spectrum is safer than trusting one threshold: if `σ = (10, 8, 6, 0.001, 1e−4)`, the effective rank is probably 3.

Singular values also generate the standard matrix norms:

| Norm | Formula | Meaning |
|---|---|---|
| Spectral (operator 2-norm) | `σ_1` | largest stretch |
| Frobenius | `√(σ_1² + ⋯ + σ_r²)` | Euclidean norm of the whole matrix |
| Nuclear (trace) | `σ_1 + ⋯ + σ_r` | convex surrogate for rank |
| Ky Fan k | `σ_1 + ⋯ + σ_k` | sum of the k largest |

`σ_min` has a geometric meaning too: for a square matrix it is the 2-norm distance to the nearest singular matrix. A matrix with a tiny `σ_min` is "almost singular", even if its entries look harmless.

## Truncated SVD

Keep the `k` largest singular values and their vectors:

```
A_k = U_k Σ_k V_kᵀ = Σᵢ₌₁ᵏ σ_i u_i v_iᵀ
```

This is no longer equal to `A`, but it is the best rank-`k` approximation, and it is cheap to store: `k(m + n + 1)` numbers instead of `mn`. A 1000×1000 matrix with 10 useful singular values needs about 20,000 numbers instead of 1,000,000.

The error is read directly off the tail:

```
‖A − A_k‖₂ = σ_(k+1)
‖A − A_k‖_F = √(σ_(k+1)² + ⋯ + σ_r²)
```

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Cumulative energy of the singular values 4, 3, 2, 1: after one component 53 percent, after two 83 percent, after three 97 percent, after four 100 percent.">
<text class="h" x="20" y="22">Cumulative energy, σ = (4, 3, 2, 1)</text>
<path class="gr" d="M40,200 H250"/>
<path class="gr" d="M40,200 V40"/>
<text class="s m" x="30" y="44" text-anchor="end">100%</text>
<text class="s m" x="30" y="204" text-anchor="end">0</text>
<path class="la" d="M40,200 H80 V114.7 H120 V66.7 H160 V45.3 H200 V40"/>
<circle class="fa" cx="80" cy="114.7" r="3.5"/>
<circle class="fa" cx="120" cy="66.7" r="3.5"/>
<circle class="fa" cx="160" cy="45.3" r="3.5"/>
<circle class="fa" cx="200" cy="40" r="3.5"/>
<text class="s m" x="80" y="218" text-anchor="middle">k=1</text>
<text class="s m" x="120" y="218" text-anchor="middle">k=2</text>
<text class="s m" x="160" y="218" text-anchor="middle">k=3</text>
<text class="s m" x="200" y="218" text-anchor="middle">k=4</text>
<text class="s ac" x="80" y="104" text-anchor="middle">53%</text>
<text class="s ac" x="120" y="56" text-anchor="middle">83%</text>
<text class="s ac" x="160" y="72" text-anchor="middle">97%</text>
<text class="s mono" x="272" y="56">σ = (4, 3, 2, 1)</text>
<text class="s" x="272" y="84">energy of a layer = σᵢ²</text>
<text class="s" x="272" y="108">total energy = 16+9+4+1 = 30</text>
<text class="s mono" x="272" y="136">rank 0 error: √30 = 5.48</text>
<text class="s mono" x="272" y="160">rank 1 error: √14 = 3.74</text>
<text class="s mono" x="272" y="184">rank 2 error: √5 = 2.24</text>
<text class="s ok" x="272" y="212">each extra layer cuts the</text>
<text class="s ok" x="272" y="230">error by its own σᵢ</text>
<text class="s mono m" x="20" y="256">A = σ₁u₁v₁ᵀ + σ₂u₂v₂ᵀ + σ₃u₃v₃ᵀ + σ₄u₄v₄ᵀ</text>
</svg>
<figcaption>A few large singular values usually carry most of the energy, which is why rank-k truncation can be a big win in storage with a small loss in Frobenius error.</figcaption>
</figure>

Where truncation shows up:

- **PCA.** For centered data `X` (`n` samples × `p` features), `X = UΣWᵀ`; the right singular vectors `W` are the principal directions, the scores are `UΣ`, and the explained variance of component `i` is `σ_i² / (n − 1)`. PCA is truncated SVD of centered data.
- **LSA / latent semantic analysis.** SVD of a term–document count or TF-IDF matrix, keep a few hundred dimensions, compare documents by cosine similarity in the reduced space. `sklearn.decomposition.TruncatedSVD` is exactly this and does **not** center (centering would destroy sparsity).
- **Recommenders.** A ratings matrix is approximately low rank (users and items described by a few latent factors). Truncating its SVD predicts missing entries; the Netflix Prize popularized the idea, and Simon Funk's gradient-descent variant made it scale.
- **Image compression.** A grayscale image is a matrix; keeping `k` layers stores `k(m+n+1)` numbers. Natural images have quickly decaying spectra, so a small `k` can look close. It is still usually worse than JPEG for the same bytes.
- **Noise filtering, model compression, embeddings.** The same "keep the signal subspace" move.

For huge matrices, compute only the top `k`: Lanczos bidiagonalization (ARPACK `svds`) for sparse matrices, or randomized SVD (Halko, Martinsson, Tropp 2009) for dense ones. Randomized SVD sketches `Y = AΩ` with a random `Ω`, optionally does power iterations `Y ← A(AᵀY)` to separate a slowly decaying spectrum, takes `Q = qr(Y)`, then computes an exact SVD of the small `B = QᵀA`.

## Eckart–Young theorem

**Theorem (Eckart–Young–Mirsky).** Let `A = UΣVᵀ` have rank `r`, and let `A_k` be its truncation to the `k` largest singular values. Then for every matrix `B` with `rank(B) ≤ k`:

```
‖A − A_k‖₂ = σ_(k+1) ≤ ‖A − B‖₂
‖A − A_k‖_F = √(σ_(k+1)² + ⋯ + σ_r²) ≤ ‖A − B‖_F
```

The minimizer is unique exactly when `σ_k > σ_(k+1)`.

Proof sketch for the spectral norm. If `rank(B) ≤ k`, then `B` has a null space of dimension at least `n − k`. The span of `v_1, …, v_(k+1)` has dimension `k + 1`, so the two subspaces intersect in some unit vector `x` with `Bx = 0`. Then

```
‖A − B‖₂ ≥ ‖(A − B)x‖₂ = ‖Ax‖₂ ≥ σ_(k+1)
```

because `x` is a unit combination of the first `k+1` right singular vectors, so `‖Ax‖₂ ≥ σ_(k+1)`. The truncation `A_k` achieves exactly `σ_(k+1)` (apply it to `v_(k+1)`), so it is optimal. The Frobenius case follows from the same subspace argument applied to the whole tail, or from Mirsky's extension to every unitarily invariant norm.

History: Schmidt proved the low-rank approximation result for integral operators in 1907; Eckart and Young gave the matrix version in 1936; Mirsky extended it to all unitarily invariant norms in 1960. The theorem is the reason "SVD compression" and "PCA with k components" are not heuristics: they are optimal in the squared-error sense.

One caveat: optimality is for unitarily invariant norms. If your loss is entrywise L1, or you need non-negative factors (NMF), or you care about a specific downstream classifier, truncation is a good baseline but not necessarily the best.

## Pseudoinverse

The Moore–Penrose pseudoinverse `A⁺` generalizes the inverse to any matrix. From the SVD:

```
A⁺ = V Σ⁺ Uᵀ
```

where `Σ⁺` transposes the rectangular `Σ` and replaces each nonzero `σ_i` by `1/σ_i`; zeros stay zero. Equivalently `A⁺ = Σᵢ (1/σ_i) v_i u_iᵀ` over the nonzero singular values.

`A⁺` is the unique matrix satisfying the four Penrose conditions:

```
A A⁺ A = A       A⁺ A A⁺ = A⁺
(A A⁺)ᵀ = A A⁺   (A⁺ A)ᵀ = A⁺ A
```

What it solves: `x = A⁺b` is

- the exact solution when `Ax = b` has one (square, full rank);
- the least-squares solution `argmin ‖Ax − b‖₂` when the system is overdetermined;
- among all least-squares solutions, the one with the smallest `‖x‖₂` when the system is underdetermined or rank-deficient.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: the unit circle with two nearby input vectors near v2. Right: their images in a long thin ellipse, far apart along u1 because the horizontal semiaxis is 9 and the vertical one is 1.">
<defs><marker id="r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Condition number κ = σmax / σmin</text>
<path class="gr" d="M30,160 H170"/>
<path class="gr" d="M100,230 V90"/>
<circle class="ln" cx="100" cy="160" r="42"/>
<path class="la" d="M100,160 L108.7,118.4" marker-end="url(#r3a)"/>
<path class="la" d="M100,160 L91.3,118.4" marker-end="url(#r3a)"/>
<text class="s ac" x="118" y="112">δ</text>
<text class="s m" x="100" y="252" text-anchor="middle">input: two nearby unit vectors</text>
<path class="gr" d="M190,160 H205" marker-end="url(#r3a)"/>
<text class="s m" x="197" y="180" text-anchor="middle">A</text>
<path class="gr" d="M195,160 H455"/>
<path class="gr" d="M320,190 V130"/>
<ellipse class="bxa" cx="320" cy="160" rx="135" ry="15"/>
<path class="lo" d="M320,160 L437.2,155.7" marker-end="url(#r3b)"/>
<path class="lo" d="M320,160 L202.8,164.3" marker-end="url(#r3b)"/>
<text class="s ok" x="378" y="148" text-anchor="middle">9δ</text>
<text class="s mono" x="452" y="188" text-anchor="end">σmax = 9</text>
<text class="s mono" x="320" y="198" text-anchor="middle">σmin = 1</text>
<text class="s m" x="320" y="252" text-anchor="middle">output: δ spreads to 9δ along u₁</text>
<text class="s" x="20" y="270">A⁺ multiplies errors by 1/σmin instead: κ measures how much worse that is.</text>
</svg>
<figcaption>A small input error near the thin direction can come out σmax/σmin times larger, which is why tiny singular values make inversion and least squares unstable.</figcaption>
</figure>

A rank-deficient example: `B = [[1, 2], [2, 4], [3, 6]]` has rank 1 (`σ ≈ 8.37, 0`). Its pseudoinverse is

```
B⁺ = [[0.0143, 0.0286, 0.0429],
      [0.0286, 0.0571, 0.0857]]
```

For `b = (1, 2, 3)` (already in the column space), `B⁺b = (0.2, 0.4)`, which satisfies `Bx = b` and is the shortest of the infinitely many solutions `x = (0.2, 0.4) + t(−2, 1)`.

Practical notes:

- `A⁺` is **not continuous** in `A`: let a singular value cross zero and the `1/σ` term blows up. That is why `pinv` uses a tolerance: NumPy's `rcond` (default `1e−15`) or SciPy's `atol + rtol·σ_max` decides which singular values count as nonzero.
- Ridge regression is the smooth version: it replaces `1/σ` by a damped factor, and as the penalty goes to zero it converges to `A⁺`.
- Truncated pseudoinverse (keep `k` singular values) is another regularization: it explicitly discards the noisy directions.

## Computing it

Classical dense SVD, as implemented in LAPACK:

1. **Bidiagonalize** with Householder reflections: `A = U₁ B V₁ᵀ`, with `B` upper bidiagonal (`m ≥ n`) or lower bidiagonal (`m < n`). Cost `O(mn²)`.
2. **Bidiagonal SVD** by an implicit QR variant (Golub–Kahan 1965; Golub–Reinsch 1970), with dqds for singular values only, or divide-and-conquer for vectors too. `xBDSQR` / `xBDSDC` in LAPACK; `xGESVD` and `xGESDD` are the full drivers (`GESDD` is the faster divide-and-conquer one; SciPy's default `lapack_driver='gesdd'`).

Total complexity for `m ≥ n`: `O(mn²)`, or `O(mn · min(m,n))` in general. The bidiagonalization dominates: about `4mn² − 4n³/3` flops if only singular values are wanted. If `m ≫ n`, a QR first reduces it further (`2mn² + 2n³`).

Other algorithms:

- **Jacobi** (one-sided or two-sided): slower but very accurate and easy to parallelize.
- **Lanczos bidiagonalization / ARPACK**: for a few extreme singular values of a sparse matrix (`scipy.sparse.linalg.svds`). Needs only matrix–vector products.
- **Randomized SVD**: for the top `k` of a dense or sparse matrix. Dense cost `O(mn log k)` per Halko et al., versus `O(mnk)` for classical partial methods; sparse cost matches Krylov methods but with fewer passes over data.
- **Incremental / streaming SVD**: update when rows arrive; used by `IncrementalPCA`.

Small singular values are harder to compute accurately than large ones, which matters for pseudoinverses and rank decisions. This is why one never computes the SVD through `AᵀA`: the condition number gets squared and the small `σ` disappear into rounding error.

## What it unlocks

- **PCA**: SVD of centered data; right singular vectors are principal axes, `σ_i²/(n−1)` the explained variance.
- **LSA / embeddings**: low-rank term–document or co-occurrence matrices.
- **Recommenders / matrix completion**: latent factors; nuclear-norm relaxation for the completion problem.
- **Least squares and total least squares**: pseudoinverse for `Ax = b`; the smallest right singular vector solves `min ‖Ax‖` subject to `‖x‖ = 1`.
- **Condition number and numerical rank**: `σ_max/σ_min` and the spectrum gap.
- **Polar decomposition**: `A = (UVᵀ)(VΣVᵀ) = QP` with `Q` orthogonal and `P` PSD.
- **Orthogonal Procrustes / Kabsch**: the closest rotation to `M = UΣVᵀ` is `UVᵀ`; for a proper rotation use `U diag(1,1,det(UVᵀ)) Vᵀ` (structure alignment, molecular dynamics).
- **CCA / correspondence analysis / MDS**: canonical correlations and inertia are singular values of normalized matrices; classical MDS is an eigendecomposition of a double-centered distance matrix.
- **Principal angles between subspaces**: `cos θ_i = σ_i(Q₁ᵀQ₂)`.
- **Signal processing / MIMO**: the channel matrix `H = UDVᴴ` turns a coupled channel into parallel subchannels; the optimal input covariance uses `V`.
- **Quantum information**: the Schmidt decomposition of a bipartite state is the SVD of its coefficient matrix; Schmidt rank measures entanglement.
- **Deep learning**: low-rank weight compression, LoRA adapters (`W = W₀ + BA`, with `r ≪ min(d, k)`), and spectral analysis of weight matrices and attention heads.

## Gotchas

- **Signs are arbitrary.** `u_i` and `v_i` can both flip; libraries differ. Compare products, not factors.
- **Repeated singular values** make the vectors non-unique: any rotation inside the subspace is valid.
- **`np.linalg.svd` returns `vh`, not `v`.** Reconstruct with `U @ np.diag(s) @ vh`.
- **`full_matrices=True` is the default in NumPy**, which builds the big `m×m` and `n×n` matrices; use `full_matrices=False` for the thin version, especially when `m ≫ n`.
- **Centering matters.** `TruncatedSVD` on uncentered data is not PCA. PCA centers (and usually scales) first.
- **Truncation is optimal only for the norm you measure.** Frobenius/spectral: yes. Entrywise L1 or a downstream task: not guaranteed.
- **Numerical rank needs a tolerance.** A "rank-deficient" matrix in floating point has tiny nonzero `σ`, not exact zeros.
- **Don't invert `AᵀA`.** Use SVD/QR; the condition number squares otherwise.
- **Huge matrices need partial methods.** Full SVD is cubic-ish; randomized or Lanczos variants compute top `k` only.

## Recall

1. `A` is 100×5. What are the shapes of `U`, `Σ`, `Vᵀ` in the full and thin SVD, and how many singular values can be nonzero?
2. Why can a rectangular matrix have an SVD but not an eigendecomposition?
3. How do you read the four fundamental subspaces off the SVD?
4. What does the unit circle look like after `A = UΣVᵀ`, and what are the semiaxis lengths?
5. State the Eckart–Young theorem and the two error formulas.
6. How is `A⁺` computed from the SVD, and what problem does it solve?
7. Why is `σ_min` important for conditioning, and what is the 2-norm distance from `A` to the nearest singular matrix?

<details><summary>Answers</summary>

1. Full: `U 100×100`, `Σ 100×5`, `Vᵀ 5×5`. Thin: `U 100×5`, `Σ 5×5`, `Vᵀ 5×5`. At most 5 singular values are nonzero (rank ≤ 5).
2. Eigendecomposition needs the same basis on both sides, so the matrix must be square (and diagonalizable). A rectangular matrix maps between different spaces; the SVD uses one basis for the input and another for the output.
3. `u_1..u_r` span the column space, `u_(r+1)..u_m` the left null space, `v_1..v_r` the row space, `v_(r+1)..v_n` the null space.
4. An ellipse (or ellipsoid) with semiaxis lengths `σ_1, …, σ_min`, along the `u_i` directions; the preimages are the `v_i`.
5. The best rank-k approximation is the truncated SVD: `‖A − A_k‖₂ = σ_(k+1)` and `‖A − A_k‖_F = √(Σ_{i>k} σ_i²)`.
6. `A⁺ = VΣ⁺Uᵀ`, inverting the nonzero singular values and dropping the zero ones. It gives the least-squares solution, and the minimum-norm one when there are many.
7. `σ_min` is the smallest stretch; `κ = σ_max/σ_min` measures how much inversion can amplify error. The 2-norm distance from `A` to the nearest singular matrix is exactly `σ_min`.

</details>

## Source list

1. Wikipedia, *Singular value decomposition* — statement, geometry, four subspaces, reduced forms, norms, history, numerical approach. https://en.wikipedia.org/wiki/Singular_value_decomposition
2. Wikipedia, *Low-rank approximation* (redirect target of *Eckart–Young theorem*) — Eckart–Young–Mirsky statement and proofs. https://en.wikipedia.org/wiki/Low-rank_approximation
3. Wikipedia, *Moore–Penrose inverse* — `A⁺ = VΣ⁺Uᵀ`, Penrose conditions, least squares and minimum norm, condition number. https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse
4. Wikipedia, *Principal component analysis* — PCA via SVD, right singular vectors as eigenvectors of `XᵀX`, explained variance. https://en.wikipedia.org/wiki/Principal_component_analysis
5. Wikipedia, *Latent semantic analysis* — term–document SVD and cosine similarity.
6. Wikipedia, *Condition number* — `κ = σ_max/σ_min` for the 2-norm.
7. Wikipedia, *Orthogonal Procrustes problem* and *Kabsch algorithm* — SVD-based closest orthogonal/rotation matrix.
8. Wikipedia, *Polar decomposition* — `A = QP` from the SVD.
9. Wikipedia, *Matrix norm* and *Schatten norm* — spectral, Frobenius, nuclear and Ky Fan norms as functions of `σ`.
10. Wikipedia, *Total least squares* — smallest singular vector solution.
11. Wikipedia, *Principal angles*, *Canonical correlation analysis*, *Correspondence analysis*, *Multidimensional scaling* — SVD/eigen relatives.
12. Wikipedia, *MIMO* — channel SVD and optimal covariance.
13. Wikipedia, *Schmidt decomposition* — SVD in quantum information.
14. Wikipedia, *History* within the SVD article, citing Beltrami (1873), Jordan (1874), Sylvester (1889), Autonne (1915), Schmidt (1907), Picard (1910), Eckart–Young (1936), Golub–Kahan (1965), Golub–Reinsch (1970).
15. Deisenroth, Faisal, Ong, *Mathematics for Machine Learning* (CUP 2020), §4.5 — SVD theorem, geometry, construction from `AᵀA` and `AAᵀ`, worked example. https://mml-book.github.io/
16. Halko, Martinsson, Tropp, *Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions* (SIAM Review 2011; arXiv:0909.4061) — randomized SVD and its cost.
17. Golub & Reinsch, *Singular value decomposition and least squares solutions*, Numerische Mathematik 14 (1970) 403–420. https://doi.org/10.1007/BF02163027
18. Golub & Kahan, *Calculating the singular values and pseudo-inverse of a matrix*, SIAM J. Numer. Anal. 2 (1965) 205–224.
19. Stewart, *On the early history of the singular value decomposition*, SIAM Review 35(4) (1993) 551–566. https://doi.org/10.1137/1035162
20. Eckart & Young, *The approximation of one matrix by another of lower rank*, Psychometrika 1 (1936) 211–218.
21. Schmidt, *Zur Theorie der linearen und nichtlinearen Integralgleichungen*, Math. Annalen 63 (1907) 433–476.
22. Mirsky, *Symmetric gauge functions and unitarily invariant norms*, Quart. J. Math. 11 (1960) 50–59.
23. LAPACK Users' Guide, *Singular Value Decomposition* — bidiagonalization and bidiagonal drivers. https://www.netlib.org/lapack/lug/node53.html
24. NumPy, `numpy.linalg.svd`, `pinv`, `matrix_rank`, `cond` documentation. https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html
25. SciPy, `scipy.linalg.svd`, `scipy.linalg.pinv`, `scipy.sparse.linalg.svds` documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html
26. scikit-learn, `TruncatedSVD` and its *Decomposition* guide (randomized vs ARPACK, LSA). https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
27. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (arXiv:2106.09685) — low-rank adapters.
28. Simon Funk, *Netflix Update: Try This at Home* (2006) — SVD-style latent-factor recommendations. https://sifter.org/~simon/journal/20061211.html
29. MathWorld, *Singular Value Decomposition*, *Eckart–Young Theorem*, *Moore–Penrose Matrix Inverse*.
30. Gregory Gundersen, *Singular Value Decomposition as Simply as Possible* (2018). https://gregorygundersen.com/blog/2018/12/10/svd/
