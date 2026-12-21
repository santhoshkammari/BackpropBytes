# Eigendecomposition

**Part:** 03 Mathematical Foundations > Decompositions & Calculus: Eigen → SVD → PCA → Gradients → Autodiff
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Most vectors get turned by a matrix. A few special ones come out on the same line they went in, only stretched: `A v = λ v`. Those directions are the **eigenvectors**, the stretch factors are the **eigenvalues**, and stacking them gives the **eigendecomposition** `A = P D P⁻¹`. It is the telescope view of a transformation: from the right angle, a mess of mixing becomes a list of independent scalings.

Everything downstream is a corollary: powers `A^k`, the exponential `e^{At}`, Markov chains and PageRank, the principal axes of a covariance matrix (PCA), graph spectral clustering, and why some matrix computations stay stable while others explode after a tiny change in the input.

## The idea in one page

- `A v = λ v` with `v ≠ 0`. λ may be 0 (v then sits in the null space), negative (the direction flips), or complex (a rotation is hiding in the matrix).
- λ solves `det(A − λI) = 0`, a degree-n polynomial. Over the complex numbers an n×n matrix has exactly n eigenvalues counted with multiplicity.
- If A has n independent eigenvectors, then `A = P D P⁻¹`, so `A^k = P D^k P⁻¹` and `f(A) = P f(D) P⁻¹` for any function f defined on the spectrum.
- Symmetric matrices are the good case: real eigenvalues and an orthonormal eigenbasis, `A = Q Λ Qᵀ`.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: the vector v = (1, 0) turns under A = [[2, 1], [1, 2]] into (2, 1). Right: the eigenvector w = (1, 1) stays on its dashed line and becomes 3w.">
<defs><marker id="r77a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="20" text-anchor="middle">Generic v: turns</text>
<text class="h" x="360" y="20" text-anchor="middle">Eigenvector w: only scales</text>
<line class="gr" x1="30" y1="150" x2="210" y2="150"/>
<line class="gr" x1="120" y1="35" x2="120" y2="245"/>
<line class="gr" x1="270" y1="150" x2="450" y2="150"/>
<line class="gr" x1="360" y1="35" x2="360" y2="245"/>
<line class="gr dash" x1="330" y1="180" x2="450" y2="60"/>
<line class="ln" x1="120" y1="150" x2="155" y2="150" marker-end="url(#r77a)"/>
<text class="mono s" x="148" y="170">v</text>
<line class="la" x1="120" y1="150" x2="196" y2="112" marker-end="url(#r77a)"/>
<text class="mono s ac" x="200" y="108">Av</text>
<line class="lo" x1="360" y1="150" x2="386" y2="124" marker-end="url(#r77a)"/>
<text class="mono s ok" x="374" y="144">w</text>
<line class="lo" x1="360" y1="150" x2="442" y2="68" marker-end="url(#r77a)"/>
<text class="mono s ok" x="424" y="58" text-anchor="middle">Aw = 3w</text>
</svg>
<figcaption>The vector v changes direction; w keeps its direction and only grows, because A w = 3 w.</figcaption>
</figure>

## Deep reads

### Source 1: Wikipedia, "Eigenvalues and eigenvectors" + 3Blue1Brown, "Eigenvectors and eigenvalues"

**URL:** https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors · https://www.3blue1brown.com/lessons/eigenvalues

- **What a matrix does to directions.** A linear map sends the whole plane somewhere: a grid of squares becomes a grid of parallelograms. A generic vector is both rotated and stretched. An **invariant direction** is one whose image stays on the same line through the origin.
- **The eigenvalue equation:** `A v = λ v`, `v ≠ 0`. λ may be any scalar. Rewriting, `(A − λI) v = 0`: for a nonzero v to exist, `A − λI` must be singular, which is exactly `det(A − λI) = 0`.
- **Eigenspace:** `E_λ = ker(A − λI)`, a subspace. Every nonzero vector in it is an eigenvector with the same λ. The dimension of `E_λ` is the **geometric multiplicity**; the root multiplicity in the characteristic polynomial is the **algebraic multiplicity**. Always `1 ≤ geometric ≤ algebraic`.
- **Invariants:** a change of basis does not change eigenvalues, `det = ∏ λ_i`, `tr = ∑ λ_i`. A triangular matrix exposes its eigenvalues on the diagonal.
- **Names:** "eigen" is German for "own"; the study goes back to Euler (rotation axes of rigid bodies), Lagrange and d'Alembert; Hilbert introduced `Eigenwert` around 1904.
- **The telescope picture (3Blue1Brown):** most angles show a blurry galaxy; a few angles snap the structure into focus. Eigenvectors are those viewing angles. It returns in PCA and SVD.

### Source 2: Wikipedia, "Characteristic polynomial" + "Cayley–Hamilton theorem"

**URL:** https://en.wikipedia.org/wiki/Characteristic_polynomial · https://en.wikipedia.org/wiki/Cayley%E2%80%93Hamilton_theorem

- **Definition:** `p_A(λ) = det(λI − A)` is monic of degree n. (`det(A − λI)` is the same up to `(−1)^n`; the roots are identical.)
- **Coefficients:** `p_A(λ) = λ^n − tr(A) λ^{n−1} + … + (−1)^n det(A)`. For 2×2 this is the shortcut `λ² − tr(A) λ + det(A)`.
- **Worked example:** `A = [[2, 1], [1, 2]]` gives `λ² − 4λ + 3 = (λ − 3)(λ − 1)`, so λ = 3 and λ = 1.
- **Solving in practice:** the polynomial is only a computational route for tiny n. For n ≥ 4 it is numerically a bad one (root finding is ill-conditioned and the coefficients may overflow), which is why real code runs the QR algorithm (Source 9).
- **Cayley–Hamilton:** every matrix satisfies its own characteristic polynomial, `p_A(A) = 0`. Hamilton proved the quaternion case in 1853; Cayley stated the matrix version in 1858 and checked it for 2×2 and 3×3; Frobenius gave the general proof in 1878.
- **What it buys you:** powers reduce to degree < n, `A^n = −(c_{n−1} A^{n−1} + … + c_0 I)`. For 2×2, `A² = tr(A) A − det(A) I`, hence `A⁻¹ = (tr(A) I − A) / det(A)` (check: `(4 I − A)/3` is the inverse of `[[2,1],[1,2]]`). The minimal polynomial divides `p_A`.

<figure class="dg">
<svg viewBox="0 0 480 170" role="img" aria-label="A = [[2,1],[1,2]] goes to A minus lambda I, then to its determinant (2 minus lambda) squared minus 1, which equals lambda squared minus 4 lambda plus 3, whose roots are 3 and 1.">
<defs><marker id="r77b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="40" width="104" height="58" rx="6"/>
<text class="mono" x="67" y="68" text-anchor="middle">A</text>
<text class="mono s m" x="67" y="86" text-anchor="middle">[[2,1],[1,2]]</text>
<line class="ln" x1="119" y1="69" x2="135" y2="69" marker-end="url(#r77b)"/>
<rect class="bx" x="139" y="40" width="104" height="58" rx="6"/>
<text class="mono" x="191" y="76" text-anchor="middle">A − λI</text>
<line class="ln" x1="243" y1="69" x2="259" y2="69" marker-end="url(#r77b)"/>
<rect class="bx" x="263" y="40" width="104" height="58" rx="6"/>
<text class="mono" x="315" y="68" text-anchor="middle">det</text>
<text class="mono s m" x="315" y="86" text-anchor="middle">(2−λ)² − 1</text>
<line class="ln" x1="367" y1="69" x2="383" y2="69" marker-end="url(#r77b)"/>
<rect class="bx" x="387" y="40" width="84" height="58" rx="6"/>
<text class="mono s" x="429" y="68" text-anchor="middle">λ²−4λ+3</text>
<text class="mono s m" x="429" y="86" text-anchor="middle">(λ−3)(λ−1)</text>
<line class="ln" x1="429" y1="98" x2="429" y2="118" marker-end="url(#r77b)"/>
<text class="mono" x="429" y="140" text-anchor="middle">λ = 3, 1</text>
<text class="s m" x="20" y="140">2×2 shortcut: λ² − tr(A)λ + det(A)</text>
</svg>
<figcaption>Eigenvalues are the roots of the characteristic polynomial; for 2×2 the trace and determinant give it directly.</figcaption>
</figure>

### Source 3: Wikipedia, "Diagonalizable matrix" + "Defective matrix" + "Jordan normal form"

**URL:** https://en.wikipedia.org/wiki/Diagonalizable_matrix · https://en.wikipedia.org/wiki/Defective_matrix · https://en.wikipedia.org/wiki/Jordan_normal_form

- **Diagonalization:** A is diagonalizable iff it has n linearly independent eigenvectors. Stack them as columns of P and the eigenvalues on the diagonal of D: `A = P D P⁻¹`, equivalently `P⁻¹ A P = D`.
- **Why it matters:** `A^k = P D^k P⁻¹` and `f(A) = P f(D) P⁻¹`. A matrix power becomes n scalar powers. The same trick gives the matrix exponential, the square root, and the inverse.
- **Similar matrices** (`B = P⁻¹ A P`) share eigenvalues, trace, determinant and characteristic polynomial. They differ in conditioning, not in spectrum.
- **When it fails:** a matrix is **defective** when some eigenvalue has geometric multiplicity below algebraic multiplicity. The 2×2 shear `[[1, 1], [0, 1]]` has λ = 1 twice but only a one-dimensional eigenspace (spanned by (1,0)). A rotation `[[0, −1], [1, 0]]` has the complex pair ±i and no real eigenvectors at all.
- **Jordan form:** over the complex numbers every matrix is `A = P J P⁻¹` with J block diagonal, each block `J_m(λ) = λI + N` where N is the nilpotent superdiagonal shift (`N^m = 0`). Defective means some block is bigger than 1×1.
- **Jordan blocks in functions:** `f(λI + N) = f(λ)I + f'(λ)N + f''(λ)N²/2 + …`, a finite sum because `N^m = 0`. That is where `t e^{λt}` and `k λ^{k−1}` terms come from in exponentials and powers.
- **Counting:** diagonalizable ⟺ geometric multiplicity = algebraic multiplicity for every λ ⟺ the minimal polynomial has only simple roots.

### Source 4: Wikipedia, "Spectral theorem" + "Defective matrix"

**URL:** https://en.wikipedia.org/wiki/Spectral_theorem

- **Real symmetric matrices:** A = Aᵀ has real eigenvalues and an orthonormal basis of eigenvectors, `A = Q Λ Qᵀ` with Q orthogonal (`Qᵀ Q = I`). This is the spectral decomposition, and it is the most numerically friendly case in all of linear algebra.
- **Why eigenvalues are real:** if `A v = λ v`, then `λ ‖v‖² = v* A v`. For Hermitian A the right side is real, and `‖v‖² > 0`.
- **Why eigenvectors of distinct eigenvalues are orthogonal:** `λ₁ v₁* v₂ = v₁* A v₂ = μ v₁* v₂` forces `(λ₁ − μ) v₁* v₂ = 0`.
- **Normal matrices** (`A A* = A* A`) are exactly the unitarily diagonalizable ones; symmetric, skew-symmetric, orthogonal and Hermitian matrices are all normal.
- **Quadratic forms:** `xᵀ A x = ∑ λ_i (q_iᵀ x)²`. Level sets are ellipses when all λ > 0, hyperbolas when signs differ. Positive definite ⟺ all λ > 0; positive semidefinite ⟺ all λ ≥ 0.
- **Rank and definiteness from eigenvalues:** for symmetric A, rank = number of nonzero λ, and inertia (counts of +, −, 0) classifies the form (Sylvester's law of inertia: it is basis-independent).

### Source 5: Wikipedia, "Power iteration" + "PageRank" + "Perron–Frobenius theorem"

**URL:** https://en.wikipedia.org/wiki/Power_iteration · https://en.wikipedia.org/wiki/PageRank · https://en.wikipedia.org/wiki/Perron%E2%80%93Frobenius_theorem

- **The algorithm:** `v_{k+1} = A v_k / ‖A v_k‖`. Expand `v_0 = ∑ c_i u_i` in the eigenbasis: `A^k v_0 = ∑ c_i λ_i^k u_i = λ_1^k (c_1 u_1 + ∑ c_i (λ_i/λ_1)^k u_i)`. The dominant term wins if `|λ_1| > |λ_2|` and `c_1 ≠ 0`.
- **Convergence rate:** the error shrinks like `|λ_2 / λ_1|^k`. Close eigenvalues mean slow convergence; a shift or inverse iteration (`(A − μI)⁻¹`) fixes that by moving the target eigenvalue to be dominant.
- **Rayleigh quotient:** `λ ≈ vᵀ A v / vᵀ v` converges twice as fast for symmetric matrices (a real error ε gives λ error O(ε²)).
- **PageRank:** model a random surfer on the web graph with a damping factor d ≈ 0.85: `π = d S π + (1 − d)/n · 1`, where S is the link matrix with each column summing to 1 (it spreads a page's rank over its outgoing links). This is `G π = π` for the Google matrix `G = d S + (1−d)/n · 11ᵀ`, so the PageRank vector is the eigenvector of G for λ = 1, and power iteration is the original algorithm.
- **Perron–Frobenius (Perron 1907, Frobenius 1912):** a positive square matrix has a unique largest real eigenvalue with a strictly positive eigenvector. For the nonnegative stochastic G, that is λ = 1 and a positive stationary distribution, which is why PageRank exists and is unique.
- **Markov chains:** a column-stochastic transition matrix always has λ = 1 with the stationary distribution as its eigenvector; the other eigenvalues control mixing. Example `[[0.9, 0.5], [0.1, 0.5]]` has λ = 1 and 0.4, stationary `(5/6, 1/6)`.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Vectors k = 0 to 4, each A power times (1,0) normalized, swing from the horizontal toward the 45 degree line of the dominant eigenvector (1,1). The error shrinks by one third per step.">
<defs><marker id="r77c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="40" y1="180" x2="300" y2="180"/>
<line class="gr" x1="60" y1="40" x2="60" y2="200"/>
<line class="gr dash" x1="60" y1="180" x2="166" y2="74"/>
<line class="ln" x1="60" y1="180" x2="188" y2="180" marker-end="url(#r77c)"/>
<line class="ln" x1="60" y1="180" x2="175" y2="122" marker-end="url(#r77c)"/>
<line class="ln" x1="60" y1="180" x2="160" y2="99" marker-end="url(#r77c)"/>
<line class="ln" x1="60" y1="180" x2="154" y2="91.5" marker-end="url(#r77c)"/>
<line class="la" x1="60" y1="180" x2="152" y2="89" marker-end="url(#r77c)"/>
<text class="mono s" x="194" y="184">k=0</text>
<text class="mono s" x="180" y="116">k=1</text>
<text class="mono s" x="150" y="102" text-anchor="end">k=2…4</text>
<text class="mono s ac" x="172" y="70">eigenvector (1,1)</text>
</svg>
<figcaption>Each step multiplies by A and renormalizes; the direction slides toward the dominant eigenvector, with error shrinking by |λ₂/λ₁| = 1/3 per step.</figcaption>
</figure>

### Source 6: Wikipedia, "Matrix exponential" + "Matrix differential equation" + "Eigendecomposition of a matrix"

**URL:** https://en.wikipedia.org/wiki/Matrix_exponential · https://en.wikipedia.org/wiki/Matrix_differential_equation

- **Solving ODEs:** `x'(t) = A x(t)` has the solution `x(t) = e^{At} x(0)`, where `e^{At} = I + At + A²t²/2! + …`. If A is diagonalizable, `e^{At} = P e^{Dt} P⁻¹`, one scalar exponential per eigenvalue.
- **Stability:** the origin is asymptotically stable iff every eigenvalue has `Re λ < 0`. A repeated eigenvalue with a Jordan block adds a `t^k` factor, so pure `Re λ = 0` can still grow polynomially.
- **2×2 shortcut (continuous time):** stable ⟺ `tr A < 0` and `det A > 0`. Because `λ = (tr ± √(tr² − 4 det))/2`: the real parts are negative exactly when the sum (trace) is negative and the product (determinant) is positive.
- **Discrete time:** `x_{k+1} = A x_k` is stable iff `|λ_i| < 1` for all i, i.e. spectral radius `ρ(A) < 1`. The condition differs from continuous time, so never mix the two.
- **Eigenvalues of e^A** are `e^λ`, so `det e^A = e^{tr A} > 0`: the exponential is always invertible. Example: `e^{t[[0,−1],[1,0]]}` is rotation by t.
- **Gotcha:** ρ(A) < 1 does not prevent transient growth. `[[0.9, 10], [0, 0.9]]` has both eigenvalues 0.9, yet `A^k` contains a `k · 0.9^k` term that first grows. Non-normal matrices can amplify, which is what the field of pseudospectra studies.

### Source 7: Wikipedia, "Eigenvalue perturbation"

**URL:** https://en.wikipedia.org/wiki/Eigenvalue_perturbation

- **Simple eigenvalue:** perturb `A` to `A + εE`. The first-order shift is `δλ = ε (yᵀ E v) / (yᵀ v)`, where v is the right and y the left eigenvector. The eigenvalue is Lipschitz in ε; the eigenvector's sensitivity scales like `1/gap` where gap is the distance to the other eigenvalues.
- **Repeated eigenvalues are different:** `A(ε) = [[1, 1], [ε, 1]]` has `p(λ) = (1−λ)² − ε`, so `λ = 1 ± √ε`. Verified numerically: ε = 10⁻² gives 1.1 and 0.9; ε = 10⁻⁸ gives 1.0001 and 0.9999. A perturbation of 10⁻⁸ moves the eigenvalue by 10⁻⁴, a factor 10⁴ worse.
- **Why:** at a repeated eigenvalue the eigenvalue branch is not differentiable in ε; the √ε behavior is generic for a Jordan block. This is the mathematical root of "eigenvalue computation is ill-conditioned", and the reason to look at `np.linalg.cond(v)` of the eigenvector matrix.
- **Practical rule:** eigenvalues of symmetric matrices are perfectly conditioned (Weyl: `|λ_i(A+E) − λ_i(A)| ≤ ‖E‖`). Nonsymmetric ones can be arbitrarily sensitive, especially when nearly defective.

### Source 8: NumPy, `numpy.linalg.eig` and `numpy.linalg.eigh`

**URL:** https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html · https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html

- **`eig(a)`:** general square matrix. Returns `w` (eigenvalues, **not ordered**, complex dtype if any eigenvalue is complex) and `v` (columns are the right eigenvectors, each normalized to unit length). Backed by LAPACK `_geev`. Raises `LinAlgError` if it fails to converge.
- **`eigh(a, UPLO='L')`:** symmetric/Hermitian matrix. Returns real eigenvalues in **ascending** order and orthonormal eigenvectors. Backed by `_syevd`/`_heevd`. It reads only one triangle, so passing a non-symmetric matrix silently uses half of it.
- **Choosing:** use `eigh` whenever the matrix is symmetric, by construction or up to round-off. It is faster, always real, and gives orthogonal vectors even for repeated eigenvalues. `eig` is for genuinely non-symmetric problems (companion matrices, Markov chains, non-reversible dynamics).
- **Eigenvectors are defined up to sign/phase:** `v` and `−v` (or `e^{iθ}v`) are equally valid. Never compare eigenvectors elementwise without fixing the sign or comparing subspaces.
- **Reconstruction:** `A ≈ v @ np.diag(w) @ np.linalg.inv(v)`. This is a test, not a method: when A is near-defective, `inv(v)` is ill-conditioned and the round-trip error is large.

### Source 9: Wikipedia, "QR algorithm" + Golub & Van Loan, *Matrix Computations*

**URL:** https://en.wikipedia.org/wiki/QR_algorithm

- **The workhorse:** the QR algorithm (Francis and Kublanovskaya, 1961) iterates `A_k = Q_k R_k`, `A_{k+1} = R_k Q_k`. Each step is a similarity transform, so eigenvalues are preserved, and the matrix converges to triangular (Schur) form with the eigenvalues on the diagonal.
- **Cost:** a naive step is O(n³); with Householder QR, shifts, and deflation it is a few O(n²) steps per eigenvalue, O(n³) overall. This is what LAPACK `geev` runs after reducing A to Hessenberg form.
- **Symmetric case:** Wilkinson shifts make it converge very fast (cubic in practice) and the result is diagonal, which is how `eigh` gets orthogonal eigenvectors essentially for free.
- **Why not the characteristic polynomial:** forming p_A and finding its roots loses accuracy. Wilkinson's classic example shows a small coefficient change can move roots dramatically; the QR algorithm works with orthogonal transformations that preserve accuracy.

### Source 10: Graph Laplacian and spectral clustering

**URL:** https://en.wikipedia.org/wiki/Laplacian_matrix · https://en.wikipedia.org/wiki/Spectral_clustering

- **Laplacian:** for a graph with adjacency A and degree matrix D, `L = D − A`. Then `L 1 = 0`, so λ₁ = 0 always, and the multiplicity of 0 equals the number of connected components.
- **Fiedler value:** λ₂ (algebraic connectivity) measures how well connected the graph is; its eigenvector (the Fiedler vector) gives the cheapest cut.
- **Normalized version:** `L_norm = I − D^{−1/2} A D^{−1/2}` has eigenvalues in [0, 2], better behaved for irregular degrees.
- **Spectral clustering:** take the eigenvectors for the k smallest eigenvalues, embed each node as a row, and run k-means there (Ng, Jordan, Weiss 2001). The eigenvector coordinates separate clusters that k-means cannot separate in the original space.
- **Example (path graph on 4 nodes):** L eigenvalues are `0, 2−√2 ≈ 0.586, 2, 2+√2 ≈ 3.414`; the normalized Laplacian gives `0, 0.5, 1.5, 2`.

## What to keep

1. **`A v = λ v` is the whole idea.** Everything else is algebra around it.
2. **Eigenvalues are roots of `det(λI − A)`**, with `∑λ = tr`, `∏λ = det`. For 2×2: `λ² − tr λ + det`.
3. **`A = P D P⁻¹` turns matrix functions into scalar functions**, which is why powers, exponentials and Markov chains are all eigenvalue problems.
4. **Symmetric matrices are the well-behaved case:** real λ, orthogonal eigenvectors, `A = QΛQᵀ`, well-conditioned eigenvalues.
5. **Diagonalization fails exactly when a matrix is defective**, and near-defective matrices have eigenvalues that move like √ε under perturbation.
6. **The same eigenvalues decide dynamics:** `Re λ < 0` (continuous) or `|λ| < 1` (discrete) means stable.
7. **In code:** `eigh` for symmetric, `eig` otherwise; results are unordered (except `eigh`) and eigenvectors are sign-ambiguous.
