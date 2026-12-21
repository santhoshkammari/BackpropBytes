# 074 — Structure: Subspaces, Rank, Determinant, Definiteness

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A matrix is a linear map, and four questions recover almost everything about it:

1. **Where can input and output live?** The subspaces attached to A: row space, null space, column space, left null space.
2. **How many dimensions survive?** The rank r: how much of the input is not crushed to zero, and the matching dimension of the output.
3. **How is volume scaled, and can the map be undone?** The determinant: a signed volume factor. Zero means space is flattened and there is no inverse.
4. **What is the sign of the quadratic form?** Definiteness: whether xᵀAx is always positive, always negative, both, or only nonnegative. That is curvature, and it decides minimum vs maximum vs saddle.

These are not four separate chapters. The SVD shows them at once, and every claim below can be checked on a single small matrix.

---

## The unifying picture: SVD

Every matrix A ∈ R^{m×n} factors as

```
A = U Σ Vᵀ
```

with U (m×m) and V (n×n) orthogonal, and Σ (m×n) diagonal with

```
σ₁ ≥ σ₂ ≥ … ≥ σᵣ > 0 = … = 0
```

The columns line up with the four subspaces:

| factor | columns | what they span |
|---|---|---|
| V | v₁ … vᵣ | row space C(Aᵀ) |
| V | vᵣ₊₁ … vₙ | null space N(A) |
| U | u₁ … uᵣ | column space C(A) |
| U | uᵣ₊₁ … uₘ | left null space N(Aᵀ) |

and A vᵢ = σᵢ uᵢ for i ≤ r, A vᵢ = 0 for i > r. Expanded:

```
A = σ₁ u₁ v₁ᵀ + σ₂ u₂ v₂ᵀ + … + σᵣ uᵣ vᵣᵀ
```

A is a sum of r rank-1 pieces. That one line explains why r is the rank, why truncating the sum gives the best low-rank approximation, and why |det A| = ∏ σᵢ for square A.

---

## 1. Subspaces: the sets that stay put

A subset S ⊆ V of a vector space is a **subspace** if it is closed under the two vector operations and contains 0:

- 0 ∈ S
- v, w ∈ S → v + w ∈ S
- v ∈ S, c ∈ R → cv ∈ S

Equivalently: S is closed under every linear combination. That single test covers all three.

Examples that matter:

- {0} and V itself (the trivial and the whole space).
- The span of any set of vectors: all linear combinations.
- The kernel of a linear map T: V → W, ker T = {v : Tv = 0}.
- The image of T, im T = {Tv : v ∈ V}.
- An eigenspace: {v : Av = λv} for a fixed λ.
- The solution set of a homogeneous system Ax = 0.

Non-examples teach the boundary:

- The solution set of Ax = b with b ≠ 0: it does not contain 0. It is a **coset** x_p + N(A), an affine subspace.
- The unit circle, or the first quadrant of R²: the first quadrant is closed under addition but not under multiplication by −1.

**Affine subspace.** A set of the form v₀ + S = {v₀ + s : s ∈ S} for a subspace S. Lines and planes that miss the origin are affine subspaces. Every nonempty solution set of a linear system is one, and the parallel subspace S is unique. Optimization over linear equality constraints moves on an affine subspace.

**Basis and dimension.** A basis is a linearly independent spanning set. Every spanning set contains a basis, every independent set extends to one, and any two bases of the same space have the same size: the dimension. Two useful dimension facts:

```
dim(U + W) = dim U + dim W − dim(U ∩ W)
dim(ker T) + dim(im T) = dim V          (rank-nullity, section 3)
```

## 2. The four fundamental subspaces

For A ∈ R^{m×n} of rank r:

| name | symbol | lives in | dimension |
|---|---|---|---|
| row space | C(Aᵀ) | Rⁿ | r |
| null space | N(A) | Rⁿ | n − r |
| column space | C(A) | Rᵐ | r |
| left null space | N(Aᵀ) | Rᵐ | m − r |

**Why the dimensions.** The row space and column space have the same dimension r: row reduction keeps the row space and produces r nonzero rows, and the pivot columns of the original A form a basis of the column space. The null space has dimension n − r by rank-nullity. Applying the same to Aᵀ gives dim N(Aᵀ) = m − r.

**Orthogonality.** The two spaces in each column above are orthogonal complements:

```
C(Aᵀ)⊥ = N(A)          C(A)⊥ = N(Aᵀ)
```

Proof of the first: x ∈ N(A) ⇔ Ax = 0 ⇔ every row of A is orthogonal to x ⇔ x ⊥ row space. Both sides have compatible dimensions (r + (n − r) = n), and a subspace and its orthogonal complement intersect only in 0, so

```
Rⁿ = C(Aᵀ) ⊕ N(A)        Rᵐ = C(A) ⊕ N(Aᵀ)
```

This is Strang's "fundamental theorem of linear algebra": the domain and codomain each split into two orthogonal pieces, and A is a bijection from the row space onto the column space while it kills the null space.

**What that implies for Ax = b.**

- Solvable iff b ∈ C(A) iff b ⊥ N(Aᵀ). The last form is the Fredholm alternative: either Ax = b has a solution, or there is a y with Aᵀy = 0 and yᵀb ≠ 0, not both.
- If solvable, the solution set is x_p + N(A): one particular solution plus any null vector. It is unique iff N(A) = {0}, i.e. A has full column rank.
- The minimum-norm solution is the one with no component in N(A); it is A⁺b.

**Row operations are not harmless.** Elimination preserves the row space and the null space (both are about the rows and about Ax = 0), but it changes the column space. Example:

```
A = [[1, 1],          RREF = [[1, 1],
     [1, 1]]                  [0, 0]]
```

C(A) = span{(1, 1)} but C(RREF) = span{(1, 0)}. The dimension is preserved; the actual subspace is not.

**Least squares and projection.** When Ax = b has no solution, the best substitute is the point of C(A) closest to b: the orthogonal projection Pb. The residual b − Pb is orthogonal to C(A), so it lies in N(Aᵀ), and

```
Aᵀ(b − Ax̂) = 0   ⇔   AᵀA x̂ = Aᵀb      (normal equations)
```

For A full column rank, AᵀA is invertible and the projection matrix is

```
P = A(AᵀA)⁻¹Aᵀ        P² = P, Pᵀ = P, rank P = trace P = r
```

P projects onto C(A); I − P projects onto N(Aᵀ).

<figure class="dg">
<svg viewBox="0 0 480 180" role="img" aria-label="A vector b above the column space plane is projected onto it at the foot of the perpendicular. The projection is Ax-hat, the closest point of the plane to b, and the residual b minus Ax-hat is orthogonal to the plane.">
<defs><marker id="r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="18" text-anchor="middle">least squares: drop b onto C(A)</text>
<path class="bx" d="M60,140 L340,140 L400,90 L120,90 Z"/>
<path class="la" d="M110,130 L280,40" marker-end="url(#r1a)"/>
<path class="lo" d="M110,130 L280,110" marker-end="url(#r1a)"/>
<path class="lw dash" d="M280,110 L280,40" marker-end="url(#r1a)"/>
<path class="gr" d="M268,110 V98 H280"/>
<text class="s m" x="330" y="126">C(A)</text>
<text class="ac" x="290" y="52">b</text>
<text class="ok" x="196" y="134">Ax̂ = Pb</text>
<text class="wa" x="292" y="80">b − Ax̂</text>
<text class="s m" x="96" y="146">0</text>
</svg>
<figcaption>The best approximation of b in the column space is its shadow Pb; the leftover b − Pb is orthogonal to the space, which is exactly the normal equation.</figcaption>
</figure>

**Dual view: row vectors are functionals.** A column vector x ∈ Rⁿ is a vector; a row vector yᵀ is a linear functional x ↦ yᵀx. The transpose Aᵀ is the induced map on functionals ("pullback"): (Aᵀy)(x) = y(Ax). For finite dimensions V ≅ V*, but not canonically: the correspondence depends on a basis or an inner product. This is why gradients are covectors (row vectors), why they transform by the transpose Jacobian under a change of coordinates, and why Lagrange multipliers are coefficients of functionals on the constraint gradients.

## 3. Rank-nullity: the dimension budget

**Theorem.** For a linear map T: V → W,

```
dim(ker T) + dim(im T) = dim V
```

**Proof.** Let k = dim ker T and pick a basis {v₁ … vₖ} of ker T. Extend it to a basis {v₁ … vₙ} of V. Claim: {T vₖ₊₁ … T vₙ} is a basis of im T.

- It spans: any T v is a combination of these images, since the first k terms vanish.
- It is independent: if Σᵢ>ₖ cᵢ T vᵢ = 0 then T(Σ cᵢ vᵢ) = 0, so Σ cᵢ vᵢ ∈ ker T is a combination of v₁ … vₖ; basis independence forces all cᵢ = 0.

So dim im T = n − k. ∎

For an m×n matrix this is two budgets:

```
n = rank + nullity            m = rank + left nullity
```

Consequences:

- If n > m (more unknowns than equations), N(A) ≠ {0}: a solvable system is never unique. Least squares handles the rest by picking the minimum-norm solution.
- A square matrix is invertible iff N(A) = {0} iff rank = n.
- For a neural net layer W: N(W) is the set of input directions that do not change the output at all. In a deep net, the Jacobian's null space is the set of directions that are invisible to first order.
- For the Jacobian of f: Rⁿ → Rᵐ at a point, rank + nullity = n, so m < n always leaves null directions at that point.

## 4. Rank: how many dimensions survive

For A ∈ R^{m×n}, these are all the same number:

- dim C(A) = dim C(Aᵀ)
- the number of pivots in the row echelon form
- the size of the largest invertible square submatrix
- the number of nonzero singular values
- the number of nonzero rows of the SVD expansion

**Gotcha: rank is not "number of nonzero eigenvalues".** For square matrices, rank ≥ the number of nonzero eigenvalues, with strict inequality possible:

```
N = [[0, 1], [0, 0]]    rank 1, eigenvalues 0, 0
```

A nilpotent matrix shifts vectors without stretching them; the eigenvalue count misses it. Rank is about the image, eigenvalues about invariant directions.

**Rank inequalities.** For conformable A, B:

```
rank(AB) ≤ min(rank A, rank B)
rank(A) + rank(B) − n ≤ rank(AB)          (Sylvester)
rank(A + B) ≤ rank A + rank B
rank(AᵀA) = rank(AAᵀ) = rank(A)
rank(A) = rank(Aᵀ)
```

Proofs:

- Columns of AB are combinations of columns of A, so im(AB) ⊆ im(A), giving rank(AB) ≤ rank(A). Also ker(AB) ⊇ ker(B), so by rank-nullity rank(AB) ≤ rank(B).
- Sylvester: restrict A to im(B). rank(AB) = dim im(B) − dim(im B ∩ ker A) ≥ rank(B) − dim ker A = rank(B) − (n − rank A).
- rank(A + B): im(A + B) ⊆ im(A) + im(B).
- rank(AᵀA) = rank(A): N(AᵀA) = N(A), because AᵀAx = 0 → xᵀAᵀAx = ‖Ax‖² = 0 → Ax = 0.

**Numerical rank.** Rank is discontinuous. The matrix diag(1, ε) has rank 2 for every ε > 0 and rank 1 at ε = 0. In floating point you must choose a tolerance: `np.linalg.matrix_rank` uses the SVD with tol = max(m, n) · ε_machine · σ_max. This is why "exactly singular" is not a useful program condition; use the condition number (section 5) or a tolerance on the singular values.

**Best low-rank approximation (Eckart–Young–Mirsky).** If A = Σ σᵢ uᵢ vᵢᵀ and Aₖ keeps the first k terms, then

```
‖A − Aₖ‖₂ = σₖ₊₁            ‖A − Aₖ‖_F = sqrt(σₖ₊₁² + … + σᵣ²)
```

and no rank-k matrix does better in either norm. Truncated SVD is the optimal compressor, and that is the mathematical basis of low-rank compression, PCA and LoRA.

**Effective rank.** Hard rank counts every nonzero σ, however tiny, so a matrix with 1000 singular values of size 10⁻¹² still has rank 1000. Roy and Vetterli's *effective rank* turns the singular value mass into a probability and takes the entropy:

```
pᵢ = σᵢ / Σⱼ σⱼ            erank(A) = exp(−Σᵢ pᵢ log pᵢ) ∈ [1, r]
```

It equals 1 for rank-1 matrices, r for matrices with all σ equal, and drops smoothly as the spectrum becomes concentrated. It is a much better measure of "how many directions a learned weight matrix really uses" than the exact rank.

**In machine learning.**

- A linear layer W ∈ R^{d_out×d_in} has rank ≤ min(d_out, d_in). Its image is a subspace of the output: low rank means the layer can only write a thin slice of the output space.
- **LoRA**: instead of fine-tuning W₀, train ΔW = BA with B ∈ R^{d×r}, A ∈ R^{r×k}, r ≪ min(d, k). Then rank(ΔW) ≤ r and the trainable parameter count is r(d + k) instead of dk. The LoRA paper reports that r = 1 or 2 was enough for GPT-3-scale adaptation even with d = 12288.
- **Attention bottleneck**: for one head with Q, K ∈ R^{n×d_h}, the score matrix QKᵀ has rank ≤ d_h. Bhojanapalli et al. (ICML 2020) proved that with per-head dimension d_h ≥ n any positive column-stochastic attention matrix can be represented, but with d_h < n some cannot, no matter the weights. More heads at smaller d_h does not fix it: the per-head rank bound is the bottleneck.
- Embedding tables E ∈ R^{V×d} have rank ≤ min(V, d): all token vectors live in a subspace of dimension at most d.
- **PCA / data rank**: for centered data X ∈ R^{n×d}, the covariance has rank ≤ min(n − 1, d). That is why a covariance estimated from fewer samples than features is singular, and why Gaussian likelihoods need Σ + εI.

## 5. Determinant: the volume factor

For a square A ∈ R^{n×n}, the determinant is the unique function of the columns that is

- **multilinear**: linear in each column separately,
- **alternating**: 0 when two columns are equal (hence it flips sign when two columns swap),
- **normalized**: det(I) = 1.

Uniqueness follows because these axioms force the permutation expansion

```
det A = Σ_{π ∈ Sₙ} sign(π) a₁,π(1) a₂,π(2) … aₙ,π(n)
```

Properties that fall out (each is a one-line consequence of the axioms):

```
det(AB) = det A · det B            det(Aᵀ) = det A
det(A⁻¹) = 1 / det A              det(cA) = cⁿ det A
det(diagonal or triangular) = product of the diagonal
det = 0 ⇔ columns linearly dependent ⇔ A singular
```

The product rule has a slick proof: for fixed B, A ↦ det(AB) is alternating multilinear in the columns of A, so by uniqueness it equals det(A) · det(B).

**Geometry: signed volume.** The image of the unit cube under A is a parallelepiped, and

```
det A = signed volume of that parallelepiped
|det A| = volume scaling factor for any region: vol(A(S)) = |det A| · vol(S)
sign = orientation: + keeps it, − flips it (a reflection)
```

In 2D it is the signed area of the parallelogram on the columns; in 3D it is the scalar triple product a · (b × c). A singular matrix flattens the cube onto a lower-dimensional set, which is exactly why it has no inverse.

**Eigenvalues and singular values.**

```
det(A − λI) = ∏ᵢ (λᵢ − λ)   ⇒   det A = ∏ᵢ λᵢ,   trace A = Σᵢ λᵢ
|det A| = ∏ᵢ σᵢ
```

For a rotation, det = 1 in any dimension; for a reflection, −1; for an orthogonal matrix, ±1.

**Computation and numerics.** Use LU with partial pivoting: O(n³), and det is ± the product of the pivots. Never test invertibility with det: determinants overflow or underflow long before matrices become ill-conditioned. `np.linalg.slogdet` returns (sign, log|det|), which is the right tool:

```
det(diag(0.1, …, 0.1)) = 10⁻ⁿ   but the condition number is 1
det(diag(1000, 0.001)) = 1      but the condition number is 10⁶
```

A tiny determinant says "volume is small", not "the solve is unstable". The right measure for that is the condition number κ = σ_max / σ_min.

**Useful determinant identities.**

```
det(I + uvᵀ) = 1 + vᵀu                        (rank-1 update)
det(A + UVᵀ) = det A · det(I + VᵀA⁻¹U)         (matrix determinant lemma)
det(I_m + AB) = det(I_n + BA)                  (Sylvester's identity)
log det A = tr log A
∇_A log det A = (A⁻¹)ᵀ
```

The low-rank lemma is what makes determinant computations cheap for LoRA-style updates: the inner matrix is r×r, not d×d. The pseudo-determinant (product of the nonzero eigenvalues) is the right substitute for singular PSD matrices, e.g. degenerate Gaussians and graph Laplacians.

<figure class="dg">
<svg viewBox="0 0 480 185" role="img" aria-label="Three panels: the unit square with area 1, its image under A with area 2, and the final image under BA with area 4. The determinant of a composition multiplies: det BA equals det B times det A equals 4.">
<text class="h" x="240" y="20" text-anchor="middle">det of a composition multiplies</text>
<rect class="bx dash" x="40" y="100" width="25" height="25"/>
<text class="s m" x="52" y="145" text-anchor="middle">area 1</text>
<path class="ln" d="M75,112 H105" marker-end="url(#r2a)"/>
<text class="s ac" x="90" y="104" text-anchor="middle">A</text>
<text class="s m" x="90" y="128" text-anchor="middle">×2</text>
<path class="bxa" d="M120,125 L170,125 L195,100 L145,100 Z"/>
<text class="s m" x="157" y="145" text-anchor="middle">area 2</text>
<path class="ln" d="M210,112 H240" marker-end="url(#r2a)"/>
<text class="s ok" x="225" y="104" text-anchor="middle">B</text>
<text class="s m" x="225" y="128" text-anchor="middle">×2</text>
<path class="bxo" d="M250,125 L325,100 L375,50 L300,75 Z"/>
<text class="s m" x="315" y="145" text-anchor="middle">area 4</text>
<text class="s m" x="240" y="172" text-anchor="middle">det(BA) = det B · det A = 2 · 2 = 4</text>
<defs><marker id="r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Each linear map multiplies area by its determinant, so a composition multiplies: the square of area 1 becomes area 2, then area 4.</figcaption>
</figure>

**In machine learning.**

- **Multivariate Gaussian**: p(x) = (2π)^{−k/2} (det Σ)^{−1/2} exp(−½ (x − μ)ᵀΣ⁻¹(x − μ)). The determinant normalizes the density; the log-likelihood contains log det Σ.
- **Normalizing flows**: for x = f(z), log p(x) = log p(z) − log |det ∂f/∂z|. Stacking layers adds log-determinants; triangular Jacobians make each one cheap.
- **Change of variables** in integration: dx = |det J_T(u)| du. The Jacobian determinant is the local volume factor.
- **Log-det estimation**: log det A = tr log A, and tr of a matrix can be estimated with random probes (Hutchinson: tr M ≈ (1/m) Σ zᵢᵀ M zᵢ with zᵢ random ±1), which is how log-determinants enter large-scale likelihoods and Bayesian deep learning.
- **Covariance determinant** = generalized variance, the squared volume of the uncertainty ellipsoid.

## 6. Definiteness: the sign of the quadratic form

A quadratic form is xᵀAx. Only the symmetric part matters:

```
xᵀAx = xᵀ((A + Aᵀ)/2)x
```

so definiteness is a property of symmetric matrices. For symmetric A:

| name | condition | all x ≠ 0 |
|---|---|---|
| positive definite (PD) | xᵀAx > 0 | A ≻ 0 |
| positive semidefinite (PSD) | xᵀAx ≥ 0 | A ⪰ 0 |
| negative definite (ND) | xᵀAx < 0 | A ≺ 0 |
| negative semidefinite (NSD) | xᵀAx ≤ 0 | A ⪯ 0 |
| indefinite | both signs occur | |

**Eigenvalue characterization.** With A = QΛQᵀ and y = Qᵀx:

```
xᵀAx = Σᵢ λᵢ yᵢ²
```

So the sign pattern is exactly the sign pattern of the eigenvalues: PD ⇔ all λᵢ > 0, PSD ⇔ all λᵢ ≥ 0, indefinite ⇔ both signs. The **Rayleigh quotient** makes this quantitative:

```
λ_min ≤ xᵀAx / xᵀx ≤ λ_max
```

**Tests for positive definiteness** (all equivalent for symmetric A):

1. All eigenvalues > 0.
2. All leading principal minors > 0 (Sylvester's criterion).
3. The Cholesky factorization A = LLᵀ exists with positive diagonal (equivalently, no zero pivots without row exchange).
4. A = BᵀB with B of full column rank.
5. xᵀAx is strictly convex, with a unique minimizer.

For PSD the criterion is all principal minors ≥ 0 (not just the leading ones):

```
A = [[0, 0], [0, -1]]    leading minors: 0, 0    but not PSD: (0,1)ᵀA(0,1) = -1
```

Sylvester's criterion for PD is exact arithmetic gold but numerically fragile (minors overflow and cancel); Cholesky or eigenvalues are what code should use.

**PSD facts worth memorizing.**

```
BᵀB and BBᵀ are always PSD;  PD iff B has full column rank
A PSD ⇒ singular values = eigenvalues, det A ≥ 0, A has a PSD square root
A, B PSD ⇒ A + B PSD;  cA PSD for c ≥ 0;  A PSD ⇒ BᵀAB PSD for any B
Covariance, Gram and kernel matrices are PSD; graph Laplacians are PSD
```

**Hessian test.** At a critical point (∇f = 0):

```
H ≻ 0  → local minimum
H ≺ 0  → local maximum
H indefinite → saddle
H semidefinite → inconclusive, look at higher order
```

The last row matters: f(x, y) = x² + y⁴ has H = diag(2, 0) at 0 and a minimum, while f(x, y) = x² − y⁴ has the same H and a saddle.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Level sets of three quadratic forms: positive definite gives nested ellipses, positive semidefinite gives two parallel lines because one eigenvalue is zero, and indefinite gives two hyperbola branches separated by asymptotes.">
<text class="h" x="80" y="20" text-anchor="middle">positive definite</text>
<text class="h" x="240" y="20" text-anchor="middle">positive semidefinite</text>
<text class="h" x="400" y="20" text-anchor="middle">indefinite</text>
<ellipse class="la" cx="80" cy="80" rx="55" ry="35"/>
<ellipse class="la" cx="80" cy="80" rx="35" ry="22"/>
<text class="s m" x="80" y="145" text-anchor="middle">λ = 2, 1</text>
<text class="s m" x="80" y="165" text-anchor="middle">level sets: ellipses</text>
<path class="lw" d="M215,80 V35"/>
<path class="lw" d="M265,80 V35"/>
<text class="s m" x="240" y="145" text-anchor="middle">λ = 2, 0</text>
<text class="s m" x="240" y="165" text-anchor="middle">flat direction: lines</text>
<path class="gr dash" d="M370,120 L430,40"/>
<path class="gr dash" d="M370,40 L430,120"/>
<path class="la" d="M425,80 C440,60 445,45 447,34"/>
<path class="la" d="M425,80 C440,100 445,115 447,126"/>
<path class="la" d="M375,80 C360,60 355,45 353,34"/>
<path class="la" d="M375,80 C360,100 355,115 353,126"/>
<text class="s m" x="400" y="145" text-anchor="middle">λ = 2, −1</text>
<text class="s m" x="400" y="165" text-anchor="middle">saddle: hyperbolas</text>
<path class="gr" d="M160,10 V175"/>
<path class="gr" d="M320,10 V175"/>
</svg>
<figcaption>Level sets of xᵀAx: closed ellipses when all eigenvalues are positive, parallel lines when one is zero, hyperbola branches when the signs disagree.</figcaption>
</figure>

**In machine learning.**

- **Loss curvature**: at a minimum the Hessian is PSD; at a saddle it is indefinite. In high dimensions saddles often dominate, which is why escaping them (momentum, noise) matters more than finding minima.
- **Gauss–Newton** builds H_GN = JᵀJ, PSD by construction; Levenberg–Marquardt adds λI to make it PD. Newton's method needs H ≻ 0; damping λI is exactly the fix when it is not.
- **Fisher information** is PSD (it is a covariance of score vectors), which is why natural gradient preconditioners are well defined.
- **Covariance** Σ is PSD, PD if no direction has zero variance. Multivariate Gaussians need PD Σ; otherwise the distribution lives on a subspace and the density needs a pseudo-determinant.
- **Kernels**: a kernel matrix Kᵢⱼ = k(xᵢ, xⱼ) must be PSD for every finite set of points (Mercer). That is the definition of a valid kernel, and the reason SVMs and Gaussian processes have a convex problem.
- **Graph Laplacian** L = D − W is PSD: xᵀLx = ½ Σᵢⱼ wᵢⱼ (xᵢ − xⱼ)². Its zero eigenvalues count connected components, and the second-smallest eigenvector (Fiedler) cuts the graph: spectral clustering.
- **Cholesky sampling**: to draw N(μ, Σ), compute L = chol(Σ) and set x = μ + Lz, z ~ N(0, I), because Cov(Lz) = LLᵀ = Σ.

## 7. Four matrices through all four lenses

```
A = [[2, 1],      B = [[1, 2],      C = [[0, 1],      D = [[1, 2],
     [1, 2]]           [2, 4]]           [-1, 0]]          [2, 1]]
```

| matrix | rank | null space | det | eigenvalues | definiteness | what it does |
|---|---:|---|---:|---|---|---|
| A | 2 | {0} | 3 | 3, 1 | PD | stretches along (1,1) and (1,−1), invertible |
| B | 1 | span{(2,−1)} | 0 | 5, 0 | PSD, not PD | collapses onto the line span{(1,2)} |
| C | 2 | {0} | 1 | ±i | not symmetric (xᵀCx = 0) | rotates by 90°, preserves area |
| D | 2 | {0} | −3 | 3, −1 | indefinite | stretches one direction, flips the other |

Checks: B(2, −1) = (0, 0); C is skew-symmetric, so xᵀCx = 0 for all x, and its symmetric part is the zero matrix, which is both PSD and NSD but not PD; det is the product of eigenvalues in every row (B: 5·0 = 0; C: i·(−i) = 1; D: 3·(−1) = −3).

## Sources

- **Strang, MIT 18.06**, *The Four Fundamental Subspaces: 4 Lines* — https://web.mit.edu/18.06/www/Essays/newpaper_ver3.pdf
- **Strang**, *Introduction to Linear Algebra* (Wellesley–Cambridge) — the four-subspace picture, rank-nullity.
- **Hefferon**, *Linear Algebra* — https://hefferon.net/linearalgebra/
- **Axler**, *Linear Algebra Done Right* (Springer) — subspaces, null spaces, dimension.
- **Deisenroth, Faisal, Ong**, *Mathematics for Machine Learning* — https://mml-book.github.io/
- **Goodfellow, Bengio, Courville**, *Deep Learning* — https://www.deeplearningbook.org/
- **TU Delft**, *Linear algebra* (orthogonal complements) — https://interactivetextbooks.tudelft.nl/linear-algebra/Chapter7/OrthoComp.html
- **Northwestern**, *Notes on dual spaces* — https://sites.math.northwestern.edu/scg479/courses/notes/dual-spaces.pdf
- **Higham**, *Matrix Rank Relations* — https://nhigham.com/2021/02/23/matrix-rank-relations
- **Roy, Vetterli**, *The effective rank: a measure of effective dimensionality* (EUSIPCO 2007) — erank used in https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41567-023-02303-0/MediaObjects/41567_2023_2303_MOESM1_ESM.pdf
- **Bhojanapalli, Yun, Rawat, Reddi, Kumar**, *Low-Rank Bottleneck in Multi-head Attention Models* (ICML 2020) — https://proceedings.mlr.press/v119/bhojanapalli20a/bhojanapalli20a.pdf
- **Hu et al.**, *LoRA: Low-Rank Adaptation of Large Language Models* (arXiv 2106.09685) — https://arxiv.org/html/2106.09685
- **Amsel et al.**, *Quality over Quantity in Attention Layers* (ICLR 2025) — rank and representational capacity of attention.
- **OpenStax**, *Calculus Volume 3*, change of variables in multiple integrals — https://openstax.org/books/calculus-volume-3/pages/5-7-change-of-variables-in-multiple-integrals
- **Grossberg / Toronto CSC311**, *Multivariate Gaussians* lecture 8 — https://www.cs.toronto.edu/~rgrosse/courses/csc311_f21/lectures/lec08.pdf
- **Stanford CS224W**, *Spectral clustering* slides — http://snap.stanford.edu/class/cs224w-2016/slides/clustering.pdf
- **Manning, Raghavan, Schütze**, *Introduction to Information Retrieval* (Mercer kernels) — https://nlp.stanford.edu/IR-book/html/htmledition/nonlinear-svms-1.html
- **Brunton, Kutz**, *Pseudoinverse and least squares* notes — https://faculty.washington.edu/sbrunton/me565/pdf/L28secure.pdf
- **Warwick**, *Quadratic forms and definiteness* (Sylvester criterion) — https://warwick.ac.uk/fac/soc/economics/current/mres/induction/adv-maths/matrixalge_23.pdf
- **Harvard Math 21b**, *Determinants fact sheet* — https://abel.math.harvard.edu/~elkies/M21b.06/det.html
- **ACME Labs**, *Conditioning and Stability* — https://labs.acme.byu.edu/Volume1/Conditioning_Stability/Conditioning_Stability.html
- **The Elements of Differentiable Programming**, automatic differentiation chapter — https://diffprog.github.io/auto_diff.html
