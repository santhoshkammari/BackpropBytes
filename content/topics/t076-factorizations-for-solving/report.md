# 076 — Factorizations for solving

**Part:** 03 Mathematical Foundations
**Section:** Decompositions & Calculus: Eigen → SVD → PCA → Gradients → Autodiff
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section's long reads → pull primary sources → cross-check every number in two places → notes with diagrams

## What we are looking at

One question hides behind most of numerical machine learning: *given A, how do I use it cheaply and safely?* A factorization answers it by writing A as a product of simple pieces. For solving systems the pieces are **triangular** (easy to substitute through) or **orthogonal** (they never amplify error). Once the pieces exist, every right-hand side costs O(n²) instead of O(n³), and quantities that look like they need an inverse (determinants, covariances, marginal likelihoods) fall out for free.

The four things this note covers:

1. **The decision map** — the structure of A picks the factorization. Using the wrong one is either slow or unstable.
2. **LU, QR, Cholesky** — the three workhorses, what each guarantees, what each costs, and when each fails.
3. **Two applications where the choice matters** — sampling a multivariate Gaussian and Gaussian-process prediction, both built on Cholesky.
4. **Jordan form and operator decompositions** — the conceptual decomposition that explains powers and exponentials, and why it is never computed numerically (Schur form replaces it).

The section's long reads are the calculus half of the story: `ch02/03-calculus` and `ch02/05-optimization`. They connect here at one point worth naming up front: Newton's method is a factorization in disguise. Each step solves `H d = −g` (Hessian times a step equals minus the gradient), Gauss–Newton solves a least-squares problem with QR or Cholesky, and K-FAC approximates H by Kronecker factors. Optimization asks *where to go*; factorization answers *how to get there without inverting anything*.

## Matrix Decompositions: The Right Tool

The first rule of numerical linear algebra: **never invert a matrix to solve a system.** Forming `A⁻¹` costs about 3× the work of an LU solve (`2n³` vs `2n³/3` for the factorization), adds a rounding error step, and throws away structure. Higham states it as sin #1 of the seven sins of numerical linear algebra (Higham 1996, *Seven Sins of Numerical Linear Algebra*, SIAM Review 38(2)). So the map below is not "which decomposition is prettiest" but "which one turns my problem into triangular solves".

| What you know about A | Factorization | Leading flops | Use it for |
|---|---|---|---|
| Square, symmetric, positive definite | Cholesky `A = LLᵀ` | `n³/3` | solves, det, sampling, GP, least squares |
| Square, invertible | LU with partial pivoting `PA = LU` | `2n³/3` | solves, det, inverse, many right-hand sides |
| Tall `m×n`, full column rank | QR `A = QR` | `2mn² − 2n³/3` | least squares, orthonormal basis, rank check |
| Any shape, rank-deficient | SVD `A = UΣVᵀ` or rank-revealing QR | `O(mn²)` | rank, pseudoinverse, PCA, compression |
| General square, eigenvalues | Schur `A = QTQ*` | `O(n³)` | eigenvalues, stable substitute for Jordan |
| Defective operator, theory only | Jordan `A = PJP⁻¹` | not computable stably | structure of powers and exponentials |

Three cost facts make the table useful (all from Trefethen & Bau 1997 and Golub & Van Loan 2013):

- A **triangular solve** is `n²` flops: forward substitution for L, back substitution for U.
- A **dense factorization** is `n³` flops: LU `2n³/3`, Cholesky `n³/3`, QR `2mn² − 2n³/3`.
- If you have `k` right-hand sides, factor once and solve `k` times: `n³ + kn²` instead of `kn³`.

Two more distinctions worth keeping:

- **Direct vs iterative.** The factorizations here are direct: they finish in a fixed number of steps (in exact arithmetic). For huge sparse systems, Krylov methods (conjugate gradient for SPD, GMRES for general) use only matrix–vector products and never factor A; a factorization of a nearby matrix (incomplete Cholesky) is then used as a *preconditioner*.
- **Stability vs conditioning.** A backward-stable algorithm returns the exact answer to a slightly perturbed problem. The forward error still scales with the condition number `κ(A) = σmax/σmin`, which is a property of the problem, not the algorithm. Pivoting, orthogonal factors and jitter are how we keep the perturbation small.

## LU decomposition

### What it is

Gaussian elimination is a sequence of row operations. Each one is multiplication by a unit lower triangular matrix `M_k` (ones on the diagonal, multipliers below). After `n−1` steps

```
M_{n−1} ⋯ M_1 A = U          so          A = L U,   L = M_1^{-1} ⋯ M_{n−1}^{-1}
```

L is unit lower triangular (the multipliers, in order) and U is upper triangular (the row echelon form). This is the **Doolittle** convention; Crout's variant makes U unitriangular instead. The LDU form `A = LDU` is unique when it exists.

**Pivoting is not optional in practice.** Rows are swapped before each step:

```
PA = LU        P a permutation, L unit lower, U upper
```

- **Partial pivoting** picks the largest-magnitude entry in the current column. Every multiplier then satisfies `|l_ij| ≤ 1`, which prevents the elimination from blowing up.
- **Full pivoting** searches the whole remaining submatrix (`PAQ = LU`). More stable in theory, much slower in practice because of the search and the loss of memory locality.
- **Every square matrix has a `PA = LU`** with partial pivoting. Without pivoting, an LU factorization exists and is unique iff all leading principal minors are nonzero; `[[0,1],[1,0]]` is the smallest counterexample.
- **Growth factor** `ρ = max|u_ij| / max|a_ij|` measures element growth. Partial pivoting keeps ρ small on real matrices, but the worst case is exponential (Wilkinson's matrices). In practice LUP is backward stable; a proof for all matrices is not available.

### Cost and what you get

- Factorization: `2n³/3` flops (`n³/3` multiplications, `n³/3` additions).
- Each solve: `2n²` flops (forward then back substitution).
- Determinant: `det(A) = det(P)⁻¹ ∏ u_ii = ± ∏ u_ii` (one sign flip per row swap).
- Inverse: solve with `I` as the right-hand side, i.e. n solves, about `2n³` extra flops. Only do it when you actually need the matrix.
- Sparse A: sparse LU can still be the right tool, but fill-in decides everything. Reordering (AMD, nested dissection) keeps L and U sparse; in circuit simulation and FEM this is the difference between seconds and hours.

### Code

```python
import numpy as np
from scipy.linalg import lu_factor, lu_solve

A = np.array([[4., 3.], [6., 3.]])
lu, piv = lu_factor(A)              # packed PA = LU
x = lu_solve((lu, piv), np.array([10., 12.]))
print(x)                            # [1. 2.]
print(np.linalg.det(A))              # -6 = sign(piv) * prod(diag(U))
```

`lu_factor` returns the combined matrix (L below the diagonal, U on and above it) plus the pivot indices; `lu_solve` does the two triangular solves. This is the same path as `np.linalg.solve`, which calls LAPACK's `dgesv` (`dgetrf` for the factorization, `dgetrs` for the solve).

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="PA = LU drawn as shapes: A is a full square, L a lower triangle, U an upper triangle. Below, solving Ax = b takes three steps: permute b, forward substitute L y = P b, then back substitute U x = y. The factorization costs about 2 n cubed over 3; each solve costs about 2 n squared.">
<defs><marker id="d76a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d76b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">PA = LU: factor once, solve many times</text>
<text class="s m" x="60" y="36" text-anchor="middle">A</text>
<rect class="bx" x="25" y="42" width="70" height="70"/>
<path class="gr" d="M25,60 H95 M25,77 H95 M25,94 H95 M43,42 V112 M60,42 V112 M77,42 V112"/>
<text class="mono" x="60" y="84" text-anchor="middle">A</text>
<text x="118" y="82" text-anchor="middle">=</text>
<text class="s m" x="175" y="36" text-anchor="middle">L (unit lower)</text>
<rect class="bx dash" x="140" y="42" width="70" height="70"/>
<path class="bxa" d="M140,112 L140,42 L210,112 Z"/>
<text x="232" y="82" text-anchor="middle">·</text>
<text class="s m" x="285" y="36" text-anchor="middle">U (upper)</text>
<rect class="bx dash" x="250" y="42" width="70" height="70"/>
<path class="bxa" d="M250,42 L320,42 L320,112 Z"/>
<text class="s m" x="400" y="60">P swaps rows</text>
<text class="s m" x="400" y="78">so no pivot is 0</text>
<text class="s mono m" x="400" y="98">2n³/3 flops</text>
<rect class="bxa" x="20" y="146" width="70" height="40" rx="5"/>
<text x="55" y="171" text-anchor="middle">A x = b</text>
<rect class="bx" x="110" y="146" width="96" height="40" rx="5"/>
<text x="158" y="165" text-anchor="middle">L y = P b</text>
<text class="s m" x="158" y="180" text-anchor="middle">forward, n²</text>
<rect class="bx" x="226" y="146" width="96" height="40" rx="5"/>
<text x="274" y="165" text-anchor="middle">U x = y</text>
<text class="s m" x="274" y="180" text-anchor="middle">back, n²</text>
<rect class="bxo" x="342" y="146" width="60" height="40" rx="5"/>
<text x="372" y="171" text-anchor="middle">x</text>
<path class="la" d="M90,166 H108" marker-end="url(#d76b)"/>
<path class="la" d="M206,166 H224" marker-end="url(#d76b)"/>
<path class="la" d="M322,166 H340" marker-end="url(#d76b)"/>
<text class="s m" x="20" y="218">the factorization is the expensive part: O(n³)</text>
<text class="s m" x="20" y="238">each new right-hand side only costs O(n²)</text>
<text class="s ok" x="20" y="258">det A = ± ∏ U_ii, with the sign from P</text>
</svg>
<figcaption>LU turns one O(n³) factorization into two O(n²) triangular solves; pivoting makes it stable.</figcaption>
</figure>

## QR decomposition

### What it is

```
A = QR        Q orthogonal (QᵀQ = I), R upper triangular
```

For an `m×n` matrix with `m ≥ n`: the **economy** (thin) QR has `Q` of size `m×n` and `R` of size `n×n`; the **full** QR has `Q` of size `m×m` and `R` of size `m×n`. If A has full column rank and the diagonal of R is chosen positive, the thin QR is unique.

Three ways to compute it, with different trade-offs:

- **Gram–Schmidt** (`q_j = (a_j − Σ ⟨q_i,a_j⟩q_i)/‖·‖`). Classical Gram–Schmidt loses orthogonality badly; modified Gram–Schmidt (subtract each projection immediately) is much better but still not backward stable in the worst case. Use it to *understand* QR, not to compute it.
- **Householder reflections.** For each column, reflect it onto the span of `e_1`: `H = I − 2vvᵀ/vᵀv` with `v = x − αe_1`, `α = −sign(x_1)‖x‖`. Apply `H` to the trailing block. Backward stable, the default in LAPACK (`dgeqrf`). Cost `2mn² − 2n³/3` flops.
- **Givens rotations.** Zero one entry at a time with a plane rotation. More arithmetic than Householder for dense matrices, but ideal for sparse/banded matrices and easy to parallelize because each rotation touches only two rows.

### Least squares: the reason QR matters

To minimize `‖Ax − b‖₂` for overdetermined A:

```
‖Ax − b‖² = ‖Rx − Qᵀb‖² + ‖(I − QQᵀ)b‖²
```

The second term does not depend on x. So solve `R x = (Qᵀb)_{1:n}` by back substitution.

The alternative, the **normal equations**, multiplies by `Aᵀ`:

```
AᵀA x = Aᵀb        κ(AᵀA) = κ(A)²
```

That squares the condition number. If `κ(A) = 10⁴`, the normal equations see `10⁸` and lose about eight digits. QR works with R, and `κ(R) = κ(A)` for full-rank A, so it keeps the original accuracy. It also avoids forming `AᵀA`, which can cancel catastrophically. Normal equations are still used when A is huge and sparse and a good preconditioner exists; Cholesky of `AᵀA` is also cheap when `AᵀA` is small (n ≪ m).

Two more uses: **column-pivoted QR** (`AP = QR`, with |R11| ≥ |R22| ≥ …) reveals rank from small diagonal entries and gives a cheap alternative to SVD; and the **QR algorithm** for eigenvalues repeatedly factors `A_k = Q_k R_k` and forms `A_{k+1} = R_k Q_k`, which converges to Schur form (topics 77 and 78 pick this up).

### Code

```python
import numpy as np
from scipy.linalg import qr

A = np.array([[1., 2.], [3., 4.], [5., 6.]])
Q, R = qr(A, mode="economic")        # Q: 3x2, R: 2x2 upper
x = np.linalg.solve(R, Q.T @ np.array([1., 2., 3.]))   # least squares
print(Q.T @ Q)                       # identity: orthonormal columns
print(np.linalg.lstsq(A, np.array([1., 2., 3.]), rcond=None)[0])
```

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="QR shapes: a tall A of size m by n equals a tall thin Q of m by n times a small square upper-triangular R of n by n. On the right, a vector b is projected onto the column space of A; the projection is the least-squares fit and the leftover is the residual, perpendicular to the plane. Normal equations square the condition number; QR does not.">
<defs><marker id="d76c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">A = Q R, and what least squares does</text>
<text class="s m" x="60" y="36" text-anchor="middle">A: m×n</text>
<rect class="bx" x="25" y="42" width="60" height="96"/>
<path class="gr" d="M25,66 H85 M25,90 H85 M25,114 H85 M47,42 V138"/>
<text class="mono" x="55" y="94" text-anchor="middle">A</text>
<text x="103" y="94" text-anchor="middle">=</text>
<text class="s m" x="140" y="36" text-anchor="middle">Q: m×n</text>
<rect class="bxa" x="110" y="42" width="60" height="96"/>
<path class="gr" d="M110,66 H170 M110,90 H170 M110,114 H170 M130,42 V138 M150,42 V138"/>
<text class="mono" x="140" y="94" text-anchor="middle">QᵀQ = I</text>
<text x="188" y="94" text-anchor="middle">·</text>
<text class="s m" x="240" y="36" text-anchor="middle">R: n×n</text>
<rect class="bx dash" x="210" y="42" width="60" height="60"/>
<path class="bxa" d="M210,42 L270,42 L270,102 Z"/>
<text class="mono" x="245" y="64" text-anchor="middle">R</text>
<text class="s m" x="210" y="122">upper triangular</text>
<text class="s m" x="210" y="138">m ≥ n, full rank</text>
<text class="h" x="20" y="178">Least squares: project b onto col(A)</text>
<path class="gr" d="M380,260 H470"/><path class="gr" d="M380,260 V175"/>
<path class="ln dash" d="M445,215 L465,201"/>
<path class="la" d="M380,260 L445,215" marker-end="url(#d76c)"/>
<path class="ln" d="M380,260 L425,185" marker-end="url(#d76c)"/>
<text class="s m" x="420" y="178" text-anchor="end">b</text>
<path class="lw" d="M425,185 L445,215" marker-end="url(#d76c)"/>
<text class="s wa" x="448" y="190">r</text>
<path class="gr" d="M438.4,219.6 L433,214 L440.6,208.4"/>
<text class="s ac" x="445" y="240" text-anchor="middle">A x̂</text>
<text class="s m" x="20" y="270">normal equations: κ(AᵀA) = κ(A)²   ← squares the error</text>
<text class="s ok" x="20" y="290">QR: κ(R) = κ(A)                    ← keeps the accuracy</text>
<text class="s m" x="20" y="310">Householder QR: 2mn² − 2n³/3 flops</text>
</svg>
<figcaption>QR splits A into an orthonormal basis and a triangular factor, so least squares becomes a triangular solve without squaring the condition number.</figcaption>
</figure>

## Cholesky decomposition

### What it is

For symmetric positive definite (SPD) A:

```
A = L Lᵀ         L lower triangular, positive diagonal
```

This is the LU of a symmetric matrix with U = Lᵀ, and it exists iff A is SPD. The factor is unique when the diagonal is required positive. The **LDLᵀ** form (`A = L D Lᵀ`, L unit lower, D diagonal) is the square-root-free version; Bunch–Kaufman extends it to symmetric indefinite matrices with pivoting.

The algorithm is short:

```
for j in range(n):
    l_jj = sqrt(a_jj - Σ_{k<j} l_jk²)
    for i > j:
        l_ij = (a_ij - Σ_{k<j} l_ik l_jk) / l_jj
```

Cost: `n³/3` flops (`n³/6` multiplications + `n³/6` additions), exactly half of LU, because symmetry halves the work. The triangular solve afterwards is `2n²`.

### Why it is the default for SPD

- **No pivoting needed.** Cholesky is numerically stable without pivoting (Higham 2002, ch. 10); the growth factor is not an issue. LU needs pivoting even for symmetric A unless you use Bunch–Kaufman.
- **It proves definiteness.** If A is not SPD, a diagonal entry goes negative and the square root fails. NumPy raises `LinAlgError: Matrix is not positive definite`; that is information, not just an error.
- **It gives a generalized determinant for free:** `det(A) = ∏ L_ii²`, so `log det A = 2 Σ log L_ii` with no overflow.
- **It is a matrix square root:** `L` is the triangular factor with `L Lᵀ = A`. That is exactly what you need to sample a Gaussian and to whiten one.

For positive *semi*definite A the factorization exists with zero diagonal entries, but it is not unique; pivoted Cholesky (`LAPACK dpstrf`) makes it rank-revealing and is what to use for degenerate covariances.

### Where it shows up

- Solving SPD systems (finite elements, interior-point methods, Kalman filters).
- Least squares through the normal equations when n is small.
- Gaussian processes (next sections): every training and prediction step is a Cholesky solve.
- Sampling and whitening multivariate normals.
- Preconditioning conjugate gradient: incomplete Cholesky keeps only the sparsity pattern of A and is a classic SPD preconditioner.
- Unscented Kalman filters: the columns of L give the sigma points.

### Code

```python
import numpy as np
from scipy.linalg import cho_factor, cho_solve

A = np.array([[4., 2.], [2., 2.]])
c = cho_factor(A)                    # (L, lower=True)
x = cho_solve(c, np.array([1., 2.]))
print(c[0])                          # [[2. 0.], [1. 1.]]
print(np.allclose(A, c[0] @ c[0].T))  # True
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Cholesky shapes: the symmetric square A equals the lower triangle L times its transpose, which is an upper triangle. A cost bar chart compares LU at about 2 n cubed over 3, Cholesky at n cubed over 3, and a triangular solve at 2 n squared. Cholesky needs no pivoting and is stable.">
<text class="h" x="20" y="20">Cholesky: half the work of LU, no pivoting</text>
<text class="s m" x="60" y="36" text-anchor="middle">A = Aᵀ</text>
<rect class="bx" x="25" y="42" width="70" height="70"/>
<path class="gr" d="M25,60 H95 M25,77 H95 M25,94 H95 M43,42 V112 M60,42 V112 M77,42 V112"/>
<text class="mono" x="60" y="84" text-anchor="middle">A</text>
<text x="118" y="82" text-anchor="middle">=</text>
<rect class="bx dash" x="140" y="42" width="70" height="70"/>
<path class="bxa" d="M140,112 L140,42 L210,112 Z"/>
<text class="mono" x="162" y="100" text-anchor="middle">L</text>
<text x="232" y="82" text-anchor="middle">·</text>
<rect class="bx dash" x="250" y="42" width="70" height="70"/>
<path class="bxa" d="M250,42 L320,42 L320,112 Z"/>
<text class="mono" x="300" y="62" text-anchor="middle">Lᵀ</text>
<text class="s ok" x="345" y="62">only for SPD</text>
<text class="s ok" x="345" y="80">stable, no pivots</text>
<text class="s m" x="345" y="98">n³/3 flops</text>
<text x="20" y="150">LU</text>
<rect class="bxw" x="175" y="138" width="240" height="16"/>
<text class="s mono wa" x="423" y="150">2n³/3</text>
<text x="20" y="182">Cholesky</text>
<rect class="bxo" x="175" y="170" width="120" height="16"/>
<text class="s mono ok" x="303" y="182">n³/3</text>
<text x="20" y="214">triangular solve</text>
<rect class="bxa" x="175" y="202" width="40" height="16"/>
<text class="s mono" x="223" y="214">2n² per right-hand side</text>
<text class="s m" x="20" y="240">L is A's matrix square root: sampling and GPs use it.</text>
</svg>
<figcaption>For SPD matrices, Cholesky halves LU's flops, needs no pivoting, and hands you a triangular square root.</figcaption>
</figure>

## Sampling multivariate Gaussian

Goal: draw `x ~ N(μ, Σ)`. The affine property of Gaussians does all the work: if `z ~ N(0, I)` and `x = μ + A z`, then

```
E[x] = μ,      Cov(x) = A Cov(z) Aᵀ = A Aᵀ
```

So any A with `AAᵀ = Σ` works. Three choices:

- **Cholesky** `A = L` (from `Σ = LLᵀ`): cheapest (`n³/3`), triangular, and exists for every SPD Σ.
- **Eigen / symmetric square root** `A = UΛ^{1/2}`: also works for singular Σ (drop zero eigenvalues), and the columns are the principal axes. More expensive (`O(n³)` with larger constants, iterative for the eigendecomposition).
- **SVD** `A = UΣ^{1/2}`: same idea, general purpose. NumPy's `multivariate_normal` checks the singular values of the covariance, i.e. it works through an SVD internally.

Cholesky is the usual default (the multivariate-normal Wikipedia page: "When Σ is positive-definite, the Cholesky decomposition is typically used because it is widely available, computationally efficient, and well known"). Per sample the cost is `O(n²)` (one matrix–vector product); the `O(n³)` factor is paid once.

### The log-density is a triangular solve too

```
log p(x) = −½ [ n log 2π + log det Σ + (x−μ)ᵀ Σ⁻¹ (x−μ) ]
         = −½ [ n log 2π + 2 Σ_i log L_ii + ‖L⁻¹(x−μ)‖² ]
```

Both scary terms become cheap: `log det Σ = 2 Σ log L_ii`, and the Mahalanobis term is the norm of a forward solve. No inverse, no determinant of a big matrix, no overflow when n is large. This is exactly the formula GP libraries use for the marginal likelihood.

Degenerate Σ: if it is only positive semidefinite, use pivoted Cholesky, an eigendecomposition with zero eigenvalues dropped, or add jitter `Σ + εI`. `scipy.stats.multivariate_normal` has `allow_singular=True` for this case; NumPy warns unless you pass `check_valid="ignore"`.

```python
rng = np.random.default_rng(0)
mu, S = np.zeros(2), np.array([[4., 2.], [2., 2.]])
L = np.linalg.cholesky(S)                 # S = L Lᵀ
z = rng.normal(size=(2, 10_000))
x = mu + L @ z                           # 10k samples, covariance ≈ S

def logpdf(x, mu, L):
    d = np.linalg.solve(L, x - mu)
    return -0.5 * (len(mu) * np.log(2 * np.pi)
                   + 2 * np.log(np.diag(L)).sum() + d @ d)
```

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Left: the unit circle of standard normal points z. Right: the same points after multiplying by L = [[2, 0], [1, 1]], which gives an ellipse tilted up and to the right. The three marked vectors show how each direction is stretched. Since L L transpose equals Sigma, the ellipse is the covariance contour of x.">
<defs><marker id="d76d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d76e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">z ~ N(0, I)</text>
<text class="h" x="350" y="22" text-anchor="middle">x = μ + L z</text>
<path class="gr" d="M60,120 H180 M120,60 V180"/>
<path class="ln" d="M162.0,120.0 161.6,114.5 160.6,109.1 158.8,103.9 156.4,99.0 153.3,94.4 149.7,90.3 145.6,86.7 141.0,83.6 136.1,81.2 130.9,79.4 125.5,78.4 120.0,78.0 114.5,78.4 109.1,79.4 103.9,81.2 99.0,83.6 94.4,86.7 90.3,90.3 86.7,94.4 83.6,99.0 81.2,103.9 79.4,109.1 78.4,114.5 78.0,120.0 78.4,125.5 79.4,130.9 81.2,136.1 83.6,141.0 86.7,145.6 90.3,149.7 94.4,153.3 99.0,156.4 103.9,158.8 109.1,160.6 114.5,161.6 120.0,162.0 125.5,161.6 130.9,160.6 136.1,158.8 141.0,156.4 145.6,153.3 149.7,149.7 153.3,145.6 156.4,141.0 158.8,136.1 160.6,130.9 161.6,125.5 162.0,120.0"/>
<path class="ln" d="M120,120 L162,120" marker-end="url(#d76d)"/>
<path class="ln" d="M120,120 L141,83.6" marker-end="url(#d76d)"/>
<path class="ln" d="M120,120 L99,83.6" marker-end="url(#d76d)"/>
<text class="s m" x="120" y="200" text-anchor="middle">unit variance in every direction</text>
<path class="gr" d="M290,120 H470 M350,60 V180"/>
<path class="la" d="M434.0,78.0 433.3,72.9 431.1,68.6 427.6,65.1 422.7,62.6 416.6,61.1 409.4,60.6 401.1,61.1 392.0,62.6 382.1,65.1 371.7,68.6 361.0,72.9 350.0,78.0 339.0,83.8 328.3,90.3 317.9,97.3 308.0,104.6 298.9,112.2 290.6,120.0 283.4,127.8 277.3,135.4 272.4,142.7 268.9,149.7 266.7,156.2 266.0,162.0 266.7,167.1 268.9,171.4 272.4,174.9 277.3,177.4 283.4,178.9 290.6,179.4 298.9,178.9 308.0,177.4 317.9,174.9 328.3,171.4 339.0,167.1 350.0,162.0 361.0,156.2 371.7,149.7 382.1,142.7 392.0,135.4 401.1,127.8 409.4,120.0 416.6,112.2 422.7,104.6 427.6,97.3 431.1,90.3 433.3,83.8 434.0,78.0"/>
<path class="la" d="M350,120 L434,78" marker-end="url(#d76e)"/>
<path class="la" d="M350,120 L392,62.6" marker-end="url(#d76e)"/>
<path class="la" d="M350,120 L308,104.6" marker-end="url(#d76e)"/>
<text class="s m" x="350" y="200" text-anchor="middle">stretched and tilted</text>
<text class="s mono m" x="240" y="224" text-anchor="middle">L = [[2, 0], [1, 1]]   →   Cov = L Lᵀ = [[4, 2], [2, 2]]</text>
</svg>
<figcaption>Multiplying standard normal points by the Cholesky factor turns the unit circle into the covariance ellipse; the triangular L keeps the first coordinate's ordering.</figcaption>
</figure>

## Gaussian process prediction

A Gaussian process is a distribution over functions such that every finite set of values `f(x₁),…,f(xₙ)` is multivariate Gaussian with mean `m(x)` and covariance `k(x_i, x_j)`. The kernel k must be positive definite, which makes the Gram matrix K SPD for distinct inputs - and that is exactly Cholesky's precondition.

**Regression model.** With `y = f(X) + ε`, `ε ~ N(0, σ_n²I)`:

```
y | X ~ N( m(X),  K_y ),      K_y = K(X, X) + σ_n² I
```

**Prediction at x\*** comes from the joint Gaussian of `(y, f*)` and the conditional formula:

```
mean(f*) = m* + k*ᵀ K_y⁻¹ (y − m)
var(f*)  = k** − k*ᵀ K_y⁻¹ k*
```

Both formulas contain `K_y⁻¹`, and that is a trap. The Cholesky implementation never forms it (Rasmussen & Williams 2006, Algorithm 2.1):

```
L  = chol(K_y)                         # O(n³), n = number of training points
α  = Lᵀ \ (L \ (y − m))                 # two triangular solves, O(n²)
mean(f*) = m* + k*ᵀ α                   # one dot product per test point
v  = L \ k*                            # O(n²)
var(f*) = k** − vᵀ v                    # O(n²)
log p(y) = −½ (y−m)ᵀ α − Σ log L_ii − n/2 log 2π     # marginal likelihood
```

Why not invert: forming `K_y⁻¹` costs about `2n³` extra flops and adds rounding error; solving with L costs `2n²`. The log determinant is again `2 Σ log L_ii`. Hyperparameters (length scale, noise) are chosen by maximizing the marginal likelihood; its gradient also needs `K_y⁻¹`, obtained by the same solves.

**Costs and limits.** Training `O(n³)` time and `O(n²)` memory; each prediction `O(n²)`. That cubic is why GP libraries offer sparse/inducing-point approximations (many small Cholesky factors instead of one big one), are limited to roughly ten thousand points on a laptop, and why GPyTorch and scikit-learn both build on Cholesky.

**Numerical practice.** K can be nearly singular (duplicate inputs, short length scale). Add jitter `K + (σ_n² + 10⁻⁶)I`; prefer `cho_factor`/`cho_solve` over `inv`; for sequential data update the Cholesky factor with rank-one updates instead of refactoring. For classification, where the likelihood is not Gaussian, the Laplace approximation ends in a Newton step whose Hessian is `K⁻¹ + diagonal`, so Cholesky again.

```python
import numpy as np
def gp_predict(X, y, xs, length=0.7, noise=0.1):
    k = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None, :]) / length) ** 2)
    K = k(X, X) + noise ** 2 * np.eye(len(X))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    Ks = k(xs, X)
    mean = Ks @ alpha
    v = np.linalg.solve(L, Ks.T)
    var = 1 - np.sum(v ** 2, axis=0)
    return mean, np.sqrt(np.maximum(var, 0))
```

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A one-dimensional Gaussian process posterior. Five data points sit near a wavy mean curve. A dashed band shows plus or minus two standard deviations: it is narrow at the data and wide between and beyond them. The mean and band were computed by a Cholesky solve of the kernel matrix.">
<path class="gr" d="M55,35 V205 H445"/>
<text class="s m" x="50" y="124" text-anchor="end">0</text>
<text class="s m" x="50" y="58" text-anchor="end">2</text>
<text class="s m" x="50" y="190" text-anchor="end">−2</text>
<text class="s m" x="55" y="220" text-anchor="middle">0</text>
<text class="s m" x="250" y="220" text-anchor="middle">3</text>
<text class="s m" x="445" y="220" text-anchor="middle">6</text>
<text class="s m" x="445" y="240" text-anchor="end">input x</text>
<path class="la dash" d="M55.0,44.9 59.9,46.4 64.8,48.6 69.6,51.6 74.5,55.5 79.4,60.2 84.2,65.8 89.1,71.9 94.0,78.2 98.9,83.5 103.8,85.1 108.6,84.3 113.5,83.6 118.4,83.9 123.2,85.2 128.1,87.7 133.0,91.3 137.9,95.7 142.8,100.8 147.6,106.3 152.5,111.9 157.4,117.3 162.2,121.9 167.1,125.3 172.0,126.1 176.9,123.6 181.8,119.2 186.6,114.1 191.5,109.1 196.4,104.5 201.2,100.8 206.1,98.0 211.0,96.3 215.9,95.6 220.8,95.2 225.6,93.7 230.5,90.2 235.4,86.3 240.2,82.8 245.1,80.4 250.0,79.1 254.9,79.3 259.8,80.8 264.6,83.7 269.5,87.9 274.4,93.2 279.2,99.5 284.1,106.6 289.0,114.1 293.9,121.8 298.8,129.2 303.6,135.7 308.5,139.3 313.4,137.3 318.2,132.4 323.1,126.3 328.0,119.9 332.9,113.6 337.8,107.5 342.6,101.9 347.5,97.1 352.4,93.2 357.2,90.3 362.1,88.5 367.0,87.9 371.9,88.4 376.8,90.0 381.6,92.4 386.5,95.4 391.4,97.5 396.2,95.2 401.1,89.4 406.0,83.1 410.9,77.0 415.8,71.5 420.6,66.7 425.5,62.6 430.4,59.1 435.2,56.4 440.1,54.3 445.0,52.8"/>
<path class="la dash" d="M55.0,147.0 59.9,141.1 64.8,134.9 69.6,128.4 74.5,121.9 79.4,115.4 84.2,109.3 89.1,103.7 94.0,99.3 98.9,97.2 103.8,100.1 108.6,106.6 113.5,114.1 118.4,121.5 123.2,128.5 128.1,134.7 133.0,139.9 137.9,143.9 142.8,146.5 147.6,147.8 152.5,147.7 157.4,146.3 162.2,143.9 167.1,141.1 172.0,139.1 176.9,138.5 181.8,138.5 186.6,137.8 191.5,136.0 196.4,133.1 201.2,129.2 206.1,124.4 211.0,119.0 215.9,113.6 220.8,109.1 225.6,107.2 230.5,108.8 235.4,112.6 240.2,117.7 245.1,123.6 250.0,129.8 254.9,136.0 259.8,141.9 264.6,147.3 269.5,151.9 274.4,155.5 279.2,158.0 284.1,159.3 289.0,159.3 293.9,158.2 298.8,156.0 303.6,153.4 308.5,152.3 313.4,155.1 318.2,159.5 323.1,163.5 328.0,166.5 332.9,168.3 337.8,168.8 342.6,168.0 347.5,165.9 352.4,162.5 357.2,158.0 362.1,152.5 367.0,146.1 371.9,139.1 376.8,131.7 381.6,124.0 386.5,116.7 391.4,111.2 396.2,111.0 401.1,115.1 406.0,120.6 410.9,126.6 415.8,132.8 420.6,138.9 425.5,144.7 430.4,150.3 435.2,155.4 440.1,160.0 445.0,164.2"/>
<path class="lo" d="M55.0,96.0 59.9,93.8 64.8,91.8 69.6,90.0 74.5,88.7 79.4,87.8 84.2,87.5 89.1,87.8 94.0,88.7 98.9,90.3 103.8,92.6 108.6,95.4 113.5,98.8 118.4,102.7 123.2,106.9 128.1,111.2 133.0,115.6 137.9,119.8 142.8,123.7 147.6,127.0 152.5,129.8 157.4,131.8 162.2,132.9 167.1,133.2 172.0,132.6 176.9,131.1 181.8,128.8 186.6,125.9 191.5,122.5 196.4,118.8 201.2,115.0 206.1,111.2 211.0,107.7 215.9,104.6 220.8,102.1 225.6,100.4 230.5,99.5 235.4,99.5 240.2,100.3 245.1,102.0 250.0,104.5 254.9,107.6 259.8,111.4 264.6,115.5 269.5,119.9 274.4,124.4 279.2,128.8 284.1,132.9 289.0,136.7 293.9,140.0 298.8,142.6 303.6,144.6 308.5,145.8 313.4,146.2 318.2,145.9 323.1,144.9 328.0,143.2 332.9,140.9 337.8,138.1 342.6,135.0 347.5,131.5 352.4,127.8 357.2,124.1 362.1,120.5 367.0,117.0 371.9,113.7 376.8,110.8 381.6,108.2 386.5,106.1 391.4,104.4 396.2,103.1 401.1,102.3 406.0,101.8 410.9,101.8 415.8,102.2 420.6,102.8 425.5,103.6 430.4,104.7 435.2,105.9 440.1,107.2 445.0,108.5"/>
<circle class="fa" cx="100.5" cy="90.6" r="4"/>
<circle class="fa" cx="172.0" cy="133.1" r="4"/>
<circle class="fa" cx="224.0" cy="100.4" r="4"/>
<circle class="fa" cx="308.5" cy="146.2" r="4"/>
<circle class="fa" cx="393.0" cy="103.7" r="4"/>
<text class="s ok" x="60" y="30">mean</text>
<text class="s ac" x="120" y="30">± 2σ</text>
<text class="s m" x="176" y="30">data</text>
<circle class="fa" cx="168" cy="26" r="4"/>
</svg>
<figcaption>The Cholesky solve gives both the mean curve and the uncertainty band: narrow where data is, wide where it is not.</figcaption>
</figure>

## Jordan Form & Operator Decompositions (L2)

### What it is

Not every matrix is diagonalizable. `A = [[1,1],[0,1]]` has the single eigenvalue 1 with a one-dimensional eigenspace, so there is no basis of eigenvectors. The Jordan form is the next best thing:

```
J = P⁻¹ A P,      J = blockdiag( J₁(λ₁), …, J_p(λ_p) ),      J_k(λ) = λI + N
```

where N has ones on the superdiagonal and is nilpotent (`N^k = 0`). Over ℂ every square matrix has one, unique up to the order of the blocks. The **generalized eigenvectors** are a chain: `(A − λI)p_j = p_{j−1}`, with `p_1` an ordinary eigenvector and `p_b` killed by `(A − λI)^b`. The sizes of the blocks are read from the nullities (ranks of `(A − λI)^k`). A is diagonalizable iff every block is 1×1, iff geometric multiplicity = algebraic multiplicity for every eigenvalue. For real A the real Jordan form replaces complex pairs by 2×2 blocks `[[a, −b], [b, a]]`.

### Why it matters in theory

Powers and exponentials decouple per block:

```
A^m = P J^m P⁻¹,     J_k(λ)^m = Σ_{i=0}^{min(m,k−1)} C(m,i) λ^{m−i} N^i
e^{At} = P e^{Jt} P⁻¹,   e^{J_k(λ)t} = e^{λt} (I + Nt + N²t²/2! + … + N^{k−1}t^{k−1}/(k−1)!)
```

The nilpotent part is where the polynomial factors `t e^{λt}` come from - the reason a defective system has solutions that grow polynomially even when Re λ < 0. Example: `A = [[1,1],[0,1]]` gives `e^{At} = [[e^t, t e^t], [0, e^t]]`. This is the theory behind linear ODEs, difference equations, Markov chains and control systems.

### Why it is never computed numerically

The Jordan form is **discontinuous** in the matrix entries. Wikipedia's example:

```
A(ε) = [[1, 1], [ε, 1]]
ε = 0:  one 2×2 Jordan block J₂(1)
ε > 0:  eigenvalues 1 ± √ε, diagonalizable
```

An arbitrarily small perturbation (`ε = 10⁻¹⁶`) changes the block structure completely. The transforming matrix P becomes infinitely ill-conditioned as ε → 0, and rounding makes it impossible to decide whether two eigenvalues are truly equal. Golub & Van Loan (§7.6) and Demmel (1997, §4.4) both say the same thing: do not compute it.

The stable replacement is the **Schur decomposition**:

```
A = Q T Q*,      Q unitary, T upper triangular (real: quasi-triangular with 2×2 blocks)
```

T is computed by the QR algorithm in `O(n³)` and is backward stable. The diagonal of T holds the eigenvalues. If A is **normal** (`AA* = A*A`), T is diagonal - that is the spectral theorem, and for symmetric A it is `A = QΛQᵀ` with real eigenvalues and orthonormal eigenvectors. The Jordan form is the conceptual extreme (perfectly simple J, arbitrarily bad P); the Schur form is the numerical compromise (slightly less simple T, perfectly conditioned Q).

### Operator decompositions

For linear operators on inner-product spaces the same family reappears:

- **Spectral theorem.** A normal operator diagonalizes in an orthonormal basis; a self-adjoint one has real eigenvalues; a positive one has positive eigenvalues. This is the infinite-dimensional version of the symmetric eigendecomposition.
- **SVD** `A = UΣVᵀ` for any bounded operator (compact operators have a discrete singular-value expansion). It is the decomposition that survives non-squareness and discontinuity: singular values are continuous in A.
- **Polar decomposition** `A = UP` with U unitary and P positive semidefinite - the operator version of "rotate times stretch", read off the SVD.
- **Schur** is what numerical libraries actually return; **Jordan** explains what the eigenvalues mean when you need exact statements.

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="Left: a Jordan matrix J with a two-by-two block for lambda and a one-by-one block for mu, so lambda and 1 sit above the diagonal. Right: an upper-triangular Schur matrix T with the eigenvalues on the diagonal and a unitary Q. Below: for A(epsilon) = [[1,1],[epsilon,1]], at epsilon = 0 the matrix has one Jordan block, and for any epsilon greater than 0 it becomes diagonal with eigenvalues 1 plus or minus the square root of epsilon, so the Jordan structure is discontinuous.">
<defs><marker id="d76f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Jordan J vs Schur T</text>
<rect class="bx" x="40" y="44" width="100" height="100"/>
<path class="gr" d="M40,77.3 H140 M40,110.7 H140 M73.3,44 V144 M106.7,44 V144"/>
<text class="mono" x="56.7" y="68" text-anchor="middle">λ</text>
<text class="mono" x="90" y="68" text-anchor="middle">1</text>
<text class="mono" x="90" y="101" text-anchor="middle">λ</text>
<text class="mono" x="123.3" y="134" text-anchor="middle">μ</text>
<text class="s m" x="90" y="162" text-anchor="middle">J = P⁻¹ A P</text>
<text class="s m" x="90" y="180" text-anchor="middle">block diagonal</text>
<rect class="bx" x="240" y="44" width="100" height="100"/>
<path class="gr" d="M240,77.3 H340 M240,110.7 H340 M273.3,44 V144 M306.7,44 V144"/>
<text class="mono" x="256.7" y="68" text-anchor="middle">λ₁</text>
<text class="mono" x="290" y="68" text-anchor="middle">*</text>
<text class="mono m" x="256.7" y="101" text-anchor="middle">0</text>
<text class="mono" x="290" y="101" text-anchor="middle">λ₂</text>
<text class="mono" x="323.3" y="101" text-anchor="middle">*</text>
<text class="mono m" x="256.7" y="134" text-anchor="middle">0</text>
<text class="mono m" x="290" y="134" text-anchor="middle">0</text>
<text class="mono" x="323.3" y="134" text-anchor="middle">λ₃</text>
<text class="s m" x="290" y="162" text-anchor="middle">T = Q* A Q</text>
<text class="s m" x="290" y="180" text-anchor="middle">upper triangular, Q unitary</text>
<text class="h" x="20" y="208">The discontinuity, A(ε) = [[1, 1], [ε, 1]]</text>
<text class="s m" x="87" y="220" text-anchor="middle">ε = 0: one block</text>
<rect class="bx" x="60" y="226" width="54" height="54"/>
<path class="gr" d="M60,253 H114 M87,226 V280"/>
<text class="mono" x="73.5" y="247" text-anchor="middle">1</text>
<text class="mono" x="100.5" y="247" text-anchor="middle">1</text>
<text class="mono" x="73.5" y="274" text-anchor="middle">0</text>
<text class="mono" x="100.5" y="274" text-anchor="middle">1</text>
<path class="ln" d="M124,253 H292" marker-end="url(#d76f)"/>
<text class="s m" x="208" y="244" text-anchor="middle">perturb</text>
<text class="s m" x="327" y="220" text-anchor="middle">ε &gt; 0: diagonal</text>
<rect class="bx" x="300" y="226" width="54" height="54"/>
<path class="gr" d="M300,253 H354 M327,226 V280"/>
<text class="mono" x="313.5" y="247" text-anchor="middle">1+√ε</text>
<text class="mono" x="340.5" y="247" text-anchor="middle">0</text>
<text class="mono" x="313.5" y="274" text-anchor="middle">0</text>
<text class="mono" x="340.5" y="274" text-anchor="middle">1−√ε</text>
<text class="s m" x="20" y="316">Any ε &gt; 0 splits it: discontinuous, so we use Schur.</text>
</svg>
<figcaption>The Jordan form is exact and fragile; the Schur form keeps the eigenvalues but uses a unitary (perfectly conditioned) basis.</figcaption>
</figure>

## Sources

Fetched and read for this note (2026-12-21):

- Wikipedia: [LU decomposition](https://en.wikipedia.org/wiki/LU_decomposition), [QR decomposition](https://en.wikipedia.org/wiki/QR_decomposition), [Cholesky decomposition](https://en.wikipedia.org/wiki/Cholesky_decomposition), [Multivariate normal distribution](https://en.wikipedia.org/wiki/Multivariate_normal_distribution), [Gaussian process](https://en.wikipedia.org/wiki/Gaussian_process), [Jordan normal form](https://en.wikipedia.org/wiki/Jordan_normal_form), [Schur decomposition](https://en.wikipedia.org/wiki/Schur_decomposition), [Matrix decomposition](https://en.wikipedia.org/wiki/Matrix_decomposition), [Matrix exponential](https://en.wikipedia.org/wiki/Matrix_exponential), [Triangular matrix](https://en.wikipedia.org/wiki/Triangular_matrix), [Whitening transformation](https://en.wikipedia.org/wiki/Whitening_transformation), [Gaussian elimination](https://en.wikipedia.org/wiki/Gaussian_elimination), [Gram–Schmidt process](https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process), [Square root of a matrix](https://en.wikipedia.org/wiki/Square_root_of_a_matrix), [Diagonalizable matrix](https://en.wikipedia.org/wiki/Diagonalizable_matrix), [Pivot element](https://en.wikipedia.org/wiki/Pivot_element), [Sparse matrix](https://en.wikipedia.org/wiki/Sparse_matrix)
- SciPy docs: [lu_factor](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_factor.html), [cho_factor](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_factor.html), [qr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.qr.html), [multivariate_normal](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html)
- NumPy docs: [multivariate_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.multivariate_normal.html), [cholesky](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html)
- Eigen docs: [Catalogue of dense decompositions](https://eigen.tuxfamily.org/dox/group__TopicLinearAlgebraDecompositions.html), [PartialPivLU](https://eigen.tuxfamily.org/dox/classEigen_1_1PartialPivLU.html)
- scikit-learn: [GaussianProcessRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html)

Books, cited by section:

- Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins University Press. §3.2 LU, §3.3 pivoting, §4.2 Cholesky, §5.2 Householder QR, §7.6 Jordan form.
- Trefethen, L. N., & Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Lectures 7 (QR), 11–12 (least squares), 20–23 (LU, pivoting, Cholesky), 31 (Householder).
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM. Ch. 9 (LU), 10 (Cholesky).
- Higham, N. J. (1996). "The Seven Sins of Numerical Linear Algebra." *SIAM Review* 38(2), 258–268.
- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. Ch. 2 (Algorithm 2.1), Ch. 4 (numerics).
- Horn, R. A., & Johnson, C. R. (1985). *Matrix Analysis*. Cambridge University Press. §2.5 spectral theorem, §3.1 Jordan form.
- Demmel, J. W. (1997). *Applied Numerical Linear Algebra*. SIAM. §4.4 eigenvalue problems and Schur form.
- Moler, C., & Van Loan, C. (2003). "Nineteen dubious ways to compute the exponential of a matrix, twenty-five years later." *SIAM Review* 45(1), 3–49.
- Golub, G. H., & Wilkinson, J. H. (1976). "Ill-conditioned eigensystems and the computation of the Jordan canonical form." *SIAM Review* 18(4), 578–619.
- Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.). SIAM. Routines `dgetrf`/`dgetrs`, `dgeqrf`, `dpotrf`/`dpotrs`, `dpstrf`.
