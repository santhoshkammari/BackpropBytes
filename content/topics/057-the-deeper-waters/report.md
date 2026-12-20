# 057 — The Deeper Waters

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Under `spsolve` sits a choice: factor the matrix, or project onto a subspace. The projection methods are the deeper waters. Every one of them builds the same Krylov subspace `K_m(A, r₀) = span{r₀, A r₀, …, Aᵐ⁻¹ r₀}` and differs only in which polynomial of A it picks: FOM makes the residual orthogonal (Galerkin), GMRES minimizes ‖r‖₂, CG minimizes the A-norm of the error for SPD A, MINRES minimizes ‖r‖₂ for symmetric A, BiCGSTAB keeps a short recurrence for general A. Arnoldi orthogonalizes against all previous vectors (upper Hessenberg H_m, memory O(mn), work ~½m²n per step); for symmetric A, H_m is tridiagonal and the recurrence is 3-term, so Lanczos, CG and MINRES need constant memory. The price of every method is set by the spectrum: steepest descent needs O(κ) iterations, CG O(√κ), GMRES has no general bound but likes eigenvalues clustered away from 0. Preconditioning (Jacobi, ILU, SPAI, AMG) changes the spectrum; multigrid kills the error by scale; sparse direct solvers fight fill-in instead, and `nnz(L+U)` can be tens of times `nnz(A)`. Eigenvalue problems reuse the same basis: Ritz values of H_m, with shift-invert to bring interior eigenvalues to the edge. Measured on the 60×60 2-D Poisson system (n = 3600, κ = 1507): CG 87 iterations, GMRES(20) 477, GMRES with ILU 33, and SuperLU fill 432,118 (natural order) vs 108,430 (minimum degree) from 17,760 nonzeros.

<figure class="dg">
<svg viewBox="0 0 500 266" role="img" aria-label="The Krylov family. From the subspace K m of A and r0, Arnoldi builds an upper Hessenberg H for general A and leads to FOM and GMRES; Lanczos builds a tridiagonal H for symmetric A and leads to CG for SPD A and MINRES; bi-Lanczos uses A and its transpose and leads to BiCG and BiCGSTAB.">
<rect class="bxa" x="130" y="10" width="240" height="46" rx="6"/>
<text class="mono" x="250" y="29" text-anchor="middle">K_m(A, r₀)</text>
<text class="s" x="250" y="46" text-anchor="middle">span{r₀, A r₀, …, Aᵐ⁻¹r₀}</text>
<path class="ln" d="M250,56 V66 M90,66 H410 M90,66 V72 M250,66 V72 M410,66 V72"/>
<rect class="bx" x="15" y="72" width="150" height="50" rx="5"/>
<text class="h" x="90" y="90" text-anchor="middle">Arnoldi</text>
<text class="s" x="90" y="106" text-anchor="middle">A general, H Hessenberg</text>
<rect class="bx" x="175" y="72" width="150" height="50" rx="5"/>
<text class="h" x="250" y="90" text-anchor="middle">Lanczos</text>
<text class="s" x="250" y="106" text-anchor="middle">A = Aᵀ, H tridiagonal</text>
<rect class="bx" x="335" y="72" width="150" height="50" rx="5"/>
<text class="h" x="410" y="90" text-anchor="middle">Bi-Lanczos</text>
<text class="s" x="410" y="106" text-anchor="middle">A and Aᵀ</text>
<path class="ln" d="M90,122 V130 M90,130 H50 M90,130 H130 M50,130 V140 M130,130 V140"/>
<path class="ln" d="M250,122 V130 M250,130 H210 M250,130 H290 M210,130 V140 M290,130 V140"/>
<path class="ln" d="M410,122 V130 M410,130 H370 M410,130 H450 M370,130 V140 M450,130 V140"/>
<rect class="bx" x="10" y="140" width="80" height="44" rx="5"/>
<text class="h" x="50" y="158" text-anchor="middle">FOM</text>
<text class="s" x="50" y="174" text-anchor="middle">Galerkin</text>
<rect class="bx" x="90" y="140" width="80" height="44" rx="5"/>
<text class="h" x="130" y="158" text-anchor="middle">GMRES</text>
<text class="s" x="130" y="174" text-anchor="middle">min ‖r‖₂</text>
<rect class="bx" x="170" y="140" width="80" height="44" rx="5"/>
<text class="h" x="210" y="158" text-anchor="middle">CG</text>
<text class="s" x="210" y="174" text-anchor="middle">min ‖e‖_A</text>
<rect class="bx" x="250" y="140" width="80" height="44" rx="5"/>
<text class="h" x="290" y="158" text-anchor="middle">MINRES</text>
<text class="s" x="290" y="174" text-anchor="middle">min ‖r‖₂</text>
<rect class="bx" x="330" y="140" width="80" height="44" rx="5"/>
<text class="h" x="370" y="158" text-anchor="middle">BiCG</text>
<text class="s" x="370" y="174" text-anchor="middle">needs Aᵀ</text>
<rect class="bx" x="410" y="140" width="80" height="44" rx="5"/>
<text class="h" x="450" y="158" text-anchor="middle">BiCGSTAB</text>
<text class="s" x="450" y="174" text-anchor="middle">no Aᵀ</text>
<text class="s" x="250" y="210" text-anchor="middle">symmetric A: 3-term recurrence, constant memory</text>
<text class="s" x="250" y="228" text-anchor="middle">general A: orthogonalise against all m vectors, memory O(mn)</text>
<text class="s m" x="250" y="252" text-anchor="middle">eigenvalues: Ritz values of H_m, same basis → ARPACK</text>
</svg>
<figcaption>One subspace, five methods: the shape of H (Hessenberg or tridiagonal) decides the recurrence, and the recurrence decides the memory.</figcaption>
</figure>

## 1. The one idea: project, do not invert

`Ax = b` with A of size n. Given `x₀` and `r₀ = b - A x₀`, a Krylov method looks for `x_m = x₀ + z_m` with `z_m ∈ K_m(A, r₀)`. Write `z_m = V_m y_m` for an orthonormal basis V_m. Then the residual is

`r_m = b - A(x₀ + V_m y_m) = r₀ - A V_m y_m`.

Every method is a rule for choosing y_m, and every rule is a polynomial condition. Since `K_m = {p(A) r₀ : deg p < m}`, the residual of any method has the form

`r_m = p_m(A) r₀`,  `p_m(0) = 1`,  `deg p_m ≤ m`.

The three classic choices:

- **FOM** (full orthogonalization): `V_mᵀ r_m = 0`, a Galerkin condition. With the Arnoldi relation this is `H_m y_m = ‖r₀‖₂ e₁`.
- **GMRES**: minimize `‖r_m‖₂`. That is `min_y ‖β e₁ - H̃_m y‖₂`, a least-squares problem with `H̃_m` the (m+1)×m Hessenberg matrix.
- **CG**: for SPD A, minimize the A-norm of the error `‖e_m‖_A = (e_mᵀ A e_m)^½`, which is the same as minimizing the quadratic `f(x) = ½xᵀAx - bᵀx`.

That is the whole field in one frame: **pick a polynomial that is 1 at 0 and small on the spectrum**. CG picks the best polynomial in the A-norm, GMRES picks the best in the 2-norm of the residual, FOM pins the residual to be orthogonal.

The practical catch: `{r₀, A r₀, A²r₀, …}` is a terrible basis. As the powers of A converge to the dominant eigenvector, the vectors become nearly parallel. Betcke and Scroggs measure this on a random 100×100 matrix: the condition number of the raw Krylov basis reaches about 10¹⁶ at m = 10, and "already with 10 vectors the Krylov subspace basis is effectively numerically singular". Orthogonalizing the new vector against the old ones fixes it: that is the Arnoldi process for general A and the Lanczos process for symmetric A.

In exact arithmetic any Krylov method terminates in at most n steps (Cayley-Hamilton), but n can be millions and roundoff destroys the exact termination long before. The interesting question is not whether it converges but how fast, and that answer lives in the spectrum.

## 2. Arnoldi, FOM and GMRES: the general case

Arnoldi builds `v₁ = r₀/‖r₀‖` and then, for j = 1, 2, …,

`w = A v_j - Σᵢ₌₁ʲ hᵢⱼ vᵢ`,  `hᵢⱼ = vᵢᵀ A v_j`,  `h_{j+1,j} = ‖w‖`,  `v_{j+1} = w / h_{j+1,j}`.

In matrix form this is the one relation worth remembering:

`A V_m = V_m H_m + h_{m+1,m} v_{m+1} e_mᵀ`,  `V_mᵀ A V_m = H_m`,

with H_m upper Hessenberg (zero below the first subdiagonal). Since `V_m` is orthonormal, the projection of A onto the subspace is exactly H_m, and solving with A on the big space becomes solving with H_m on a small one.

**FOM** solves `H_m y = β e₁` (β = ‖r₀‖) and returns `x_m = x₀ + V_m y`. Its beauty is that the residual is `± β h_{m+1,m} y_m e_{m+1}`, so the residual norm is available without forming x. Its weakness is that the residual is not minimized: FOM's residual norm can increase from one step to the next.

**GMRES** minimizes instead: `y_m = argmin_y ‖β e₁ - H̃_m y‖₂`, where `H̃_m` is H_m with the extra row `h_{m+1,m} e_mᵀ`. Because the Hessenberg matrix is already triangular plus one subdiagonal, the least-squares problem is solved by a sequence of Givens rotations, updated one column at a time, and the residual norm falls out of the last rotation for free. The residual never increases (the space only grows and the minimum can only improve), and the method cannot break down before it has converged.

The cost is the problem. At step m you must store m basis vectors of length n and orthogonalize against all of them: Saad and Schultz put it as "the number of vectors requiring storage increases like k and the number of multiplications like ½k²N". Hence **GMRES(m)**: run m steps, restart from the current x. Restarting throws away the subspace information and often costs far more iterations. SciPy's `gmres` defaults to `restart = min(20, n)`, and its docs warn that "larger values increase iteration cost, but may be necessary for convergence".

On our 2-D Poisson problem (n = 3600, κ = 1507) the restart effect is dramatic:

| solver | iterations |
|---|---|
| CG | 87 |
| GMRES, restart 20 | 477 |
| GMRES, restart 200 | 86 |
| GMRES + ILU | 33 |
| BiCGSTAB | 63 |

GMRES is not magic; without a preconditioner on a symmetric problem it is just a more expensive CG that has to restart.

The convergence heuristic (there is no general theorem): GMRES does well when the eigenvalues are clustered and the cluster is away from the origin. A matrix with eigenvalues on a circle around 0 can make GMRES stagnate for many iterations.

## 3. Lanczos, CG and MINRES: the symmetric case

If A is symmetric, `H_m = V_mᵀAV_m` is symmetric and Hessenberg, so it is tridiagonal. The Arnoldi orthogonalization collapses to a three-term recurrence:

`w = A v_m - (v_mᵀ A v_m) v_m - (v_{m-1}ᵀ A v_m) v_{m-1}`.

You only keep `v_{m-1}`, `v_m` and `A v_m`. That is the Lanczos method, and it is why CG and MINRES use constant memory while GMRES's memory grows with the iteration count.

**CG** is Lanczos plus a clever update of the search directions. For SPD A:

```
d₀ = r₀ = b - A x₀
αᵢ = (rᵢᵀrᵢ) / (dᵢᵀ A dᵢ)
xᵢ₊₁ = xᵢ + αᵢ dᵢ
rᵢ₊₁ = rᵢ - αᵢ A dᵢ
βᵢ₊₁ = (rᵢ₊₁ᵀrᵢ₊₁) / (rᵢᵀrᵢ)
dᵢ₊₁ = rᵢ₊₁ + βᵢ₊₁ dᵢ
```

The directions are A-conjugate (`dᵢᵀ A dⱼ = 0`), which makes the quadratic minimization exact along each direction and gives convergence in at most n steps in exact arithmetic.

Why CG beats steepest descent is the κ story. Steepest descent has

`‖e_k‖_A ≤ ((κ - 1)/(κ + 1))^k ‖e₀‖_A`,

while CG has

`‖e_k‖_A ≤ 2 ((√κ - 1)/(√κ + 1))^k ‖e₀‖_A`.

The square root is the whole point. With κ = 10, steepest descent needs ≈11 iterations per digit and CG ≈4. With κ = 1507 (our Poisson matrix), √κ ≈ 39.

The scaling is visible by just running CG on 2-D Poisson grids, where the exact eigenvalues are known: for the N×N grid, κ ≈ 0.41 N² and the iteration count tracks 2.3√κ.

| N | n | κ | √κ | CG iterations |
|---|---|---|---|---|
| 15 | 225 | 103 | 10.2 | 22 |
| 30 | 900 | 389 | 19.7 | 43 |
| 60 | 3600 | 1507 | 38.8 | 87 |
| 120 | 14400 | 5933 | 77.0 | 177 |
| 240 | 57600 | 23539 | 153.4 | 358 |

Double N, double the iterations: on a 2-D PDE the work is O(n^{3/2}) without a preconditioner. That is exactly the wall that preconditioning and multigrid exist to break.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Measured residual versus iteration on the 60 by 60 Poisson system with condition number 1507. Steepest descent stays near a residual of 1 for 150 iterations, while conjugate gradient drops to about 1e-5 after 87 iterations and keeps falling.">
<text class="h" x="20" y="20">Residual: steepest descent vs CG</text>
<path class="gr" d="M60,50 H430"/>
<path class="gr" d="M60,90 H430"/>
<path class="gr" d="M60,130 H430"/>
<path class="gr" d="M60,170 H430"/>
<path class="gr" d="M60,210 H430"/>
<text class="s m" x="54" y="54" text-anchor="end">1</text>
<text class="s m" x="54" y="94" text-anchor="end">1e-4</text>
<text class="s m" x="54" y="134" text-anchor="end">1e-8</text>
<text class="s m" x="54" y="174" text-anchor="end">1e-12</text>
<text class="s m" x="54" y="214" text-anchor="end">1e-16</text>
<path class="ln" d="M60,40 V210 H430"/>
<text class="s" x="60" y="228" text-anchor="middle">0</text>
<text class="s" x="183" y="228" text-anchor="middle">50</text>
<text class="s" x="307" y="228" text-anchor="middle">100</text>
<text class="s" x="430" y="228" text-anchor="middle">150</text>
<text class="s m" x="245" y="250" text-anchor="middle">iteration</text>
<polyline class="lw" points="60,50 62,44 65,47 67,48 70,48 72,49 75,49 77,49 80,49 82,49 85,49 87,49 90,49 92,49 95,49 97,50 99,50 102,50 104,50 107,50 109,50 122,50 134,50 146,50 159,50 171,50 183,50 196,50 208,50 220,50 233,50 245,50 257,50 270,50 282,50 294,50 307,50 319,50 331,50 344,50 356,50 368,50 381,50 393,50 405,50 418,51 430,51"/>
<polyline class="la" points="60,50 62,44 65,44 67,44 70,44 72,44 75,44 77,45 80,45 82,45 85,45 87,45 90,45 92,46 95,46 97,46 99,46 102,46 104,47 107,47 109,47 122,48 134,50 146,52 159,57 171,59 183,64 196,66 208,69 220,73 233,78 245,84 257,91 270,97 282,104 294,111 307,117 319,121 331,128 344,135 356,142 368,153 381,162 393,171 405,181 418,190 430,201"/>
<circle class="fa" cx="275" cy="100" r="4"/>
<text class="s ac" x="283" y="96">87 iters to 1e-5</text>
<text class="s ac" x="330" y="130">CG</text>
<text class="s wa" x="350" y="44">steepest descent</text>
<text class="s m" x="60" y="270">2-D Poisson 60×60, n = 3600, κ = 1507</text>
</svg>
<figcaption>The κ bound is not theory: steepest descent barely moves in 150 iterations while CG is already at machine precision. Same matrix, same cost per iteration.</figcaption>
</figure>

**MINRES** uses the same Lanczos basis but minimizes the residual instead of the A-norm of the error. It works for symmetric indefinite A (where CG can break down: if `dᵀAd ≤ 0` the step is undefined or a saddle), and it keeps constant memory. It is what GMRES becomes when A is symmetric.

One trap I hit while measuring: MINRES can return `info = 0` while the true relative residual is nowhere near the tolerance. On our Poisson system it reported convergence after 41 iterations with a true relative residual of 8.5×10⁻²; asking for `rtol=1e-10` took 93 iterations and reached 1.1×10⁻⁶. The recurrence that estimates the residual drifts from the true residual `b - Ax`. **Always compute `‖b - A x‖ / ‖b‖` yourself before believing a solver.**

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="Memory of two Krylov methods. Arnoldi and GMRES keep every basis vector v1 to v m plus the Hessenberg matrix, so memory grows with the iteration count. Lanczos, CG and MINRES keep only v m minus 1, v m and A v m, so memory is constant.">
<text class="h" x="20" y="24">Arnoldi / GMRES: keep every vector</text>
<rect class="bxa" x="30" y="38" width="42" height="30" rx="3"/>
<text class="s mono" x="51" y="57" text-anchor="middle">v₁</text>
<rect class="bxa" x="80" y="38" width="42" height="30" rx="3"/>
<text class="s mono" x="101" y="57" text-anchor="middle">v₂</text>
<rect class="bxa" x="130" y="38" width="42" height="30" rx="3"/>
<text class="s mono" x="151" y="57" text-anchor="middle">v₃</text>
<rect class="bxa" x="180" y="38" width="42" height="30" rx="3"/>
<text class="s mono" x="201" y="57" text-anchor="middle">v₄</text>
<rect class="bxa" x="230" y="38" width="42" height="30" rx="3"/>
<text class="s mono" x="251" y="57" text-anchor="middle">v₅</text>
<text class="s" x="285" y="57">…</text>
<rect class="bxa" x="305" y="38" width="56" height="30" rx="3"/>
<text class="s mono" x="333" y="57" text-anchor="middle">v_m</text>
<path class="ln" d="M30,78 H370" marker-end="url(#d057ma)"/>
<text class="s m" x="200" y="94" text-anchor="middle">memory O(mn), work ~ ½m²n per step</text>
<text class="h" x="20" y="132">Lanczos / CG / MINRES: keep three</text>
<rect class="bxo" x="30" y="146" width="64" height="30" rx="3"/>
<text class="s mono" x="62" y="165" text-anchor="middle">v[m-1]</text>
<rect class="bxo" x="104" y="146" width="54" height="30" rx="3"/>
<text class="s mono" x="131" y="165" text-anchor="middle">v[m]</text>
<rect class="bxo" x="168" y="146" width="64" height="30" rx="3"/>
<text class="s mono" x="200" y="165" text-anchor="middle">A·v[m]</text>
<rect class="bx" x="262" y="146" width="54" height="30" rx="3"/>
<text class="s mono m" x="289" y="165" text-anchor="middle">v[1]</text>
<path class="lw" d="M262,161 H316"/>
<text class="s m" x="330" y="165">discarded</text>
<text class="s m" x="20" y="200">memory O(n), independent of the iteration count</text>
<defs><marker id="d057ma" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The recurrence length is the memory bill: GMRES stores the whole basis, CG and MINRES store three vectors.</figcaption>
</figure>

## 4. Preconditioning: where the real algorithm lives

A preconditioner is a matrix M such that `M⁻¹A` has a smaller condition number than A, and such that solving `M z = r` is cheap. You never change the solution, only the system you iterate on:

- **left:** `M⁻¹A x = M⁻¹b`
- **right:** `A M⁻¹ y = b`, then `x = M y`
- **split:** if A is symmetric and M = CCᵀ, use `C⁻¹AC⁻ᵀ` to keep symmetry.

The classes, from cheap to expensive: Jacobi (diagonal), Gauss-Seidel and SSOR (splitting), incomplete LU or Cholesky with a drop rule (ILU(0), ILU(k), ILUT), sparse approximate inverse (SPAI), and algebraic multigrid (AMG). Analytic preconditioners come from an easier version of the underlying PDE instead of from the matrix alone.

Three facts that matter more than the menu:

1. **There is no general best preconditioner.** Betcke and Scroggs say it plainly: "there is no general preconditioning technique that always works well". If you do not know what to use, try ILU (`spilu`) first.
2. **Setup time counts.** In their SPAI example the condition number drops from 3962 to 40 (a factor 100) and the CG iterations drop with it, but the 50 SPAI iterations to build M are not free. "In practice, the overall computation time is the much more important measure."
3. **The preconditioner must fit the solver.** CG requires M symmetric positive definite. ILU is not symmetric, and feeding `spilu` to CG is not a preconditioner, it is a trap: on our Poisson system CG with ILU diverged (3000 iterations, relative residual 1.15), while GMRES with the same ILU converged in 33 iterations and BiCGSTAB in 19. For CG use Jacobi, SSOR, incomplete Cholesky or AMG.

Also note what a preconditioner can and cannot do: on a uniform Poisson operator the diagonal is a multiple of the identity, so Jacobi is just a scaling and changes nothing. ILU and AMG, which see the off-diagonal structure, are the ones that move κ.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The preconditioned solver loop. The Krylov solver sends v to A and receives A v; it sends the residual r to M, an approximation of the inverse of A such as ILU or AMG, and receives M r. M must be symmetric positive definite for CG.">
<text class="h" x="20" y="22">Preconditioning: the real algorithm</text>
<text class="s" x="20" y="42">left: M⁻¹A x = M⁻¹b  ·  right: A M⁻¹y = b, x = M y</text>
<rect class="bx" x="160" y="60" width="160" height="46" rx="5"/>
<text class="mono" x="240" y="88" text-anchor="middle">A</text>
<path class="la" d="M220,132 V108" marker-end="url(#d057pa)"/>
<text class="s mono" x="214" y="122" text-anchor="end">v</text>
<path class="ln" d="M260,108 V132" marker-end="url(#d057pb)"/>
<text class="s mono" x="266" y="122">A·v</text>
<rect class="bxa" x="160" y="132" width="160" height="50" rx="5"/>
<text x="240" y="153" text-anchor="middle">Krylov solver</text>
<text class="s" x="240" y="170" text-anchor="middle">cg, gmres, bicgstab</text>
<path class="ln" d="M220,182 V208" marker-end="url(#d057pb)"/>
<text class="s mono" x="214" y="198" text-anchor="end">r</text>
<path class="lo" d="M260,208 V182" marker-end="url(#d057pc)"/>
<text class="s mono" x="266" y="198">M·r</text>
<rect class="bxo" x="160" y="210" width="160" height="50" rx="5"/>
<text class="mono" x="240" y="231" text-anchor="middle">M ≈ A⁻¹</text>
<text class="s" x="240" y="248" text-anchor="middle">ILU, AMG, SPAI, Jacobi</text>
<text class="s wa" x="20" y="150">M must be SPD for CG</text>
<text class="s wa" x="20" y="168">ILU breaks symmetry</text>
<text class="s m" x="240" y="286" text-anchor="middle">κ = 1507: GMRES 477 iters; with ILU 33</text>
<defs><marker id="d057pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d057pb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d057pc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Every preconditioned iteration pays one matvec with A and one solve with M; the preconditioner is only worth it if it cuts the iteration count by more than that extra solve costs.</figcaption>
</figure>

## 5. Multigrid: kill the error by scale

Richardson iteration is `x ← x + ω(b - Ax)`, i.e. `e ← (I - ωA)e`. For the 1-D model problem `-u'' = f` on n interior points, the eigenvalues of A are `λ_k = 4 sin²(kπ/(2(n+1)))`. With `ω = 1/4`, mode k is reduced by

`1 - λ_k/4 = 1 - sin²(kπ/(2(n+1)))`.

Read that formula:

- for the **highest** frequencies (k > n/2) the factor is at most ½: a few sweeps kill them;
- for the **lowest** frequency (k = 1) the factor is `1 - O(h²)`: as the mesh refines, the slowest mode is barely touched.

That is the motivation for multigrid. Smoothing handles the oscillatory part of the error quickly; the smooth part is exactly the part that a coarse mesh can represent. So: smooth, compute the residual, restrict it to a coarser grid, solve the correction there (recursively), prolong it back, smooth again. One V-cycle is

```
pre-smooth ν₁ sweeps on A_h u = f
r = f - A_h u
r_2h = I_h^2h r        (restriction)
solve A_2h δ = r_2h     (recurse, or solve directly at the coarsest level)
u = u + I_2h^h δ        (prolongation)
post-smooth ν₂ sweeps
```

The grid-transfer operators are simple: for the 1-D model, prolongation copies coarse values at even points and averages at odd ones (`v^h_{2j} = v^{2h}_j`, `v^h_{2j+1} = (v^{2h}_j + v^{2h}_{j+1})/2`), restriction is the weighted average `(v^h_{2j-1} + 2v^h_{2j} + v^h_{2j+1})/4`, and `I_2h^h = 2(I_h^2h)ᵀ`. The cycle reduces every error component by a factor bounded below 1 independently of h, which is why multigrid is O(n) per cycle. It can be used as a solver or as a preconditioner. Algebraic multigrid builds the same hierarchy from the matrix alone (strong connections instead of a mesh), which is why it is the preconditioner of choice when there is no mesh.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A multigrid V-cycle over four levels h, 2h, 4h and 8h. Going down, the solver smooths and restricts the residual to coarser grids; at the bottom it solves the coarsest system directly; coming up, it prolongs the correction and smooths again.">
<text class="h" x="20" y="22">Multigrid V-cycle</text>
<text class="s mono" x="20" y="64">h</text>
<text class="s mono" x="20" y="124">2h</text>
<text class="s mono" x="20" y="184">4h</text>
<text class="s mono" x="20" y="244">8h</text>
<path class="gr" d="M40,60 H440"/>
<path class="gr" d="M40,120 H440"/>
<path class="gr" d="M40,180 H440"/>
<path class="gr" d="M40,240 H440"/>
<path class="gr" d="M40,61 V65 M48,61 V65 M56,61 V65 M64,61 V65 M72,61 V65 M80,61 V65 M88,61 V65 M96,61 V65 M104,61 V65 M112,61 V65 M120,61 V65 M128,61 V65 M136,61 V65 M144,61 V65 M152,61 V65 M160,61 V65 M168,61 V65 M176,61 V65 M184,61 V65 M192,61 V65 M200,61 V65 M208,61 V65 M216,61 V65 M224,61 V65 M232,61 V65 M240,61 V65 M248,61 V65 M256,61 V65 M264,61 V65 M272,61 V65 M280,61 V65 M288,61 V65 M296,61 V65 M304,61 V65 M312,61 V65 M320,61 V65 M328,61 V65 M336,61 V65 M344,61 V65 M352,61 V65 M360,61 V65 M368,61 V65 M376,61 V65 M384,61 V65 M392,61 V65 M400,61 V65 M408,61 V65 M416,61 V65 M424,61 V65 M432,61 V65 M440,61 V65"/>
<path class="gr" d="M40,121 V125 M56,121 V125 M72,121 V125 M88,121 V125 M104,121 V125 M120,121 V125 M136,121 V125 M152,121 V125 M168,121 V125 M184,121 V125 M200,121 V125 M216,121 V125 M232,121 V125 M248,121 V125 M264,121 V125 M280,121 V125 M296,121 V125 M312,121 V125 M328,121 V125 M344,121 V125 M360,121 V125 M376,121 V125 M392,121 V125 M408,121 V125 M424,121 V125 M440,121 V125"/>
<path class="gr" d="M40,181 V185 M72,181 V185 M104,181 V185 M136,181 V185 M168,181 V185 M200,181 V185 M232,181 V185 M264,181 V185 M296,181 V185 M328,181 V185 M360,181 V185 M392,181 V185 M424,181 V185"/>
<path class="gr" d="M40,241 V245 M104,241 V245 M168,241 V245 M232,241 V245 M296,241 V245 M360,241 V245 M424,241 V245"/>
<path class="ln" d="M120,60 V118" marker-end="url(#d057va)"/>
<path class="ln" d="M120,120 V178" marker-end="url(#d057va)"/>
<path class="ln" d="M120,180 V238" marker-end="url(#d057va)"/>
<path class="ln" d="M120,240 H178" marker-end="url(#d057va)"/>
<path class="ln" d="M302,240 H360" marker-end="url(#d057va)"/>
<path class="ln" d="M360,240 V182" marker-end="url(#d057va)"/>
<path class="ln" d="M360,180 V122" marker-end="url(#d057va)"/>
<path class="ln" d="M360,120 V62" marker-end="url(#d057va)"/>
<circle class="fa" cx="120" cy="90" r="5"/>
<circle class="fa" cx="120" cy="150" r="5"/>
<circle class="fa" cx="120" cy="210" r="5"/>
<circle class="fo" cx="360" cy="210" r="5"/>
<circle class="fo" cx="360" cy="150" r="5"/>
<circle class="fo" cx="360" cy="90" r="5"/>
<text class="s" x="110" y="80" text-anchor="end">restrict</text>
<text class="s" x="370" y="80">prolong</text>
<rect class="bxo" x="180" y="226" width="120" height="28" rx="4"/>
<text class="s" x="240" y="244" text-anchor="middle">solve coarsest</text>
<circle class="fa" cx="40" cy="290" r="5"/>
<text class="s" x="52" y="294">smooth, then restrict</text>
<circle class="fo" cx="240" cy="290" r="5"/>
<text class="s" x="252" y="294">prolong, then smooth</text>
<text class="s m" x="40" y="318">coarse grid sees low frequencies as high ones</text>
<defs><marker id="d057va" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Smoothing kills the oscillatory error on every level; the coarse grid is only there for the smooth part. The reduction factor does not depend on h.</figcaption>
</figure>

## 6. Sparse direct: the price is fill-in

The direct route is `PA = LU`: permute for pivoting, factor, then two triangular solves. Dense LU is `(2/3)n³ + O(n²)`, hopeless at n = 10⁶ even though A may have only a few million nonzeros. Sparse direct solvers are LU tuned for zeros, and they are very good in 1-D and 2-D. The reason is the structure of the factors: Gaussian elimination creates new nonzeros, **fill-in**, and the cost of the solve is `nnz(L+U)`, not `nnz(A)`.

Two facts shape everything:

- **Bandwidth is preserved.** If A has lower bandwidth m_L and upper bandwidth m_U, L has the same lower bandwidth and U the same upper bandwidth. For a sequence of banded matrices with fixed bandwidth, LU is O(n).
- **Ordering decides fill.** The arrow matrix with its dense row and column *last* factors with no fill; permute that dense row and column to the *front* and both L and U fill completely. Same system, same solution, different labels. Heuristics exist to find a good order: Cuthill-McKee and Reverse Cuthill-McKee for bandwidth, minimum degree (and approximate minimum degree) for fill, and nested dissection for PDE meshes.

This is not a small effect. On the 60×60 Poisson matrix (n = 3600, nnz(A) = 17,760), SuperLU produces:

| ordering | nnz(L+U) | ratio to nnz(A) |
|---|---|---|
| NATURAL | 432,118 | 24.3× |
| COLAMD (default) | 179,720 | 10.1× |
| MMD_AT_PLUS_A | 108,430 | 6.1× |

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Bar chart of nonzeros in the LU factors of the 60 by 60 Poisson matrix. The matrix has 17,760 nonzeros. Natural ordering gives 432,118, COLAMD 179,720, and minimum degree 108,430.">
<text class="h" x="20" y="20">Fill-in: 2-D Poisson, n = 3600</text>
<text class="s" x="136" y="36" text-anchor="end">nnz(A)</text>
<path class="gr dash" d="M152,42 V160"/>
<text class="s mono" x="130" y="80" text-anchor="end">NATURAL</text>
<rect class="bxw" x="140" y="62" width="300" height="22"/>
<text class="s wa" x="446" y="78">432,118 (24×)</text>
<text class="s mono" x="130" y="120" text-anchor="end">COLAMD</text>
<rect class="bx" x="140" y="102" width="124.8" height="22"/>
<text class="s" x="270.8" y="118">179,720 (10×)</text>
<text class="s mono" x="130" y="160" text-anchor="end">MMD_AT_PLUS_A</text>
<rect class="bxo" x="140" y="142" width="75.3" height="22"/>
<text class="s ok" x="221.3" y="158">108,430 (6×)</text>
<path class="ln" d="M140,180 H440"/>
<path class="ln" d="M140,180 V186 M209.4,180 V186 M278.9,180 V186 M348.3,180 V186 M417.7,180 V186"/>
<text class="s" x="140" y="200" text-anchor="middle">0</text>
<text class="s" x="209.4" y="200" text-anchor="middle">100k</text>
<text class="s" x="278.9" y="200" text-anchor="middle">200k</text>
<text class="s" x="348.3" y="200" text-anchor="middle">300k</text>
<text class="s" x="417.7" y="200" text-anchor="middle">400k</text>
<text class="s m" x="290" y="222" text-anchor="middle">nonzeros in L + U</text>
<text class="s m" x="140" y="246">same matrix, same solution, different ordering</text>
</svg>
<figcaption>Reordering is free accuracy-wise and huge cost-wise: the default already beats natural order by 2.4×, and minimum degree beats it by 4×.</figcaption>
</figure>

In 3-D the adjacency graph is far more connected and sparse direct solvers "quickly become infeasible even with good reordering". That is where the iterative side takes over, and where the two worlds meet: incomplete LU does the same elimination but *drops* fill according to a criterion, giving an approximate factor `M = L̃Ũ` that is used as a preconditioner. It can fail: dropping can make the factorization singular. When it works it is spectacular; on the Poisson example, ILU-preconditioned GMRES converged in 10 iterations in the lecture notes and 33 in our run.

## 7. Eigenproblems: the same recurrence, no b

Everything above was for `Ax = b`. The eigenvalue problem `A x = λ x` reuses the same machinery with b replaced by a vector you iterate:

- **Power iteration** `v ← A v / ‖A v‖` converges to the dominant eigenvector at rate |λ₂/λ₁|, and the Rayleigh quotient `vᵀAv / vᵀv` gives the eigenvalue estimate.
- **Inverse iteration** applies power iteration to `(A - μI)⁻¹`, converging to the eigenvalue nearest μ; updating μ with the Rayleigh quotient each step gives Rayleigh quotient iteration, which can converge cubically.
- **Lanczos/Arnoldi for eigenvalues**: build V_m and H_m as before, then take the eigenvalues of the small H_m (the **Ritz values**) as approximations. Extremal eigenvalues converge first, which is why `eigsh(A, which="LM")` is cheap and `which="SM"` is not.
- **Shift-invert** turns the interior problem into an extremal one: the eigenvalues of `(A - σI)⁻¹` are `1/(λ - σ)`, so eigenvalues near σ become the largest. `eigsh(A, sigma=σ)` does this, factoring `A - σI` once.

SciPy's `eigsh` is a wrapper over ARPACK's implicitly restarted Lanczos method, the restarted version of the same recurrence (keep the best Ritz vectors, discard the rest, continue). Two traps are documented and worth repeating: with `sigma` set, `which` refers to the *shifted* eigenvalues `w' = 1/(w - σ)`, so `which="SM"` asks for the ones *far* from σ, not near it. On our Poisson matrix `eigsh(A, k=3, which="SM", sigma=0.0)` returned [7.89, 7.89, 7.96] (the largest), while `eigsh(A, k=3, sigma=0.0)` returned [0.005, 0.013, 0.013] (the smallest). Leave `which` at its default when using `sigma`. Second, `sigma` exactly equal to an eigenvalue makes `A - σI` singular, so nudge it.

## Code

Everything below runs on a 60×60 2-D Poisson matrix and prints the numbers quoted in this note.

```python
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg, gmres, spilu, splu, LinearOperator, eigsh

N = 60
T = sp.diags([2.0*np.ones(N), -np.ones(N-1), -np.ones(N-1)], [0, 1, -1])
A = (sp.kron(sp.eye(N), T) + sp.kron(T, sp.eye(N))).tocsc()   # 2-D Poisson
b = np.ones(A.shape[0])

def iters(solve, **kw):
    n = [0]
    x, info = solve(A, b, callback=lambda arg: n.__setitem__(0, n[0]+1), maxiter=3000, **kw)
    return n[0], info, np.linalg.norm(b - A @ x) / np.linalg.norm(b)

print(iters(cg))                                    # (87, 0, 9.6e-06)
print(iters(gmres, callback_type="pr_norm"))         # (477, 0, 9.9e-06)
M = LinearOperator(A.shape, matvec=spilu(A).solve)
print(iters(gmres, M=M, callback_type="pr_norm"))    # (33, 0, 7.6e-06)

for spec in ["NATURAL", "MMD_AT_PLUS_A"]:
    lu = splu(A, permc_spec=spec)
    print(spec, lu.L.nnz + lu.U.nnz)                 # 432118, 108430

w, v = eigsh(A, k=3, sigma=0.0)                      # smallest eigenvalues
print(w)                                            # [0.0053 0.0133 0.0133]
```

## Pitfalls

1. **Residual is not error.** `‖x - x̂‖/‖x‖ ≤ κ(A) ‖r‖/‖b‖`. A relative residual of 1e-8 on a matrix with κ = 10⁸ can still be a relative error of order 1. Judge the answer, not just the residual.
2. **`info > 0` means no convergence.** SciPy's iterative solvers return the solution anyway; they do not raise. Check `info` every time.
3. **The solver's residual estimate can lie.** MINRES returned `info = 0` at a true relative residual of 8.5e-2. Recompute `‖b - Ax‖/‖b‖` yourself.
4. **Restarted GMRES stagnates.** GMRES(20) took 477 iterations where GMRES(200) took 86. Restarting trades memory for iterations, and sometimes for no convergence at all.
5. **ILU is not a CG preconditioner.** It is not symmetric; CG with ILU diverged in our test. Use GMRES/BiCGSTAB with ILU, or a symmetric preconditioner with CG.
6. **CG needs SPD A** (and an SPD preconditioner). On indefinite A the denominator `dᵀAd` can vanish or change sign; use MINRES or GMRES.
7. **Shift-invert changes the meaning of `which`.** With `sigma`, `which="SM"` returns eigenvalues far from sigma. Leave `which` alone, and do not set `sigma` to an exact eigenvalue.
8. **Fill-in is the cost, not nnz(A).** A 17,760-nonzero matrix produced 432,118 nonzeros in L+U. Watch `splu` memory and try different `permc_spec` values.
9. **Do not form `inv(A)`.** It costs roughly 3× the LU work, adds roundoff proportional to κ, and turns a sparse matrix dense.
10. **Do not use dense LU on a sparse giant.** `A.toarray()` can be the expensive line.
11. **Incomplete factorizations can be singular.** Dropping fill can produce a zero pivot; `spilu` can fail or return a useless M.
12. **Matrix-free still needs a preconditioner.** `LinearOperator` frees you from storing A, not from conditioning; and `matvec` must respect shape and dtype.
13. **Jacobi does nothing on a uniform Poisson operator.** The diagonal is a multiple of I, so it is a scaling, not a change of spectrum.
14. **Multigrid is not free either.** Setup of the hierarchy and AMG coarse spaces costs; AMG can fail on non-elliptic problems.
15. **Count iterations with a callback, not by guessing from `info`.** `info` is 0 on success, not the iteration count.

## Deep reads

### Source 1: https://tbetcke.github.io/hpc_lecture_notes/it_solvers1.html — Krylov subspaces, Arnoldi, FOM
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers1.html
- "The Krylov subspace K_m(A, b) is defined by K_m(A, b) := span{b, Ab, A²b, …, Aᵐ⁻¹b}."
- "Already with 10 vectors the Krylov subspace basis is effectively numerically singular."
- "AV_m = V_mH_m + h_{m+1,m}v_{m+1}e_mᵀ" and "V_mᵀAV_m = H_m."
- "We used the classical Gram-Schmidt algorithm to do this, which is often taught in theoretical text books, but is not numerically stable."

### Source 2: https://tbetcke.github.io/hpc_lecture_notes/it_solvers2.html — From FOM to GMRES
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers2.html
- "FOM is rarely used in practical applications. A problem is that it does not guarantee that the global residuals reduce from step to step."
- "A heuristical guide is that GMRES converges well if the eigenvalues are clustered together and the cluster is well separated from the origin."
- "One issue with GMRES is that for high number of iterations it needs a lot of memory and each step is increasingly becoming more expensive since we always have to orthogonalise against all previous vectors."

### Source 3: https://tbetcke.github.io/hpc_lecture_notes/it_solvers3.html — The Conjugate Gradient Method
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers3.html
- "The big advantage is that in addition to Av_m we only need to keep v_m and v_{m-1} in memory. Hence, no matter how many iterations we do, the memory requirement remains constant."
- "‖e_i‖_A ≤ 2((√κ−1)/(√κ+1))^i ‖e_0‖_A"
- "If we choose again the example that κ=10 we obtain ‖e_i‖_A ≈ 0.52^i ‖e_0‖_A. Hence, we need around 4 iterations for each digits of accuracy instead of 11."

### Source 4: https://tbetcke.github.io/hpc_lecture_notes/it_solvers4.html — Preconditioning
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers4.html
- "We obtain either the left-preconditioned system P⁻¹Ax = P⁻¹b or the right-preconditioned system AP⁻¹y = b, where in the latter case we then additionally need to solve Px = y."
- "There is no general preconditioning technique that always works well."
- "In practice, the overall computation time is the much more important measure."
- SPAI example: condition number 3961.97 → 40.19, a factor 100.

### Source 5: https://tbetcke.github.io/hpc_lecture_notes/sparse_direct_solvers.html — Sparse Direct Solvers
**URL:** https://tbetcke.github.io/hpc_lecture_notes/sparse_direct_solvers.html
- "The complexity of dense LU decomposition is (2/3)n³ + O(n²)."
- "Banded matrices have a wonderful property, namely the LU decomposition does not increase the bandwidth m."
- "In three dimensions we have significantly more intricate connectivity between unknowns and sparse direct solvers quickly become infeasible even with good reordering."
- "The difficulty with the incomplete LU decomposition is that it may lead to a singular approximate decomposition."

### Source 6: https://tbetcke.github.io/hpc_lecture_notes/multigrid.html — Multigrid Methods
**URL:** https://tbetcke.github.io/hpc_lecture_notes/multigrid.html
- "High-frequency components in the error are rapidly reduced through the Richardson iteration. In order to reduce low-frequency errors we move to a coarser mesh."
- For the model problem `λ_k = 4 sin²(θ_k/2)`, `θ_k = kπ/(n+1)`, `v_k = sin(kπx_i)`.
- Prolongation `v^h_{2j} = v^{2h}_j`, `v^h_{2j+1} = (v^{2h}_j + v^{2h}_{j+1})/2`; restriction `v_j^{2h} = (v^h_{2j-1} + 2v^h_{2j} + v^h_{2j+1})/4`.

### Source 7: Saad & Schultz (1986), GMRES
**URL:** https://web.stanford.edu/class/cme324/saad-schultz.pdf
- "We present an iterative method for solving linear systems, which has the property of minimizing at every step the norm of the residual vector over a Krylov subspace."
- "When k increases the number of vectors requiring storage increases like k and the number of multiplications like ½k²N."

### Source 8: Wikipedia — Minimal residual method (MINRES) and Biconjugate gradient stabilized method (BiCGSTAB)
**URL:** https://en.wikipedia.org/wiki/Minimal_residual_method
- "MINRES is a short-recurrence method with a constant memory requirement, whereas GMRES requires storing the whole Krylov space, so its memory requirement is roughly proportional to the number of iterations."
- BiCGSTAB "has faster and smoother convergence than the original BiCG … Unlike the original BiCG method, it doesn't require multiplication by the transpose of the system matrix."

### Source 9: SciPy documentation — `gmres`, `eigsh`
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html
- "In this implementation, left preconditioning is used, and the preconditioned residual is minimized. However, the final convergence is tested with respect to the b - A @ x residual."
- `eigsh`: "when sigma is specified, the keyword 'which' refers to the shifted eigenvalues w'[i]" with "w'[i] = 1 / (w[i] - sigma)".

## The single fact

**Every fast solver here is a projection onto a Krylov subspace: Arnoldi gives GMRES, Lanczos gives CG and MINRES, the spectrum decides how many iterations, and preconditioning, multigrid or reordering is what changes the spectrum (or the fill) enough to make the projection cheap.**

## Source list

1. `tbetcke-krylov-arnoldi.md` — Krylov subspace, ill-conditioned raw basis, Arnoldi, FOM
2. `tbetcke-gmres.md` — FOM to GMRES, least squares, restart, eigenvalue heuristic
3. `tbetcke-cg.md` — SPD, Lanczos 3-term recurrence, CG algorithm, κ bound
4. `tbetcke-preconditioning.md` — left/right preconditioning, SPAI, classes, no universal best
5. `tbetcke-sparse-direct.md` — LU, bandwidth, arrow structure, fill-in, reordering, ILU
6. `tbetcke-multigrid.md` — Richardson smoothing, coarse grid, restriction/prolongation, AMG
7. `saad-schultz-gmres-1986.md` — GMRES, Arnoldi, storage ½k²N
8. `paige-saunders-minres-1975.md` — MINRES, symmetric indefinite, short recurrence
9. `van-der-vorst-bicgstab-1992.md` — BiCGSTAB, no transpose product
10. `meijerink-van-der-vorst-ilu-1977.md` — incomplete LU preconditioning
11. `scipy-sparse-linalg-api.md` — cg, gmres, minres, bicgstab, splu, spilu, LinearOperator, eigsh
12. Measured in this worktree with SciPy 1.17 / NumPy 2.3 on the 60×60 2-D Poisson matrix.
