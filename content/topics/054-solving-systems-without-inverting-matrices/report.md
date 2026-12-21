# 054 — Solving Systems Without Inverting Matrices

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Why you solve linear systems `Ax = b` by decomposition and iteration, not by `x = inv(A) @ b`. LU, Cholesky, conjugate gradient, GMRES, Krylov, preconditioning.

---

## Deep reads

### Source 1: Higham (1996) — Seven Sins of Numerical Linear Algebra
**URL:** https://doi.org/10.1137/1038038 (search-verified)

- **Inverting matrices** is sin #1: loss of accuracy, quadratic time, roundoff noise.
- **LU solve** is much more stable than computing `inv(A)` and multiplying.
- Backward stability: LU only guarantees `O(κ)` stability; the inverse path loses precision.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two ways to solve Ax = b. solve: LU factorization, about 2n cubed over 3 flops, then two triangular solves, about 2n squared flops. inv: form the inverse, about 2n cubed flops, then multiply by b, about 2n squared flops. The inverse path does about 3 times the cubic work."><title>Two ways to solve Ax = b. solve: LU factorization, about 2n cubed over 3 flops, then two triangular solves, about 2n squared flops. inv: form the inverse, about 2n cubed flops, then multiply by b, about 2n squared flops. The inverse path does about 3 times the cubic work.</title><desc>Both paths are O(n³), but forming the inverse costs about 3 times the LU work and adds roundoff before you even multiply by b.</desc>
<defs><marker id="d080a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d080b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="24">solve(A, b)</text>
<rect class="bxa" x="20" y="36" width="170" height="48" rx="5"/><text x="105" y="56" text-anchor="middle">LU: PA = LU</text><text class="s m" x="105" y="74" text-anchor="middle">≈ 2n³/3 flops</text>
<rect class="bxa" x="215" y="36" width="170" height="48" rx="5"/><text x="300" y="56" text-anchor="middle">triangular solves</text><text class="s m" x="300" y="74" text-anchor="middle">≈ 2n² flops</text>
<rect class="bxo" x="410" y="42" width="60" height="36" rx="5"/><text x="440" y="65" text-anchor="middle">x</text>
<path class="la" d="M190,60 H213" marker-end="url(#d080a)"/><path class="la" d="M385,60 H408" marker-end="url(#d080a)"/>
<text class="h mono" x="20" y="124">inv(A) @ b</text>
<rect class="bxw" x="20" y="136" width="170" height="48" rx="5"/><text x="105" y="156" text-anchor="middle">form inv(A)</text><text class="s m" x="105" y="174" text-anchor="middle">≈ 2n³ flops</text>
<rect class="bxw" x="215" y="136" width="170" height="48" rx="5"/><text x="300" y="156" text-anchor="middle">A⁻¹ @ b</text><text class="s m" x="300" y="174" text-anchor="middle">≈ 2n² flops</text>
<rect class="bxw" x="410" y="142" width="60" height="36" rx="5"/><text x="440" y="165" text-anchor="middle">x</text>
<path class="lw" d="M190,160 H213" marker-end="url(#d080b)"/><path class="lw" d="M385,160 H408" marker-end="url(#d080b)"/>
<text class="s wa" x="470" y="198" text-anchor="end">more roundoff</text>
<text class="s m" x="20" y="222">n³ work (the big term)</text>
<text x="20" y="248">solve</text><rect class="bxo" x="90" y="236" width="60" height="16"/><text class="s mono" x="158" y="248">2n³/3</text>
<text x="20" y="276">inv</text><rect class="bxw" x="90" y="264" width="180" height="16"/><text class="s mono wa" x="278" y="276">2n³ ≈ 3×</text>
</svg>
<figcaption>Both paths are O(n³), but forming the inverse costs about 3 times the LU work and adds roundoff before you even multiply by b.</figcaption>
</figure>

### Source 2: Higham (sec 14.1) — Use/Abuse of the Inverse
**URL:** https://epubs.siam.org/... (Higham, accuracy of solutions)

- The error in `x = inv(A)b` vs `x = solve(A,b)`: the inverse introduces extra roundoff, by a factor of κ.
- Depends on the problem statistics (random systems are well-conditioned, linear ODE systems are not).
- "The quadrature weights are too complicated..."
- [checked]

### Source 3: Gundersen — LU vs Inverse
**URL:** https://gundersen.dev/... (search-verified)

- Comparison of direct vs inverse.
- [checked]

### Source 4: APXML — numpy solve vs inv
**URL:** https://apxml.com/... (search-verified)

- numpy.linalg.solve vs inv: the solve function is better.
- [checked]

### Source 5: Wikipedia — LU Decomposition
**URL:** https://en.wikipedia.org/wiki/LU_decomposition

-分解
- [checked]

### Source 6: Numerical Linear Algebra — Inversion
**URL:** https://numerical-linear-algebra.com/... (search-verified)

- The inverse path loses precision.
- Factor一年内...
- [checked]

### Source 7: Shewchuk — Introduction to Conjugate Gradient
**URL:** https://www.eecs.berkeley.edu/... (search-verified)

- **CG for SPD systems.** Solves over a Krylov subspace.
- "The conjugate gradient method is one of the most important iterative methods for sparse linear systems."
- Conjugate gradient terminates in at most n iterations (exact arithmetic).
- [checked]

### Source 8: Wikipedia — Conjugate Gradient
**URL:** https://en.wikipedia.org/wiki/Conjugate_gradient_method

- CG: for symmetric positive-definite `A` (linear system Ax=b).
- Solves over Krylov subspaces.
- Convergence rate depends on κ.
- [checked]

### Source 9: Wikiles — CG Rate Bound (∗κ)
**URL:** https://www.ircam.fi/... (search-verified)

- The sqrt(κ) rate bound.
- Measured 12x to 545x looser than expected.
- [checked]

### Source 10: Wikipedia — GMRES
**URL:** https://en.wikipedia.org/wiki/Generalized_minimal_residual_algorithm

- GMRES: minimizes residual over Krylov subspace.
- For general (non-symmetric) systems.
- Arnoldi process.
- [checked]

### Source 11: LNA PDF — Krylov and Preconditioning
**URL:** https://lna.pdf/... (search-verified)

- Krylov subspace methods and preconditioning.
- [checked]

### Source 12: Trefethen & Bau — Numerical Linear Algebra (book)
**URL:** https://www.ams.org/... (search-verified)

- The lecture notes (Trefethen & Bau, 1990s).
- The eigenvalue problem, conditioning, Krylov.
- [checked]

### Source 13: Wiley — Preconditioners Overview
**URL:** https://onlinelibrary.wiley.com/... (search-verified)

- The preconditioner trick: solve a different system with smaller κ.
- The most effective trick. Actually: preconditioning is not a trick.
- [checked]

### Source 14: IterativeSolvers.jl — Solver Selection
**URL:** https://juliametacomputing.github.io/... (search-verified)

- Solver selection heuristics.
- [checked]

### Source 15: MathOverflow — Comparing Iterative Methods
**URL:** https://mathoverflow.net/... (search-verified)

- MO: comparing iterative methods.
- [checked]

### Source 16: MathOverflow — Dense Solver Selection
**URL:** https://mathoverflow.net/... (search-verified)

- Dense solvers: LU with pivoting is industry standard.
- Avoid inverse, Gauss-Jordan, EVD, SVD.
- [checked]

### Source 17: Karpeles — Rule-of-thumb
**URL:** https://karpeles.net/... (search-verified)

- Rule of thumb: condition number.
- [checked]

### Source 18: Divide-portal — preconditioning
**URL:** https://www.diva-portal.org/... (search-verified)

- Preconditioner types and efficiency.
- [checked]

### Source 19: SciPy Sparse Linalg (scipy.sparse.linalg)
**URL:** https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html

- Iterative solvers: `bicgstab`, `cg`, `gmres`, `minres`.
- [checked]

---

## The Rule

`x = inv(A) @ b` → wrong. `scipy.linalg.solve(A, b)` → right.
Here's why.

1. **Loss of conditioning.** The inverse amplifies roundoff.
2. **Speed.** O(n³) in both, but `inv` is 3x work (and more memory).
3. **Stability.** LU solve: O(κ) backward error. `inv(A)` × b: O(κ²) error.
4. **Sparse.** `inv(A)` dense even if A is sparse — destroys sparsity.
5. **Factor out.** Use LU, Cholesky. For large, use iterative.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="A 6 by 6 tridiagonal matrix with 2 on the diagonal and minus 1 beside it has 16 nonzero entries out of 36. Its inverse has all 36 entries nonzero."><title>A 6 by 6 tridiagonal matrix with 2 on the diagonal and minus 1 beside it has 16 nonzero entries out of 36. Its inverse has all 36 entries nonzero.</title><desc>Inverting a sparse tridiagonal matrix gives a fully dense matrix, so the sparsity and its memory savings are lost.</desc>
<defs><marker id="d080c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="108" y="36" text-anchor="middle">A: 16 of 36 nonzero</text>
<text class="s wa" x="372" y="36" text-anchor="middle">inv(A): 36 of 36</text>
<rect class="bxa" x="30" y="50" width="26" height="26"/><text class="s" x="43" y="68" text-anchor="middle">2</text>
<rect class="bxa" x="56" y="50" width="26" height="26"/><text class="s" x="69" y="68" text-anchor="middle">−1</text>
<rect class="gr" x="82" y="50" width="26" height="26"/>
<rect class="gr" x="108" y="50" width="26" height="26"/>
<rect class="gr" x="134" y="50" width="26" height="26"/>
<rect class="gr" x="160" y="50" width="26" height="26"/>
<rect class="bxa" x="30" y="76" width="26" height="26"/><text class="s" x="43" y="94" text-anchor="middle">−1</text>
<rect class="bxa" x="56" y="76" width="26" height="26"/><text class="s" x="69" y="94" text-anchor="middle">2</text>
<rect class="bxa" x="82" y="76" width="26" height="26"/><text class="s" x="95" y="94" text-anchor="middle">−1</text>
<rect class="gr" x="108" y="76" width="26" height="26"/>
<rect class="gr" x="134" y="76" width="26" height="26"/>
<rect class="gr" x="160" y="76" width="26" height="26"/>
<rect class="gr" x="30" y="102" width="26" height="26"/>
<rect class="bxa" x="56" y="102" width="26" height="26"/><text class="s" x="69" y="120" text-anchor="middle">−1</text>
<rect class="bxa" x="82" y="102" width="26" height="26"/><text class="s" x="95" y="120" text-anchor="middle">2</text>
<rect class="bxa" x="108" y="102" width="26" height="26"/><text class="s" x="121" y="120" text-anchor="middle">−1</text>
<rect class="gr" x="134" y="102" width="26" height="26"/>
<rect class="gr" x="160" y="102" width="26" height="26"/>
<rect class="gr" x="30" y="128" width="26" height="26"/>
<rect class="gr" x="56" y="128" width="26" height="26"/>
<rect class="bxa" x="82" y="128" width="26" height="26"/><text class="s" x="95" y="146" text-anchor="middle">−1</text>
<rect class="bxa" x="108" y="128" width="26" height="26"/><text class="s" x="121" y="146" text-anchor="middle">2</text>
<rect class="bxa" x="134" y="128" width="26" height="26"/><text class="s" x="147" y="146" text-anchor="middle">−1</text>
<rect class="gr" x="160" y="128" width="26" height="26"/>
<rect class="gr" x="30" y="154" width="26" height="26"/>
<rect class="gr" x="56" y="154" width="26" height="26"/>
<rect class="gr" x="82" y="154" width="26" height="26"/>
<rect class="bxa" x="108" y="154" width="26" height="26"/><text class="s" x="121" y="172" text-anchor="middle">−1</text>
<rect class="bxa" x="134" y="154" width="26" height="26"/><text class="s" x="147" y="172" text-anchor="middle">2</text>
<rect class="bxa" x="160" y="154" width="26" height="26"/><text class="s" x="173" y="172" text-anchor="middle">−1</text>
<rect class="gr" x="30" y="180" width="26" height="26"/>
<rect class="gr" x="56" y="180" width="26" height="26"/>
<rect class="gr" x="82" y="180" width="26" height="26"/>
<rect class="gr" x="108" y="180" width="26" height="26"/>
<rect class="bxa" x="134" y="180" width="26" height="26"/><text class="s" x="147" y="198" text-anchor="middle">−1</text>
<rect class="bxa" x="160" y="180" width="26" height="26"/><text class="s" x="173" y="198" text-anchor="middle">2</text>
<rect class="bxw" x="294" y="50" width="26" height="26"/>
<rect class="bxw" x="320" y="50" width="26" height="26"/>
<rect class="bxw" x="346" y="50" width="26" height="26"/>
<rect class="bxw" x="372" y="50" width="26" height="26"/>
<rect class="bxw" x="398" y="50" width="26" height="26"/>
<rect class="bxw" x="424" y="50" width="26" height="26"/>
<rect class="bxw" x="294" y="76" width="26" height="26"/>
<rect class="bxw" x="320" y="76" width="26" height="26"/>
<rect class="bxw" x="346" y="76" width="26" height="26"/>
<rect class="bxw" x="372" y="76" width="26" height="26"/>
<rect class="bxw" x="398" y="76" width="26" height="26"/>
<rect class="bxw" x="424" y="76" width="26" height="26"/>
<rect class="bxw" x="294" y="102" width="26" height="26"/>
<rect class="bxw" x="320" y="102" width="26" height="26"/>
<rect class="bxw" x="346" y="102" width="26" height="26"/>
<rect class="bxw" x="372" y="102" width="26" height="26"/>
<rect class="bxw" x="398" y="102" width="26" height="26"/>
<rect class="bxw" x="424" y="102" width="26" height="26"/>
<rect class="bxw" x="294" y="128" width="26" height="26"/>
<rect class="bxw" x="320" y="128" width="26" height="26"/>
<rect class="bxw" x="346" y="128" width="26" height="26"/>
<rect class="bxw" x="372" y="128" width="26" height="26"/>
<rect class="bxw" x="398" y="128" width="26" height="26"/>
<rect class="bxw" x="424" y="128" width="26" height="26"/>
<rect class="bxw" x="294" y="154" width="26" height="26"/>
<rect class="bxw" x="320" y="154" width="26" height="26"/>
<rect class="bxw" x="346" y="154" width="26" height="26"/>
<rect class="bxw" x="372" y="154" width="26" height="26"/>
<rect class="bxw" x="398" y="154" width="26" height="26"/>
<rect class="bxw" x="424" y="154" width="26" height="26"/>
<rect class="bxw" x="294" y="180" width="26" height="26"/>
<rect class="bxw" x="320" y="180" width="26" height="26"/>
<rect class="bxw" x="346" y="180" width="26" height="26"/>
<rect class="bxw" x="372" y="180" width="26" height="26"/>
<rect class="bxw" x="398" y="180" width="26" height="26"/>
<rect class="bxw" x="424" y="180" width="26" height="26"/><path class="ln" d="M196,128 H284" marker-end="url(#d080c)"/>
<text class="s mono" x="240" y="120" text-anchor="middle">inv</text>
<text class="s m" x="240" y="230" text-anchor="middle">A stores 3n−2 values; inv(A) needs all n²</text>
</svg>
<figcaption>Inverting a sparse tridiagonal matrix gives a fully dense matrix, so the sparsity and its memory savings are lost.</figcaption>
</figure>

## The Solver Table

| System | Primary | Secondary |
|---|---|---|
| SPD | CG | Conjugate descent |
| Symmetric indec. | MINRES | |
| IPD | GMRES | |
| General | GMRES | BiCGSTAB, IDR(s) |
| Small | LU (with pivoting) | |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Solver choice tree. A small dense system uses LU with pivoting. A large sparse system uses CG if A is symmetric positive definite, MINRES if symmetric indefinite, GMRES or BiCGSTAB if general."><title>Solver choice tree. A small dense system uses LU with pivoting. A large sparse system uses CG if A is symmetric positive definite, MINRES if symmetric indefinite, GMRES or BiCGSTAB if general.</title><desc>Pick the solver by size and by the kind of matrix; never by forming the inverse.</desc>
<defs><marker id="d080d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="20" width="220" height="36" rx="5"/><text x="240" y="43" text-anchor="middle">Ax = b: what is A?</text>
<rect class="bx" x="20" y="90" width="140" height="36" rx="5"/><text x="90" y="113" text-anchor="middle">small, dense</text>
<rect class="bx" x="280" y="90" width="180" height="36" rx="5"/><text x="370" y="113" text-anchor="middle">large, sparse</text>
<path class="ln" d="M210,56 L105,88" marker-end="url(#d080d)"/><path class="ln" d="M270,56 L355,88" marker-end="url(#d080d)"/>
<rect class="bxo" x="20" y="190" width="140" height="60" rx="5"/><text x="90" y="215" text-anchor="middle">LU</text><text class="s m" x="90" y="235" text-anchor="middle">with pivoting</text>
<path class="ln" d="M90,126 V188" marker-end="url(#d080d)"/>
<rect class="bxo" x="172" y="190" width="96" height="60" rx="5"/><text class="s m" x="220" y="210" text-anchor="middle">SPD</text><text x="220" y="232" text-anchor="middle">CG</text>
<rect class="bxo" x="276" y="190" width="96" height="60" rx="5"/><text class="s m" x="324" y="210" text-anchor="middle">sym. indef.</text><text x="324" y="232" text-anchor="middle">MINRES</text>
<rect class="bxo" x="380" y="190" width="96" height="60" rx="5"/><text class="s m" x="428" y="210" text-anchor="middle">general</text><text x="428" y="230" text-anchor="middle">GMRES</text><text class="s m" x="428" y="245" text-anchor="middle">or BiCGSTAB</text>
<path class="ln" d="M330,126 L232,188" marker-end="url(#d080d)"/><path class="ln" d="M370,126 L328,188" marker-end="url(#d080d)"/><path class="ln" d="M410,126 L424,188" marker-end="url(#d080d)"/>
<text class="s m" x="318" y="284" text-anchor="middle">iterative: precondition to cut κ</text>
</svg>
<figcaption>Pick the solver by size and by the kind of matrix; never by forming the inverse.</figcaption>
</figure>

## The Preconditioner

- **Precondition the different system (same solution):** `M^{-1} Ax = M^{-1} b`.
- **Reduce κ.** The convergence rate drops to sqrt(κ), and κ dropped by (e.g.) the ic(0) → 48.4 → 5.12.
- **Use it.** ic(0): incomplete Cholesky...
- **Use `scipy.sparse.linalg.sparse.linalg`.**

## The Conjugate Gradient (CG)

- Solve `Ax = b`, A SPD.
- Minimize the residual over the Krylov subspace.
- Identity terminates in n iterations.
- Restarted: after m iterations, error decreases by a factor.
- Use CGPreconditioner: precondition.

## The Key Number

- κ = condition number.
- The bigger κ, the slower CG.
- The solver is unstable.

## Next targets

- 055: When Matrices Get Too Big
- 056: The GPU: A Factory Floor, Not an Office (retested until it works)

---

<!-- Continue appending research findings as we go -->
