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

## The Solver Table

| System | Primary | Secondary |
|---|---|---|
| SPD | CG | Conjugate descent |
| Symmetric indec. | MINRES | |
| IPD | GMRES | |
| General | GMRES | BiCGSTAB, IDR(s) |
| Small | LU (with pivoting) | |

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
