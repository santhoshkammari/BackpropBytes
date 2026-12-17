# 131 — When Matrices Get Too Big

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Dense LU decomposition costs (2/3)n³, so it ignores sparse structure and breaks when a matrix gets too big. Sparse direct solvers are variants of LU tuned for zeros: SuperLU is SciPy's default and UMFPACK is the faster optional alternative. The key failure mode is **fill-in** — Gaussian elimination creates new nonzeros, so (2/3)n³ becomes the real cost. Reordering methods (Cuthill-McKee, Reverse Cuthill-McKee, Minimal Degree) minimize fill-in. Bandwidth stays constant under LU, so banded matrices get O(n) solves. For 3D PDEs, direct solvers quickly become infeasible even with good reordering. The alternatives: Krylov subspace iterative solvers (CG, GMRES, bicgstab, qmr) — Krylov methods only need matrix-vector products and can approach near-optimal complexity, but their performance depends on conditioning, so preconditioners (SPAI, ILU, AMG) are often necessary. Multigrid cycles between coarser discretization levels and refines again; it can be a solver or a preconditioner. Incomplete LU bridges direct and iterative methods by dropping fill-in during factorization. In SciPy the split is `dsolve` (direct: spsolve/splu/spilu/factorized) versus `isolve` (iterative: cg/gmres/bicgstab/qmr), with `M` as the preconditioner parameter and `LinearOperator` as the matrix-free abstraction.

## Deep reads

### Source 1: https://tbetcke.github.io/hpc_lecture_notes/sparse_solvers_introduction.html — Intro to.sparse linear system solvers (Betcke & Scroggs)
**URL:** https://tbetcke.github.io/hpc_lecture_notes/sparse_solvers_introduction.html
- "We could attempt to use standard LU Decomposition (Gaussian Elimination). But the computational complexity is O(n³), making this method infeasible for very large sparse system."
- "Sparse direct solvers are essentially variants of LU decomposition, but tuned for taken into account that most of the matrix consist of zero elements."
- "Iterative Methods... Krylov subspace iterations. The idea is that the matrix is only known through its actions on vectors, that is we are allowed to use matrix-vector products only. A sequence of matrix-vector products is then used to build up a low-dimensional model of the matrix that can be solved efficiently and well approximates the solution of the original large linear system. Iterative methods are widely used in applications and can give almost optimal complexity in the number of unknowns. However, the performance of iterative methods depends very much on certain properties of the matrix... preconditioning techniques often need to be used."
- "Multigrid methods follow a different idea. Here, starting from our discretisation we move to coarser and coarser discretisation levels... Multigrid can be used as solver on its own or as preconditioner for iterative methods."
- Software packages: UMFPACK, Pardiso, SuperLU (SciPy default, serial), MUMPS (parallel), AMESOS2, Eigen. Iterative: SciPy, PETSc, Belos, Eigen. Multigrid: AmgX, PyAMG, ML.

### Source 2: https://scipy-lectures.org/advanced/scipy_sparse/solvers.html — Scipy lecture notes
**URL:** https://scipy-lectures.org/advanced/scipy_sparse/solvers.html
- "sparse matrix/eigenvalue problem solvers live in `scipy.sparse.linalg`: submodules `dsolve`: direct factorization methods, `isolve`: iterative methods, `eigen`: sparse eigenvalue problem solvers."
- "default solver: SuperLU 4.0 — included in SciPy, real and complex systems, both single and double precision. optional: umfpack — real and complex systems, double precision only, recommended for performance."
- "`cg` (Conjugate Gradient) - symmetric positive definite matrices only; `gmres` (Generalized Minimal RESidual); `bicg`; `bicgstab`; `minres`; `qmr`; `cgs`."
- "Common Parameters: M : preconditioner for A... Effective preconditioning dramatically improves the rate of convergence."
- "LinearOperator Class: common interface for performing matrix vector products. useful abstraction that enables using dense and sparse matrices within the solvers, as well as matrix-free solutions. has shape and matvec()."
- "A Few Notes on Preconditioning: problem specific, often hard to develop, if not sure, try ILU (available in `dsolve` as `spilu()`)."

### Source 3: https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html — SciPy sparse.linalg reference
**URL:** https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html
- "Direct methods for linear equation systems: `spsolve` — Solve the sparse linear system Ax=b; `splu` — Compute the LU decomposition of a sparse, square matrix; `spilu` — Compute an incomplete LU decomposition; `factorized` — Return a function for solving a sparse linear system, with A pre-factorized."
- "Iterative methods for linear equation systems: `cg` — Solve Ax=b with the Conjugate Gradient method, for a symmetric, positive-definite A; `bicg`; `bicgstab`; `cgs`; `gmres`; `lgmres`; `minres` — for a real symmetric or complex hermitian matrix A; `qmr`; `gcrotmk`; `tfqmr`."
- "Iterative methods for least-squares problems: `lsqr` — Find the least-squares solution to a large, sparse, linear system; `lsmr` — Iterative solver for least-squares problems."

## The single fact

**When matrices get too big, dense LU at (2/3)n³ with fill-in wins nothing: sparse direct solvers are tuned LU, Krylov iterative solvers use only matrix-vector products, and preconditioners fix the conditioning that decides the iterations.**

## Source list

1. `tbetcke-intro-solvers.md` — O(n³) wall, direct/iterative/multigrid taxonomy, Krylov matvec-only idea
2. `scipy-lectures-solvers.md` — SciPy direct vs iterative, preconditioner interface, LinearOperator
3. `scipy-sparse-linalg-api.md` — full API inventory: spsolve/splu/spilu/factorized, cg/gmres/bicgstab/...
