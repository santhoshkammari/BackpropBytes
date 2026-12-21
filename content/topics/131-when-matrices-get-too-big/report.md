# 131 — When Matrices Get Too Big

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Dense LU decomposition costs (2/3)n³, so it ignores sparse structure and breaks when a matrix gets too big. Sparse direct solvers are variants of LU tuned for zeros: SuperLU is SciPy's default and UMFPACK is the faster optional alternative. The key failure mode is **fill-in** — Gaussian elimination creates new nonzeros, so (2/3)n³ becomes the real cost. Reordering methods (Cuthill-McKee, Reverse Cuthill-McKee, Minimal Degree) minimize fill-in. Bandwidth stays constant under LU, so banded matrices get O(n) solves. For 3D PDEs, direct solvers quickly become infeasible even with good reordering. The alternatives: Krylov subspace iterative solvers (CG, GMRES, bicgstab, qmr) — Krylov methods only need matrix-vector products and can approach near-optimal complexity, but their performance depends on conditioning, so preconditioners (SPAI, ILU, AMG) are often necessary. Multigrid cycles between coarser discretization levels and refines again; it can be a solver or a preconditioner. Incomplete LU bridges direct and iterative methods by dropping fill-in during factorization. In SciPy the split is `dsolve` (direct: spsolve/splu/spilu/factorized) versus `isolve` (iterative: cg/gmres/bicgstab/qmr), with `M` as the preconditioner parameter and `LinearOperator` as the matrix-free abstraction.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="A big sparse system Ax = b can go to direct solvers in dsolve, tuned LU that suffers from fill-in, or iterative solvers in isolve that only need A times v but slow down when badly conditioned. spilu, an incomplete LU, drops fill-in and gives the preconditioner M for the iterative side."><title>A big sparse system Ax = b can go to direct solvers in dsolve, tuned LU that suffers from fill-in, or iterative solvers in isolve that only need A times v but slow down when badly conditioned. spilu, an incomplete LU, drops fill-in and gives the preconditioner M for the iterative side.</title><desc>Direct solvers fight fill-in, iterative solvers fight bad conditioning; incomplete LU sits between and feeds M to the iterative side.</desc>
<defs><marker id="d136a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d136b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="14" width="220" height="32" rx="5"/>
<text x="240" y="35" text-anchor="middle">Ax = b, A big, sparse</text>
<path class="ln" d="M190,46 L128,72" marker-end="url(#d136a)"/>
<path class="ln" d="M290,46 L352,72" marker-end="url(#d136a)"/>
<rect class="bx" x="20" y="74" width="200" height="32" rx="5"/>
<text class="h" x="120" y="95" text-anchor="middle">Direct: dsolve</text>
<rect class="bx" x="260" y="74" width="200" height="32" rx="5"/>
<text class="h" x="360" y="95" text-anchor="middle">Iterative: isolve</text>
<path class="ln" d="M120,106 V120" marker-end="url(#d136a)"/>
<path class="ln" d="M360,106 V120" marker-end="url(#d136a)"/>
<rect class="bx" x="20" y="122" width="200" height="46" rx="5"/>
<text class="s" x="120" y="141" text-anchor="middle">LU tuned for zeros</text>
<text class="s mono" x="120" y="159" text-anchor="middle">spsolve, splu</text>
<rect class="bx" x="260" y="122" width="200" height="46" rx="5"/>
<text class="s" x="360" y="141" text-anchor="middle">only needs A·v</text>
<text class="s mono" x="360" y="159" text-anchor="middle">cg, gmres, bicgstab</text>
<path class="ln" d="M120,168 V182" marker-end="url(#d136a)"/>
<path class="ln" d="M360,168 V182" marker-end="url(#d136a)"/>
<rect class="bxw" x="20" y="184" width="200" height="32" rx="5"/>
<text class="s" x="120" y="205" text-anchor="middle">fill-in grows</text>
<rect class="bxw" x="260" y="184" width="200" height="32" rx="5"/>
<text class="s" x="360" y="205" text-anchor="middle">slow if badly conditioned</text>
<path class="lo" d="M120,216 V248" marker-end="url(#d136b)"/>
<text class="s ok" x="128" y="236">drop it</text>
<path class="lo" d="M360,250 V218" marker-end="url(#d136b)"/>
<text class="s ok" x="352" y="236" text-anchor="end">fix it</text>
<rect class="bxo" x="100" y="250" width="280" height="46" rx="5"/>
<text class="h" x="240" y="269" text-anchor="middle">spilu: incomplete LU</text>
<text class="s" x="240" y="287" text-anchor="middle">gives M for cg / gmres</text>
</svg>
<figcaption>Direct solvers fight fill-in, iterative solvers fight bad conditioning; incomplete LU sits between and feeds M to the iterative side.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 346" role="img" aria-label="Iterative solvers see A only through a LinearOperator with a shape and a matvec. The solver sends a vector v of shape n and gets A times v back; it sends the residual r to the preconditioner M, which approximates the inverse of A, and gets M times r back."><title>Iterative solvers see A only through a LinearOperator with a shape and a matvec. The solver sends a vector v of shape n and gets A times v back; it sends the residual r to the preconditioner M, which approximates the inverse of A, and gets M times r back.</title><desc>The solver never looks inside A: it only asks for A·v and M·r, so A can be dense, sparse, or just a function.</desc>
<defs><marker id="d136c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d136d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d136e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="130" height="28" rx="5"/>
<text class="s" x="85" y="33" text-anchor="middle">dense array</text>
<rect class="bx" x="175" y="14" width="130" height="28" rx="5"/>
<text class="s" x="240" y="33" text-anchor="middle">sparse matrix</text>
<rect class="bx" x="330" y="14" width="130" height="28" rx="5"/>
<text class="s" x="395" y="33" text-anchor="middle">matvec function</text>
<path class="ln" d="M85,42 L188,68" marker-end="url(#d136c)"/>
<path class="ln" d="M240,42 V68" marker-end="url(#d136c)"/>
<path class="ln" d="M395,42 L292,68" marker-end="url(#d136c)"/>
<rect class="bx" x="140" y="70" width="200" height="46" rx="5"/>
<text x="240" y="90" text-anchor="middle">LinearOperator A</text>
<text class="s mono" x="240" y="108" text-anchor="middle">shape (n, n), matvec(v)</text>
<rect class="bxa" x="140" y="168" width="200" height="46" rx="5"/>
<text x="240" y="188" text-anchor="middle">cg / gmres / bicgstab</text>
<text class="s" x="240" y="206" text-anchor="middle">builds x step by step</text>
<path class="la" d="M210,166 V118" marker-end="url(#d136d)"/>
<text class="s mono" x="202" y="147" text-anchor="end">v (n,)</text>
<path class="la" d="M270,118 V166" marker-end="url(#d136d)"/>
<text class="s mono" x="278" y="147">A·v (n,)</text>
<rect class="bxo" x="140" y="262" width="200" height="46" rx="5"/>
<text x="240" y="282" text-anchor="middle">M ≈ A⁻¹</text>
<text class="s" x="240" y="300" text-anchor="middle">e.g. from spilu(A)</text>
<path class="lo" d="M210,216 V260" marker-end="url(#d136e)"/>
<text class="s mono" x="202" y="243" text-anchor="end">r (n,)</text>
<path class="lo" d="M270,260 V216" marker-end="url(#d136e)"/>
<text class="s mono" x="278" y="243">M·r (n,)</text>
<text class="s m" x="240" y="334" text-anchor="middle">repeat until the residual r is small</text>
</svg>
<figcaption>The solver never looks inside A: it only asks for A·v and M·r, so A can be dense, sparse, or just a function.</figcaption>
</figure>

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
