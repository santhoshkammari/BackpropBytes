# 133 — The Deeper Waters

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The deeper algorithms behind "solve the linear system": CG comes from SPD structure — Lanczos with the 3-term recurrence keeps memory constant per iteration. CG as optimization of the quadratic f(x) = ½xᵀAx − bᵀx with step d_{i+1} = r_{i+1} + β_{i+1}d_i, and an error bound ∥e_i∥_A ≤ 2((√κ−1)/(√κ+1))^i ∥e_0∥_A, so conditioning κ governs the iterations. Preconditioning (left P^{-1}Ax = P^{-1}b, right AP^{-1}y = b) is the machinery that fixes badly conditioned matrices; the algebraic preconditioner classes are SPAI, ILU, incomplete Cholesky, splitting preconditioners, and algebraic multigrid — and there is no general preconditioning technique that always works. The SPAI example shows a condition-number reduction 3962 → 40 and measurable iteration reduction in CG, though preconditioner setup time also counts. On the direct side, LU does not increase the bandwidth of banded matrices (O(n) solves); an arrow-structure matrix permutations-shows that fill-in depends on the unknown ordering; 3D PDEs quickly become infeasible even with good reordering; reordering heuristics (Cuthill-McKee, Reverse Cuthill-McKee, Minimal Degree) exist to minimize fill-in; and incomplete LU bridges direct and iterative methods, as ILU preconditioning of GMRES can converge the Poisson problem in 10 iterations instead of the hundreds otherwise.

## Deep reads

### Source 1: https://tbetcke.github.io/hpc_lecture_notes/it_solvers3.html — The Conjugate Gradient Method (Betcke & Scroggs)
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers3.html
- "A is called symmetric positive definite if xᵀAx > 0, ∀x≠0. This is equivalent to the condition that all eigenvalues of A are larger than zero."
- "For symmetric A... H_m is upper Hessenberg, but now it is also symmetric. The only possible type of matrices to satisfy this condition are tridiagonal matrices."
- "Instead of orthogonalising Av_m against all previous vectors we only need to orthogonalise against v_m and v_{m-1}... This is also called a 3-term recurrence. The big advantage is that in addition to Av_m we only need to keep v_m and v_{m-1} in memory."
- "Conjugate Gradients has a much more favourable convergence bound than steepest descent: ∥e_i∥_A ≤ 2((√κ−1)/(√κ+1))^i ∥e_0∥_A. If we choose again the example that κ=10 we obtain ∥e_i∥_A ≈ 0.52^i ∥e_0∥_A. Hence, we need around 4 iterations for each digits of accuracy instead of 11."

### Source 2: https://tbetcke.github.io/hpc_lecture_notes/it_solvers4.html — Preconditioning (Betcke & Scroggs)
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers4.html
- "For both the GMRES method and CG we have seen that the eigenvalue distribution is crucial for fast convergence... in many applications the matrices that arise naturally are badly behaved... Preconditioning is a strategy to try to modify a linear system so that it becomes more ameniable to iterative solvers."
- "We obtain either the left-preconditioned system P^{-1}Ax = P^{-1}b or the right-preconditioned system AP^{-1}y = b, where in the latter case we then additionally need to solve Px = y."
- "Classes of preconditioners include: SPAI, Incomplete LU Decomposition, Incomplete Cholesky Decomposition, Splitting Preconditioners, Algebraic Multigrid Methods."
- "There is no general preconditioning technique that always works well."
- "Let us check the condition number of the right-preconditioned system... It has been reduced by a factor 100."
- "In practice, the overall computation time is the much more important measure."

### Source 3: https://tbetcke.github.io/hpc_lecture_notes/sparse_direct_solvers.html — Sparse Direct Solvers (Betcke & Scroggs)
**URL:** https://tbetcke.github.io/hpc_lecture_notes/sparse_direct_solvers.html
- "The complexity of dense LU decomposition is (2/3)n³ + O(n²). The forward and backward substitution have quadratic complexity. Hence, this method is without modification not suitable for large systems of equations."
- "Banded matrices have a wonderful property, namely the LU decomposition does not increase the bandwidth m... linear complexity O(n). Hence, LU decomposition is a highly efficient solver for problems with small bandwidth."
- "Matrices with arrow structure... both L and U will fill up completely."
- "The difficulty with sparse direct solvers is to achieve a reordering that minimizes fill-in... heuristic reordering methods... Cuthil-McKeee, Reverse Cuthill-McKee or Minimal Degree Reorderings."
- "Three-dimensional PDE discretisations can be more problematic... sparse direct solvers quickly become infeasible even with good reordering."
- Incomplete LU: "the idea is to heuristically reduce the generated fill-in through the course of the LU decomposition by using a dropping criterion." Example: GMRES converges in 10 iterations with ILU preconditioning.

## The single fact

**The deeper waters: CG's 3-term Lanczos recurrence bounds iterations by κ, preconditioning fixes the conditioning, and fill-in decides when the sparse direct solvers themselves stop working.**

## Source list

1. `tbetcke-cg.md` — CG Method: SPD, Lanczos 3-term recurrence, CG convergence bound with κ
2. `tbetcke-preconditioning.md` — Preconditioning: left/right forms, SPAI, ILU, AMG
3. `tbetcke-sparse-direct.md` — LU, bandwidth O(n), arrow structure, fill-in, reordering, incomplete LU bridge
