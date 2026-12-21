# 133 — The Deeper Waters

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The deeper algorithms behind "solve the linear system": CG comes from SPD structure — Lanczos with the 3-term recurrence keeps memory constant per iteration. CG as optimization of the quadratic f(x) = ½xᵀAx − bᵀx with step d_{i+1} = r_{i+1} + β_{i+1}d_i, and an error bound ∥e_i∥_A ≤ 2((√κ−1)/(√κ+1))^i ∥e_0∥_A, so conditioning κ governs the iterations. Preconditioning (left P^{-1}Ax = P^{-1}b, right AP^{-1}y = b) is the machinery that fixes badly conditioned matrices; the algebraic preconditioner classes are SPAI, ILU, incomplete Cholesky, splitting preconditioners, and algebraic multigrid — and there is no general preconditioning technique that always works. The SPAI example shows a condition-number reduction 3962 → 40 and measurable iteration reduction in CG, though preconditioner setup time also counts. On the direct side, LU does not increase the bandwidth of banded matrices (O(n) solves); an arrow-structure matrix permutations-shows that fill-in depends on the unknown ordering; 3D PDEs quickly become infeasible even with good reordering; reordering heuristics (Cuthill-McKee, Reverse Cuthill-McKee, Minimal Degree) exist to minimize fill-in; and incomplete LU bridges direct and iterative methods, as ILU preconditioning of GMRES can converge the Poisson problem in 10 iterations instead of the hundreds otherwise.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="For any matrix, Arnoldi builds an upper Hessenberg H and must keep every basis vector, so memory grows. For a symmetric positive definite matrix, H is tridiagonal, so Lanczos and CG keep only v m minus 1, v m and A times v m."><title>For any matrix, Arnoldi builds an upper Hessenberg H and must keep every basis vector, so memory grows. For a symmetric positive definite matrix, H is tridiagonal, so Lanczos and CG keep only v m minus 1, v m and A times v m.</title><desc>Symmetry makes H tridiagonal, so each new vector needs only the last two: CG memory stays fixed per iteration.</desc>
<text class="h" x="20" y="22">Any A: Arnoldi (GMRES)</text>
<text class="h" x="260" y="22">SPD A: Lanczos (CG)</text>
<rect class="bxa" x="80" y="36" width="18" height="18"/>
<rect class="bxa" x="98" y="36" width="18" height="18"/>
<rect class="bxa" x="116" y="36" width="18" height="18"/>
<rect class="bxa" x="134" y="36" width="18" height="18"/>
<rect class="bxa" x="152" y="36" width="18" height="18"/>
<rect class="bxa" x="80" y="54" width="18" height="18"/>
<rect class="bxa" x="98" y="54" width="18" height="18"/>
<rect class="bxa" x="116" y="54" width="18" height="18"/>
<rect class="bxa" x="134" y="54" width="18" height="18"/>
<rect class="bxa" x="152" y="54" width="18" height="18"/>
<rect class="bx" x="80" y="72" width="18" height="18"/>
<rect class="bxa" x="98" y="72" width="18" height="18"/>
<rect class="bxa" x="116" y="72" width="18" height="18"/>
<rect class="bxa" x="134" y="72" width="18" height="18"/>
<rect class="bxa" x="152" y="72" width="18" height="18"/>
<rect class="bx" x="80" y="90" width="18" height="18"/>
<rect class="bx" x="98" y="90" width="18" height="18"/>
<rect class="bxa" x="116" y="90" width="18" height="18"/>
<rect class="bxa" x="134" y="90" width="18" height="18"/>
<rect class="bxa" x="152" y="90" width="18" height="18"/>
<rect class="bx" x="80" y="108" width="18" height="18"/>
<rect class="bx" x="98" y="108" width="18" height="18"/>
<rect class="bx" x="116" y="108" width="18" height="18"/>
<rect class="bxa" x="134" y="108" width="18" height="18"/>
<rect class="bxa" x="152" y="108" width="18" height="18"/>
<rect class="bxa" x="320" y="36" width="18" height="18"/>
<rect class="bxa" x="338" y="36" width="18" height="18"/>
<rect class="bx" x="356" y="36" width="18" height="18"/>
<rect class="bx" x="374" y="36" width="18" height="18"/>
<rect class="bx" x="392" y="36" width="18" height="18"/>
<rect class="bxa" x="320" y="54" width="18" height="18"/>
<rect class="bxa" x="338" y="54" width="18" height="18"/>
<rect class="bxa" x="356" y="54" width="18" height="18"/>
<rect class="bx" x="374" y="54" width="18" height="18"/>
<rect class="bx" x="392" y="54" width="18" height="18"/>
<rect class="bx" x="320" y="72" width="18" height="18"/>
<rect class="bxa" x="338" y="72" width="18" height="18"/>
<rect class="bxa" x="356" y="72" width="18" height="18"/>
<rect class="bxa" x="374" y="72" width="18" height="18"/>
<rect class="bx" x="392" y="72" width="18" height="18"/>
<rect class="bx" x="320" y="90" width="18" height="18"/>
<rect class="bx" x="338" y="90" width="18" height="18"/>
<rect class="bxa" x="356" y="90" width="18" height="18"/>
<rect class="bxa" x="374" y="90" width="18" height="18"/>
<rect class="bxa" x="392" y="90" width="18" height="18"/>
<rect class="bx" x="320" y="108" width="18" height="18"/>
<rect class="bx" x="338" y="108" width="18" height="18"/>
<rect class="bx" x="356" y="108" width="18" height="18"/>
<rect class="bxa" x="374" y="108" width="18" height="18"/>
<rect class="bxa" x="392" y="108" width="18" height="18"/>
<text class="s" x="125" y="144" text-anchor="middle">H: upper Hessenberg</text>
<text class="s" x="365" y="144" text-anchor="middle">H: tridiagonal</text>
<rect class="bxw" x="20" y="166" width="30" height="26" rx="3"/>
<text class="s mono" x="35" y="184" text-anchor="middle">v1</text>
<rect class="bxw" x="54" y="166" width="30" height="26" rx="3"/>
<text class="s mono" x="69" y="184" text-anchor="middle">v2</text>
<rect class="bxw" x="88" y="166" width="30" height="26" rx="3"/>
<text class="s mono" x="103" y="184" text-anchor="middle">v3</text>
<rect class="bxw" x="122" y="166" width="30" height="26" rx="3"/>
<text class="s mono" x="137" y="184" text-anchor="middle">v4</text>
<rect class="bxw" x="156" y="166" width="30" height="26" rx="3"/>
<text class="s mono" x="171" y="184" text-anchor="middle">v5</text>
<rect class="bxw" x="190" y="166" width="30" height="26" rx="3"/>
<text class="s mono" x="205" y="184" text-anchor="middle">v6</text>
<text class="s" x="222" y="184">…</text>
<text class="s wa" x="20" y="214">keeps every v: memory grows</text>
<rect class="bxo" x="260" y="166" width="58" height="26" rx="3"/>
<text class="s mono" x="289.0" y="184" text-anchor="middle">v[m-1]</text>
<rect class="bxo" x="324" y="166" width="50" height="26" rx="3"/>
<text class="s mono" x="349.0" y="184" text-anchor="middle">v[m]</text>
<rect class="bxo" x="380" y="166" width="62" height="26" rx="3"/>
<text class="s mono" x="411.0" y="184" text-anchor="middle">A·v[m]</text>
<text class="s ok" x="260" y="214">keeps 3 vectors: fixed</text>
</svg>
<figcaption>Symmetry makes H tridiagonal, so each new vector needs only the last two: CG memory stays fixed per iteration.</figcaption>
</figure>

## Deep reads

### Source 1: https://tbetcke.github.io/hpc_lecture_notes/it_solvers3.html — The Conjugate Gradient Method (Betcke & Scroggs)
**URL:** https://tbetcke.github.io/hpc_lecture_notes/it_solvers3.html
- "A is called symmetric positive definite if xᵀAx > 0, ∀x≠0. This is equivalent to the condition that all eigenvalues of A are larger than zero."
- "For symmetric A... H_m is upper Hessenberg, but now it is also symmetric. The only possible type of matrices to satisfy this condition are tridiagonal matrices."
- "Instead of orthogonalising Av_m against all previous vectors we only need to orthogonalise against v_m and v_{m-1}... This is also called a 3-term recurrence. The big advantage is that in addition to Av_m we only need to keep v_m and v_{m-1} in memory."
- "Conjugate Gradients has a much more favourable convergence bound than steepest descent: ∥e_i∥_A ≤ 2((√κ−1)/(√κ+1))^i ∥e_0∥_A. If we choose again the example that κ=10 we obtain ∥e_i∥_A ≈ 0.52^i ∥e_0∥_A. Hence, we need around 4 iterations for each digits of accuracy instead of 11."

<figure class="dg">
<svg viewBox="0 0 460 262" role="img" aria-label="Log plot of error against iterations for condition number 10. Steepest descent shrinks the error by about 0.82 per step and needs about 11 steps per digit; CG shrinks it by about 0.52 per step and needs about 4 steps per digit."><title>Log plot of error against iterations for condition number 10. Steepest descent shrinks the error by about 0.82 per step and needs about 11 steps per digit; CG shrinks it by about 0.52 per step and needs about 4 steps per digit.</title><desc>On a log scale both bounds are straight lines; the CG line is much steeper, about 4 steps per digit instead of 11.</desc>
<text class="h" x="20" y="18">κ = 10: error left after i steps</text>
<path class="gr" d="M56,30 H356"/>
<text class="s" x="50" y="34" text-anchor="end">1</text>
<path class="gr" d="M56,90 H356"/>
<text class="s" x="50" y="94" text-anchor="end">0.1</text>
<path class="gr" d="M56,150 H356"/>
<text class="s" x="50" y="154" text-anchor="end">0.01</text>
<path class="gr" d="M56,210 H356"/>
<text class="s" x="50" y="214" text-anchor="end">0.001</text>
<path class="ln" d="M56,24 V210 H360"/>
<text class="s" x="56" y="228" text-anchor="middle">0</text>
<text class="s" x="156" y="228" text-anchor="middle">4</text>
<text class="s" x="256" y="228" text-anchor="middle">8</text>
<text class="s" x="356" y="228" text-anchor="middle">12</text>
<text class="s" x="206" y="248" text-anchor="middle">iterations i</text>
<path class="lw" d="M56,30 L356,92.7"/>
<path class="la" d="M56,30 L320.1,210"/>
<text class="s wa" x="364" y="97.7481265176081">SD 0.82^i</text>
<text class="s ac" x="328.0876162413511" y="206">CG 0.52^i</text>
<circle class="fa" cx="144.0" cy="90" r="4"/>
<text class="s ac" x="152.0292054137837" y="80">≈4 steps</text>
<circle class="fw" cx="342.9" cy="90" r="4"/>
<text class="s wa" x="342.86115425213404" y="114" text-anchor="middle">≈11 steps</text>
</svg>
<figcaption>On a log scale both bounds are straight lines; the CG line is much steeper, about 4 steps per digit instead of 11.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 280" role="img" aria-label="An arrow matrix with its dense row and column first makes L plus U fill up completely. The same matrix reordered with the dense row and column last gives L plus U with no fill-in."><title>An arrow matrix with its dense row and column first makes L plus U fill up completely. The same matrix reordered with the dense row and column last gives L plus U with no fill-in.</title><desc>Moving the dense row and column to the end removes all fill-in: the unknown ordering decides the cost.</desc>
<defs><marker id="d137a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same matrix, two orders</text>
<text class="s" x="82" y="46" text-anchor="middle">A</text>
<text class="s" x="242" y="46" text-anchor="middle">L + U</text>
<rect class="bx" x="40" y="54" width="84" height="84"/>
<rect class="fa" x="42" y="56" width="10" height="10"/>
<rect class="fa" x="56" y="56" width="10" height="10"/>
<rect class="fa" x="70" y="56" width="10" height="10"/>
<rect class="fa" x="84" y="56" width="10" height="10"/>
<rect class="fa" x="98" y="56" width="10" height="10"/>
<rect class="fa" x="112" y="56" width="10" height="10"/>
<rect class="fa" x="42" y="70" width="10" height="10"/>
<rect class="fa" x="56" y="70" width="10" height="10"/>
<rect class="fa" x="42" y="84" width="10" height="10"/>
<rect class="fa" x="70" y="84" width="10" height="10"/>
<rect class="fa" x="42" y="98" width="10" height="10"/>
<rect class="fa" x="84" y="98" width="10" height="10"/>
<rect class="fa" x="42" y="112" width="10" height="10"/>
<rect class="fa" x="98" y="112" width="10" height="10"/>
<rect class="fa" x="42" y="126" width="10" height="10"/>
<rect class="fa" x="112" y="126" width="10" height="10"/>
<path class="ln" d="M130,96 H194" marker-end="url(#d137a)"/>
<rect class="bx" x="200" y="54" width="84" height="84"/>
<rect class="fa" x="202" y="56" width="10" height="10"/>
<rect class="fa" x="216" y="56" width="10" height="10"/>
<rect class="fa" x="230" y="56" width="10" height="10"/>
<rect class="fa" x="244" y="56" width="10" height="10"/>
<rect class="fa" x="258" y="56" width="10" height="10"/>
<rect class="fa" x="272" y="56" width="10" height="10"/>
<rect class="fa" x="202" y="70" width="10" height="10"/>
<rect class="fa" x="216" y="70" width="10" height="10"/>
<rect class="bxw" x="231" y="71" width="8" height="8"/>
<rect class="bxw" x="245" y="71" width="8" height="8"/>
<rect class="bxw" x="259" y="71" width="8" height="8"/>
<rect class="bxw" x="273" y="71" width="8" height="8"/>
<rect class="fa" x="202" y="84" width="10" height="10"/>
<rect class="bxw" x="217" y="85" width="8" height="8"/>
<rect class="fa" x="230" y="84" width="10" height="10"/>
<rect class="bxw" x="245" y="85" width="8" height="8"/>
<rect class="bxw" x="259" y="85" width="8" height="8"/>
<rect class="bxw" x="273" y="85" width="8" height="8"/>
<rect class="fa" x="202" y="98" width="10" height="10"/>
<rect class="bxw" x="217" y="99" width="8" height="8"/>
<rect class="bxw" x="231" y="99" width="8" height="8"/>
<rect class="fa" x="244" y="98" width="10" height="10"/>
<rect class="bxw" x="259" y="99" width="8" height="8"/>
<rect class="bxw" x="273" y="99" width="8" height="8"/>
<rect class="fa" x="202" y="112" width="10" height="10"/>
<rect class="bxw" x="217" y="113" width="8" height="8"/>
<rect class="bxw" x="231" y="113" width="8" height="8"/>
<rect class="bxw" x="245" y="113" width="8" height="8"/>
<rect class="fa" x="258" y="112" width="10" height="10"/>
<rect class="bxw" x="273" y="113" width="8" height="8"/>
<rect class="fa" x="202" y="126" width="10" height="10"/>
<rect class="bxw" x="217" y="127" width="8" height="8"/>
<rect class="bxw" x="231" y="127" width="8" height="8"/>
<rect class="bxw" x="245" y="127" width="8" height="8"/>
<rect class="bxw" x="259" y="127" width="8" height="8"/>
<rect class="fa" x="272" y="126" width="10" height="10"/>
<text class="s wa" x="296" y="90">fills up</text>
<text class="s wa" x="296" y="108">completely</text>
<rect class="bx" x="40" y="166" width="84" height="84"/>
<rect class="fa" x="42" y="168" width="10" height="10"/>
<rect class="fa" x="112" y="168" width="10" height="10"/>
<rect class="fa" x="56" y="182" width="10" height="10"/>
<rect class="fa" x="112" y="182" width="10" height="10"/>
<rect class="fa" x="70" y="196" width="10" height="10"/>
<rect class="fa" x="112" y="196" width="10" height="10"/>
<rect class="fa" x="84" y="210" width="10" height="10"/>
<rect class="fa" x="112" y="210" width="10" height="10"/>
<rect class="fa" x="98" y="224" width="10" height="10"/>
<rect class="fa" x="112" y="224" width="10" height="10"/>
<rect class="fa" x="42" y="238" width="10" height="10"/>
<rect class="fa" x="56" y="238" width="10" height="10"/>
<rect class="fa" x="70" y="238" width="10" height="10"/>
<rect class="fa" x="84" y="238" width="10" height="10"/>
<rect class="fa" x="98" y="238" width="10" height="10"/>
<rect class="fa" x="112" y="238" width="10" height="10"/>
<path class="ln" d="M130,208 H194" marker-end="url(#d137a)"/>
<rect class="bx" x="200" y="166" width="84" height="84"/>
<rect class="fa" x="202" y="168" width="10" height="10"/>
<rect class="fa" x="272" y="168" width="10" height="10"/>
<rect class="fa" x="216" y="182" width="10" height="10"/>
<rect class="fa" x="272" y="182" width="10" height="10"/>
<rect class="fa" x="230" y="196" width="10" height="10"/>
<rect class="fa" x="272" y="196" width="10" height="10"/>
<rect class="fa" x="244" y="210" width="10" height="10"/>
<rect class="fa" x="272" y="210" width="10" height="10"/>
<rect class="fa" x="258" y="224" width="10" height="10"/>
<rect class="fa" x="272" y="224" width="10" height="10"/>
<rect class="fa" x="202" y="238" width="10" height="10"/>
<rect class="fa" x="216" y="238" width="10" height="10"/>
<rect class="fa" x="230" y="238" width="10" height="10"/>
<rect class="fa" x="244" y="238" width="10" height="10"/>
<rect class="fa" x="258" y="238" width="10" height="10"/>
<rect class="fa" x="272" y="238" width="10" height="10"/>
<text class="s ok" x="296" y="202">no fill-in</text>
<text class="s ok" x="296" y="220">stays sparse</text>
<rect class="fa" x="40" y="262" width="10" height="10"/>
<text class="s" x="56" y="271">original nonzero</text>
<rect class="bxw" x="220" y="263" width="8" height="8"/>
<text class="s wa" x="236" y="271">new: fill-in</text>
</svg>
<figcaption>Moving the dense row and column to the end removes all fill-in: the unknown ordering decides the cost.</figcaption>
</figure>

## The single fact

**The deeper waters: CG's 3-term Lanczos recurrence bounds iterations by κ, preconditioning fixes the conditioning, and fill-in decides when the sparse direct solvers themselves stop working.**

## Source list

1. `tbetcke-cg.md` — CG Method: SPD, Lanczos 3-term recurrence, CG convergence bound with κ
2. `tbetcke-preconditioning.md` — Preconditioning: left/right forms, SPAI, ILU, AMG
3. `tbetcke-sparse-direct.md` — LU, bandwidth O(n), arrow structure, fill-in, reordering, incomplete LU bridge
