# 075 — 03 Math › Linear Algebra › Linear systems & least squares

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

One equation fixes one relation. A system fixes many at once: A x = b asks for the vector x that makes every row equation true simultaneously. When there are more equations than unknowns (the normal case with data), usually no x satisfies all of them, and the honest question changes from "solve" to "which x is closest". Least squares answers that: minimize the squared residual ‖A x − b‖². It is the engine under linear regression, signal fitting and inverse problems, and its normal equations are the first place where a numerically innocent formula (AᵀA) turns a well-posed problem into a damaged one (κ squared). This note covers systems, hyperplane geometry, existence and uniqueness, overdetermined systems, the least-squares solution, why it is a compromise, and the normal equations.

---

## Deep reads

### Source 1: Wikipedia — Least squares, Linear least squares, Normal equations
**URL:** https://en.wikipedia.org/wiki/Least_squares · https://en.wikipedia.org/wiki/Linear_least_squares

- Least squares picks the approximation that minimizes the sum of squared residuals; it is a general approximation principle, not only a solver.
- For A x = b with A ∈ R^{m×n} and m > n, an exact solution generally does not exist; the least-squares problem always does.
- Legendre published the method in 1805; Gauss published it in 1809 and claimed he had used it since 1795. The priority dispute is real history, not a footnote.
- Under Gaussian errors, least squares is maximum likelihood; under Gauss–Markov assumptions it is the best linear unbiased estimator.
- [checked]

### Source 2: Wikipedia — System of linear equations
**URL:** https://en.wikipedia.org/wiki/System_of_linear_equations

- Existence and uniqueness are stated in rank terms: consistent iff rank(A) = rank([A|b]) (Rouché–Capelli), unique iff also rank(A) = n.
- The general solution is x = x_p + x_h: one particular solution plus any element of the null space.
- Geometric picture: many equations, many hyperplanes; the solution set is their intersection.
- Square systems are not automatically nice: invertible is a condition (det A ≠ 0), not a consequence of m = n.
- [checked]

### Source 3: Wikipedia — Overdetermined system
**URL:** https://en.wikipedia.org/wiki/Overdetermined_system

- m > n: more equations than unknowns. Usually inconsistent, but "usually" is not "always" (a b built from some x is consistent).
- When inconsistent, one looks for an approximate solution, classically in the least-squares sense.
- The opposite case, m < n (underdetermined), usually has infinitely many solutions when consistent; then a selection principle (for example minimum norm) is needed.
- [checked]

### Source 4: Wikipedia — Hyperplane, Projection (linear algebra)
**URL:** https://en.wikipedia.org/wiki/Hyperplane · https://en.wikipedia.org/wiki/Projection_(linear_algebra)

- A hyperplane is {x : aᵀx = b} with a ≠ 0: an affine subspace of dimension n − 1, with normal vector a.
- In R² hyperplanes are lines, in R³ they are planes; each equation of a system is one hyperplane.
- A projection P satisfies P² = P; an orthogonal projection also satisfies Pᵀ = P.
- Least squares is the orthogonal projection of b onto the column space: b = P b + (I − P) b with (I − P)b ⊥ col(A).
- [checked]

### Source 5: Wikipedia — Ordinary least squares, Linear regression
**URL:** https://en.wikipedia.org/wiki/Ordinary_least_squares · https://en.wikipedia.org/wiki/Linear_regression

- In regression, the design matrix X has one row per observation and one column per feature; β̂ = (XᵀX)⁻¹Xᵀy.
- With an intercept column, the residuals sum to zero and the fitted line passes through the means.
- Gauss–Markov: under zero-mean, uncorrelated, equal-variance errors, OLS is BLUE (best linear unbiased estimator).
- Correlated errors call for generalized least squares with the error covariance Σ: minimize (y − Xβ)ᵀΣ⁻¹(y − Xβ).
- [checked]

### Source 6: Wikipedia — Moore–Penrose inverse
**URL:** https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse

- A⁺ is defined by four conditions: A A⁺ A = A, A⁺ A A⁺ = A⁺, (A A⁺)ᵀ = A A⁺, (A⁺ A)ᵀ = A⁺ A.
- For full column rank, A⁺ = (AᵀA)⁻¹Aᵀ; for full row rank, A⁺ = Aᵀ(AAᵀ)⁻¹.
- Via the SVD A = UΣVᵀ: A⁺ = VΣ⁺Uᵀ, inverting only the nonzero singular values.
- A⁺b is the least-squares solution of smallest norm when the minimizers are not unique.
- E. H. Moore (1920), Bjerhammar (1951), Penrose (1955) independently arrived at it.
- [checked]

### Source 7: Wikipedia — Numerical methods for linear least squares, Condition number
**URL:** https://en.wikipedia.org/wiki/Numerical_methods_for_linear_least_squares · https://en.wikipedia.org/wiki/Condition_number

- Three families: normal equations (fast, unstable), orthogonal methods (QR, SVD), and iterative methods (LSQR, LSMR) for huge sparse problems.
- Normal equations square the condition number: κ(AᵀA) = κ(A)² in the 2-norm.
- QR solves the same problem without squaring: A = QR, then minimize ‖Rx − Qᵀb‖.
- κ(A) = σ_max/σ_min measures the relative change in the solution for a relative change in the data; it is the price of the inverse, not a bug in the algorithm.
- [checked]

### Source 8: MathWorld — Least Squares Fitting, Normal Equation
**URL:** https://mathworld.wolfram.com/LeastSquaresFitting.html · https://mathworld.wolfram.com/NormalEquation.html

- The normal equation sets the gradient of the squared error to zero: AᵀA x = Aᵀb.
- For a straight-line fit, this yields the closed forms for slope and intercept from sums of x, y, xy, x².
- The name comes from "normal" in the old sense of perpendicular: the residual is perpendicular to the fitted space.
- [checked]

### Source 9: NumPy and SciPy docs, LAPACK Users' Guide
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html · https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html · https://netlib.org/lapack/lug/node27.html

- `np.linalg.lstsq` returns the least-squares solution, the sum of squared residuals, the effective rank and the singular values.
- Its default driver is `gelsd` (SVD-based); `rcond=None` cuts at machine epsilon times max(m, n).
- SciPy's `lstsq` also defaults to `gelsd`; `gels` (QR) is faster when A is full rank and well conditioned.
- LAPACK's LLS problem is exactly min ‖b − Ax‖; DGELS assumes full rank, DGELSS/DGELSD handle rank deficiency with the SVD.
- [checked]

### Source 10: MIT 18.06 Lecture 16, Boyd & Vandenberghe VMLS, Higham
**URL:** https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/ · https://web.stanford.edu/~boyd/vmls/ · https://nhigham.com/2020/03/19/what-is-a-condition-number/

- Strang's framing: when b is not in the column space, project it there; the normal equations are the projection equations.
- P = A(AᵀA)⁻¹Aᵀ is the projection; P² = P and Pᵀ = P, and trace(P) = rank(A).
- VMLS treats least squares as the central application of applied linear algebra (fitting, prediction, tomography).
- Higham: the condition number is a property of the problem, not the algorithm; it bounds the unavoidable error amplification.
- [checked]

---

## 1. Linear systems: one equation, many readings

A linear system is

A x = b, with A ∈ R^{m×n}, x ∈ R^{n}, b ∈ R^{m}.

There are two equally true readings, and switching between them is most of the skill:

- **Row reading (constraints).** Each row i gives one scalar equation aᵢᵀx = bᵢ. m equations, n unknowns.
- **Column reading (combinations).** x is a recipe: x₁a₁ + x₂a₂ + … + xₙaₙ = b, where aⱼ is column j. The question becomes: is b a combination of the columns, and with which weights?

Counts get names: m = n is square, m > n is overdetermined, m < n is underdetermined. The names describe the count, not the outcome: a square system can still be singular, and an overdetermined one can still be consistent.

The homogeneous system A x = 0 is always consistent (x = 0). Its solution set is the null space null(A), a subspace of dimension n − rank(A) (rank-nullity). If x_p is one solution of A x = b, every solution is

x = x_p + z, z ∈ null(A).

So the solution set is either empty or an affine subspace of dimension n − rank(A).

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Two views of a 2 by 2 system. Top: the row view, two lines crossing at one point, with notes that parallel lines give no point and identical lines give a whole line. Bottom: the column view, b drawn as 0.8 times column a1 plus 0.6 times column a2, with the dashed parallelogram showing the combination.">
<defs><marker id="r75a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r75ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same system, two pictures</text>
<text class="h" x="20" y="52">Row view: each equation is a hyperplane</text>
<path class="ln" d="M60,180 V80"/>
<path class="ln" d="M60,180 H230"/>
<path class="ln" d="M65,160 L220,100"/>
<path class="ln" d="M65,105 L220,165"/>
<circle class="fa" cx="136" cy="132.5" r="4"/>
<text class="s m" x="150" y="92">a₁ᵀx = b₁</text>
<text class="s m" x="150" y="172">a₂ᵀx = b₂</text>
<text class="s" x="255" y="100">Two lines cross: one point.</text>
<text class="s" x="255" y="122">Parallel: no point at all.</text>
<text class="s" x="255" y="144">Same line: a whole line.</text>
<text class="s m" x="255" y="166">m equations, m hyperplanes.</text>
<text class="h" x="20" y="214">Column view: b is a combination of the columns</text>
<path class="la" d="M100,360 L240,340" marker-end="url(#r75a)"/>
<path class="la" d="M100,360 L150,240" marker-end="url(#r75a)"/>
<path class="lo" d="M100,360 L242,272" marker-end="url(#r75ao)"/>
<path class="gr dash" d="M212,344 L242,272"/>
<path class="gr dash" d="M130,288 L242,272"/>
<text class="s" x="248" y="338">a₁</text>
<text class="s" x="158" y="236">a₂</text>
<text class="s ok" x="250" y="268">b</text>
<text class="s m" x="170" y="364">0.8 a₁</text>
<text class="s m" x="105" y="302">0.6 a₂</text>
<text class="s" x="280" y="296">x picks how far along a₁.</text>
<text class="s" x="280" y="318">y picks how far along a₂.</text>
<text class="s" x="280" y="340">b reachable: exact solution.</text>
<text class="s m" x="280" y="362">Otherwise: no exact x, only best.</text>
</svg>
<figcaption>The same Ax = b twice: rows are hyperplanes to intersect, columns are directions to combine.</figcaption>
</figure>

## 2. Equations as hyperplanes

Each row aᵢᵀx = bᵢ defines a hyperplane: the level set of the linear functional x ↦ aᵢᵀx. In R² it is a line, in R³ a plane, in Rⁿ a flat slice of dimension n − 1 (when aᵢ ≠ 0). The normal direction is the row aᵢ itself.

Solving is intersecting: the solution set is the common intersection of m hyperplanes. Three things can happen, and the picture already contains the algebra:

- Two hyperplanes can cross in a point (or lower-dimensional flat), giving a solution.
- They can be parallel and distinct, giving none.
- They can be the same hyperplane (or redundantly aligned), giving infinitely many.

The row picture explains why more data usually means inconsistency: each equation is a constraint, and constraints rarely have a common point exactly. The column picture explains what inconsistency means: b lies off the span of the columns. Least squares is the bridge between the two: stay as close to b as the column space allows.

A useful duality: b ∈ col(A) exactly when b is orthogonal to every y in null(Aᵀ). This is the **Fredholm alternative**: either A x = b is solvable, or Aᵀy = 0 with yᵀb ≠ 0 is solvable, never both. It is also the first version of the projection story.

## 3. Existence and uniqueness

Existence:

- b ∈ col(A) (the range of A), equivalently rank([A|b]) = rank(A) (**Rouché–Capelli**).
- Equivalently b ⊥ null(Aᵀ), since col(A) = null(Aᵀ)⊥.

Uniqueness, given existence:

- null(A) = {0}, equivalently rank(A) = n (**full column rank**).
- If rank(A) = r < n, there are n − r free directions: infinitely many solutions (a line, plane, …).

Putting existence and uniqueness together gives four cases. This is the table worth memorizing:

| | b ∈ col(A) (consistent) | b ∉ col(A) (inconsistent) |
|---|---|---|
| **rank(A) = n** | exactly one solution | no exact solution; exactly one least-squares x̂ |
| **rank(A) < n** | infinitely many; dimension n − r | no exact solution; infinitely many LS minimizers |

In the last cell, the minimizers form x̂ + null(A) and the pseudoinverse picks the shortest, A⁺b.

For a square matrix, unique means det(A) ≠ 0, and then x = A⁻¹b mathematically. Numerically one never forms the inverse: `np.linalg.solve` uses LU with pivoting, and that is both cheaper and more accurate.

Also worth keeping straight:

- m < n (underdetermined) can never have a unique exact solution when consistent: rank ≤ m < n leaves at least one free direction. If consistent, pick a principle: minimum norm is the standard one, x = Aᵀ(AAᵀ)⁻¹b = A⁺b.
- A square singular system behaves like a mix of cases: some b are reachable, most are not; when reachable, many x work.
- rank is about the columns, not the count: a 1000 × 3 matrix can have rank 3, a 3 × 3 matrix can have rank 1.

## 4. Overdetermined systems

m > n: more equations than unknowns. If rank(A) = n, col(A) is an n-dimensional subspace inside R^m, a thin slice; a generic b points out of it. So "usually" no exact solution.

But the qualifier matters:

- If b was produced by some x (b = A x₀), the system is consistent and the least-squares solution recovers x₀ (uniquely, when full rank).
- If b carries noise, b = A x₀ + e, no exact x exists; the best we can do is choose x to make A x close to b.
- If A is rank-deficient, even the best x is not unique; the residual-minimizing fit is unique but the coefficients are not.

The overdetermined case is the native home of least squares: many measurements, few parameters, incompatible demands. Underdetermined problems are the mirror image: few equations, many unknowns, and the need for a selection principle.

## 5. Least-squares solutions

When A x = b has no solution, minimize the distance instead:

x̂ = argmin_x ‖A x − b‖₂².

Expand the objective:

f(x) = (A x − b)ᵀ(A x − b) = xᵀAᵀA x − 2 xᵀAᵀb + bᵀb.

Differentiate (AᵀA is symmetric):

∇f(x) = 2AᵀA x − 2Aᵀb, ∇²f(x) = 2AᵀA.

Setting the gradient to zero gives the **normal equations**:

AᵀA x = Aᵀb.

The Hessian AᵀA is always positive semidefinite (xᵀAᵀA x = ‖A x‖² ≥ 0), so every critical point is a global minimum. It is positive definite exactly when rank(A) = n, which is exactly when the minimizer x̂ is unique. This is the same full-column-rank condition as before, reappearing for the same reason: the null space is the set of directions that change x but not A x.

The normal equations are always consistent, even when A x = b is not. Reason: null(AᵀA) = null(A), so col(AᵀA) = null(A)⊥ = col(Aᵀ), and Aᵀb lies in col(Aᵀ).

Geometry: A x ranges over col(A). Minimizing the distance to b means taking the closest point:

A x̂ = P b, P = orthogonal projection onto col(A).

The residual r = b − A x̂ is orthogonal to col(A):

Aᵀ(b − A x̂) = 0 ⟺ AᵀA x̂ = Aᵀb.

So the normal equations say exactly "the residual is perpendicular to every column", which is where the name comes from (normal = perpendicular, in the older sense).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The plane col(A) inside R3, a point b above it, its projection Pb in the plane, and the residual r from Pb up to b drawn perpendicular to the plane. b minus its projection is the shortest error.">
<defs><marker id="r75b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r75bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r75bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Least squares: drop b onto col(A)</text>
<path class="bx" d="M40,220 L200,180 L440,220 L280,260 Z"/>
<text class="s m" x="100" y="226">col(A)</text>
<circle class="fa" cx="150" cy="235" r="3"/>
<path class="la" d="M150,235 L318,92" marker-end="url(#r75b)"/>
<path class="lo" d="M150,235 L318,218" marker-end="url(#r75bo)"/>
<path class="lw dash" d="M318,218 L318,92" marker-end="url(#r75bw)"/>
<path class="ln" d="M310,218 L310,210 L318,210"/>
<text class="s" x="328" y="88">b</text>
<text class="s ok" x="328" y="238">Ax̂ = Pb</text>
<text class="s wa" x="328" y="158">r</text>
<text class="s" x="20" y="300">r = b − Ax̂ is orthogonal to every column: Aᵀr = 0.</text>
<text class="s m" x="20" y="320">Ax̂ is the nearest point of col(A) to b, so ‖r‖ is the smallest error.</text>
</svg>
<figcaption>Project b onto the column space; the leftover r is perpendicular to the plane.</figcaption>
</figure>

For full column rank, AᵀA is invertible and

x̂ = (AᵀA)⁻¹Aᵀb, P = A(AᵀA)⁻¹Aᵀ.

The hat matrix P is symmetric and idempotent (Pᵀ = P, P² = P) and trace(P) = rank(A) = n here. In general (rank-deficient A):

x̂ = A⁺b, A⁺ = VΣ⁺Uᵀ from A = UΣVᵀ, x̂ = Σ_{σᵢ>0} (uᵢᵀb / σᵢ) vᵢ.

The last formula is the whole numerical story in one line: directions with small σᵢ are divided by small numbers, so noise in b gets amplified by 1/σᵢ. If A has tiny singular values, the data determines x̂ poorly, no matter how clever the solver is.

## 6. Least squares as a compromise

Least squares is a choice of loss, not a law of nature. It treats every equation equally and penalizes an error by its square:

- Small errors are cheap, large errors are expensive: one outlier can dominate the fit.
- Minimizing the sum of absolute errors would behave more like a median and resist outliers.
- Minimizing the maximum error (Chebyshev, L∞) is the worst-case compromise.
- Huber loss is the practical middle: quadratic near zero, linear in the tails.

Why the square is special:

- **Probability.** If b = A x + ε with ε ~ N(0, σ²I), the log-likelihood is −(1/2σ²)‖b − A x‖² + const. Maximizing likelihood is exactly minimizing the squared error. Least squares is Gaussian maximum likelihood.
- **Statistics.** The Gauss–Markov theorem says that with zero-mean, uncorrelated, equal-variance errors, ordinary least squares is BLUE: the smallest-variance estimator among all linear unbiased ones.
- **Calculus.** The objective is quadratic, so the optimum is one linear solve. That is why it scales to huge problems.
- **Geometry.** The projection is the unique closest point, with a clean orthogonality characterization.

The compromise is literal in the residual vector: each equation pulls, and the solution balances the pulls so that their weighted sum is zero (Aᵀr = 0). The errors are not equalized; they are made orthogonal to the model's directions.

Variants that change the compromise:

- **Weighted LS**: minimize (b − Ax)ᵀW(b − Ax) → AᵀWA x = AᵀWb. Uncertain measurements get small weight.
- **Generalized LS**: W = Σ⁻¹ for correlated errors.
- **Ridge (Tikhonov)**: minimize ‖A x − b‖² + λ‖x‖² → (AᵀA + λI)x = Aᵀb. It trades a little bias for a lot of variance and tames an ill-conditioned AᵀA.

History, briefly: Legendre published the method in 1805 (on comets); Gauss published it in 1809 and claimed priority from 1795 (on planetary orbits). The method predates the linear algebra that explains it.

## 7. Normal equations

The algebra:

AᵀA x = Aᵀb.

Properties:

- AᵀA is n × n, symmetric, positive semidefinite; positive definite iff rank(A) = n.
- Its entries are dot products of columns: (AᵀA)_{jk} = aⱼᵀaₖ. The right side Aᵀb is the vector of correlations of b with each column.
- Solving it is equivalent to the least-squares problem, and it is always solvable.
- Cost: forming AᵀA is about m n² multiplications; factoring it is n³/3. For tall skinny A, the first term dominates.

The numerical catch:

κ₂(AᵀA) = κ₂(A)².

Squaring the condition number roughly doubles the number of digits lost. Concrete example, A = [[1, 1], [1, 1+ε]] with ε = 1e-8:

- κ(A) ≈ 4e8 (exactly about 4/ε).
- κ(AᵀA) = κ(A)² ≈ 1.6e17.
- In float64 (u ≈ 2.2e-16), the computed AᵀA has determinant 0.0 although the true determinant is ε² = 1e-16: the entries are O(1) and the subtraction that produces the determinant loses the whole answer to rounding. `np.linalg.solve(A.T @ A, A.T @ b)` raises `LinAlgError: Singular matrix`.
- The SVD-based `np.linalg.lstsq` still returns the correct x̂ ≈ (1e8, −1e8). That is the difference between a method that squares the condition number and one that does not.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two paths to the least-squares solution. Normal equations: A goes to AᵀA, whose condition number is κ(A) squared, about 1.6e17 in the example. QR or SVD: A goes to the factored form, whose condition number is only κ(A), about 4e8.">
<defs><marker id="r75c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r75cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="r75co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Normal equations square the conditioning</text>
<text class="s m" x="20" y="44">example: A = [[1, 1], [1, 1+1e-8]]</text>
<text class="h" x="20" y="74">Normal equations</text>
<rect class="bxa" x="20" y="84" width="80" height="40" rx="5"/>
<text class="mono" x="60" y="109" text-anchor="middle">A</text>
<path class="la" d="M100,104 H128" marker-end="url(#r75c)"/>
<rect class="bx" x="130" y="84" width="100" height="40" rx="5"/>
<text class="mono" x="180" y="109" text-anchor="middle">AᵀA</text>
<path class="lw" d="M230,104 H258" marker-end="url(#r75cw)"/>
<rect class="bxw" x="260" y="84" width="130" height="40" rx="5"/>
<text class="mono" x="325" y="103" text-anchor="middle">κ(A)²</text>
<text class="s wa" x="325" y="119" text-anchor="middle">≈ 1.6e17</text>
<text class="h" x="20" y="180">QR or SVD</text>
<rect class="bxa" x="20" y="190" width="80" height="40" rx="5"/>
<text class="mono" x="60" y="215" text-anchor="middle">A</text>
<path class="la" d="M100,210 H128" marker-end="url(#r75c)"/>
<rect class="bx" x="130" y="190" width="100" height="40" rx="5"/>
<text x="180" y="215" text-anchor="middle">QR / SVD</text>
<path class="lo" d="M230,210 H258" marker-end="url(#r75co)"/>
<rect class="bxo" x="260" y="190" width="130" height="40" rx="5"/>
<text class="mono" x="325" y="209" text-anchor="middle">κ(A)</text>
<text class="s ok" x="325" y="225" text-anchor="middle">≈ 4e8</text>
<text class="s" x="20" y="264">κ(AᵀA) = κ(A)²: squaring doubles the digits lost.</text>
<text class="s m" x="20" y="284">float64 u ≈ 2.2e-16, so κ²·u ≈ 36: no correct digits.</text>
</svg>
<figcaption>Same problem, two paths: AᵀA squares κ, a factorization does not.</figcaption>
</figure>

So why ever use the normal equations? When A is well conditioned (or is regularized, as in ridge, where AᵀA + λI is deliberately made better conditioned), they are the fastest and are the natural form for streaming/online updates and Kalman filters. When accuracy matters and A is not tame, use orthogonal methods:

- **QR**: A = QR with Q orthonormal, R upper triangular. ‖A x − b‖ = ‖R x − Qᵀb‖ + const, so solve the triangular system R x = Qᵀb. κ(R) = κ(A): no squaring. Cost about 2mn² − 2n³/3.
- **SVD**: A = UΣVᵀ, x = VΣ⁺Uᵀb. The most robust; handles rank deficiency, reveals numerical rank, and gives the minimum-norm solution. This is what `np.linalg.lstsq` does by default (`gelsd`).
- **Iterative**: for huge sparse A, LSQR/LSMR only need matrix-vector products; they iterate on the same normal-equations system but with better numerical behavior.

The practical ladder: `np.linalg.lstsq` unless you have measured that it is too slow; `np.linalg.solve(A.T@A, A.T@b)` only if κ(A) is comfortably small; never `np.linalg.inv(A.T@A) @ A.T @ b`.

## Worked example

Three equations, two unknowns:

A = [[1, 0], [0, 1], [1, 1]], b = (1, 1, 0).

The first two equations demand x = 1 and y = 1; the third demands x + y = 0. No exact solution exists: the three lines in the (x, y) plane do not share a point.

AᵀA = [[2, 1], [1, 2]], Aᵀb = (1, 1), so the normal equations are

2x + y = 1
x + 2y = 1

with solution x̂ = (1/3, 1/3).

Check:

- A x̂ = (1/3, 1/3, 2/3).
- Residual r = b − A x̂ = (2/3, 2/3, −2/3).
- Aᵀr = (2/3 − 2/3, 2/3 − 2/3) = (0, 0). ✓
- ‖r‖² = 4/3, ‖r‖ = 2/√3 ≈ 1.155.

The column space of A is the plane x + y − z = 0 in R³ (a combination of (1,0,1) and (0,1,1) is (x, y, x+y)). b = (1,1,0) is off it: 1 + 1 − 0 = 2 ≠ 0. The distance from b to the plane is |2|/√3 = 2/√3, matching the residual norm. The projection matrix is

P = A(AᵀA)⁻¹Aᵀ = (1/3) [[2, −1, 1], [−1, 2, 1], [1, 1, 2]],

and P b = (1/3, 1/3, 2/3) = A x̂, as required. Trace(P) = 2 = rank(A).

## Code

```python
import numpy as np

A = np.array([[1, 0], [0, 1], [1, 1]], float)
b = np.array([1, 1, 0], float)

x_ne = np.linalg.solve(A.T @ A, A.T @ b)          # normal equations
Q, R = np.linalg.qr(A)
x_qr = np.linalg.solve(R, Q.T @ b)                # QR, no squaring
x_svd = np.linalg.lstsq(A, b, rcond=None)[0]      # SVD (default driver)
print(x_ne, x_qr, x_svd)                         # all [1/3, 1/3]

r = b - A @ x_svd
print(np.round(A.T @ r, 12), np.sum(r**2))       # ~0, 4/3

# Conditioning: AᵀA squares it
M = np.array([[1, 1], [1, 1 + 1e-8]])
print(np.linalg.cond(M), np.linalg.cond(M) ** 2)  # 4e8, 1.6e17
print(np.linalg.det(M.T @ M))                     # 0.0 (true: 1e-16)
```

## Recall

1. What are the conditions for A x = b to have (a) at least one solution, (b) exactly one?
2. What does the normal equation AᵀA x = Aᵀb say geometrically?
3. Why is AᵀA positive definite exactly when A has full column rank?
4. If A has more columns than rows, what is special about A⁺b among the least-squares minimizers?
5. Why can the normal equations lose all accuracy on a matrix with κ(A) ≈ 1e8 in float64?
6. What is the difference between the residual-minimizing fit and the coefficient vector when A is rank-deficient?

<details><summary>Answers</summary>

1. (a) b ∈ col(A), equivalently rank([A|b]) = rank(A); (b) additionally rank(A) = n (full column rank), so the null space is trivial.
2. The residual b − A x̂ is orthogonal to the column space of A: the error has no component along any column, so the fit cannot be improved by moving in any column direction.
3. xᵀAᵀA x = ‖A x‖², which is positive for every x ≠ 0 exactly when A x ≠ 0 for every x ≠ 0, i.e. null(A) = {0}.
4. It is the minimum-norm one: among all x with the same best fit A x, A⁺b has the smallest ‖x‖.
5. κ(AᵀA) = κ(A)² ≈ 1.6e17, and κ²·u ≈ 36 with u ≈ 2.2e-16: the rounding error can exceed the solution itself. The computed AᵀA even has determinant 0 instead of 1e-16.
6. A x̂ (the projection) is unique; x̂ itself is not: x̂ + null(A) gives the same fit. A⁺b selects the shortest x̂.

</details>

## Related

- 074 Structure: subspaces, rank, determinant, definiteness: the four subspaces and rank are the vocabulary this note leans on.
- 076 Factorizations for solving: LU, QR, Cholesky are the machinery behind `solve` and least squares.
- 078 SVD: the pseudoinverse and the 1/σ noise amplification in one decomposition.
- 113 Linear regression (statistical view): the same normal equations with a probabilistic interpretation.
- 146 Regularized linear models: ridge adds λI and repairs the conditioning.
- Long read: `content/book/ch02/02-linear-algebra.md`, "Systems of Equations and the Least Squares Trick" and the QR section.
