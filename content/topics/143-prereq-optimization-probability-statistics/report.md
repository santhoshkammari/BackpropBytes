# 143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report
**Cross-ref type:** This item is a tree cross-reference (↪) inside the SciPy chapter. It links SciPy's `scipy.optimize` module to the math prereq from Part 03 Math on optimization, probability & statistics.

## What we are looking at
This item is a SciPy node that cross-references the mathematical optimization prereq. `scipy.optimize` is where the math prereq gets implemented in code: local minimization of multivariate scalar functions via `minimize` (Nelder-Mead simplex, BFGS, Newton-CG, trust-ncg, trust-krylov, trust-exact, SLSQP, trust-constr), global optimizers (basinhopping, differential evolution, shgo, dual annealing, direct, brute), least-squares minimization via `least_squares`, root finding via `root_scalar`/`root`, and linear programming / MILP via `linprog`/`milp` with the simplex and highs algorithms. The math prereq itself is: convexity (a local minimum of a convex function is also a global minimum), smooth vs non-smooth problems, conditioning and preconditioning (ill-conditioned quadratic functions make gradient methods oscillate across valleys), gradient descent and conjugate gradient methods, Newton methods that use the Hessian (second differential), and quasi-Newton methods (BFGS updating the Hessian approximation on the fly, L-BFGS for very high dimensions where the full Hessian is too costly). In code, the guiding rule is: prefer BFGS or L-BFGS when you have no gradient, and BFGS or Newton-CG when you can compute the gradient; prefer Newton-CG or TCG if you can compute the Hessian; use Nelder-Mead or Powell when the function is noisy or gradient-less; use `least_squares` for non-linear least squares and `linprog` for linear programming. This node documents that map from math to code.

## Deep reads

### Source 1: https://docs.scipy.org/doc/scipy/tutorial/optimize.html — SciPy optimization tutorial
**URL:** https://docs.scipy.org/doc/scipy/tutorial/optimize.html
- "`scipy.optimize` provides several commonly used optimization algorithms... Local minimization of multivariate scalar functions (`minimize`): Unconstrained minimization — Nelder-Mead Simplex (method='Nelder-Mead'), Broyden-Fletcher-Goldfarb-Shanno algorithm (method='BFGS'), Newton-Conjugate-Gradient algorithm (method='Newton-CG'), Trust-Region Newton-Conjugate-Gradient Algorithm (method='trust-ncg'), Trust-Region Truncated Generalized Lanczos / Conjugate Gradient Algorithm (method='trust-krylov'), Trust-Region Nearly Exact Algorithm (method='trust-exact'). Constrained minimization — Trust-Region Constrained Algorithm (method='trust-constr'), Sequential Least SQuares Programming (SLSQP) Algorithm (method='SLSQP')."
- "The simplex algorithm is probably the simplest way to minimize a fairly well-behaved function... However, because it does not use any gradient evaluations, it may take longer to find the minimum."
- "BFGS typically requires fewer function calls than the simplex algorithm even when the gradient must be estimated."
- "Global optimization aims to find the global minimum of a function within given bounds, in the presence of potentially many local minima."
- "Least-squares minimization (`least_squares`): SciPy is capable of solving robustified bound-constrained nonlinear least-squares problems."
- "Linear programming: `linprog` supports the methods simplex, interior-point, revised simplex, highs-ipm, highs-ds, and highs."

### Source 2: https://docs.scipy.org/doc/scipy/reference/optimize.html — SciPy API reference: Optimization and root finding
**URL:** https://docs.scipy.org/doc/scipy/reference/optimize.html
- "SciPy `optimize` provides functions for minimizing (or maximizing) objective functions, possibly subject to constraints. It includes solvers for nonlinear problems (with support for both local and global optimization algorithms), linear programming, constrained and nonlinear least-squares, root finding, and curve fitting."
- "The `minimize` function supports the following methods: Nelder-Mead, Powell, CG, BFGS, Newton-CG, L-BFGS-B, TNC, COBYLA, COBYQA, SLSQP, trust-constr, dogleg, trust-ncg, trust-krylov, trust-exact."
- "Global optimization: basinhopping, brute, differential_evolution, shgo, dual_annealing, direct."
- "Least-squares minimization: `least_squares`. Curve fitting: `curve_fit`. Root finding: `root_scalar` (brentq, brenth, bisect, ridder, newton, toms748, secant, halley) and `root`."
- "Linear programming / MILP: `milp`, `linprog` (simplex, interior-point, revised simplex, highs)."

### Source 3: https://scipy-lectures.org/advanced/mathematical_optimization.html — Mathematical optimization (Gaël Varoquaux)
**URL:** https://scipy-lectures.org/advanced/mathematical_optimization.html
- "Mathematical optimization deals with the problem of finding numerically minimums (or maximums or zeros) of a function. In this context, the function is called cost function, or objective function, or energy."
- "Optimizing convex functions is easy. Optimizing non-convex functions can be very hard. It can be proven that for a convex function a local minimum is also a global minimum."
- "Take home message: conditioning number and preconditioning... With ill-conditioned functions, the gradient tends not to point in the direction of the minimum."
- "The conjugate gradient solves this problem by adding a friction term: each step depends on the two last values of the gradient and sharp turns are reduced."
- "Newton methods: using the Hessian (2nd differential)... Newton methods use a local quadratic approximation to compute the jump direction."
- "Quasi-Newton methods: approximating the Hessian on the fly... BFGS (Broyden-Fletcher-Goldfarb-Shanno algorithm) refines at each step an approximation of the Hessian."
- "L-BFGS: Limited-memory BFGS Sits between BFGS and conjugate gradient: in very high dimensions (> 250) the Hessian matrix is too costly to compute and invert."
- "Without knowledge of the gradient: In general, prefer BFGS or L-BFGS... With the Hessian: If you can compute the Hessian, prefer the Newton method (Newton-CG or TCG)."
- "If you have noisy measurements: Use Nelder-Mead or Powell."
- "special case: non-linear least-squares... least squares problems, minimizing the norm of a vector function, have a specific structure that can be used in the Levenberg–Marquardt algorithm implemented in scipy.optimize.leastsq."

## The single fact
**SciPy's optimize module is the code layer of the math prereq: scipy.optimize implements gradient descent (CG), Newton (Hessian), quasi-Newton (BFGS/L-BFGS), simplex, trust-region, global, least-squares, and linear-programming solvers, while the math prereq supplies the convexity/conditioning/Hessian theory that decides which one to pick.**

## Source list
1. `scipy-optimize-tutorial.md` — SciPy optimization tutorial: minimize local, global, least_squares, linprog
2. `scipy-optimize-api.md` — Full scipy.optimize API reference: all methods, constraints, root finding, LP
3. `scipy-lectures-optimize.md` — Mathematical optimization: convexity, conditioning, gradient descent, Newton, quasi-Newton, choosing a method
