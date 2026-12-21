# 143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report
**Cross-ref type:** This item is a tree cross-reference (↪) inside the SciPy chapter. It links SciPy's `scipy.optimize` module to the math prereq from Part 03 Math on optimization, probability & statistics.

## What we are looking at
This item is a SciPy node that cross-references the mathematical optimization prereq. `scipy.optimize` is where the math prereq gets implemented in code: local minimization of multivariate scalar functions via `minimize` (Nelder-Mead simplex, BFGS, Newton-CG, trust-ncg, trust-krylov, trust-exact, SLSQP, trust-constr), global optimizers (basinhopping, differential evolution, shgo, dual annealing, direct, brute), least-squares minimization via `least_squares`, root finding via `root_scalar`/`root`, and linear programming / MILP via `linprog`/`milp` with the simplex and highs algorithms. The math prereq itself is: convexity (a local minimum of a convex function is also a global minimum), smooth vs non-smooth problems, conditioning and preconditioning (ill-conditioned quadratic functions make gradient methods oscillate across valleys), gradient descent and conjugate gradient methods, Newton methods that use the Hessian (second differential), and quasi-Newton methods (BFGS updating the Hessian approximation on the fly, L-BFGS for very high dimensions where the full Hessian is too costly). In code, the guiding rule is: prefer BFGS or L-BFGS when you have no gradient, and BFGS or Newton-CG when you can compute the gradient; prefer Newton-CG or TCG if you can compute the Hessian; use Nelder-Mead or Powell when the function is noisy or gradient-less; use `least_squares` for non-linear least squares and `linprog` for linear programming. This node documents that map from math to code.

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="Contours of the ill-conditioned quadratic f equals one half of x squared plus 10 y squared form long ellipses. Gradient descent from the start point zigzags across the valley; conjugate gradient reaches the minimum in 2 steps."><title>Contours of the ill-conditioned quadratic f equals one half of x squared plus 10 y squared form long ellipses. Gradient descent from the start point zigzags across the valley; conjugate gradient reaches the minimum in 2 steps.</title><desc>In a narrow valley the gradient points across it, so gradient descent zigzags; conjugate gradient needs only 2 steps on this 2D quadratic.</desc>
<text class="h" x="20" y="22">f = ½(x² + 10y²): long narrow valley</text>
<ellipse class="gr" cx="240" cy="120" rx="210.0" ry="66.4"/>
<ellipse class="gr" cx="240" cy="120" rx="140.0" ry="44.3"/>
<ellipse class="gr" cx="240" cy="120" rx="80.0" ry="25.3"/>
<ellipse class="gr" cx="240" cy="120" rx="36.0" ry="11.4"/>
<polyline class="lw" points="60.0,84.0 82.0,127.9 138.4,99.7 150.8,124.5 182.6,108.5 189.6,122.5 207.6,113.5 211.6,121.4 221.7,116.3 224.0,120.8 229.7,117.9 230.9,120.5 234.2,118.8"/>
<polyline class="la dash" points="60.0,84.0 82.0,127.9 240.0,120.0"/>
<circle class="fa" cx="60.0" cy="84.0" r="4"/>
<circle class="fa" cx="82.0" cy="127.9" r="4"/>
<circle class="fa" cx="240.0" cy="120.0" r="4"/>
<circle class="fo" cx="240.0" cy="120.0" r="5"/>
<text class="s" x="60.0" y="74.0" text-anchor="middle">start</text>
<text class="s wa" x="20" y="206">gradient descent: zigzags across the valley</text>
<text class="s ac" x="20" y="226">conjugate gradient (dashed): 2 steps</text>
</svg>
<figcaption>In a narrow valley the gradient points across it, so gradient descent zigzags; conjugate gradient needs only 2 steps on this 2D quadratic.</figcaption>
</figure>

## Deep reads

### Source 1: https://docs.scipy.org/doc/scipy/tutorial/optimize.html — SciPy optimization tutorial
**URL:** https://docs.scipy.org/doc/scipy/tutorial/optimize.html
- "`scipy.optimize` provides several commonly used optimization algorithms... Local minimization of multivariate scalar functions (`minimize`): Unconstrained minimization — Nelder-Mead Simplex (method='Nelder-Mead'), Broyden-Fletcher-Goldfarb-Shanno algorithm (method='BFGS'), Newton-Conjugate-Gradient algorithm (method='Newton-CG'), Trust-Region Newton-Conjugate-Gradient Algorithm (method='trust-ncg'), Trust-Region Truncated Generalized Lanczos / Conjugate Gradient Algorithm (method='trust-krylov'), Trust-Region Nearly Exact Algorithm (method='trust-exact'). Constrained minimization — Trust-Region Constrained Algorithm (method='trust-constr'), Sequential Least SQuares Programming (SLSQP) Algorithm (method='SLSQP')."
- "The simplex algorithm is probably the simplest way to minimize a fairly well-behaved function... However, because it does not use any gradient evaluations, it may take longer to find the minimum."
- "BFGS typically requires fewer function calls than the simplex algorithm even when the gradient must be estimated."
- "Global optimization aims to find the global minimum of a function within given bounds, in the presence of potentially many local minima."
- "Least-squares minimization (`least_squares`): SciPy is capable of solving robustified bound-constrained nonlinear least-squares problems."
- "Linear programming: `linprog` supports the methods simplex, interior-point, revised simplex, highs-ipm, highs-ds, and highs."

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="Left: a convex bowl with one minimum, which minimize finds. Right: a non-convex curve with a local and a global minimum; minimize may stop at the local one, so global optimizers such as basinhopping or shgo are used."><title>Left: a convex bowl with one minimum, which minimize finds. Right: a non-convex curve with a local and a global minimum; minimize may stop at the local one, so global optimizers such as basinhopping or shgo are used.</title><desc>For a convex function any local minimum is the global one; with many local minima you need a global optimizer.</desc>
<text class="h" x="20" y="22">convex</text>
<text class="h" x="250" y="22">not convex</text>
<rect class="bx" x="20" y="30" width="210" height="172" rx="6"/>
<rect class="bx" x="250" y="30" width="210" height="172" rx="6"/>
<polyline class="la" points="30.0,40.0 31.6,44.3 33.2,48.5 34.8,52.7 36.3,56.8 37.9,60.8 39.5,64.7 41.1,68.6 42.7,72.4 44.2,76.1 45.8,79.7 47.4,83.3 49.0,86.8 50.6,90.2 52.2,93.6 53.8,96.9 55.3,100.1 56.9,103.2 58.5,106.3 60.1,109.3 61.7,112.2 63.2,115.1 64.8,117.9 66.4,120.6 68.0,123.2 69.6,125.8 71.2,128.3 72.8,130.7 74.3,133.0 75.9,135.3 77.5,137.5 79.1,139.6 80.7,141.7 82.2,143.7 83.8,145.6 85.4,147.4 87.0,149.2 88.6,150.9 90.2,152.5 91.8,154.1 93.3,155.6 94.9,157.0 96.5,158.3 98.1,159.6 99.7,160.8 101.2,161.9 102.8,162.9 104.4,163.9 106.0,164.8 107.6,165.6 109.2,166.4 110.8,167.1 112.3,167.7 113.9,168.2 115.5,168.7 117.1,169.1 118.7,169.4 120.2,169.7 121.8,169.9 123.4,170.0 125.0,170.0 126.6,170.0 128.2,169.9 129.8,169.7 131.3,169.4 132.9,169.1 134.5,168.7 136.1,168.2 137.7,167.7 139.2,167.1 140.8,166.4 142.4,165.6 144.0,164.8 145.6,163.9 147.2,162.9 148.8,161.9 150.3,160.8 151.9,159.6 153.5,158.3 155.1,157.0 156.7,155.6 158.2,154.1 159.8,152.5 161.4,150.9 163.0,149.2 164.6,147.4 166.2,145.6 167.8,143.7 169.3,141.7 170.9,139.6 172.5,137.5 174.1,135.3 175.7,133.0 177.2,130.7 178.8,128.3 180.4,125.8 182.0,123.2 183.6,120.6 185.2,117.9 186.8,115.1 188.3,112.2 189.9,109.3 191.5,106.3 193.1,103.2 194.7,100.1 196.2,96.9 197.8,93.6 199.4,90.2 201.0,86.8 202.6,83.3 204.2,79.7 205.8,76.1 207.3,72.4 208.9,68.6 210.5,64.7 212.1,60.8 213.7,56.8 215.2,52.7 216.8,48.5 218.4,44.3 220.0,40.0"/>
<circle class="fo" cx="125" cy="170" r="5"/>
<text class="s ok" x="125" y="146" text-anchor="middle">one min</text>
<polyline class="la" points="260.0,47.1 261.6,59.6 263.2,71.2 264.8,82.0 266.3,92.0 267.9,101.2 269.5,109.7 271.1,117.4 272.7,124.5 274.2,130.9 275.8,136.7 277.4,141.9 279.0,146.6 280.6,150.7 282.2,154.2 283.8,157.3 285.3,159.9 286.9,162.1 288.5,163.9 290.1,165.2 291.7,166.2 293.2,166.9 294.8,167.2 296.4,167.3 298.0,167.0 299.6,166.5 301.2,165.7 302.8,164.8 304.3,163.6 305.9,162.2 307.5,160.7 309.1,159.1 310.7,157.3 312.2,155.3 313.8,153.3 315.4,151.2 317.0,149.1 318.6,146.8 320.2,144.6 321.8,142.3 323.3,140.0 324.9,137.7 326.5,135.4 328.1,133.1 329.7,130.9 331.2,128.7 332.8,126.5 334.4,124.4 336.0,122.4 337.6,120.4 339.2,118.5 340.8,116.7 342.3,115.0 343.9,113.4 345.5,111.9 347.1,110.5 348.7,109.3 350.2,108.1 351.8,107.1 353.4,106.2 355.0,105.4 356.6,104.7 358.2,104.2 359.8,103.8 361.3,103.5 362.9,103.4 364.5,103.3 366.1,103.4 367.7,103.7 369.2,104.0 370.8,104.4 372.4,105.0 374.0,105.7 375.6,106.4 377.2,107.3 378.8,108.2 380.3,109.3 381.9,110.4 383.5,111.5 385.1,112.8 386.7,114.1 388.2,115.4 389.8,116.7 391.4,118.1 393.0,119.5 394.6,120.9 396.2,122.3 397.8,123.6 399.3,124.9 400.9,126.2 402.5,127.3 404.1,128.4 405.7,129.5 407.2,130.4 408.8,131.1 410.4,131.7 412.0,132.2 413.6,132.5 415.2,132.6 416.8,132.4 418.3,132.1 419.9,131.4 421.5,130.5 423.1,129.3 424.7,127.8 426.2,125.9 427.8,123.7 429.4,121.0 431.0,118.0 432.6,114.5 434.2,110.6 435.8,106.2 437.3,101.2 438.9,95.7 440.5,89.7 442.1,83.1 443.7,75.8 445.2,67.9 446.8,59.3 448.4,50.0 450.0,40.0"/>
<circle class="fo" cx="295.8" cy="167.3" r="5"/>
<text class="s ok" x="295.77241379310345" y="191.28042421215048" text-anchor="middle">global</text>
<circle class="fw" cx="415.0" cy="132.6" r="5"/>
<text class="s wa" x="414.9810344827586" y="156.5641373042837" text-anchor="middle">local</text>
<text class="s" x="125" y="224" text-anchor="middle">minimize finds it</text>
<text class="s" x="355" y="224" text-anchor="middle">minimize may stop at local</text>
<text class="s mono" x="355" y="242" text-anchor="middle">→ basinhopping, shgo</text>
</svg>
<figcaption>For a convex function any local minimum is the global one; with many local minima you need a global optimizer.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="A chain of questions: linear cost with limits goes to linprog or milp; a sum of squares to least_squares; many local minima to basinhopping or shgo; noisy values to Nelder-Mead or Powell; a known Hessian to Newton-CG or trust-ncg; otherwise BFGS, or L-BFGS above 250 dimensions."><title>A chain of questions: linear cost with limits goes to linprog or milp; a sum of squares to least_squares; many local minima to basinhopping or shgo; noisy values to Nelder-Mead or Powell; a known Hessian to Newton-CG or trust-ncg; otherwise BFGS, or L-BFGS above 250 dimensions.</title><desc>Ask about the problem shape first, then what you know about f; most smooth problems end at BFGS or L-BFGS.</desc>
<defs><marker id="d142a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d142b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Which scipy.optimize tool?</text>
<rect class="bx" x="20" y="36" width="180" height="32" rx="5"/>
<text class="s" x="110" y="57" text-anchor="middle">linear cost, limits?</text>
<path class="la" d="M200,52 H250" marker-end="url(#d142a)"/>
<text class="s m" x="225" y="46" text-anchor="middle">yes</text>
<rect class="bxa" x="252" y="36" width="212" height="32" rx="5"/>
<text class="s mono" x="358" y="57" text-anchor="middle">linprog / milp</text>
<path class="ln" d="M110,68 V80" marker-end="url(#d142b)"/>
<text class="s m" x="118" y="78">no</text>
<rect class="bx" x="20" y="82" width="180" height="32" rx="5"/>
<text class="s" x="110" y="103" text-anchor="middle">sum of squares?</text>
<path class="la" d="M200,98 H250" marker-end="url(#d142a)"/>
<text class="s m" x="225" y="92" text-anchor="middle">yes</text>
<rect class="bxa" x="252" y="82" width="212" height="32" rx="5"/>
<text class="s mono" x="358" y="103" text-anchor="middle">least_squares</text>
<path class="ln" d="M110,114 V126" marker-end="url(#d142b)"/>
<text class="s m" x="118" y="124">no</text>
<rect class="bx" x="20" y="128" width="180" height="32" rx="5"/>
<text class="s" x="110" y="149" text-anchor="middle">many local minima?</text>
<path class="la" d="M200,144 H250" marker-end="url(#d142a)"/>
<text class="s m" x="225" y="138" text-anchor="middle">yes</text>
<rect class="bxa" x="252" y="128" width="212" height="32" rx="5"/>
<text class="s mono" x="358" y="149" text-anchor="middle">basinhopping, shgo</text>
<path class="ln" d="M110,160 V172" marker-end="url(#d142b)"/>
<text class="s m" x="118" y="170">no</text>
<rect class="bx" x="20" y="174" width="180" height="32" rx="5"/>
<text class="s" x="110" y="195" text-anchor="middle">values noisy?</text>
<path class="la" d="M200,190 H250" marker-end="url(#d142a)"/>
<text class="s m" x="225" y="184" text-anchor="middle">yes</text>
<rect class="bxa" x="252" y="174" width="212" height="32" rx="5"/>
<text class="s mono" x="358" y="195" text-anchor="middle">Nelder-Mead, Powell</text>
<path class="ln" d="M110,206 V218" marker-end="url(#d142b)"/>
<text class="s m" x="118" y="216">no</text>
<rect class="bx" x="20" y="220" width="180" height="32" rx="5"/>
<text class="s" x="110" y="241" text-anchor="middle">Hessian known?</text>
<path class="la" d="M200,236 H250" marker-end="url(#d142a)"/>
<text class="s m" x="225" y="230" text-anchor="middle">yes</text>
<rect class="bxa" x="252" y="220" width="212" height="32" rx="5"/>
<text class="s mono" x="358" y="241" text-anchor="middle">Newton-CG, trust-ncg</text>
<path class="ln" d="M110,252 V264" marker-end="url(#d142b)"/>
<text class="s m" x="118" y="262">no</text>
<rect class="bx" x="20" y="266" width="180" height="32" rx="5"/>
<text class="s" x="110" y="287" text-anchor="middle">otherwise</text>
<path class="la" d="M200,282 H250" marker-end="url(#d142a)"/>
<rect class="bxo" x="252" y="266" width="212" height="32" rx="5"/>
<text class="s mono" x="358" y="287" text-anchor="middle">BFGS; L-BFGS &gt; 250 dim</text>
</svg>
<figcaption>Ask about the problem shape first, then what you know about f; most smooth problems end at BFGS or L-BFGS.</figcaption>
</figure>

## The single fact
**SciPy's optimize module is the code layer of the math prereq: scipy.optimize implements gradient descent (CG), Newton (Hessian), quasi-Newton (BFGS/L-BFGS), simplex, trust-region, global, least-squares, and linear-programming solvers, while the math prereq supplies the convexity/conditioning/Hessian theory that decides which one to pick.**

## Source list
1. `scipy-optimize-tutorial.md` — SciPy optimization tutorial: minimize local, global, least_squares, linprog
2. `scipy-optimize-api.md` — Full scipy.optimize API reference: all methods, constraints, root finding, LP
3. `scipy-lectures-optimize.md` — Mathematical optimization: convexity, conditioning, gradient descent, Newton, quasi-Newton, choosing a method
