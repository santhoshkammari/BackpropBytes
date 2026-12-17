# 123 — Epsilon selection

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The epsilon-selection principle for gradient checks: the two-sided finite difference d^T nabla f(x) ≈ (f(x + eps d) - f(x - eps d))/(2 eps) approximates the true gradient, and the truncation error decreases as h goes to zero but the roundoff error increases because the numerator approaches zero and subtractive cancellation destroys the digits. The total error is bounded by truncation plus roundoff: ||f'(x) - tilde delta(h)|| <= ||tau_f(h)|| + ||f(x)|| eps_mach h^{-1}. The two error terms balance when ||f(x)|| eps_mach h^{-1} ≈ C h, i.e., h ≈ K sqrt(eps_mach). For a finite-difference method of order m, the optimal spacing is h_opt ≈ eps_mach^{1/(m+1)} and the optimum total error is roughly eps_mach^{m/(m+1)}. For the common first-order formula, at most half the available machine digits can be recovered. The protocol: use two-sided differences, test multiple inputs, use random directions, compare via relative error (skipping zeros) and Pearson correlation, and record diagnostics. A working value in double precision is eps = 1e-8.

## Deep reads

### Source 1: FNC — Convergence of Finite Differences (Driscoll & Braun)
**URL:** https://tobydriscoll.net/fnc-julia/localapprox/fd-converge.html
**Author:** Tobin A. Driscoll and Richard J. Braun
- "The truncation error tau_f(h) of a finite-difference formula is dominated by a leading term O(h^m) for an integer m. This error decreases as h → 0."
- "As h → 0, the numerator approaches zero even though the values f(x+h) and f(x) are not necessarily near zero. This is the recipe for subtractive cancellation error! In fact, finite-difference formulas are inherently ill-conditioned as h → 0."
- "Combining the truncation error and the roundoff error leads to || f'(x) - tilde delta(h) || <= || tau_f(h) || + ||f(x)|| eps_mach h^{-1}."
- "At some value of h the two error contributions will be of roughly equal size. This occurs when ||f(x)|| eps_mach h^{-1} ≈ C h, or h ≈ K sqrt(eps_mach) for a constant K that depends on x and f, but not h."
- "In summary, for a first-order finite-difference method, the optimum spacing between nodes is proportional to eps_mach^{1/2}."
- "For computing with a finite-difference method of order m in the presence of roundoff, the optimal spacing of nodes satisfies h_opt ≈ eps_mach^{1/(m+1)}, and the optimum total error is roughly eps_mach^{m/(m+1)}."
- "A different statement is that for a first-order formula, at most we can expect accuracy in only about half of the available machine digits. As m increases, we get ever closer to using the full accuracy available."

### Source 2: Tim Vieira — How to Test Gradient Implementations
**URL:** https://timvieira.github.io/blog/how-to-test-gradient-implementations
**Author:** Tim Vieira
- "The main way that people test gradient computation is by comparing it against a finite-difference approximation: d^T nabla f(x) ≈ (1/(2 epsilon))(f(x + epsilon d) - f(x - epsilon d))."
- "Always use the two-sided difference formula. There is a version which doesn't add and subtract, just does one or the other. Do not use it ever."
- "Absolute difference is the devil. You should never compare vectors in absolute difference (this is Lecture 1 of any numerical methods course)."
- "Most people use relative error = ||want - got|| / ||want||, to get a scale-free error measure, but unfortunately relative error chokes when want is zero."
- "I use two metrics to test gradients: 1. Relative error (skipping zeros). 2. Pearson correlation: Checks the direction of the gradient, but allows a scale and shift transformation."

### Source 3: Alex Hayes — Numerical Gradient Checks
**URL:** https://www.alexpghayes.com/post/2017-10-18_gradient-checks
**Author:** Alex Hayes
- "We can compare our implementation of the gradient of L to a finite difference approximation of the gradient. Recall that the gradient of L, nabla_L, in a direction d in R^n at a point x in R^n is defined as d^T nabla_L(x) = lim_{epsilon→0} (L(x + epsilon d) - L(x - epsilon d))/(2 epsilon)."
- "If we take epsilon to be fixed and small, we can use this formula to approximate the gradient in any direction."
- "numerical_directional_grad <- function(f, x, d, eps = 1e-8): (f(x + eps*d) - f(x - eps*d))/(2*eps)"
- "The relative error is small, and we can feel confident that our implementation of the gradient is correct. relative_error(num_grad, ana_grad) [1] 1.003577e-08 -7.984970e-09."

## The single fact

**Epsilon is a balance**: truncation error O(h^m) decreases with h, roundoff error O(eps_mach/h) increases; the optimum for a first-order check is h_opt ≈ sqrt(eps_mach), and 1e-8 is the practical value in double precision.

## Source list

1. `fnc-fd-converge.md` — truncation vs roundoff, h_opt ≈ eps_mach^{1/(m+1)}, first-order half-digits
2. `vieira-gradcheck.md` — two-sided difference, relative error + correlation, diagnostics
3. `hayes-gcheck.md` — practical epsilon = 1e-8, linear regression gradient check, relative error
