# 123 — Epsilon selection

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The epsilon-selection principle for gradient checks: the two-sided finite difference d^T nabla f(x) ≈ (f(x + eps d) - f(x - eps d))/(2 eps) approximates the true gradient, and the truncation error decreases as h goes to zero but the roundoff error increases because the numerator approaches zero and subtractive cancellation destroys the digits. The total error is bounded by truncation plus roundoff: ||f'(x) - tilde delta(h)|| <= ||tau_f(h)|| + ||f(x)|| eps_mach h^{-1}. The two error terms balance when ||f(x)|| eps_mach h^{-1} ≈ C h, i.e., h ≈ K sqrt(eps_mach). For a finite-difference method of order m, the optimal spacing is h_opt ≈ eps_mach^{1/(m+1)} and the optimum total error is roughly eps_mach^{m/(m+1)}. For the common first-order formula, at most half the available machine digits can be recovered. The protocol: use two-sided differences, test multiple inputs, use random directions, compare via relative error (skipping zeros) and Pearson correlation, and record diagnostics. A working value in double precision is eps = 1e-8.

<figure class="dg">
<svg viewBox="0 0 460 312" role="img" aria-label="The two-sided difference uses the chord through f at x minus h and x plus h, whose slope is close to the tangent at x. With f equal exp, x equal 1 and h equal 1e-8, f of x plus h is 2.718281855641863 and f of x minus h is 2.718281801276227: the first 8 digits are the same and cancel."><title>The two-sided difference uses the chord through f at x minus h and x plus h, whose slope is close to the tangent at x. With f equal exp, x equal 1 and h equal 1e-8, f of x plus h is 2.718281855641863 and f of x minus h is 2.718281801276227: the first 8 digits are the same and cancel.</title><desc>The chord between the two points gives the slope, but the two f values share their first 8 digits, so the subtraction throws those digits away.</desc>
<text class="h" x="20" y="22">Two-sided difference</text>
<text class="s mono" x="20" y="44">f′(x) ≈ (f(x+h) − f(x−h)) / 2h</text>
<path class="ln" d="M30,190 H440"/>
<polyline class="ln" points="40,180.7 55,180.0 70,179.3 85,178.5 100,177.5 115,176.4 130,175.2 145,173.8 160,172.1 175,170.2 190,168.1 205,165.6 220,162.8 235,159.5 250,155.8 265,151.5 280,146.6 295,141.0 310,134.6 325,127.3 340,118.8 355,109.1 370,98.1 385,85.4 400,70.8 415,54.1 430,35.0"/>
<path class="la dash" d="M230,166.5 L410,70.5"/>
<path class="gr dash" d="M250,155.8 V190 M320,129.8 V190 M390,80.7 V190"/>
<circle class="fa" cx="250" cy="155.8" r="4"/><circle class="fm" cx="320" cy="129.8" r="4"/><circle class="fa" cx="390" cy="80.7" r="4"/>
<text class="s" x="250" y="208" text-anchor="middle">x − h</text><text class="s" x="320" y="208" text-anchor="middle">x</text><text class="s" x="390" y="208" text-anchor="middle">x + h</text>
<text class="s ac" x="244" y="146" text-anchor="end">f(x − h)</text>
<text class="s ac" x="380" y="76" text-anchor="end">f(x + h)</text>
<text class="s ac" x="300" y="66" text-anchor="end">chord slope ≈ f′(x)</text>
<text class="s m" x="20" y="236">f = exp, x = 1, h = 1e-8:</text>
<rect class="bxw" x="93" y="243" width="80" height="44" rx="3"/>
<text class="mono" x="20" y="260">f(x+h) = 2.718281855641863</text>
<text class="mono" x="20" y="281">f(x−h) = 2.718281801276227</text>
<text class="s wa" x="20" y="306">8 equal digits cancel: about half of 16 remain</text>
</svg>
<figcaption>The chord between the two points gives the slope, but the two f values share their first 8 digits, so the subtraction throws those digits away.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Log-log sketch of derivative error against step h for exp at x equal 1. One-sided difference is best near h 1.5e-8, the square root of epsilon. Two-sided difference is best near h 6e-6, the cube root of epsilon, with much lower error."><title>Log-log sketch of derivative error against step h for exp at x equal 1. One-sided difference is best near h 1.5e-8, the square root of epsilon. Two-sided difference is best near h 6e-6, the cube root of epsilon, with much lower error.</title><desc>Sketch for f = exp at x = 1: shrinking h first cuts truncation error, then roundoff takes over; the two-sided formula bottoms out at a larger h and a far smaller error.</desc>
<text class="s m" x="10" y="18">error</text>
<path class="gr" d="M60,30 H440 M60,103 H440 M60,176 H440 M60,250 H440 M129,30 V250 M198,30 V250 M267,30 V250 M336,30 V250 M405,30 V250"/>
<path class="ln" d="M60,30 V250 H440"/>
<text class="s m" x="54" y="34" text-anchor="end">1</text><text class="s m" x="54" y="107" text-anchor="end">1e-4</text><text class="s m" x="54" y="180" text-anchor="end">1e-8</text><text class="s m" x="54" y="254" text-anchor="end">1e-12</text>
<text class="s m" x="60" y="268" text-anchor="middle">1e-12</text><text class="s m" x="198" y="268" text-anchor="middle">1e-8</text><text class="s m" x="336" y="268" text-anchor="middle">1e-4</text>
<text class="s m" x="250" y="292" text-anchor="middle">step h (log scale)</text>
<polyline class="lw" points="60.0,88.9 68.6,93.5 77.2,98.1 85.9,102.6 94.5,107.2 103.1,111.8 111.8,116.4 120.4,120.9 129.0,125.5 137.6,130.1 146.2,134.7 154.9,139.2 163.5,143.8 172.1,148.3 180.8,152.8 189.4,157.0 198.0,160.5 206.6,162.4 215.2,161.9 223.9,159.2 232.5,155.3 241.1,151.0 249.8,146.5 258.4,141.9 267.0,137.4 275.6,132.8 284.2,128.2 292.9,123.6 301.5,119.1 310.1,114.5 318.8,109.9 327.4,105.3 336.0,100.8 344.6,96.2 353.2,91.6 361.9,87.0 370.5,82.5 379.1,77.9 387.8,73.3 396.4,68.7 405.0,64.2 413.6,59.6 422.2,55.0 430.9,50.4"/>
<polyline class="lo" points="60.0,94.4 68.6,99.0 77.2,103.6 85.9,108.1 94.5,112.7 103.1,117.3 111.8,121.9 120.4,126.4 129.0,131.0 137.6,135.6 146.2,140.2 154.9,144.7 163.5,149.3 172.1,153.9 180.8,158.5 189.4,163.0 198.0,167.6 206.6,172.2 215.2,176.8 223.9,181.3 232.5,185.9 241.1,190.5 249.8,195.1 258.4,199.6 267.0,204.2 275.6,208.7 284.2,213.0 292.9,216.1 301.5,215.2 310.1,209.3 318.8,200.8 327.4,191.8 336.0,182.7 344.6,173.5 353.2,164.4 361.9,155.2 370.5,146.1 379.1,136.9 387.8,127.8 396.4,118.6 405.0,109.5 413.6,100.3 422.2,91.2 430.9,82.0"/>
<circle class="fw" cx="209" cy="162.5" r="4"/><circle class="fo" cx="296" cy="216.4" r="4"/>
<text class="s wa" x="209" y="134" text-anchor="middle">√ε ≈ 1.5e-8</text>
<text class="s ok" x="286" y="236" text-anchor="end">∛ε ≈ 6e-6</text>
<text class="s wa" x="380" y="60" text-anchor="end">one-sided, m = 1</text>
<text class="s ok" x="312" y="236">two-sided, m = 2</text>
<text class="s m" x="70" y="80">roundoff ∝ 1/h</text>
<text class="s m" x="436" y="44" text-anchor="end">truncation ∝ hᵐ</text>
</svg>
<figcaption>Sketch for f = exp at x = 1: shrinking h first cuts truncation error, then roundoff takes over; the two-sided formula bottoms out at a larger h and a far smaller error.</figcaption>
</figure>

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
