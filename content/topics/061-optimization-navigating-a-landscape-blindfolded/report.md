# 061 — Optimization — Navigating a Landscape Blindfolded

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Optimization is finding the input that makes a function as small as possible:

    min over x of f(x)

The blindfold is the point. In almost every real problem you never see f: you can query it at one point, feel the slope there, maybe the curvature, but the whole surface stays hidden. Training a model is the extreme case - millions of weights, a loss that depends on a random batch, no picture at all - yet the same handful of ideas decide whether it converges in minutes or never.

Everything below is about what to do with that little information: how to pick a direction from a slope, how far to step, what to remember from the last steps, and when to trust curvature. `scipy.optimize` is where these ideas become functions you call: `minimize` (BFGS, Newton-CG, trust-region methods, Nelder-Mead, SLSQP...), `least_squares`, `linprog`, global optimizers like `basinhopping` and `differential_evolution`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="An unseen landscape drawn as ellipse contours. A hiker stands at one point. The only thing felt is the slope arrow pointing downhill, perpendicular to the contour line through the point; the bottom of the landscape is somewhere in the fog.">
<text class="h" x="20" y="22">the landscape is hidden, the slope is not</text>
<ellipse class="gr" cx="240" cy="130" rx="200.0" ry="80.0"/>
<ellipse class="gr" cx="240" cy="130" rx="150.0" ry="60.0"/>
<ellipse class="gr" cx="240" cy="130" rx="100.0" ry="40.0"/>
<ellipse class="gr" cx="240" cy="130" rx="50.0" ry="20.0"/>
<path class="ln dash" d="M156.1,72.7 L83.9,107.3"/>
<text class="s m" x="87.9" y="111.3">level set</text>
<circle class="fa" cx="120.0" cy="90.0" r="5"/>
<text class="s" x="112.0" y="80.0" text-anchor="end">you are here</text>
<path class="la" d="M120.0,90.0 L146.8,145.9"/>
<text class="s ac" x="152.8" y="150.9">−∇f(x)</text>
<circle class="fo" cx="240" cy="130" r="3"/>
<text class="s m" x="248" y="148">the bottom: unseen</text>
<text class="s m" x="20" y="240">each step: measure the slope, move a little, measure again</text>
</svg>
<figcaption>You never see the whole surface; you only feel the slope and the height under your feet, and the slope is always perpendicular to the level set you are standing on.</figcaption>
</figure>

## Deep reads

### Source 1: CMU 10-725, Lecture 6 - Gradient descent convergence analysis
**URL:** https://www.stat.cmu.edu/~ryantibs/convexopt-F13/scribes/lec6.pdf

- With only convexity and smoothness, gradient descent converges at O(1/k) in function value.
- Add strong convexity (a lower bound on curvature) and the rate becomes linear: the error is multiplied by a constant factor each step, so the log-error falls on a straight line.
- The constant is governed by the condition number κ = L/μ (largest over smallest curvature), not by the problem size.
- The analysis is the standard three-step template: descent lemma (smoothness bounds f(x⁺) by f(x) − a little), then lower bound by strong convexity, then telescope.

### Source 2: MIT 18.335, Lecture 30 - Quasi-Newton optimization
**URL:** https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/1b52b607c223977b35ba1d826e4d8df1_MIT18_335JS19_lec30.pdf

- The Newton step is d = −H⁻¹∇f: it minimizes the local quadratic model exactly.
- Quasi-Newton methods approximate H (or H⁻¹) from gradients alone, using the secant condition H⁺(x⁺ − x) ≈ ∇f(x⁺) − ∇f(x).
- BFGS is the most popular update; storing the inverse costs Θ(n²) memory and Θ(n²) work per step.
- L-BFGS stores only the last m rank-1 updates: Θ(mn) memory and work, which is what makes it usable for large n.
- The update only needs gradient differences, so quasi-Newton works wherever a gradient is cheap - no Hessian assembly, no linear solve with H.

### Source 3: Dive into Deep Learning - Momentum, Adam, AdamW
**URLs:** http://d2l.smola.org/chapter_optimization/momentum.html, https://d2l.ai/chapter_optimization/adam.html

- Momentum accumulates a velocity v ← βv + g and steps with −ηv. On ill-conditioned problems the oscillating component cancels while the consistent component adds up.
- Nesterov momentum evaluates the gradient at the look-ahead point x − ηβv, not at x, which corrects overshoot earlier.
- Adam keeps two running averages: m of the gradient (momentum) and v of its square (per-coordinate scale), then steps by η m̂ / (√v̂ + ε).
- The bias correction m̂ = m/(1−β1^t), v̂ = v/(1−β2^t) matters in the first steps, when both averages are still pulled toward zero.
- Defaults: η = 1e-3, β1 = 0.9, β2 = 0.999, ε = 1e-8. Large models often use β2 = 0.95 and a much smaller ε.
- AdamW decouples the weight decay from the gradient: x ← x − η m̂/(√v̂ + ε) − ηλx. Under Adam, adding λx to the gradient does not act like plain weight decay, because the preconditioner rescales it coordinate by coordinate.

### Source 4: Dauphin et al. 2014 - Identifying and attacking the saddle point problem
**URL:** https://proceedings.neurips.cc/paper_files/paper/2014/file/04192426585542c54b96ba14445be996-Paper.pdf

- In high-dimensional non-convex optimization, critical points with high error are exponentially more likely to be saddle points than local minima.
- A saddle has directions of negative curvature; gradient descent slows to a crawl near one because the gradient vanishes there.
- Random matrix theory says the Hessian of a deep network has many negative eigenvalues, so "stuck at a local minimum" is usually a wrong diagnosis.
- Their fix: saddle-free Newton - take the absolute value of the Hessian eigenvalues in the Newton step, so negative-curvature directions are followed downhill too.

### Source 5: SciPy - minimize documentation
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html

- One call, one objective: `minimize(fun, x0, method=..., jac=..., hess=..., bounds=..., constraints=...)`.
- Unconstrained methods: Nelder-Mead, Powell, CG, BFGS, Newton-CG, L-BFGS-B, TNC, trust-constr, dogleg, trust-ncg, trust-krylov, trust-exact.
- `jac` can be a callable, True (fun also returns the gradient), or omitted (finite-difference estimate); `hess` can be a Hessian or, for the trust-region methods, a Hessian-vector product.
- Every method returns `x`, `fun`, `nit`, `nfev`, `njev`, `success` and `message` - always check `success`, never just read `x`.
- Conventions: minimize only, always; maximize by minimizing −f; constraints and bounds only for the methods that support them.

### Source 6: Wikipedia - Gradient descent and Rosenbrock function
**URLs:** https://en.wikipedia.org/wiki/Gradient_descent, https://en.wikipedia.org/wiki/Rosenbrock_function

- Gradient descent is x ← x − η∇f; for a quadratic with Hessian A, the error along eigenvector i is multiplied by (1 − ηλi) each step.
- Stability needs η < 2/λmax; the best fixed step for a quadratic is η = 2/(λmax + λmin), which balances the two rates.
- For that step the convergence factor is (κ − 1)/(κ + 1) - almost 1 when κ is large, hence the slow crawl along narrow valleys.
- The Rosenbrock function f(x,y) = (a−x)² + b(y−x²)² (a=1, b=100) has its global minimum at (1,1) with f = 0, inside a curved banana-shaped valley.
- Its Hessian at the minimum has eigenvalues ≈ 0.4 and ≈ 1001.6, so κ ≈ 2500 right at the solution: the valley is narrow even where you want to stop.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two parabolas crossing at one point: along one axis the function rises away from the point, along the other it falls. The gradient is zero at the crossing, but it is a saddle, not a minimum.">
<text class="h" x="20" y="22">saddle: flat, but not a bottom</text>
<polyline class="la" points="90.0,45.0 92.5,48.0 95.0,50.9 97.6,53.8 100.1,56.7 102.6,59.5 105.1,62.2 107.6,64.9 110.2,67.6 112.7,70.2 115.2,72.7 117.7,75.2 120.3,77.6 122.8,80.0 125.3,82.4 127.8,84.7 130.3,86.9 132.9,89.1 135.4,91.2 137.9,93.3 140.4,95.3 142.9,97.3 145.5,99.3 148.0,101.1 150.5,103.0 153.0,104.7 155.5,106.5 158.1,108.1 160.6,109.8 163.1,111.4 165.6,112.9 168.2,114.4 170.7,115.8 173.2,117.1 175.7,118.5 178.2,119.7 180.8,121.0 183.3,122.1 185.8,123.2 188.3,124.3 190.8,125.3 193.4,126.3 195.9,127.2 198.4,128.1 200.9,128.9 203.4,129.7 206.0,130.4 208.5,131.0 211.0,131.6 213.5,132.2 216.1,132.7 218.6,133.2 221.1,133.6 223.6,133.9 226.1,134.2 228.7,134.5 231.2,134.7 233.7,134.8 236.2,134.9 238.7,135.0 241.3,135.0 243.8,134.9 246.3,134.8 248.8,134.7 251.3,134.5 253.9,134.2 256.4,133.9 258.9,133.6 261.4,133.2 263.9,132.7 266.5,132.2 269.0,131.6 271.5,131.0 274.0,130.4 276.6,129.7 279.1,128.9 281.6,128.1 284.1,127.2 286.6,126.3 289.2,125.3 291.7,124.3 294.2,123.2 296.7,122.1 299.2,121.0 301.8,119.7 304.3,118.5 306.8,117.1 309.3,115.8 311.8,114.4 314.4,112.9 316.9,111.4 319.4,109.8 321.9,108.1 324.5,106.5 327.0,104.7 329.5,103.0 332.0,101.1 334.5,99.3 337.1,97.3 339.6,95.3 342.1,93.3 344.6,91.2 347.1,89.1 349.7,86.9 352.2,84.7 354.7,82.4 357.2,80.0 359.7,77.6 362.3,75.2 364.8,72.7 367.3,70.2 369.8,67.6 372.4,64.9 374.9,62.2 377.4,59.5 379.9,56.7 382.4,53.8 385.0,50.9 387.5,48.0 390.0,45.0"/>
<polyline class="lw" points="90.0,225.0 92.5,222.0 95.0,219.1 97.6,216.2 100.1,213.3 102.6,210.5 105.1,207.8 107.6,205.1 110.2,202.4 112.7,199.8 115.2,197.3 117.7,194.8 120.3,192.4 122.8,190.0 125.3,187.6 127.8,185.3 130.3,183.1 132.9,180.9 135.4,178.8 137.9,176.7 140.4,174.7 142.9,172.7 145.5,170.7 148.0,168.9 150.5,167.0 153.0,165.3 155.5,163.5 158.1,161.9 160.6,160.2 163.1,158.6 165.6,157.1 168.2,155.6 170.7,154.2 173.2,152.9 175.7,151.5 178.2,150.3 180.8,149.0 183.3,147.9 185.8,146.8 188.3,145.7 190.8,144.7 193.4,143.7 195.9,142.8 198.4,141.9 200.9,141.1 203.4,140.3 206.0,139.6 208.5,139.0 211.0,138.4 213.5,137.8 216.1,137.3 218.6,136.8 221.1,136.4 223.6,136.1 226.1,135.8 228.7,135.5 231.2,135.3 233.7,135.2 236.2,135.1 238.7,135.0 241.3,135.0 243.8,135.1 246.3,135.2 248.8,135.3 251.3,135.5 253.9,135.8 256.4,136.1 258.9,136.4 261.4,136.8 263.9,137.3 266.5,137.8 269.0,138.4 271.5,139.0 274.0,139.6 276.6,140.3 279.1,141.1 281.6,141.9 284.1,142.8 286.6,143.7 289.2,144.7 291.7,145.7 294.2,146.8 296.7,147.9 299.2,149.0 301.8,150.3 304.3,151.5 306.8,152.9 309.3,154.2 311.8,155.6 314.4,157.1 316.9,158.6 319.4,160.2 321.9,161.9 324.5,163.5 327.0,165.3 329.5,167.0 332.0,168.9 334.5,170.7 337.1,172.7 339.6,174.7 342.1,176.7 344.6,178.8 347.1,180.9 349.7,183.1 352.2,185.3 354.7,187.6 357.2,190.0 359.7,192.4 362.3,194.8 364.8,197.3 367.3,199.8 369.8,202.4 372.4,205.1 374.9,207.8 377.4,210.5 379.9,213.3 382.4,216.2 385.0,219.1 387.5,222.0 390.0,225.0"/>
<circle class="fa" cx="240" cy="135" r="5"/>
<text class="s m" x="240" y="123" text-anchor="middle">∇f = 0 here</text>
<text class="s ac" x="96" y="36">f rises this way: λ &gt; 0</text>
<text class="s wa" x="96" y="248">f falls this way: λ &lt; 0</text>
<text class="s m" x="20" y="270">the Hessian decides: λ &gt; 0 minimum, λ &lt; 0 saddle</text>
</svg>
<figcaption>At a saddle the slope is zero, so a gradient method slows to a crawl, but one direction still leads down: the curvature, not the gradient, tells you where.</figcaption>
gd 0.7094
hb 0.3498
</figure>

## The landscape

Everything the optimizer knows is local. At a point x it can ask three questions, at three very different prices:

| You can compute | Cost | What it buys you |
|---|---|---|
| f(x) | one function call | compare two points, decide a step size |
| ∇f(x) | one backward pass, ~2x f | a direction: the steepest way down |
| ∇²f(x) | n backward passes, or a structure trick | curvature: how fast the slope changes |

A point where ∇f = 0 is a critical point. The Hessian decides what kind: all eigenvalues positive is a minimum, all negative a maximum, mixed signs a saddle. Convex functions have exactly one kind of critical point (a global minimum), which is why convexity is such a big deal - local information then certifies a global answer.

For anything non-convex (every neural network) the Hessian at a critical point is usually mixed. In n dimensions, a random critical point is a minimum only if all n eigenvalues happen to be positive; the probability collapses as n grows, so saddle points dominate. That is the modern picture: training does not usually get stuck at a bad local minimum, it slows down on a saddle or a plateau.

Around a point, the second-order Taylor model is the only picture we ever have:

    f(x + d) ≈ f(x) + ∇f(x)ᵀd + ½ dᵀ∇²f(x) d

Every method in this note is a different answer to "what do I do with this model?" - follow its linear part (gradient descent), solve it exactly (Newton), approximate its Hessian (quasi-Newton), or trust it only inside a small ball (trust region).

## Conditioning: the one number that predicts pain

For a quadratic f(x) = ½xᵀAx the level sets are ellipses whose axes are eigenvectors of A, with axis lengths proportional to 1/√λ. The condition number

    κ = λmax / λmin

is the ratio between the longest and the shortest axis. It is the single number that predicts how hard a smooth problem is for a first-order method.

Why: gradient descent multiplies the error along eigenvector i by (1 − ηλi) every step. One η has to serve all λi at once. To keep the largest one stable (η < 2/λmax) you are forced into tiny relative progress on the smallest one, so the error along the flat direction shrinks by roughly 1 − 2/κ per step. Total steps to reach error ε:

    O(κ log(1/ε))

A factor of 10 in κ costs a factor of 10 in steps. This is why normalizing inputs, whitening, and preconditioning matter so much: they change κ, not the algorithm.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Ellipse contours of f equals half of x squared plus 10 y squared, very elongated. Gradient descent from a point on the right bounces from one wall of the valley to the other, zigzagging, while creeping along the valley floor.">
<text class="h" x="20" y="22">κ = 10: steep walls, shallow floor</text>
<ellipse class="gr" cx="240" cy="145" rx="60.0" ry="19.0"/>
<ellipse class="gr" cx="240" cy="145" rx="120.0" ry="37.9"/>
<ellipse class="gr" cx="240" cy="145" rx="180.0" ry="56.9"/>
<polyline class="lw" points="306.0,79.0 294.0,199.0 284.2,100.8 276.1,181.1 269.6,115.4 264.2,169.2 259.8,125.2 256.2,161.2 253.3,131.7 250.8,155.8 248.9,136.1"/>
<circle class="fw" cx="306.0" cy="79.0" r="2.8"/>
<circle class="fw" cx="294.0" cy="199.0" r="2.8"/>
<circle class="fw" cx="284.2" cy="100.8" r="2.8"/>
<circle class="fw" cx="276.1" cy="181.1" r="2.8"/>
<circle class="fw" cx="269.6" cy="115.4" r="2.8"/>
<circle class="fw" cx="264.2" cy="169.2" r="2.8"/>
<circle class="fw" cx="259.8" cy="125.2" r="2.8"/>
<circle class="fw" cx="256.2" cy="161.2" r="2.8"/>
<circle class="fw" cx="253.3" cy="131.7" r="2.8"/>
<circle class="fw" cx="250.8" cy="155.8" r="2.8"/>
<circle class="fo" cx="240" cy="145" r="4"/>
<text class="s ok" x="248" y="161">minimum</text>
<text class="s wa" x="306.0" y="69.0" text-anchor="middle">start</text>
<text class="s ac" x="20" y="268">the gradient points across the valley,</text>
<text class="s ac" x="20" y="286">so the path zigzags instead of going along it</text>
</svg>
<figcaption>In a narrow valley the gradient is almost perpendicular to the direction you need to travel, so you bounce wall to wall and make progress along the floor only slowly.</figcaption>
</figure>

The picture is the whole story: the gradient is perpendicular to the contour you stand on, so in a narrow valley it points at the wall, not along the floor. You bounce wall to wall, and the along-valley progress is only the small residual of each bounce.

## Gradient descent

The algorithm is one line:

    x ← x − η ∇f(x)

with η the learning rate (step size). It is the cheapest thing you can do with a gradient, and on well-conditioned problems it is fine. On bad ones it is the slowest thing in this note.

What η does, on the simplest possible landscape f(x) = x² (so f′ = 2x, and each step multiplies x by 1 − 2η):

```python
for eta in (0.01, 0.1, 1.05):
    x = 1.0
    for _ in range(20):
        x -= eta * 2 * x          # f = x², f' = 2x
    print(eta, round(abs(x), 4))
# 0.01 0.6676   0.1 0.0115   1.05 6.7275
```

- η = 0.01: the multiplier is 0.98, so 20 steps barely move: still 0.67 away.
- η = 0.1: multiplier 0.8, 20 steps: 0.0115, well on the way.
- η = 1.05: multiplier −1.1, the sign flips and the size grows: 6.73, diverging.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Loss on the quadratic f of x equals x squared against step number, log scale. With learning rate 0.01 the loss falls slowly; with 0.1 it falls fast and straight; with 1.05 it grows every step, so the run diverges.">
<text class="h" x="20" y="22">loss vs step on f(x) = x², start x = 1</text>
<path class="gr" d="M70,40.0 H340"/>
<text class="s m" x="62" y="44.0" text-anchor="end">1e2</text>
<path class="gr" d="M70,93.3 H340"/>
<text class="s m" x="62" y="97.3" text-anchor="end">1</text>
<path class="gr" d="M70,146.7 H340"/>
<text class="s m" x="62" y="150.7" text-anchor="end">1e-2</text>
<path class="gr" d="M70,200.0 H340"/>
<text class="s m" x="62" y="204.0" text-anchor="end">1e-4</text>
<text class="s m" x="70.0" y="222" text-anchor="middle">0</text>
<text class="s m" x="137.5" y="222" text-anchor="middle">5</text>
<text class="s m" x="205.0" y="222" text-anchor="middle">10</text>
<text class="s m" x="272.5" y="222" text-anchor="middle">15</text>
<text class="s m" x="340.0" y="222" text-anchor="middle">20</text>
<text class="s m" x="205.0" y="242" text-anchor="middle">step</text>
<text class="s m" x="62" y="30" text-anchor="end">loss</text>
<polyline class="la" points="70.0,93.3 83.5,93.8 97.0,94.3 110.5,94.7 124.0,95.2 137.5,95.7 151.0,96.1 164.5,96.6 178.0,97.1 191.5,97.5 205.0,98.0 218.5,98.5 232.0,98.9 245.5,99.4 259.0,99.9 272.5,100.4 286.0,100.8 299.5,101.3 313.0,101.8 326.5,102.2 340.0,102.7"/>
<text class="s ac" x="348" y="106.7">η=0.01 slow</text>
<polyline class="lo" points="70.0,93.3 83.5,98.5 97.0,103.7 110.5,108.8 124.0,114.0 137.5,119.2 151.0,124.3 164.5,129.5 178.0,134.7 191.5,139.9 205.0,145.0 218.5,150.2 232.0,155.4 245.5,160.5 259.0,165.7 272.5,170.9 286.0,176.0 299.5,181.2 313.0,186.4 326.5,191.5 340.0,196.7"/>
<text class="s ok" x="348" y="188.7">η=0.1 good</text>
<polyline class="lw" points="70.0,93.3 83.5,91.1 97.0,88.9 110.5,86.7 124.0,84.5 137.5,82.3 151.0,80.1 164.5,77.9 178.0,75.7 191.5,73.5 205.0,71.3 218.5,69.0 232.0,66.8 245.5,64.6 259.0,62.4 272.5,60.2 286.0,58.0 299.5,55.8 313.0,53.6 326.5,51.4 340.0,49.2"/>
<text class="s wa" x="348" y="53.2">η=1.05 diverges</text>
</svg>
<figcaption>On a quadratic each step multiplies the distance from the bottom by |1 − 2η|: small η shrinks it slowly, a good η fast, and past 2/λ it grows.</figcaption>
</figure>

Three regimes, one picture: too small crawls, good converges, above 2/λmax it oscillates and blows up. In practice you find η by a logarithmic sweep (1e-5, 1e-4, ... 1e-1) and pick the largest value that is still stable, then decay it.

The same code on an ill-conditioned quadratic shows the κ story in two lines:

```python
import numpy as np

A = np.diag([1.0, 10.0])          # steep one way, shallow the other
x0 = np.array([2.2, 2.2])

def run(step, n=12):
    x, v = x0.copy(), np.zeros_like(x0)
    for _ in range(n):
        v = step(v, A @ x)
        x = x + v
    return np.linalg.norm(x)

print(run(lambda v, g: -0.09 * g))            # 0.7094
print(run(lambda v, g: 0.7 * v - 0.09 * g))   # 0.3498
```

After 12 steps plain descent is still 0.71 from the minimum; with momentum (next section) it is 0.35.

## Momentum

Keep a velocity and let it carry you:

    v ← β v − η ∇f(x)
    x ← x + v

Think of a ball rolling down the valley. Across the valley the gradient alternates sign every step, so the bounces cancel in v. Along the valley the gradient keeps the same sign, so v adds up and the effective step along the floor grows by 1/(1−β) (10x for β = 0.9).

The rates are the payoff. For a quadratic with condition number κ:

| Method | Error factor per step | Steps to error ε |
|---|---|---|
| gradient descent | (κ−1)/(κ+1) ≈ 1 − 2/κ | O(κ log 1/ε) |
| heavy-ball momentum | (√κ−1)/(√κ+1) ≈ 1 − 2/√κ | O(√κ log 1/ε) |
| Nesterov (convex) | - | O(1/k²) in value |

Momentum turns κ into √κ: κ = 100 goes from ~1000 steps to ~100. Nesterov's variant evaluates the gradient at the look-ahead point x − ηβv instead of x, so it starts braking before the overshoot; it is the version with the O(1/k²) guarantee for convex problems. β = 0.9 is the usual default, β = 0.99 for very ill-conditioned or noisy problems.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The same elongated valley. Gradient descent zigzags and is still far from the minimum after 12 steps; heavy-ball momentum averages the bounces out and travels along the valley floor toward the minimum.">
<text class="h" x="20" y="22">same valley: plain steps vs a rolling ball</text>
<ellipse class="gr" cx="240" cy="145" rx="60.0" ry="19.0"/>
<ellipse class="gr" cx="240" cy="145" rx="120.0" ry="37.9"/>
<ellipse class="gr" cx="240" cy="145" rx="180.0" ry="56.9"/>
<polyline class="lw" points="306.0,79.0 300.1,138.4 294.7,144.3 289.7,144.9 285.3,145.0 281.2,145.0 277.5,145.0 274.1,145.0 271.0,145.0 268.2,145.0 265.7,145.0 263.4,145.0 261.3,145.0"/>
<circle class="fw" cx="300.1" cy="138.4" r="2.6"/>
<circle class="fw" cx="285.3" cy="145.0" r="2.6"/>
<circle class="fw" cx="274.1" cy="145.0" r="2.6"/>
<circle class="fw" cx="265.7" cy="145.0" r="2.6"/>
<polyline class="lo" points="306.0,79.0 300.1,138.4 290.5,185.9 279.3,182.4 267.9,146.2 257.4,119.8 248.5,124.0 241.5,145.8 236.4,160.3 233.2,156.7 231.6,143.6 231.2,135.7 231.7,138.5"/>
<circle class="fo" cx="300.1" cy="138.4" r="2.6"/>
<circle class="fo" cx="267.9" cy="146.2" r="2.6"/>
<circle class="fo" cx="241.5" cy="145.8" r="2.6"/>
<circle class="fo" cx="231.6" cy="143.6" r="2.6"/>
<circle class="fo" cx="240" cy="145" r="4"/>
<text class="s wa" x="20" y="268">gradient descent</text>
<text class="s ok" x="20" y="286">momentum: bounces cancel, the downhill adds up</text>
</svg>
<figcaption>Momentum keeps a running velocity: the alternating across-valley gradients cancel, while the consistent along-valley part accumulates, so the path straightens out.</figcaption>
</figure>

Momentum is also why optimizers like Adam keep a first moment: it is the same averaging of gradients, just per coordinate.

## Newton: use the curvature

Fit the local quadratic model and jump to its bottom:

    x ← x − ∇²f(x)⁻¹ ∇f(x)

For a quadratic that is the exact answer in one step, whatever κ is - conditioning stops mattering because the Hessian rescales every direction correctly. Near a minimum of a smooth function the convergence is quadratic: the number of correct digits doubles each step.

```python
import numpy as np
from scipy.optimize import rosen, rosen_der, rosen_hess

x = np.array([-1.2, 1.0])
for _ in range(12):
    x -= np.linalg.solve(rosen_hess(x), rosen_der(x))
print(x.round(4))   # [1. 1.]
```

The catch is the price: forming ∇²f costs n backward passes (or O(n²) memory even if you never form it), and solving H d = −g costs O(n³). For n = 10⁶ that is impossible directly. Newton also needs H positive definite to be a descent direction - at a saddle it happily walks uphill - so practical versions add a line search, a damping term (H + μI), or a trust region.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A curved one-dimensional function with a minimum at x = 3. At x = 0.4 the tangent and the local parabola are drawn; the parabola bottom is at x = 1.9, and Newton jumps straight there, much closer to the minimum at 3.">
<text class="h" x="20" y="22">Newton: fit a bowl, jump to its bottom</text>
<path class="ln" d="M60,220 H450"/>
<path class="ln" d="M330.0,220 v6"/>
<polyline class="la" points="60.0,50.0 61.8,53.0 63.6,55.9 65.3,58.8 67.1,61.7 68.9,64.5 70.7,67.3 72.5,70.1 74.2,72.8 76.0,75.5 77.8,78.1 79.6,80.8 81.4,83.3 83.2,85.9 84.9,88.4 86.7,90.8 88.5,93.3 90.3,95.7 92.1,98.0 93.8,100.4 95.6,102.7 97.4,104.9 99.2,107.2 101.0,109.4 102.7,111.5 104.5,113.7 106.3,115.8 108.1,117.9 109.9,119.9 111.6,121.9 113.4,123.9 115.2,125.9 117.0,127.8 118.8,129.7 120.5,131.6 122.3,133.5 124.1,135.3 125.9,137.1 127.7,138.8 129.5,140.6 131.2,142.3 133.0,144.0 134.8,145.6 136.6,147.3 138.4,148.9 140.1,150.4 141.9,152.0 143.7,153.5 145.5,155.0 147.3,156.5 149.0,158.0 150.8,159.4 152.6,160.9 154.4,162.2 156.2,163.6 157.9,165.0 159.7,166.3 161.5,167.6 163.3,168.9 165.1,170.1 166.8,171.4 168.6,172.6 170.4,173.8 172.2,175.0 174.0,176.1 175.8,177.3 177.5,178.4 179.3,179.5 181.1,180.6 182.9,181.6 184.7,182.7 186.4,183.7 188.2,184.7 190.0,185.7 191.8,186.7 193.6,187.6 195.3,188.6 197.1,189.5 198.9,190.4 200.7,191.3 202.5,192.1 204.2,193.0 206.0,193.8 207.8,194.6 209.6,195.4 211.4,196.2 213.2,197.0 214.9,197.8 216.7,198.5 218.5,199.2 220.3,199.9 222.1,200.6 223.8,201.3 225.6,202.0 227.4,202.6 229.2,203.3 231.0,203.9 232.7,204.5 234.5,205.1 236.3,205.7 238.1,206.2 239.9,206.8 241.6,207.3 243.4,207.9 245.2,208.4 247.0,208.9 248.8,209.4 250.5,209.9 252.3,210.3 254.1,210.8 255.9,211.2 257.7,211.7 259.5,212.1 261.2,212.5 263.0,212.9 264.8,213.3 266.6,213.6 268.4,214.0 270.1,214.4 271.9,214.7 273.7,215.0 275.5,215.3 277.3,215.6 279.0,215.9 280.8,216.2 282.6,216.5 284.4,216.8 286.2,217.0 287.9,217.2 289.7,217.5 291.5,217.7 293.3,217.9 295.1,218.1 296.8,218.3 298.6,218.5 300.4,218.6 302.2,218.8 304.0,219.0 305.8,219.1 307.5,219.2 309.3,219.3 311.1,219.4 312.9,219.5 314.7,219.6 316.4,219.7 318.2,219.8 320.0,219.8 321.8,219.9 323.6,219.9 325.3,220.0 327.1,220.0 328.9,220.0 330.7,220.0 332.5,220.0 334.2,220.0 336.0,219.9 337.8,219.9 339.6,219.9 341.4,219.8 343.2,219.7 344.9,219.7 346.7,219.6 348.5,219.5 350.3,219.4 352.1,219.3 353.8,219.1 355.6,219.0 357.4,218.8 359.2,218.7 361.0,218.5 362.7,218.3 364.5,218.2 366.3,218.0 368.1,217.7 369.9,217.5 371.6,217.3 373.4,217.1 375.2,216.8 377.0,216.6 378.8,216.3 380.5,216.0 382.3,215.7 384.1,215.4 385.9,215.1 387.7,214.8 389.5,214.4 391.2,214.1 393.0,213.7 394.8,213.4 396.6,213.0 398.4,212.6 400.1,212.2 401.9,211.8 403.7,211.3 405.5,210.9 407.3,210.4 409.0,210.0 410.8,209.5 412.6,209.0 414.4,208.5 416.2,208.0 417.9,207.5 419.7,206.9 421.5,206.4 423.3,205.8 425.1,205.2 426.8,204.6 428.6,204.0 430.4,203.4 432.2,202.8 434.0,202.1 435.8,201.5 437.5,200.8 439.3,200.1 441.1,199.4 442.9,198.7 444.7,197.9 446.4,197.2 448.2,196.4 450.0,195.6"/>
<path class="lw dash" d="M120.0,132.0 L202.5,208.1"/>
<polyline class="lo" points="112.5,123.0 114.4,125.1 116.3,127.2 118.2,129.2 120.1,131.2 122.0,133.1 123.9,135.1 125.8,137.0 127.7,138.9 129.6,140.7 131.5,142.6 133.4,144.4 135.3,146.1 137.2,147.9 139.1,149.6 141.1,151.2 143.0,152.9 144.9,154.5 146.8,156.1 148.7,157.7 150.6,159.2 152.5,160.7 154.4,162.2 156.3,163.6 158.2,165.0 160.1,166.4 162.0,167.8 163.9,169.1 165.8,170.4 167.7,171.7 169.6,172.9 171.5,174.1 173.4,175.3 175.3,176.5 177.2,177.6 179.1,178.7 181.0,179.8 182.9,180.8 184.8,181.8 186.7,182.8 188.6,183.7 190.5,184.6 192.4,185.5 194.3,186.4 196.2,187.2 198.2,188.0 200.1,188.8 202.0,189.5 203.9,190.3 205.8,191.0 207.7,191.6 209.6,192.2 211.5,192.8 213.4,193.4 215.3,193.9 217.2,194.5 219.1,194.9 221.0,195.4 222.9,195.8 224.8,196.2 226.7,196.6 228.6,196.9 230.5,197.2 232.4,197.5 234.3,197.7 236.2,198.0 238.1,198.2 240.0,198.3 241.9,198.4 243.8,198.5 245.7,198.6 247.6,198.7 249.5,198.7 251.4,198.7 253.4,198.6 255.3,198.5 257.2,198.4 259.1,198.3 261.0,198.2 262.9,198.0 264.8,197.7 266.7,197.5 268.6,197.2 270.5,196.9 272.4,196.6 274.3,196.2 276.2,195.8 278.1,195.4 280.0,195.0 281.9,194.5 283.8,194.0 285.7,193.4 287.6,192.9 289.5,192.3 291.4,191.6 293.3,191.0 295.2,190.3 297.1,189.6 299.0,188.8 300.9,188.1 302.8,187.3 304.7,186.4 306.6,185.6 308.6,184.7 310.5,183.8 312.4,182.8 314.3,181.8 316.2,180.8 318.1,179.8 320.0,178.7 321.9,177.6 323.8,176.5 325.7,175.3 327.6,174.2 329.5,173.0 331.4,171.7 333.3,170.4 335.2,169.2 337.1,167.8 339.0,166.5 340.9,165.1 342.8,163.7 344.7,162.2 346.6,160.7 348.5,159.2 350.4,157.7 352.3,156.2 354.2,154.6 356.1,152.9 358.0,151.3 359.9,149.6 361.8,147.9 363.7,146.2 365.7,144.4 367.6,142.6 369.5,140.8 371.4,138.9 373.3,137.1 375.2,135.1 377.1,133.2"/>
<circle class="fw" cx="135.0" cy="145.8" r="4"/>
<text class="s wa" x="135.0" y="135.8" text-anchor="middle">x₀</text>
<circle class="fo" cx="249.6" cy="198.7" r="4"/>
<text class="s ok" x="257.6" y="202.7">x₁</text>
<text class="s m" x="330.0" y="238" text-anchor="middle">the real minimum</text>
<text class="s ac" x="60" y="252">one Newton step: x ← x − f′(x)/f″(x)</text>
</svg>
<figcaption>The dashed tangent and the green parabola are the local model. Newton solves that model exactly, so it lands at the parabola bottom, not merely downhill.</figcaption>
</figure>

The picture: the dashed tangent is what gradient descent knows, the green parabola is what Newton knows. Newton solves the parabola, not the function - and near a minimum those agree.

## Quasi-Newton, CG, and what scipy.optimize gives you

Between the cheap-but-slow and the fast-but-expensive extremes:

- **BFGS** builds an approximation of H⁻¹ from successive gradients (the secant condition), Θ(n²) memory, Θ(n²) work per step, superlinear convergence. The workhorse for medium n.
- **L-BFGS** keeps only the last m pairs (usually 5–20), Θ(mn) memory and work - the default for large smooth problems with cheap gradients.
- **Conjugate gradient** needs only Hessian-vector products Hv (one extra gradient per product), Θ(n) memory; on a quadratic it is exact after n steps in exact arithmetic.
- **Trust-region Newton** (trust-ncg, trust-krylov, trust-exact) solves the model inside a ball of radius Δ, growing or shrinking Δ by how well the model predicted the actual decrease. This handles indefinite Hessians gracefully.
- **Derivative-free** (Nelder-Mead, Powell) - use only when you cannot get a gradient at all, or the function is noisy: no gradient means the dimension-by-dimension search is all you have.

In SciPy:

```python
import numpy as np
from scipy.optimize import minimize, rosen, rosen_der, rosen_hess

x0 = np.array([-1.2, 1.0])
bfgs = minimize(rosen, x0, method="BFGS", jac=rosen_der)
newt = minimize(rosen, x0, method="Newton-CG", jac=rosen_der, hess=rosen_hess)
print(bfgs.nit, bfgs.x.round(4), f"{bfgs.fun:.1e}")   # 32 [1. 1.] 2.5e-15
print(newt.nit, newt.x.round(4), f"{newt.fun:.1e}")   # 83 [1. 1.] 3.0e-10
```

Both find the minimum. BFGS wins here in iterations (32 vs 83) even though it never touches the Hessian: Newton-CG spends inner CG iterations per outer step, and the exact Hessian only pays off when it is cheap and the problem is truly ill-conditioned. The lesson is the SciPy-lectures one: with a gradient prefer BFGS or L-BFGS; with a Hessian prefer Newton-CG or a trust-region method; with noise use Nelder-Mead or Powell.

Choosing (from the scipy.optimize docs and the scipy-lectures chapter):

| Problem | First choice |
|---|---|
| linear objective + constraints | `linprog` / `milp` |
| sum of squares (fitting) | `least_squares`, `curve_fit` |
| many local minima | `basinhopping`, `shgo`, `differential_evolution` |
| noisy f, no gradient | Nelder-Mead, Powell |
| smooth, gradient, medium n | BFGS |
| smooth, gradient, large n | L-BFGS-B, CG |
| Hessian available | Newton-CG, trust-ncg, trust-exact |

## Line search: half of the algorithm

A direction is not a step. Given a descent direction d (e.g. −∇f), how far do you go? Fixed steps are fragile; the standard answer is to accept the first α that gives enough decrease, and shrink until it does (Armijo / sufficient decrease):

    f(x + αd) ≤ f(x) + c1 α ∇f(x)ᵀd

with c1 = 1e-4 and backtracking factor ρ = 0.5.

```python
import numpy as np
from scipy.optimize import rosen, rosen_der

def backtrack(f, df, x, d, a=1.0, c=1e-4, rho=0.5):
    fx, slope = f(x), df(x) @ d
    while f(x + a * d) > fx + c * a * slope:
        a *= rho
    return a

x = np.array([-1.2, 1.0])
print(backtrack(rosen, rosen_der, x, -rosen_der(x)))   # 0.0009765625
```

From the classic Rosenbrock start the full step is rejected ten times: α = 2⁻¹⁰. That is not a quirk - the valley is curved, the full gradient step overshoots, and the line search's job is to discover the local scale. Newton steps usually accept α = 1 near the solution; gradient steps rarely do.

## Stochastic gradients

In ML, f is an average over data: f(x) = (1/n) Σ fi(x). You never compute the full ∇f; you sample a minibatch B of size b and use ĝ = (1/b) Σ_{i∈B} ∇fi(x). It is unbiased, E[ĝ] = ∇f, with covariance Σ/b where Σ is the covariance of one example's gradient. So the noise std falls as 1/√b - the "1/√b law":

```python
import numpy as np

rng = np.random.default_rng(0)
single = rng.normal(size=(10000, 2)) * 3      # one gradient per example
for b in (1, 4, 16, 64):
    batches = single[rng.integers(0, 10000, size=(2000, b))]
    print(b, batches.mean(axis=1).std(axis=0).round(2))
# 1 [3.06 2.99]   4 [1.47 1.47]   16 [0.75 0.76]   64 [0.38 0.36]
```

Consequences:

- 4x the batch halves the noise, at 4x the cost. Past a point (the gradient is already accurate), a bigger batch is wasted money - that is the "critical batch size" idea behind the batch-size/lr debate.
- Fixed-step SGD does not converge to a point: it jitters in a ball whose radius is set by η and the noise. Decay η (1/t, cosine, or step decay) to shrink the ball.
- The noise is also a feature: it kicks you off saddles and plateaus and prefers flatter minima, which often generalize better. That is the intuition behind "SGD finds flat minima".
- With a batch of b, scale the lr with √b (or linearly with b plus warmup) to keep the per-step progress comparable.

Gradient clipping caps the gradient norm before the step:

```python
g = np.array([30.0, 40.0])        # norm 50
g = g * min(1.0, 1.0 / (np.linalg.norm(g) + 1e-6))
print(g.round(2))                # [0.6 0.8]
```

It rescales, never rotates, so it only matters when a spike (a bad batch, an exploding RNN or transformer) would otherwise blow the weights up. Clip by global norm to 1.0 (or 0.5–5.0) and you turn a divergence into a bad step.

## Adam: one learning rate per coordinate

Adam combines the two running averages and divides one by the square root of the other:

    m ← β1 m + (1−β1) g          (momentum)
    v ← β2 v + (1−β2) g²         (per-coordinate scale)
    x ← x − η m̂ / (√v̂ + ε)      with m̂ = m/(1−β1^t), v̂ = v/(1−β2^t)

The division is the key: each coordinate gets a step of roughly η regardless of the gradient's magnitude, so a coordinate with curvature 100 and one with curvature 1 move at comparable speed. That is a cheap diagonal preconditioner - it does not remove κ, but it rescales most of it away.

```python
import numpy as np

A = np.diag([100.0, 1.0])            # one very steep axis, one flat
x0 = np.array([1.0, 1.0])

def gd(x, lr, n):
    for _ in range(n):
        x = x - lr * A @ x
    return x

def adam(grad, x, n, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    m = np.zeros_like(x); v = np.zeros_like(x)
    for t in range(1, n + 1):
        g = grad(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = x - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
    return x

print(gd(x0, lr=0.019, n=200).round(4))            # [0.     0.0216]
print(adam(lambda x: A @ x, x0, 200).round(4))     # [0. 0.]
```

After 200 steps gradient descent is stuck at 0.0216 on the flat axis (its step is limited by the steep one); Adam finishes both axes. Note the trade-offs:

- Adam is a heuristic, not a descent method: it can step uphill, and it can fail to converge even on convex problems. Decay η and it settles.
- ε matters when gradients get tiny (it caps the effective step); β2 = 0.999 has a memory of ~1000 steps, too long for noisy LLM training - hence β2 = 0.95 there.
- Weight decay must be decoupled (AdamW): with coupled decay, the adaptive denominator shrinks the decay for large-gradient coordinates, so it is not a uniform pull toward zero.
- Adam needs warmup more than SGD does: v is estimated from the first few gradients, and a full-size step on an unreliable estimate is exactly how runs die.

## The recipe that actually trains something

1. **Normalize the inputs / the loss scale.** This fixes κ at the source.
2. **Warm up the learning rate** for the first few hundred to few thousand steps, so the second-moment estimates settle.
3. **Decay after warmup** - cosine to ~0 is the standard for transformers, step decay for CNNs.
4. **Clip the gradient norm** (1.0 is a good default).
5. **Sweep η** on a log grid; pick the largest stable one, then decay.
6. **Watch the gradient norm and the loss scale**, not just the loss: a spike in grad norm is the early warning of divergence.
7. **Save the optimizer state** (m, v, step count) in the checkpoint, or resume restarts from scratch.

```python
import numpy as np

def lr_at(step, base=1e-3, warmup=100, total=1000):
    if step < warmup:
        return base * step / warmup
    p = (step - warmup) / (total - warmup)
    return base * 0.5 * (1 + np.cos(np.pi * p))

print([round(float(lr_at(s)), 5) for s in (0, 50, 100, 550, 1000)])
# [0.0, 0.0005, 0.001, 0.0005, 0.0]
```

## The pitfalls

| Trap | Symptom | Fix |
|---|---|---|
| η too large | loss spikes / NaN, weights huge | warmup, clip, lower η |
| η too small | loss plateaus, tiny updates | sweep η, use momentum/Adam |
| ill-conditioning | zigzag, slow along a valley | normalize, precondition, momentum |
| fixed step in SGD | jitter around the minimum | decay η |
| calling a saddle a local min | grad ≈ 0 but high loss | noise, restarts, second-order check |
| batch far too large | 4x compute for 2x less noise | find the critical batch size |
| coupled weight decay | decay fights the preconditioner | AdamW |
| forgetting optimizer state | resume behaves like a new run | checkpoint m, v, t |
| trusting `minimize` | wrong answer, no check | read `success`, `message`, compare with `fun` |
| overfitting the val set | "improvement" from many trials | holdout, or an honest test set |

## Key facts

- Gradient descent on a strongly convex problem needs O(κ log 1/ε) steps; momentum cuts κ to √κ: O(√κ log 1/ε).
- The condition number κ = λmax/λmin is the difficulty of a smooth problem, not the dimension.
- The Newton step is H⁻¹g: exact for a quadratic, quadratic convergence near a minimum, but O(n³) per step unless you exploit structure.
- BFGS is O(n²) memory, L-BFGS O(mn) with m ≈ 5–20: the practical default for large smooth problems.
- Minibatch gradient noise has covariance Σ/b: std scales as 1/√b.
- Adam ≈ momentum / RMS of the gradient, per coordinate; defaults 1e-3, 0.9, 0.999, 1e-8; use AdamW for weight decay.
- In high dimensions, most critical points are saddles, not local minima: escape them with noise or negative-curvature directions.
- Line search (Armijo backtracking) is what makes "a direction" into "a working step".

## Recall

1. Why does gradient descent zigzag in a narrow valley?
2. What does momentum change in the convergence rate, and why?
3. When is Newton's method cheap, and when is it impossible?
4. Why can Adam converge on a problem where one η for gradient descent is stuck?
5. How does minibatch noise scale with batch size, and why does it matter for η?
6. Why is a high-error critical point more likely a saddle than a minimum?

<details><summary>Answers</summary>

1. The gradient is perpendicular to the level set, so in an elongated valley it points across the valley, not along it; each step overshoots to the other wall, and progress along the floor is only the small residual.
2. Momentum turns the rate from ≈ 1 − 2/κ into ≈ 1 − 2/√κ (heavy ball), because alternating across-valley gradients cancel in the velocity while the consistent along-valley part accumulates.
3. Cheap when the Hessian is available with structure - a small n, a sparse Hessian, or Hessian-vector products via automatic differentiation (Newton-CG needs only Hv). Impossible when n is huge and H is dense: O(n²) storage and O(n³) solve.
4. Adam divides by √v per coordinate, so each coordinate gets roughly the same step size regardless of its curvature; one global η no longer has to serve λ = 1 and λ = 100 at once.
5. The minibatch mean has variance Σ/b, so the noise std falls as 1/√b; with 4x the batch you can afford a larger step (√b or linear scaling with warmup), and at fixed η the SGD jitter ball shrinks with b.
6. At a critical point in n dimensions, the Hessian has n eigenvalues; being a minimum requires all of them positive, which becomes exponentially unlikely as n grows, while a mixed sign is the generic case.

</details>

## Source list

1. CMU 10-725 Lecture 6 notes - gradient descent convergence: https://www.stat.cmu.edu/~ryantibs/convexopt-F13/scribes/lec6.pdf
2. MIT 18.335 Lecture 30 - quasi-Newton methods: https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/1b52b607c223977b35ba1d826e4d8df1_MIT18_335JS19_lec30.pdf
3. Dive into Deep Learning - momentum, Adam, AdamW: http://d2l.smola.org/chapter_optimization/momentum.html, https://d2l.ai/chapter_optimization/adam.html
4. Dauphin et al., Identifying and attacking the saddle point problem in high-dimensional non-convex optimization (NeurIPS 2014): https://proceedings.neurips.cc/paper_files/paper/2014/file/04192426585542c54b96ba14445be996-Paper.pdf
5. SciPy - scipy.optimize.minimize: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
6. Wikipedia - Gradient descent: https://en.wikipedia.org/wiki/Gradient_descent
7. Wikipedia - Rosenbrock function: https://en.wikipedia.org/wiki/Rosenbrock_function

---

<!-- Continue appending research findings as we go -->
