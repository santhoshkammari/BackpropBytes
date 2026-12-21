# 080 — Derivatives (one variable)

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The derivative of a one-variable function: the instantaneous rate of change, the slope of the tangent line, and the best linear approximation of a function near a point. The whole topic is one question asked in four costumes:

1. **Geometry:** how steep is the curve here?
2. **Physics:** how fast is this changing right now?
3. **ML:** if I nudge this weight, how much does the loss move?
4. **Numerics:** how do I compute the above on a computer?

Everything in the rest of the calculus arc (chain rule, gradients, Jacobians, Hessians, Taylor, optimizers, backprop) is built from this page.

---

## Deep reads

### Source 1: OpenStax Calculus Volume 1 §3.1 "Defining the Derivative"
**URL:** https://openstax.org/books/calculus-volume-1/pages/3-1-defining-the-derivative

- **Average rate of change** of f on [a, a+h]: (f(a+h) − f(a)) / h. Geometrically it is the slope of the **secant line** through (a, f(a)) and (a+h, f(a+h)).
- **Instantaneous rate of change** = the limit of the average rate as h → 0. That limit is the **derivative at a**, written f′(a).
- **Tangent line slope:** f′(a) is the slope of the tangent to the graph at x = a, so the tangent line is y = f(a) + f′(a)(x − a).
- **Two equivalent limit forms:** f′(a) = lim(h→0) [f(a+h) − f(a)]/h = lim(x→a) [f(x) − f(a)]/(x − a). The second is the same quotient with h = x − a.
- **Velocity:** if s(t) is position, average velocity is the difference quotient and instantaneous velocity is s′(t). Same object, different units.
- **Example done by hand:** d/dx(√x) at a point by multiplying by the conjugate; the limit exists only for x > 0.
- **Notation:** f′(a), dy/dx, y′, df/dx, Df(a).

### Source 2: OpenStax §3.2 "The Derivative as a Function"
**URL:** https://openstax.org/books/calculus-volume-1/pages/3-2-the-derivative-as-a-function

- Differentiate at every point and you get a new function f′(x). Everything from §3.1 applies point by point.
- **Differentiable ⇒ continuous.** The converse is false: |x| is continuous at 0 but has no derivative there (left slope −1, right slope +1).
- Three ways a function fails to be differentiable at a point: a **corner or cusp**, a **discontinuity**, or a **vertical tangent** (e.g. x^(1/3) at 0, where the slope goes to infinity).
- **Higher derivatives:** f″ = (f′)′ is the derivative of the derivative, f‴, and f⁽ⁿ⁾. For position, the first derivative is velocity and the second is acceleration.
- **Graph reading:** f′ is positive where f rises, negative where f falls, zero at horizontal tangents.

### Source 3: OpenStax §3.3 "Differentiation Rules"
**URL:** https://openstax.org/books/calculus-volume-1/pages/3-3-differentiation-rules

- **Constant:** d/dx(c) = 0. **Constant multiple:** (cf)′ = c f′. **Sum/difference:** (f ± g)′ = f′ ± g′.
- **Power rule:** d/dx(xⁿ) = n xⁿ⁻¹ for n a real number where the expression is defined (integer, then rational, then real in later chapters).
- **Product rule:** (fg)′ = f′g + fg′. The proof adds and subtracts f(x+h)g(x) inside the limit so the numerator splits into [f(x+h) − f(x)]g(x+h) + f(x)[g(x+h) − g(x)].
- **Quotient rule:** (f/g)′ = (f′g − fg′)/g². Order matters in the numerator.
- **Extended power rule:** the same formula handles negative exponents, e.g. d/dx(x⁻¹) = −x⁻², and the reciprocal rule d/dx(1/g) = −g′/g².
- **Polynomials:** differentiate term by term. Example: d/dx(3x⁴ − 2x² + 7x − 5) = 12x³ − 4x + 7. Each term drops one degree; the constant disappears.

### Source 4: OpenStax §3.5 "Derivatives of Trigonometric Functions"
**URL:** https://openstax.org/books/calculus-volume-1/pages/3-5-derivatives-of-trigonometric-functions

- Two limits do the work: lim(h→0) sin h / h = 1 and lim(h→0) (cos h − 1)/h = 0. Both assume **radians**.
- **d/dx(sin x) = cos x**, **d/dx(cos x) = −sin x**.
- From the quotient rule: d/dx(tan x) = sec²x = 1 + tan²x, d/dx(cot x) = −csc²x, d/dx(sec x) = sec x tan x, d/dx(csc x) = −csc x cot x.
- The sine/cosine derivatives cycle with period 4: sin → cos → −sin → −cos → sin. Simple harmonic motion s(t) = A sin(ωt) has acceleration s″ = −ω²s, the equation of a spring.
- In degrees the formulas pick up a factor π/180; radians are the unit that makes the derivative clean.

### Source 5: OpenStax §3.9 "Derivatives of Exponential and Logarithmic Functions"
**URL:** https://openstax.org/books/calculus-volume-1/pages/3-9-derivatives-of-exponential-and-logarithmic-functions

- For B(x) = bˣ, the derivative is proportional to the function itself: B′(x) = B′(0)·B(x). The base whose constant is exactly 1 is e ≈ 2.718281828, so **d/dx(eˣ) = eˣ**.
- **d/dx(aˣ) = aˣ ln a.** Forgetting the ln a factor is the classic error.
- **d/dx(ln x) = 1/x** for x > 0. More generally d/dx(log_a x) = 1/(x ln a).
- **Logarithmic differentiation:** take ln of both sides, differentiate implicitly, solve. Useful when the function is a product, quotient or power tower (e.g. y = xˣ → y′ = xˣ(1 + ln x)).
- eˣ is the fixed point of differentiation: the one function (up to scale) equal to its own derivative. That is why it shows up in every continuous-growth model, and in solutions of differential equations like dy/dx = ky.

### Source 6: Wikipedia "Derivative"
**URL:** https://en.wikipedia.org/wiki/Derivative

- The derivative is "the sensitivity to change of a function's output with respect to its input" at a chosen input value; when it exists it equals the tangent slope, and the tangent line is the **best linear approximation** of the function near that point.
- The **difference quotient** is the average rate of change over an interval; the derivative is its limit. The mean value theorem says the derivative takes that average value somewhere inside the interval.
- Historical split: Newton thought in fluxions and motion, Leibniz in infinitesimals and dy/dx notation. The limit definition is the 19th-century formalization (Cauchy, Weierstrass) that made both precise.
- **Linear approximation form:** f(a + h) ≈ f(a) + f′(a)h with error O(h²). This is the version deep learning uses.

### Source 7: 3Blue1Brown "The paradox of the derivative"
**URL:** https://www.3blue1brown.com/lessons/derivatives

- The **nudge intuition**: change x by a tiny dx, watch f change by df, and the derivative is the ratio df/dx.
- The "paradox": dx must be nonzero to divide, yet the derivative needs it to be zero. The resolution is the limit of the ratio, not the value at any one h. For x², the ratio is (2x·h + h²)/h = 2x + h, which settles at 2x as h → 0.
- The derivative is a function: df/dx varies with x, and the graph of the slope is a new curve.

### Source 8: Goodfellow, Bengio, Courville — *Deep Learning*, ch. 4 "Numerical Computation"
**URL:** https://www.deeplearningbook.org/contents/numerical.html

- Derivative: f′(x) = dy/dx = lim(h→0) [f(x+h) − f(x)]/h; it measures how a small change in x changes the output.
- **Gradient** for many inputs: stack partials; the directional derivative is ∇f·u. **Second derivative** measures curvature: how the first derivative changes.
- **Taylor approximation** justifies optimizers: first order gives gradient descent, second order gives Newton's method.
- **Problem:** numerical differentiation suffers roundoff; too small h gives a garbage ratio. Prefer analytic derivatives (autodiff) in practice.

### Source 9: CS231n "Optimization: Stochastic Gradient Descent"
**URL:** https://cs231n.github.io/optimization-1/

- Gradient = vector of derivatives, one per parameter; it points in the direction of steepest increase.
- **Numerical gradient:** forward difference [f(x+h) − f(x)]/h has error O(h); **centered difference** [f(x+h) − f(x−h)]/(2h) has error O(h²). The centered version is what gradient checking uses.
- **Analytic gradient** from calculus is exact and cheap; the numerical one is only a check.
- Update: w ← w − α·∇L(w). The sign comes from the derivative: move opposite the gradient to decrease the loss.

### Source 10: Paul's Online Math Notes, Calculus I
**URL:** https://tutorial.math.lamar.edu/Classes/CalcI/DefnOfDerivative.aspx

- Definition: f′(x) = lim(h→0) [f(x+h) − f(x)]/h, plus the alternate lim(t→x) [f(t) − f(x)]/(t − x).
- Interpretation: the derivative is the slope of the tangent line, which is also the instantaneous rate of change.
- The derivative exists only where the limit exists; the notes catalog corners, discontinuities and vertical tangents with concrete examples.
- Differentiation formulas section: constant, power, sum, product, quotient, and the warning that the product of derivatives is not the derivative of the product.

### Source 11: Mathematics for Machine Learning (MML), ch. 5 "Vector Calculus"
**URL:** https://mml-book.github.io/

- Derivatives are the foundation of ML optimization: gradients of loss functions, Taylor expansions, and the chain rule for backprop.
- Partial derivatives, gradient, Jacobian, Hessian; the one-variable rules are the atoms the multivariate rules are built from.

---

## The ideas, in order

### 1. The Nudge Test ⭐

The derivative answers: **nudge x by a tiny amount, how much does f move, and in what proportion?**

```
nudge:   x  →  x + h          (h tiny)
response: f(x + h) − f(x)
rate:    [f(x + h) − f(x)] / h
derivative: the limit of that rate as h → 0
```

For f(x) = x² at x = 1 the quotient is ((1+h)² − 1)/h = 2 + h:

| h | f(1+h) − f(1) | slope |
|---:|---:|---:|
| 1 | 3 | 3 |
| 0.1 | 0.21 | 2.1 |
| 0.01 | 0.0201 | 2.01 |
| 0.001 | 0.002001 | 2.001 |
| → 0 | → 0 | **→ 2** |

The nudge test is not a metaphor in ML: **gradient checking** is literally this table, run per parameter with a centered difference.

### 2. Average change vs derivative

- **Average rate of change** on [a, b]: (f(b) − f(a))/(b − a). Slope of the secant. For x² on [1, 3] it is (9 − 1)/2 = 4.
- **Derivative** at a: the limit as b → a. Slope of the tangent. For x² it is 2x, which equals 4 at x = 2.
- The **mean value theorem** explains the coincidence: for a differentiable f there is some c in (a, b) with f′(c) = the average rate. On [1, 3] that c is 2.

The derivative is the average change with the averaging window shrunk to a point.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Curve y = x squared near x = 1. The secant from x = 1 to x = 2 has slope 3. As h shrinks the secant tilts toward the tangent, whose slope is 2.">
<line class="gr" x1="60" y1="260" x2="350" y2="260"/>
<line class="gr" x1="60" y1="260" x2="60" y2="40"/>
<path class="ln" d="M60,260 L84,258.2 L108,252.8 L132,243.8 L156,231.2 L180,215 L204,195.2 L228,171.8 L252,144.8 L276,114.2 L300,80 L324,42.2"/>
<path class="lw dash" d="M180,215 L300,80"/>
<path class="la" d="M132,251 L324,107"/>
<circle class="fa" cx="180" cy="215" r="4"/>
<circle class="fw" cx="300" cy="80" r="4"/>
<text class="s m" x="180" y="280" text-anchor="middle">1</text>
<text class="s m" x="300" y="280" text-anchor="middle">2</text>
<text class="s m" x="52" y="219" text-anchor="end">1</text>
<text class="s m" x="52" y="84" text-anchor="end">4</text>
<text class="s wa" x="330" y="72">secant: slope 3</text>
<text class="s ac" x="330" y="106">tangent: slope 2</text>
<text class="s" x="330" y="146">h = 1, then h → 0</text>
<text class="s m" x="330" y="168">slope = 2 + h → 2</text>
<text class="s m" x="60" y="292">y = x²</text>
</svg>
<figcaption>The average change from 1 to 1+h is 2+h. Shrinking h squeezes the secant onto the tangent, and the slopes converge to 2.</figcaption>
</figure>

### 3. The limit definition

Both forms are the same quotient:

```
f′(x) = lim  [f(x + h) − f(x)] / h
        h→0

f′(x) = lim  [f(t) − f(x)] / (t − x)
        t→x
```

Worked by hand for f(x) = x²:

```
[f(x+h) − f(x)]/h = [(x² + 2xh + h²) − x²]/h
                  = (2xh + h²)/h
                  = 2x + h          (h ≠ 0, so cancel is legal)
lim (2x + h) = 2x                  (now let h → 0)
```

For f(x) = 1/x the same steps give −1/x²; for √x, multiply by the conjugate and get 1/(2√x).

**Existence:** the limit must exist from both sides and agree. f′(x) can fail at a corner (|x| at 0: slopes −1 and +1), a jump, or a vertical tangent (x^(1/3) at 0). Differentiable always implies continuous, never the reverse.

### 4. Differentiation rules

| rule | formula | check |
|---|---|---|
| constant | (c)′ = 0 | a flat line has slope 0 |
| power | (xⁿ)′ = n xⁿ⁻¹ | (x²)′ = 2x, (x³)′ = 3x² |
| constant multiple | (cf)′ = c f′ | scaling y scales slope |
| sum | (f + g)′ = f′ + g′ | slopes add |
| product | (fg)′ = f′g + fg′ | NOT f′g′ |
| quotient | (f/g)′ = (f′g − fg′)/g² | order matters |
| chain | (f(g(x)))′ = f′(g(x))·g′(x) | next topic |

The product rule has an area proof: a rectangle with sides f and g. Grow f by df and g by dg. The new area is fg + g·df + f·dg + df·dg. The last term is second order (tiny × tiny), so in the limit only the two strips survive.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Rectangle with sides f = 5 and g = 3, area 15. Growing f by 0.4 and g by 0.3 adds a strip g times df = 1.2, a strip f times dg = 1.5, and a tiny corner df times dg = 0.12. The total new area is 17.82.">
<rect class="bxa" x="60" y="80" width="200" height="120"/>
<rect class="bx" x="260" y="80" width="60" height="120"/>
<rect class="bx" x="60" y="40" width="200" height="40"/>
<rect class="bxw" x="260" y="40" width="60" height="40"/>
<text class="mono" x="160" y="145" text-anchor="middle">f · g = 15</text>
<text class="mono" x="290" y="135" text-anchor="middle">g·df</text>
<text class="mono" x="290" y="155" text-anchor="middle">= 1.2</text>
<text class="mono" x="160" y="65" text-anchor="middle">f · dg = 1.5</text>
<text class="s mono" x="290" y="56" text-anchor="middle">df·dg</text>
<text class="s mono m" x="290" y="72" text-anchor="middle">= 0.12</text>
<text class="s m" x="160" y="220" text-anchor="middle">f = 5</text>
<text class="s m" x="290" y="220" text-anchor="middle">df = 0.4</text>
<text class="s m" x="50" y="145" text-anchor="end">g = 3</text>
<text class="s m" x="50" y="62" text-anchor="end">dg = 0.3</text>
<text class="s mono" x="60" y="258">(f + df)(g + dg) = fg + g·df + f·dg + df·dg</text>
<text class="s mono m" x="60" y="282">17.82 = 15 + 1.2 + 1.5 + 0.12</text>
</svg>
<figcaption>The product rule is the two strips plus the corner. The corner is second order, so it vanishes in the derivative: (fg)′ = f′g + fg′.</figcaption>
</figure>

### 5. Polynomial derivatives

Differentiate term by term with the power rule:

```
d/dx (3x⁴ − 2x² + 7x − 5)
  = 3·4x³ − 2·2x + 7·1 − 0
  = 12x³ − 4x + 7
```

Each term loses one degree. A polynomial of degree n has derivative of degree n − 1, so a line becomes a constant and a constant becomes 0. Example with numbers: at x = 1 the derivative is 12 − 4 + 7 = 15, meaning the polynomial climbs about 15 units per unit of x there.

### 6. Exponential and logarithm

```
(eˣ)′ = eˣ
(aˣ)′ = aˣ ln a
(ln x)′ = 1/x        (x > 0)
(log_a x)′ = 1/(x ln a)
```

Why e: write bˣ and differentiate by the limit definition. The factor that comes out is lim(h→0)(bʰ − 1)/h, which depends only on b. That constant equals ln b, and equals 1 exactly when b = e. So e is the base that is its own derivative.

Why 1/x: ln is the inverse of exp. The inverse function rule says (f⁻¹)′(y) = 1/f′(x) with y = f(x). With y = ln x and x = eʸ: (ln x)′ = 1/eʸ = 1/x.

These two derivatives are everywhere in ML: e in softmax and sigmoid, ln in cross-entropy, log-likelihood, perplexity, KL divergence, and the log-derivative trick.

### 7. Trigonometric derivatives

```
(sin x)′ = cos x
(cos x)′ = −sin x
(tan x)′ = sec²x = 1 + tan²x
```

Picture: a point on the unit circle is (cos θ, sin θ). As θ advances, the point moves perpendicular to the radius, so the velocity is (−sin θ, cos θ): the pair rotates by 90°. That is exactly the pair of derivatives. Note the minus sign: cos decreases where sin is positive and rising.

Only radians give these formulas. In degrees, d/dθ sin(θ°) = (π/180)cos(θ°).

### 8. Higher derivatives and curvature

f″ is the derivative of f′: the slope of the slope. Sign of f″ is concavity: f″ > 0 bends up (convex), f″ < 0 bends down. For a polynomial the second derivative is another polynomial one degree lower again: (x³)″ = 6x, (x²)″ = 2.

In ML this is the curvature that decides step sizes and optimizer behavior: the Hessian is the multivariate f″, Newton's method divides by f″, and ill-conditioning means the curvature varies wildly across directions.

### 9. Linear approximation

The tangent line is the best linear approximation:

```
f(a + h) ≈ f(a) + f′(a)·h        error O(h²)
```

Example: √1.01 ≈ 1 + 0.5·0.01 = 1.005 (true 1.00499…).

This is the derivation of gradient descent: L(w + δ) ≈ L(w) + ∇L(w)·δ, and the δ that lowers it most (for fixed size) points along −∇L.

---

## ML connections

- **Every loss derivative:** L = ½(ŷ − y)² → dL/dŷ = ŷ − y. Linear layer ŷ = wx + b → ∂L/∂w = (ŷ − y)x.
- **Sigmoid:** σ(x) = 1/(1 + e⁻ˣ), σ′(x) = σ(x)(1 − σ(x)), maximum 1/4 at x = 0. This is why deep sigmoid stacks saturate and gradients vanish.
- **tanh:** derivative 1 − tanh²(x).
- **ReLU:** derivative is the step: 1 for x > 0, 0 for x < 0, undefined (subgradient 0) at x = 0.
- **Softmax:** ∂p_i/∂z_j = p_i(δ_ij − p_j).
- **Softmax + cross-entropy:** the messy Jacobian cancels against the log derivative, leaving ∂L/∂z = p − y. Clean because (ln x)′ = 1/x.
- **Log-likelihood:** maximizing Σ ln p(x_i | θ) needs d/dθ ln p = (1/p)·dp/dθ, again the log derivative.
- **Gradient checking:** centered difference, error O(h²), in float64 with h ≈ 1e-5, judged by relative error |num − ana|/(|num| + |ana|). Forward difference is only O(h).

---

## Common traps

- **The derivative is not the function value.** f(x) is the height; f′(x) is the slope. At x = 0 on x², height 0, slope 0; at x = 3, height 9, slope 6.
- **The product rule is not f′g′.** (x·x)′ = 2x, not 1.
- **Missing ln a** in (aˣ)′.
- **Quotient rule order:** (f′g − fg′)/g², not (f g′ − f′ g)/g².
- **Degrees vs radians** in sine and cosine.
- **Differentiable vs continuous:** |x| at 0 is the standard counterexample; Weierstrass's function is continuous everywhere and differentiable nowhere.
- **Numerical differentiation has a sweet spot.** Forward difference error ≈ (h/2)|f″| + eps·|f|/h, minimized at h ≈ √eps ≈ 1e-8. Centered: error ≈ (h²/6)|f‴| + eps·|f|/h, minimized at h ≈ eps^(1/3) ≈ 6e-6. Too small h is worse than slightly too big.
- **Relu at 0** has no derivative; pick a subgradient and move on.

---

## Where this leads

- **081 Gradients, Jacobians, Hessians** — the same definition, one partial at a time.
- **082 Taylor → optimizers** — using f′ and f″ to choose a step.
- **083 Backpropagation & autodiff** — the chain rule applied at scale.
- **051 Gradient checking** (deep dive) — the nudge test used as a unit test.
