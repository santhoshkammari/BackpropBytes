# 103 — Gaussian Processes & Bayesian Optimization

**Part:** 03 Mathematical Foundations
**Section:** Probabilistic Models & Approximate Inference
**Status:** done
**Started:** 2026-12-21
**Method:** read the section's long read first, then primary sources (GPML, scikit-learn docs, Duvenaud's kernel cookbook, BoTorch and Optuna docs, the original GP-UCB, EGO, sparse-GP, Hyperband and BOHB papers). Every formula and number below was re-checked in numpy; the figures are generated from those same numbers.

## What we are looking at

A **Gaussian process** (GP) is a probability distribution over functions, not over parameters. You give it a mean function and a covariance function (the **kernel**), and it hands back a mean and an error bar at every input. Conditioning on data is exact for regression, and the price is a matrix inverse: O(n³) time, O(n²) memory.

**Bayesian optimization** (BO) is the second half of this topic. When a function is expensive to evaluate (a training run, a simulation, a wet-lab experiment), you fit a cheap surrogate — usually a GP — and use its uncertainty to decide where to evaluate next. The GP is the engine; the acquisition function is the steering.

These two ideas sit at the end of the probabilistic-models section because they reuse everything before it: multivariate Gaussians, conditioning, marginal likelihood, and approximate inference.

## The Weather Station Problem

Three weather stations sit in a valley. A reads 18 °C near the lake, B reads 12 °C on the ridge, C reads 20 °C in town. A farmer calls and asks: what is the temperature at my field, halfway between B and C?

You could fit a line through the three readings, or a parabola, or a wiggly polynomial that hits all three exactly. Each choice silently commits to a shape using three points. A GP refuses to commit. It says: given three readings and the assumption that temperature varies smoothly over short distances, the field is probably around 13 °C, but the honest answer is 13 °C ± 1 °C: a number *with an error bar*.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Temperature along a valley from 0 to 10 km. Three stations read 18 degrees at 2 km, 12 at 5 km and 20 at 8 km. A shaded 95 percent band is thin at the stations and wide between them; three plausible curves stay inside it.">
<path class="fa" opacity="0.15" d="50.0,90.0 60.2,90.2 70.5,90.9 80.8,92.2 91.0,94.2 101.2,96.9 111.5,100.4 121.8,104.4 132.0,108.8 142.2,113.2 152.5,118.0 162.8,123.4 173.0,129.4 183.2,136.1 193.5,143.2 203.8,150.4 214.0,157.2 224.2,163.3 234.5,168.1 244.8,170.8 255.0,171.0 265.2,168.3 275.5,163.0 285.8,155.8 296.0,147.3 306.2,138.0 316.5,128.6 326.8,119.4 337.0,110.8 347.2,103.0 357.5,96.3 367.8,90.5 378.0,85.6 388.2,81.2 398.5,77.5 408.8,74.8 419.0,73.0 429.2,72.3 439.5,72.4 449.8,73.1 460.0,74.4 452.3,110.9 442.1,107.1 431.8,103.6 421.6,100.5 411.3,98.1 401.1,96.9 390.8,97.2 380.6,99.6 370.3,104.6 360.1,111.7 349.8,120.4 339.6,130.0 329.3,139.9 319.1,149.7 308.8,158.8 298.6,167.0 288.3,174.0 278.1,179.4 267.8,183.3 257.6,185.6 247.3,186.5 237.1,186.0 226.8,183.8 216.6,180.0 206.3,174.8 196.1,168.4 185.8,161.1 175.6,153.2 165.3,145.1 155.1,137.3 144.8,130.4 134.6,124.9 124.3,121.4 114.1,119.8 103.8,119.7 93.6,120.6 83.3,122.2 73.1,124.2 62.8,126.5 52.6,128.8 50.0,129.4"/>
<path class="la" d="50.0,109.7 60.2,108.7 70.5,107.9 80.8,107.5 91.0,107.6 101.2,108.4 111.5,110.0 121.8,112.6 132.0,116.3 142.2,121.0 152.5,126.7 162.8,133.2 173.0,140.3 183.2,147.6 193.5,154.9 203.8,161.8 214.0,168.0 224.2,173.2 234.5,176.8 244.8,178.7 255.0,178.5 265.2,176.2 275.5,171.8 285.8,165.6 296.0,158.1 306.2,149.5 316.5,140.3 326.8,130.9 337.0,121.6 347.2,112.9 357.5,105.0 367.8,98.3 378.0,93.1 388.2,89.4 398.5,87.1 408.8,86.2 419.0,86.4 429.2,87.5 439.5,89.3 449.8,91.5 460.0,94.1 460.0,94.1"/>
<path class="ln dash" d="50.0,109.4 60.2,106.4 70.5,104.1 80.8,102.7 91.0,102.2 101.2,102.9 111.5,105.2 121.8,109.6 132.0,116.1 142.2,123.9 152.5,131.9 162.8,140.0 173.0,148.2 183.2,156.3 193.5,163.4 203.8,169.4 214.0,174.4 224.2,178.2 234.5,180.3 244.8,180.3 255.0,177.7 265.2,173.1 275.5,167.0 285.8,159.8 296.0,151.4 306.2,142.2 316.5,132.9 326.8,124.1 337.0,115.8 347.2,107.9 357.5,100.6 367.8,94.4 378.0,89.6 388.2,86.3 398.5,84.8 408.8,84.2 419.0,84.6 429.2,86.2 439.5,89.1 449.8,92.4 460.0,95.1 460.0,95.1"/>
<path class="ln dash" d="50.0,105.1 60.2,103.6 70.5,102.7 80.8,102.7 91.0,103.3 101.2,104.8 111.5,107.3 121.8,111.1 132.0,116.3 142.2,122.9 152.5,130.4 162.8,138.4 173.0,146.0 183.2,153.2 193.5,159.8 203.8,165.6 214.0,170.7 224.2,175.6 234.5,179.8 244.8,182.1 255.0,182.3 265.2,180.5 275.5,176.6 285.8,170.1 296.0,161.2 306.2,150.4 316.5,138.8 326.8,127.4 337.0,117.1 347.2,108.5 357.5,101.3 367.8,95.2 378.0,90.5 388.2,87.2 398.5,85.5 408.8,85.5 419.0,86.8 429.2,88.7 439.5,91.5 449.8,94.3 460.0,96.9 460.0,96.9"/>
<path class="ln dash" d="50.0,117.3 60.2,114.9 70.5,112.4 80.8,110.0 91.0,107.8 101.2,106.3 111.5,106.2 121.8,108.3 132.0,112.1 142.2,117.3 152.5,123.2 162.8,129.9 173.0,137.3 183.2,144.9 193.5,152.4 203.8,159.2 214.0,165.2 224.2,170.4 234.5,174.6 244.8,177.3 255.0,177.5 265.2,175.4 275.5,171.2 285.8,164.7 296.0,156.2 306.2,146.9 316.5,137.9 326.8,129.3 337.0,120.9 347.2,113.0 357.5,105.9 367.8,100.4 378.0,96.0 388.2,92.9 398.5,90.6 408.8,89.4 419.0,88.9 429.2,89.2 439.5,90.1 449.8,91.0 460.0,92.3 460.0,92.3"/>
<circle class="fo" cx="132" cy="111.4" r="5"/><text class="s ok" x="132" y="99.4" text-anchor="middle">18°C</text><circle class="fo" cx="255" cy="188.6" r="5"/><text class="s ok" x="255" y="176.6" text-anchor="middle">12°C</text><circle class="fo" cx="378" cy="85.7" r="5"/><text class="s ok" x="378" y="73.7" text-anchor="middle">20°C</text>
<path class="ln" d="M50,30 V240 H464"/>
<path class="ln" d="M50,240 v5"/><text class="s m" x="50" y="260" text-anchor="middle">0</text><path class="ln" d="M132,240 v5"/><text class="s m" x="132" y="260" text-anchor="middle">2</text><path class="ln" d="M214,240 v5"/><text class="s m" x="214" y="260" text-anchor="middle">4</text><path class="ln" d="M296,240 v5"/><text class="s m" x="296" y="260" text-anchor="middle">6</text><path class="ln" d="M378,240 v5"/><text class="s m" x="378" y="260" text-anchor="middle">8</text><path class="ln" d="M460,240 v5"/><text class="s m" x="460" y="260" text-anchor="middle">10</text>
<text class="s m" x="460" y="278" text-anchor="end">km along the valley</text>
<text class="s m" x="14" y="22">°C</text>
<text class="s m" x="42" y="244" text-anchor="end">8</text>
<text class="s m" x="42" y="154" text-anchor="end">15</text>
<text class="s m" x="42" y="64" text-anchor="end">22</text>
</svg>
<figcaption>Three readings, no committed curve: the GP mean (solid) and 95% band (shaded) pinch at the stations and fan out between them; dashed curves are three functions the model considers plausible.</figcaption>
</figure>

The picture is the whole idea in one plot. The solid curve is the posterior mean; the shaded band is the 95% credible interval. At a station the band is narrow, because there is data there. Between stations the plausible curves fan out, and far from all of them the mean relaxes back to the prior mean. That behaviour is what makes GPs useful for decisions: they say where they know and where they are guessing.

## What “Distribution Over Functions” Actually Means

### Function distribution

Start small. One random variable with a Gaussian distribution is a bell curve. Two random variables with a *joint* Gaussian form a two-dimensional bell, and its covariance encodes that "if A is warm, B is probably warm too". Three variables give a 3×3 covariance, and so on.

Now put a temperature variable at *every* point in the valley. That is infinitely many random variables, and the object that holds all their joint distributions is a stochastic process. A GP is the Gaussian version: for any finite set of locations x₁…xₙ, the vector (f(x₁),…,f(xₙ)) is multivariate normal. That is the definition, and it is the only thing you have to remember:

```text
f(x) ~ GP(m(x), k(x, x′))

for any finite x₁ … xₙ:
[f(x₁), …, f(xₙ)] ~ Normal(μ, K),  μᵢ = m(xᵢ),  Kᵢⱼ = k(xᵢ, xⱼ)
```

Two functions specify the whole process: the **mean function** m(x), which is often zero or a constant, and the **kernel** k(x, x′), which says how much two outputs should agree before seeing data. Consistency across finite sets is guaranteed by the Kolmogorov extension theorem, so "infinite-dimensional multivariate Gaussian" is a precise phrase, not a slogan (Rasmussen & Williams 2006, ch. 2).

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Three steps. One random variable is a bell curve. Three random variables form a three-dimensional Gaussian, drawn as a tilted ellipse. Infinitely many variables indexed by x form a Gaussian process, drawn as a mean curve with a band and three sample curves.">
<defs><marker id="t103f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="40" y="22">1 value</text>
<path class="gr" d="M10,120 H100"/>
<path class="la" d="40.0,119.5 41.5,119.2 43.0,118.8 44.5,118.3 46.0,117.5 47.5,116.4 49.0,115.0 50.5,113.3 52.0,111.1 53.5,108.5 55.0,105.4 56.5,101.9 58.0,98.1 59.5,94.1 61.0,90.0 62.5,86.0 64.0,82.4 65.5,79.3 67.0,77.0 68.5,75.5 70.0,75.0 71.5,75.5 73.0,77.0 74.5,79.3 76.0,82.4 77.5,86.0 79.0,90.0 80.5,94.1 82.0,98.1 83.5,101.9 85.0,105.4 86.5,108.5 88.0,111.1 89.5,113.3 91.0,115.0 92.5,116.4 94.0,117.5 95.5,118.3 97.0,118.8 98.5,119.2 100.0,119.5 100.0,119.5"/>
<text class="s m" x="55" y="145">a bell curve</text>
<path class="ln" d="M110,95 H145" marker-end="url(#t103f2a)"/>
<text class="h" x="190" y="22">3 values</text>
<path class="gr" d="M118,120 H202 M160,140 V55"/>
<ellipse class="bxa" cx="160" cy="95" rx="42" ry="20" transform="rotate(-25 160 95)"/>
<circle class="fa" cx="160" cy="95" r="3"/>
<text class="s m" x="168" y="150">a 3-D Gaussian</text>
<path class="ln" d="M215,95 H250" marker-end="url(#t103f2a)"/>
<text class="h" x="300" y="22">a value at every x</text>
<path class="gr" d="M300,130 H450"/>
<path class="fa" opacity="0.15" d="300.0,88.0 307.5,79.7 315.0,72.0 322.5,65.4 330.0,60.5 337.5,57.4 345.0,56.3 352.5,57.3 360.0,60.0 367.5,64.0 375.0,69.0 382.5,74.3 390.0,79.5 397.5,84.0 405.0,87.4 412.5,89.4 420.0,89.9 427.5,89.0 435.0,86.7 442.5,83.6 450.0,80.0 444.4,110.3 436.9,118.2 429.4,125.1 421.9,130.5 414.4,134.0 406.9,135.6 399.4,135.1 391.9,132.9 384.4,129.1 376.9,124.3 369.4,119.0 361.9,113.7 354.4,109.0 346.9,105.3 339.4,103.0 331.9,102.1 324.4,102.7 316.9,104.6 309.4,107.5 301.9,111.1 300.0,112.0"/>
<path class="la" d="300.0,103.1 307.5,100.5 315.0,81.3 322.5,77.1 330.0,77.3 337.5,89.3 345.0,93.1 352.5,80.1 360.0,99.6 367.5,84.7 375.0,95.2 382.5,114.7 390.0,93.5 397.5,101.5 405.0,108.4 412.5,124.1 420.0,112.5 427.5,115.4 435.0,105.6 442.5,100.7 450.0,89.9 450.0,89.9"/>
<path class="ln dash" d="300.0,106.3 307.5,86.4 315.0,96.9 322.5,76.3 330.0,83.0 337.5,71.2 345.0,75.3 352.5,72.5 360.0,78.4 367.5,88.6 375.0,94.2 382.5,103.9 390.0,113.6 397.5,112.0 405.0,118.2 412.5,100.3 420.0,118.4 427.5,111.9 435.0,95.2 442.5,98.1 450.0,91.8 450.0,91.8"/>
<path class="ln dash" d="300.0,105.5 307.5,97.7 315.0,95.1 322.5,77.7 330.0,70.2 337.5,68.2 345.0,85.9 352.5,85.8 360.0,94.1 367.5,104.8 375.0,81.6 382.5,109.4 390.0,100.1 397.5,114.4 405.0,124.4 412.5,109.0 420.0,105.4 427.5,108.7 435.0,106.1 442.5,98.5 450.0,86.4 450.0,86.4"/>
<text class="s m" x="300" y="152">a whole function, with error bars</text>
</svg>
<figcaption>Stack one Gaussian per input and let the inputs go to infinity: the finite multivariate Gaussian becomes a distribution over functions. Any finite set of x values still gives an ordinary multivariate Gaussian.</figcaption>
</figure>

A function drawn from a GP is not a formula with random coefficients; it is a whole curve, and drawing one means drawing a finite vector at a grid of x values from its multivariate normal. Two curves are correlated wherever their x values are close, which is why the band is smooth rather than a row of independent error bars.

## The Kernel: Your Only Modeling Decision

### Kernel selection

In a neural network you choose layers, widths and activations. In a GP you choose a kernel, and that is essentially the whole model. The kernel encodes your beliefs before data: how smooth the function is, how fast it varies, whether it repeats, which inputs matter.

The mathematical requirement is that k be symmetric and **positive semidefinite**: for any points and coefficients, Σᵢⱼ cᵢcⱼk(xᵢ,xⱼ) ≥ 0. This is exactly what makes every finite K matrix a valid covariance matrix. Mercer's theorem then says such a kernel is an inner product in some (possibly infinite) feature space, which is the bridge back to linear models.

Practical consequences:

- **Lengthscale** ℓ sets how far apart two points can be and still influence each other. A short ℓ gives wiggly functions; a long ℓ gives slow ones.
- **Amplitude** σ² sets the vertical scale.
- Kernels are closed under **sum and product**: k₁+k₂ and k₁·k₂ are again valid kernels. Sum behaves like "or" (either structure may explain the data), product like "and" (both must hold). Multiply a periodic kernel by an RBF and you get something that repeats but whose amplitude fades away from the origin.
- **ARD** (automatic relevance determination) gives each input dimension its own lengthscale; a dimension whose lengthscale grows huge is effectively switched off.

There is no universal default. Duvenaud's kernel cookbook deliberately refuses to give one: "the choice of kernel determines almost all the generalization properties of a GP model" (Duvenaud 2014).

### GP Kernels — Matérn & Periodic `L2`

The three kernels worth knowing by heart, with distance d = ‖x − x′‖:

```text
RBF (squared exponential):  k = σ² exp(−d² / 2ℓ²)
Matérn:                     k = σ² (2^{1−ν}/Γ(ν)) (√(2ν) d/ℓ)^ν K_ν(√(2ν) d/ℓ)
periodic:                   k = σ² exp(−2 sin²(π d / p) / ℓ²)
```

The Matérn family has a parameter ν that controls differentiability: samples are ⌈ν⌉−1 times mean-square differentiable. For half-integer ν the Bessel function collapses to elementary pieces:

```text
ν = 1/2:  k = σ² exp(−d/ℓ)                              (rough, Ornstein–Uhlenbeck)
ν = 3/2:  k = σ² (1 + √3 d/ℓ) exp(−√3 d/ℓ)               (once differentiable)
ν = 5/2:  k = σ² (1 + √5 d/ℓ + 5d²/3ℓ²) exp(−√5 d/ℓ)     (twice differentiable)
ν → ∞:    k → RBF                                      (infinitely differentiable)
```

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Correlation k against distance d for four kernels with the same amplitude. RBF decays smoothly and fast; Matérn-5/2 and Matérn-3/2 decay more slowly and roughly; the periodic kernel comes back to 1 every period of 4.">
<path class="ln" d="M60,20 V220 H455"/>
<path class="la" d="60.0,60.0 71.7,61.8 83.4,67.0 95.1,75.4 106.8,86.4 118.5,99.2 130.2,113.3 141.9,127.8 153.6,142.1 165.3,155.7 177.0,168.1 188.7,179.0 200.4,188.3 212.1,196.1 223.8,202.4 235.5,207.3 247.2,211.0 258.9,213.8 270.6,215.8 282.3,217.2 294.0,218.2 305.7,218.9 317.4,219.3 329.1,219.6 340.8,219.8 352.5,219.9 364.2,219.9 375.9,220.0 387.6,220.0 399.3,220.0 411.0,220.0 422.7,220.0 434.4,220.0 446.1,220.0 450.0,220.0"/><path class="lo" d="60.0,60.0 71.7,62.9 83.4,71.0 95.1,82.9 106.8,97.0 118.5,111.9 130.2,126.7 141.9,140.7 153.6,153.5 165.3,164.8 177.0,174.7 188.7,183.1 200.4,190.2 212.1,196.1 223.8,200.9 235.5,204.9 247.2,208.1 258.9,210.6 270.6,212.7 282.3,214.3 294.0,215.6 305.7,216.6 317.4,217.4 329.1,218.0 340.8,218.4 352.5,218.8 364.2,219.1 375.9,219.3 387.6,219.5 399.3,219.6 411.0,219.7 422.7,219.8 434.4,219.8 446.1,219.9 450.0,219.9"/><path class="lw" d="60.0,60.0 71.7,64.5 83.4,75.4 95.1,89.4 106.8,104.6 118.5,119.7 130.2,133.9 141.9,146.8 153.6,158.4 165.3,168.5 177.0,177.2 188.7,184.6 200.4,190.8 212.1,196.1 223.8,200.5 235.5,204.1 247.2,207.1 258.9,209.5 270.6,211.5 282.3,213.2 294.0,214.5 305.7,215.6 317.4,216.5 329.1,217.2 340.8,217.7 352.5,218.2 364.2,218.6 375.9,218.8 387.6,219.1 399.3,219.3 411.0,219.4 422.7,219.5 434.4,219.6 446.1,219.7 450.0,219.7"/><path class="ln" d="60.0,60.0 71.7,71.7 83.4,99.8 95.1,130.9 106.8,155.5 118.5,171.1 130.2,178.7 141.9,179.8 153.6,174.4 165.3,161.7 177.0,140.1 188.7,110.5 200.4,79.9 212.1,61.4 223.8,65.3 235.5,89.4 247.2,121.0 258.9,148.3 270.6,166.9 282.3,177.0 294.0,180.1 305.7,177.0 317.4,166.9 329.1,148.3 340.8,121.0 352.5,89.4 364.2,65.3 375.9,61.4 387.6,79.9 399.3,110.5 411.0,140.1 422.7,161.7 434.4,174.4 446.1,179.8 450.0,180.1"/>
<text class="s ac" x="452" y="70" text-anchor="end">RBF</text>
<text class="s ok" x="452" y="96" text-anchor="end">Matérn-5/2</text>
<text class="s wa" x="452" y="122" text-anchor="end">Matérn-3/2</text>
<text class="s" x="452" y="148" text-anchor="end">periodic</text>
<path class="ln" d="M60,220 v5"/><text class="s m" x="60" y="240" text-anchor="middle">0</text><path class="ln" d="M138,220 v5"/><text class="s m" x="138" y="240" text-anchor="middle">2</text><path class="ln" d="M216,220 v5"/><text class="s m" x="216" y="240" text-anchor="middle">4</text><path class="ln" d="M294,220 v5"/><text class="s m" x="294" y="240" text-anchor="middle">6</text><path class="ln" d="M372,220 v5"/><text class="s m" x="372" y="240" text-anchor="middle">8</text><path class="ln" d="M450,220 v5"/><text class="s m" x="450" y="240" text-anchor="middle">10</text>
<text class="s m" x="452" y="260" text-anchor="end">distance d</text>
<text class="s m" x="14" y="26">k(d)</text>
<text class="s m" x="52" y="224" text-anchor="end">0</text>
<text class="s m" x="52" y="64" text-anchor="end">1</text>
</svg>
<figcaption>Same amplitude, different stories: RBF is very smooth, Matérn gets rougher as ν drops, and the periodic kernel repeats exactly.</figcaption>
</figure>

The RBF kernel is the famous default, and it is often the wrong one. Infinitely differentiable functions are smoother than anything physical: a temperature field has kinks, a loss surface has corners. With an RBF kernel the GP can become overconfident between points because it refuses to consider a kink. The usual advice is to **start with Matérn-5/2**: smooth enough for nice gradients, rough enough to stay honest. Matérn-3/2 is the next step down when the data look jagged.

The periodic kernel (MacKay's) is for structure that repeats exactly: daily temperature cycles, weekly sales, seasonal effects. Its period p is the distance between repetitions and ℓ controls how fast the shape changes within one period. Multiply by RBF for a *locally* periodic pattern, add a Matérn term for a trend on top.

Hyperparameters (ℓ, σ², p, ν is usually fixed) are not guessed. They are learned by maximizing the **marginal likelihood**, which is the next section.

## GP Regression, Step by Step

### GP regression

The model is a GP prior plus Gaussian noise:

```text
f ~ GP(0, k)
y = f(x) + ε,   ε ~ Normal(0, σₙ² I)
⇒ y ~ Normal(0, K + σₙ² I),   Kᵢⱼ = k(xᵢ, xⱼ)
```

Because the noise is Gaussian, everything stays Gaussian and the predictive distribution is available in closed form. With A = K + σₙ²I:

```text
predictive mean:      μ* = k*ᵀ A⁻¹ y
predictive variance:  σ²* = k** − k*ᵀ A⁻¹ k*

log marginal likelihood:
log p(y | X, θ) = −½ yᵀ A⁻¹ y − ½ log|A| − n/2 log 2π
```

Read the log marginal likelihood as three terms: a **fit** term (−½ yᵀA⁻¹y) that rewards explaining the data, a **complexity** penalty (−½ log|A|) that punishes a model that can explain anything, and a constant. Maximizing it is Occam's razor in one line: it automatically balances fit against flexibility, which is why a GP can tune its own hyperparameters without a validation set. The gradient with respect to θ has a closed form too (GPML §5.4.1), so a standard optimizer does the rest.

Numerically you never invert A. You compute its Cholesky factor A = LLᵀ once, then solve triangular systems. This is GPML Algorithm 2.1:

```text
L = cholesky(K + σₙ² I)        # O(n³), the expensive step
α = Lᵀ \ (L \ y)               # O(n²)
μ* = k*ᵀ α                    # O(n) per test point
v = L \ k*                    # O(n²) per test point
σ²* = k** − vᵀ v
```

A concrete run with the three stations x = [2, 5, 8] km, y = [18, 12, 20] °C, Matérn-5/2 with ℓ = 3, σ² = 1 and noise 0.1:

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Left: the 3 by 3 kernel matrix for stations at 2, 5 and 8 km with Matérn-5/2, lengthscale 3: diagonal 1, neighbours 0.524, the far pair 0.139. Right: the vector k star for x star 5.5 is 0.433, 0.978 and 0.624. Below: the predictive mean is 13.1 degrees and the predictive standard deviation is about 0.32 degrees.">
<text class="h" x="10" y="22">K: station vs station</text>
<text class="s m" x="102" y="48" text-anchor="middle">A 2</text>
<text class="s m" x="166" y="48" text-anchor="middle">B 5</text>
<text class="s m" x="230" y="48" text-anchor="middle">C 8</text>
<text class="s m" x="62" y="92" text-anchor="end">A 2</text>
<text class="s m" x="62" y="156" text-anchor="end">B 5</text>
<text class="s m" x="62" y="220" text-anchor="end">C 8</text>
<rect class="bxa" x="70" y="56" width="64" height="64"/><text class="mono" x="102" y="93" text-anchor="middle">1</text><rect class="bxo" x="134" y="56" width="64" height="64"/><text class="mono" x="166" y="93" text-anchor="middle">0.524</text><rect class="bx" x="198" y="56" width="64" height="64"/><text class="mono" x="230" y="93" text-anchor="middle">0.139</text><rect class="bxo" x="70" y="120" width="64" height="64"/><text class="mono" x="102" y="157" text-anchor="middle">0.524</text><rect class="bxa" x="134" y="120" width="64" height="64"/><text class="mono" x="166" y="157" text-anchor="middle">1</text><rect class="bxo" x="198" y="120" width="64" height="64"/><text class="mono" x="230" y="157" text-anchor="middle">0.524</text><rect class="bx" x="70" y="184" width="64" height="64"/><text class="mono" x="102" y="221" text-anchor="middle">0.139</text><rect class="bxo" x="134" y="184" width="64" height="64"/><text class="mono" x="166" y="221" text-anchor="middle">0.524</text><rect class="bxa" x="198" y="184" width="64" height="64"/><text class="mono" x="230" y="221" text-anchor="middle">1</text>
<text class="h" x="300" y="22">k*: x* = 5.5</text>
<rect class="bx" x="330" y="56" width="74" height="64"/><text class="mono" x="367" y="93" text-anchor="middle">0.433</text><text class="s m" x="412" y="93">3.5 km</text><rect class="bxo" x="330" y="120" width="74" height="64"/><text class="mono" x="367" y="157" text-anchor="middle">0.978</text><text class="s m" x="412" y="157">0.5 km</text><rect class="bx" x="330" y="184" width="74" height="64"/><text class="mono" x="367" y="221" text-anchor="middle">0.624</text><text class="s m" x="412" y="221">2.5 km</text>
<text class="s mono ac" x="10" y="286">μ* = k*ᵀ(K + 0.1 I)⁻¹ y ≈ 13.1 °C</text>
<text class="s mono ok" x="10" y="308">σ* = √(1 − k*ᵀ(K + 0.1 I)⁻¹k*) ≈ 0.32 °C</text>
<text class="s m" x="10" y="328">Matérn-5/2, l = 3, σ² = 1, noise 0.1</text>
</svg>
<figcaption>Correlation falls with distance: 1 on the diagonal, 0.524 at 3 km, 0.139 at 6 km. The unseen point 5.5 leans most on station B, 0.5 km away.</figcaption>
</figure>

The kernel matrix is the geometry of the problem: 1 on the diagonal, 0.524 for stations 3 km apart, 0.139 for the pair 6 km apart. For x* = 5.5 the correlation vector is (0.433, 0.978, 0.624), so station B dominates the prediction. The result is 13.1 °C with a standard deviation of 0.32 °C. Notice that the posterior mean does not pass exactly through the noisy readings; with noise 0.1 it smooths them. Set σₙ² = 0 and it interpolates them exactly.

The whole method in a few lines:

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

X = np.array([[2.], [5.], [8.]]); y = np.array([18., 12., 20.])
gp = GaussianProcessRegressor(Matern(2.5) + WhiteKernel(0.1), n_restarts_optimizer=5)
gp.fit(X, y)
xs = np.linspace(0, 10, 200)[:, None]
mean, sd = gp.predict(xs, return_std=True)   # a number and an error bar everywhere
```

That is the entire workflow: no epochs, no learning rate, no architecture search. The kernel is the model.

## GP Classification

Classification breaks the closed form. For a binary label y ∈ {0, 1} put a GP prior on a latent function f, then squash it: p(y = 1 | f) = σ(f(x)) with a sigmoid or probit link. The latent f can be any real number; the link maps it to a probability.

The problem is the likelihood: Bernoulli is not Gaussian, so the posterior over f is not Gaussian and the integral for the predictive probability has no closed form. Three standard approximations:

- **Laplace approximation** — find the posterior mode by Newton's method, then fit a Gaussian around it. Fast, and what scikit-learn's `GaussianProcessClassifier` implements.
- **Expectation Propagation (EP)** — iteratively match each likelihood term with a Gaussian; slower, often better calibrated.
- **Variational inference** — maximize a lower bound; scales best and is what sparse GP libraries use.

## The O(n³) Problem and Sparse GPs

### Sparse approximations

Every exact GP prediction pays for the Cholesky factor of an n×n matrix: O(n³) time and O(n²) memory. Three stations are free; ten thousand are seconds; a hundred thousand are impractical.


The main fix is **inducing points**. Choose m pseudo-inputs Z (m ≪ n), let u = f(Z), and assume the rest of the function is independent of the data given u. Titsias (2009) turned this into a variational lower bound on the marginal likelihood:

```text
Qnn = Knm Kmm⁻¹ Kmn
F = log N(y; 0, Qnn + σₙ² I) − (1/2σₙ²) tr(Knn − Qnn)
```

Cost drops to O(nm²) (plus m³ for the m×m matrix), and with m = 500 and n = 100,000 that is 2.5·10¹⁰ operations instead of 10¹⁵. The approximation is not free: it can miss sharp structure and it underestimates uncertainty when m is too small. Snelson & Ghahramani's FITC and Hensman et al.'s stochastic variational GP are the other names you will meet.

Two more routes:

- **Random Fourier features** (Rahimi & Recht 2007): for stationary kernels, k(x, x′) ≈ φ(x)ᵀφ(x′) with d random trigonometric features. A GP becomes Bayesian linear regression, O(nd²) instead of O(n³).
- **Structure**: Toeplitz/equispaced kernels, state-space (Kalman) formulations for 1-D data, and GPU libraries such as GPyTorch that never form the inverse, using conjugate gradients and Lanczos with fast matrix-vector products.

## Sparse Bayesian Learning — RVM & ARD `L2`

The relevance vector machine (RVM, Tipping 2001) is the sparse-Bayesian cousin of the GP. Start from a linear model with one weight per basis function, give every weight its own Gaussian prior with its own precision, and maximize the evidence. Most precisions go to infinity, which drives most weights exactly to zero; the survivors are the **relevance vectors**.

The shared idea is **automatic relevance determination**: one hyperparameter per basis function or per input dimension, learned from data. In a GP kernel ARD means a lengthscale per dimension, which is how a GP decides which features matter. The RVM is sparser than a GP and can be cheaper, but it is not a full Bayesian model (its predictive variance can be unreliable) and it is not positive semidefinite in general. For most work the GP plus ARD is the better default; the RVM is worth knowing as the origin of the sparsity-by-evidence trick.

## Bayesian Optimization: Searching Smartly

### Bayesian optimization

GP regression is exact and uncertainty-aware, which makes it the perfect surrogate for optimizing a function you can barely afford to call. The BO problem: maximize f(x) over a search space, with no gradients and a budget of maybe 20 to 200 evaluations. Grid search over five hyperparameters at ten values each is 100,000 evaluations; random search ignores history; BO learns from every evaluation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The Bayesian optimization loop. A few evaluated points fit a Gaussian process posterior. The acquisition function is maximized cheaply to pick the next point. The expensive function is evaluated there, the result is added to the data, and the loop repeats. A side branch uses cheaper low-fidelity runs through Hyperband or BOHB.">
<defs><marker id="t103b1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t103b1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="190" height="46" rx="6"/>
<text class="s" x="115" y="49" text-anchor="middle">data: a few points</text>
<text class="s m" x="115" y="67" text-anchor="middle">(x, y) so far</text>
<rect class="bxa" x="20" y="106" width="190" height="46" rx="6"/>
<text class="s" x="115" y="125" text-anchor="middle">GP posterior</text>
<text class="s mono m" x="115" y="143" text-anchor="middle">μ(x), σ(x)</text>
<rect class="bxa" x="20" y="182" width="190" height="46" rx="6"/>
<text class="s" x="115" y="201" text-anchor="middle">maximize acquisition</text>
<text class="s mono m" x="115" y="219" text-anchor="middle">EI, UCB or PI</text>
<rect class="bxw" x="270" y="182" width="190" height="46" rx="6"/>
<text class="s" x="365" y="201" text-anchor="middle">evaluate f at x⁺</text>
<text class="s m" x="365" y="219" text-anchor="middle">expensive: hours or days</text>
<rect class="bxo" x="270" y="106" width="190" height="46" rx="6"/>
<text class="s" x="365" y="125" text-anchor="middle">add (x⁺, y⁺) to data</text>
<text class="s m" x="365" y="143" text-anchor="middle">update the posterior</text>
<path class="la" d="M115,76 V104" marker-end="url(#t103b1a)"/>
<path class="la" d="M115,152 V180" marker-end="url(#t103b1a)"/>
<path class="la" d="M210,205 H268" marker-end="url(#t103b1a)"/>
<path class="ln" d="M365,182 V154" marker-end="url(#t103b1b)"/>
<path class="ln" d="M270,129 H212" marker-end="url(#t103b1b)"/>
<path class="ln dash" d="M365,106 V52 H115 V74" marker-end="url(#t103b1b)"/>
<text class="s m" x="240" y="46" text-anchor="middle">repeat until the budget runs out</text>
<rect class="bx" x="20" y="256" width="440" height="34" rx="6"/>
<text class="s" x="240" y="278" text-anchor="middle">multi-fidelity: kill bad configs after a few epochs (Hyperband, BOHB)</text>
</svg>
<figcaption>The loop spends cheap thought (fitting and maximizing the surrogate) to avoid expensive experiments. Multi-fidelity adds a second, cheaper source of truth.</figcaption>
</figure>

The loop:

1. Evaluate a few points from a space-filling design (random or Latin hypercube).
2. Fit a GP (or TPE, or a random forest) to the results.
3. Maximize an **acquisition function** over the cheap surrogate to pick x⁺.
4. Evaluate the real f at x⁺, add (x⁺, y⁺), and go back to step 2 until the budget ends.

The history is older than machine learning: Kushner (1964) and Mockus (1975) framed it as Bayesian decision making, and Jones, Schonlau and Welch (1998) made it practical with expected improvement under the name **EGO** (efficient global optimization). Snoek et al. (2012) brought it to hyperparameter tuning and showed that the GP prior and its inference choices matter a lot in practice.

## Acquisition Functions: Where to Look Next

### Acquisition functions

The acquisition function is where exploration meets exploitation. It scores each candidate using the posterior (μ(x), σ(x)); you then maximize the score, which is cheap because it involves no real evaluation. Each acquisition function is a different answer to "what is worth knowing?"

**Expected improvement (EI)** is the default. It asks: how much improvement over the current best f* do I expect, averaging over the posterior?

```text
EI(x) = E[max(f(x) − f*, 0)]
      = (μ(x) − f*) Φ(z) + σ(x) φ(z),    z = (μ(x) − f*)/σ(x)
```

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A normal curve for the next evaluation: mean 13 metres, standard deviation 5. The best depth so far is 15 metres. The tail above 15 is about 34 percent of the curve; the expected improvement is about 1.15 metres.">
<path class="fa" opacity="0.25" d="250.0,80.0 260.5,88.2 271.0,98.2 281.5,109.4 292.0,121.2 302.5,132.9 313.0,144.2 323.5,154.6 334.0,163.9 344.5,171.9 355.0,178.6 365.5,184.1 376.0,188.4 386.5,191.8 397.0,194.3 407.5,196.1 418.0,197.4 428.5,198.3 439.0,198.9 449.5,199.3 460.0,199.6 250.0,200.0"/>
<path class="la" d="40.0,195.6 50.5,193.5 61.0,190.8 71.5,187.1 82.0,182.4 92.5,176.5 103.0,169.4 113.5,160.9 124.0,151.2 134.5,140.5 145.0,129.0 155.5,117.2 166.0,105.6 176.5,94.8 187.0,85.3 197.5,77.7 208.0,72.6 218.5,70.2 229.0,70.6 239.5,74.0 250.0,80.0 260.5,88.2 271.0,98.2 281.5,109.4 292.0,121.2 302.5,132.9 313.0,144.2 323.5,154.6 334.0,163.9 344.5,171.9 355.0,178.6 365.5,184.1 376.0,188.4 386.5,191.8 397.0,194.3 407.5,196.1 418.0,197.4 428.5,198.3 439.0,198.9 449.5,199.3 460.0,199.6 460.0,199.6"/>
<path class="ln" d="M40,200 H460"/>
<path class="lw dash" d="M250,70 V200"/>
<text class="s wa" x="256" y="66">best so far: 15 m</text>
<text class="s ac" x="222" y="86" text-anchor="end">mean 13, sd 5</text>
<text class="s ok" x="320" y="150" text-anchor="middle">tail ≈ 34%</text>
<path class="ln" d="M40,200 v5"/><text class="s m" x="40" y="220" text-anchor="middle">0</text>
<path class="ln" d="M180,200 v5"/><text class="s m" x="180" y="220" text-anchor="middle">10</text>
<path class="ln" d="M320,200 v5"/><text class="s m" x="320" y="220" text-anchor="middle">20</text>
<path class="ln" d="M460,200 v5"/><text class="s m" x="460" y="220" text-anchor="middle">30</text>
<text class="s m" x="460" y="240" text-anchor="end">depth in metres</text>
<text class="s mono ac" x="10" y="262">EI = (13 − 15)·Φ(−0.4) + 5·φ(−0.4) ≈ 1.15 m</text>
</svg>
<figcaption>Even though the mean is below the best, the wide curve has a fat tail above it: expected improvement weighs both the chance and the size of a gain.</figcaption>
</figure>

With μ = 13, σ = 5 and best 15, z = −0.4: the chance of beating 15 is 1 − Φ(0.4) ≈ 0.34, and EI ≈ 1.15 m. A point with a worse mean can still win on EI if its uncertainty is large. The formula is closed form (Φ and φ are the normal CDF and PDF), which is why EI is both cheap and popular.

**Probability of improvement (PI)** is the simplest: Φ(z), the chance of beating the best. Its flaw is that it ignores magnitude: a point that beats the best by 0.001 scores the same as one that beats it by 10. It is greedy and gets stuck; use it rarely.

**Upper confidence bound (UCB)** is the explicit dial: UCB(x) = μ(x) + κσ(x). Large κ explores, small κ exploits. GP-UCB (Srinivas et al. 2010) gives regret bounds for a shrinking κ schedule, which is why UCB is the theoretically respectable choice. Set κ = 2 or 3 early, drop it toward 0.5 as the budget runs out.

Other members of the family: Thompson sampling (draw one function from the posterior, maximize it), knowledge gradient (value of one more evaluation), entropy search (reduce uncertainty about the location of the optimum), and portfolios that switch between criteria. In code, BoTorch provides analytic and Monte-Carlo versions of all of them; for small budgets EI or logEI is the safe start.

A practical note: with small σ the classic EI underflows to exactly zero, so implementations use logEI. And in noisy problems, "best so far" should be the best *posterior mean*, not the noisiest lucky observation.

## Multi-Fidelity Bayesian Optimization

### Multi-fidelity optimization

Even a smart BO loop can be too slow if each evaluation trains for hours. But a 1-epoch run is cheap and correlates with the 100-epoch result. Multi-fidelity methods use the cheap approximation to kill bad candidates early.

**Successive halving** starts many configurations with a tiny budget, keeps the best half, doubles the budget, and repeats. **Hyperband** (Li et al. 2018) runs several such races with different initial budgets, so it hedges between many cheap runs and few expensive ones. **BOHB** (Falkner et al. 2018) replaces Hyperband's random proposals with a TPE model, combining sample efficiency with early stopping.

There is also multi-fidelity BO proper, where fidelity is a continuous input to the GP (epochs, dataset size, resolution) and the acquisition function reasons about the cost of each fidelity (Klein et al. 2017, Fabolas). The practical version most people use is Optuna: TPE as the sampler and a Hyperband pruner, a few lines of code for a very large saving.

## Recall

1. What two functions define a Gaussian process, and what does the definition say about any finite set of inputs?
2. Why is Matérn-5/2 usually a better default than RBF, and what does ν control?
3. Write the predictive mean and variance of GP regression. Why is the variance independent of y?
4. Why is GP classification harder than GP regression, and what replaces the exact posterior?
5. What does the acquisition function do, and how do EI and UCB differ in how they balance exploration and exploitation?
6. Where does the O(n³) come from, and how do inducing points and random Fourier features attack it?

<details><summary>Answers</summary>

1. A mean function m(x) and a kernel k(x, x′). For any finite set of inputs, the outputs are jointly multivariate normal with mean vector m(xᵢ) and covariance Kᵢⱼ = k(xᵢ, xⱼ).
2. RBF samples are infinitely differentiable, too smooth for real data, which can make the GP overconfident between points. Matérn-5/2 is twice differentiable: smooth enough but willing to bend. ν controls differentiability: samples are ⌈ν⌉−1 times mean-square differentiable, and ν → ∞ gives RBF.
3. μ* = k*ᵀ(K + σₙ²I)⁻¹y and σ²* = k** − k*ᵀ(K + σₙ²I)⁻¹k*. The variance depends only on the locations X and x*, not on the observed values y; the data move the mean, not the uncertainty.
4. The Bernoulli likelihood is not Gaussian, so the posterior over the latent function is not Gaussian and the predictive integral is intractable. Use the Laplace approximation, expectation propagation, or variational inference.
5. It scores candidate points from the posterior so the next real evaluation goes where it is most useful. EI averages the size of the improvement over the best, so a large σ can compensate for a mediocre μ. UCB is μ + κσ, with κ an explicit knob for how much uncertainty is worth.
6. The Cholesky factorization of the n×n covariance matrix is O(n³) and storing it is O(n²). Inducing points (m of them) reduce the cost to O(nm²); random Fourier features turn the GP into Bayesian linear regression with d explicit features, O(nd²).

</details>

## Sources

1. Rasmussen & Williams, *Gaussian Processes for Machine Learning*, MIT Press 2006 (ch. 2, 4, 5) — https://gaussianprocess.org/gpml/
2. scikit-learn, *Gaussian Processes* user guide — https://scikit-learn.org/stable/modules/gaussian_process.html
3. Duvenaud, *The Kernel Cookbook* — https://www.cs.toronto.edu/~duvenaud/cookbook/
4. Jones, Schonlau & Welch, *Efficient Global Optimization of Expensive Black-Box Functions*, 1998 — https://link.springer.com/article/10.1023/A:1008306431147
5. Srinivas, Krause, Kakade & Seeger, *Gaussian Process Optimization in the Bandit Setting*, 2010 — https://arxiv.org/abs/0912.3995
6. Snoek, Larochelle & Adams, *Practical Bayesian Optimization of Machine Learning Algorithms*, 2012 — https://arxiv.org/abs/1206.2944
7. Snoek et al., *Scalable Bayesian Optimization Using Deep Neural Networks*, 2015 — https://arxiv.org/abs/1502.05700
8. Titsias, *Variational Learning of Inducing Variables in Sparse Gaussian Processes*, AISTATS 2009
9. Hensman, Fusi & Lawrence, *Gaussian Processes for Big Data*, 2013 — https://arxiv.org/abs/1309.6835
10. Rahimi & Recht, *Random Features for Large-Scale Kernel Machines*, NIPS 2007
11. Tipping, *Sparse Bayesian Learning and the Relevance Vector Machine*, JMLR 2001
12. Bergstra et al., *Algorithms for Hyper-Parameter Optimization*, NIPS 2011 (TPE)
13. Li et al., *Hyperband*, 2018 — https://arxiv.org/abs/1603.06560
14. Falkner, Klein & Hutter, *BOHB*, 2018 — https://arxiv.org/abs/1807.01774
15. BoTorch documentation, *Overview* and *Acquisition Functions* — https://botorch.org/docs/overview
16. Optuna documentation, *TPESampler* — https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
17. Wikipedia, *Gaussian process*, *Kriging*, *Bayesian optimization*, *Matérn covariance function* (cross-checks)

## Related on BackpropBytes
- [Probabilistic Models & Inference](notes/probabilistic-models-inference.html) (the section long read)
- [Bayesian Fundamentals](notes/bayesian-fundamentals.html)
- [Linear Algebra: Vectors, Matrices & Structure](parts/03-mathematical-foundations.html#linear-algebra-vectors-matrices-structure)
