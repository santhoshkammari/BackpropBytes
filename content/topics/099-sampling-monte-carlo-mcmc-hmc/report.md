# 099 — Sampling path: Monte Carlo → MCMC → HMC

**Part:** 03 Mathematical Foundations > Probabilistic Models & Approximate Inference > Sampling path: Monte Carlo → MCMC → HMC
**Status:** done
**Started:** 2026-12-21
**Method:** long read ch13/02 → syllabus 03 → primary papers (Metropolis 1953, Hastings 1970, Geman & Geman 1984, Duane et al. 1987, Neal 2011, Hoffman & Gelman 2014, Betancourt 2017, Vehtari et al. 2021) → Stan and PyMC docs → cross-check on Wikipedia

## What we are looking at

This is the sampling half of approximate inference. Bayes' theorem gives the posterior

`p(θ | D) = p(D | θ) p(θ) / p(D)`

and every term on top is easy to write down, but the evidence `p(D) = ∫ p(D | θ) p(θ) dθ` is an integral with no closed form in most real models. The long read puts the fork plainly: "cannot write posterior in closed form, but can draw samples from it. Draw enough samples, estimate any quantity you care about ... This family is **Markov chain Monte Carlo** (MCMC)." (`content/book/ch13/02-probabilistic-models-inference.md`, "The Approximation Fork".)

So this note is the path from the simplest idea (average random draws) to the workhorses used by Stan and PyMC: Monte Carlo estimation, rejection and importance sampling, MCMC, Metropolis-Hastings, Gibbs, Hamiltonian Monte Carlo and NUTS.

## When Exact Answers Are Too Expensive: The Approximation Fork

Exact inference is the ideal. For a graphical model you can do variable elimination, belief propagation on trees, or the junction tree algorithm, and get the exact marginal or posterior. The price is structural: junction tree costs time exponential in the **treewidth** of the graph, and even choosing a good elimination order is NP-hard. The long read says it directly: "Cost is exponential in **treewidth** of graph ... For densely connected graphs like grid-shaped MRFs over images, treewidth is too large for practical use." (`ch13/02`, "Asking Questions: Exact Inference".)

For continuous latent variables (a VAE, a Gaussian process, a hierarchical Bayesian model) exact inference is not even on the table: the integral is over a continuum. That leaves two philosophies, and the rest of this part of the course is the choice between them:

- **Sampling** (this topic): build a random process whose samples are distributed as the posterior, then average them. Asymptotically exact, but slow, stochastic, and sometimes stuck.
- **Optimization** (topic 100, variational inference): pick a tractable family `q(θ)` and find the member closest to the posterior by maximizing the ELBO. Fast and scalable, but biased by the family you chose.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The approximation fork. Exact inference costs exponential time in the treewidth of the graph. When that is too expensive, inference splits into a sampling path (Monte Carlo, then MCMC with Metropolis, Gibbs, HMC and NUTS) and an optimization path (variational inference with the ELBO, mean field and amortization).">
<defs><marker id="p99fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The approximation fork</text>
<rect class="bxa" x="150" y="40" width="180" height="34" rx="6"/>
<text x="240" y="62" text-anchor="middle">exact inference</text>
<text class="s m" x="240" y="90" text-anchor="middle">variable elimination · junction tree</text>
<text class="s wa" x="240" y="108" text-anchor="middle">cost grows with treewidth</text>
<path class="ln" d="M240,74 V106" marker-end="url(#p99fa)"/>
<path class="ln" d="M120,110 H360"/>
<path class="ln" d="M120,110 V136" marker-end="url(#p99fa)"/>
<path class="ln" d="M360,110 V136" marker-end="url(#p99fa)"/>
<rect class="bxa" x="40" y="140" width="160" height="34" rx="6"/>
<text x="120" y="162" text-anchor="middle">sampling (MCMC)</text>
<rect class="bx" x="280" y="140" width="160" height="34" rx="6"/>
<text x="360" y="162" text-anchor="middle">optimization (VI)</text>
<rect class="bx" x="40" y="192" width="160" height="72" rx="6"/>
<text class="s" x="120" y="212" text-anchor="middle">Monte Carlo</text>
<text class="s" x="120" y="232" text-anchor="middle">Metropolis · Gibbs</text>
<text class="s ac" x="120" y="252" text-anchor="middle">HMC · NUTS</text>
<rect class="bx" x="280" y="192" width="160" height="72" rx="6"/>
<text class="s" x="360" y="212" text-anchor="middle">ELBO</text>
<text class="s" x="360" y="232" text-anchor="middle">mean field</text>
<text class="s" x="360" y="252" text-anchor="middle">amortized</text>
<text class="s m" x="240" y="288" text-anchor="middle">same posterior, different guarantee</text>
</svg>
<figcaption>Exact inference is exponential in treewidth; past that, you either sample the posterior or optimize a surrogate for it.</figcaption>
</figure>

## Approximation methods: the map

It helps to see all the approximations in one place before diving into sampling:

- **Exact**: variable elimination, belief propagation (exact on trees), junction tree. Cost exponential in treewidth.
- **Deterministic approximate**: variational inference (mean field, structured VI, amortized VI), expectation propagation, Laplace approximation, loopy belief propagation. You get a distribution, but not necessarily the right one.
- **Stochastic approximate**: Monte Carlo / importance sampling, sequential Monte Carlo (particle filters), MCMC (Metropolis-Hastings, Gibbs, HMC/NUTS), annealing methods, nested sampling, approximate Bayesian computation. You get unbiased or asymptotically exact samples, with random error.

The two families trade a bias for a variance: VI is biased but fast; MCMC is consistent but may be slow and gives a different answer every run. The rest of this note is the stochastic column.

## Monte Carlo estimation

The whole idea rests on one identity. For `X ~ p`,

`E_p[f(X)] = ∫ f(x) p(x) dx`

so an integral over a complicated space becomes an average over samples you can draw. With `X₁ … X_N` i.i.d. from `p`, the estimator is

`μ̂_N = (1/N) Σ f(X_i)`.

It is unbiased, `E[μ̂_N] = E_p[f]`, and its variance is `σ²/N` where `σ² = Var_p[f]`. The central limit theorem then gives `√N (μ̂_N − μ) → N(0, σ²)`, so the standard error is `σ/√N`. The law of large numbers is what makes the estimate converge at all; the CLT is what tells you the error bars. (Wikipedia: Monte Carlo method, Monte Carlo integration, Law of large numbers, Central limit theorem.)

Three consequences matter more than the formula:

1. **The rate does not depend on dimension.** The exponent is `−1/2` in one dimension or a thousand. Dimension enters only through the constant `σ`, unlike grid quadrature, where `n` points in `d` dimensions give error `O(n^{−k/d})` for a `k`-th order rule. Betancourt makes this point in the HMC review: a grid of `N` points per dimension costs `N^D` evaluations in `D` dimensions, and "unless `N` is incredibly large ... it is unlikely that any of these points will intersect the narrow typical set" (Betancourt 2017, §1).
2. **Getting more accuracy is expensive.** To halve the error you need 4× the samples; one more decimal digit costs 100×. This is the single most important budgeting fact in Monte Carlo work.
3. **Variance is the lever.** Anything that lowers `σ` for the same draw budget is worth more than a faster computer. Antithetic variates, control variates, stratification, and importance sampling are the standard tricks (Wikipedia: Variance reduction).

The catch is baked into the premise: we assumed we could draw from `p`. For a posterior we usually cannot. Everything below is about manufacturing those draws.

## Rejection sampling

Rejection is the simplest way to turn a proposal you can sample into an exact sample from the target. Take a target density `f` (normalization not needed), a proposal `g` you can sample, and a constant `M` with

`f(x) ≤ M g(x)` for all `x`.

Then: draw `X ~ g` and `U ~ Uniform(0,1)`; accept `X` if `U ≤ f(X) / (M g(X))`, else try again.

Why it works: the pair `(X, U·M g(X))` is uniform under the graph of `M g`. Keeping only the pairs under `f` leaves a uniform sample under the graph of `f`, whose `x`-coordinate is distributed as `f`. The accepted samples are exactly distributed as `f` and independent of each other: rejection is exact simulation, not an approximation. The acceptance probability is

`P(accept) = ∫ f(x)/(M g(x)) · g(x) dx = 1/M`

so the number of proposals needed per accepted sample is geometric with mean `M`. Smaller `M` (a tighter envelope) is strictly better. (Wikipedia: Rejection sampling, "Theory".)

The fatal flaw is high dimension. `M = sup_x f(x)/g(x)` is a worst-case ratio, and in high dimensions the target and the proposal almost never overlap where both are large: the target occupies a thin shell, the proposal another, and the sup is attained in a region of negligible volume. `M` then grows roughly exponentially with dimension and the acceptance rate `1/M` collapses. The Metropolis-Hastings page states it as the standard motivation for MCMC: "most simple rejection sampling methods suffer from the curse of dimensionality, where the probability of rejection increases exponentially as a function of the number of dimensions." Rejection is great in one or two dimensions, hopeless in a hundred.

## Importance sampling

Importance sampling keeps every draw but reweights it. For any proposal `q` with `q(x) > 0` wherever `p(x) h(x) ≠ 0`,

`E_p[h(X)] = ∫ h(x) p(x) dx = ∫ h(x) (p(x)/q(x)) q(x) dx = E_q[h(X) w(X)]`, with `w(x) = p(x)/q(x)`.

So draw `X_i ~ q` and average `h(X_i) w(X_i)`. The estimator is unbiased, and it works even when `p` is known only up to its normalizing constant (the constant cancels between numerator and denominator if you use the self-normalized form):

`ĥ = Σ w_i h(X_i) / Σ w_i`, with `w_i = p̃(X_i)/q(X_i)`.

The self-normalized estimator is slightly biased (it is a ratio of random quantities, bias `O(1/N)`) but consistent; the unnormalized one is unbiased but needs the true constant. (Wikipedia: Importance sampling; Stanford CS228 notes on sampling.)

Its variance is

`Var = (1/N) ( E_q[h² w²] − (E_p[h])² )`,

finite only when `E_q[h² w²] < ∞`. This is the trap: if `q` has lighter tails than `p·h`, then `w = p/q` explodes in the tail, the variance is infinite, and the estimate is dominated by rare huge weights. The mean still converges, but the error bars lie and the estimate can jump by orders of magnitude when one new sample lands in the tail. The variance-minimizing proposal is `q*(x) ∝ |h(x)| p(x)` (zero variance when `h ≥ 0`), which is useless in practice because it needs the answer, but it tells you the goal: make `q` look like the thing you are integrating.

The diagnostic for weight quality is the **effective sample size** (Kish 1965):

`ESS = (Σ w_i)² / Σ w_i² = 1 / Σ ŵ_i²`, where `ŵ_i = w_i / Σ w_j`.

It equals `N` when all weights are equal and falls to 1 when one weight dominates. Equivalently `ESS = N / Deff` with design effect `Deff = 1 + CV²(w)`. A common rule of thumb is that `ESS < N/10` means the proposal is bad. In high dimensions weight degeneracy is the norm: even a proposal that is decent marginally can be terrible jointly, so a handful of samples carry all the mass. Sequential Monte Carlo (particle filters) fights this by resampling between stages; MCMC avoids it by never needing a globally good proposal, only a locally correct move.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top, rejection sampling: a dashed proposal envelope Mg sits above the target f. A draw under the envelope is accepted when it falls below f and rejected when it lands between f and the envelope. Bottom, importance sampling: samples come from the proposal q, and each is weighted by w equal to p over q, so samples in regions the target likes get large weights. The effective sample size is the sum of weights squared over the sum of weights squared.">
<text class="h" x="20" y="22">Rejection: keep the accepted ones</text>
<path class="ln dash" d="M40.0,127.8 L46.5,125.8 L53.0,123.7 L59.5,121.4 L66.0,119.0 L72.5,116.4 L79.0,113.7 L85.5,110.8 L92.0,108.0 L98.5,105.1 L105.0,102.2 L111.5,99.4 L118.0,96.8 L124.5,94.2 L131.0,92.0 L137.5,89.9 L144.0,88.2 L150.5,86.8 L157.0,85.8 L163.5,85.2 L170.0,85.0 L176.5,85.2 L183.0,85.8 L189.5,86.8 L196.0,88.2 L202.5,89.9 L209.0,92.0 L215.5,94.2 L222.0,96.8 L228.5,99.4 L235.0,102.2 L241.5,105.1 L248.0,107.8 L254.5,110.8 L261.0,113.7 L267.5,116.4 L274.0,119.0 L280.5,121.4 L287.0,123.7 L293.5,125.8 L300.0,127.8"/>
<path class="la" d="M40.0,134.2 L46.5,133.8 L53.0,133.0 L59.5,132.0 L66.0,130.6 L72.5,128.6 L79.0,126.0 L85.5,122.6 L92.0,118.5 L98.5,113.5 L105.0,107.8 L111.5,101.4 L118.0,94.7 L124.5,87.8 L131.0,81.2 L137.5,75.2 L144.0,70.4 L150.5,66.9 L157.0,65.2 L163.5,65.3 L170.0,67.2 L176.5,70.7 L183.0,75.7 L189.5,81.7 L196.0,88.3 L202.5,95.2 L209.0,101.9 L215.5,108.3 L222.0,113.9 L228.5,118.8 L235.0,122.9 L241.5,126.2 L248.0,128.8 L254.5,130.7 L261.0,132.1 L267.5,133.1 L274.0,133.8 L280.5,134.3 L287.0,134.5 L293.5,134.7 L300.0,134.8"/>
<path class="ln" d="M40,135 H300"/>
<path class="ln" d="M110,135 V101"/>
<circle class="fo" cx="110" cy="115" r="4"/>
<text class="s ok" x="110" y="155" text-anchor="middle">accept</text>
<path class="ln" d="M240,135 V106"/>
<circle class="fw" cx="240" cy="116" r="4"/>
<text class="s wa" x="240" y="155" text-anchor="middle">reject</text>
<text class="s m" x="320" y="104">solid: target f</text>
<text class="s m" x="320" y="124">dashed: envelope M g</text>
<text class="s ac" x="320" y="146">expected draws = M</text>
<text class="h" x="20" y="192">Importance: keep all, reweight</text>
<path class="ln dash" d="M40.0,287.8 L46.5,285.8 L53.0,283.7 L59.5,281.4 L66.0,279.0 L72.5,276.4 L79.0,273.7 L85.5,270.8 L92.0,268.0 L98.5,265.1 L105.0,262.2 L111.5,259.4 L118.0,256.8 L124.5,254.2 L131.0,252.0 L137.5,249.9 L144.0,248.2 L150.5,246.8 L157.0,245.8 L163.5,245.2 L170.0,245.0 L176.5,245.2 L183.0,245.8 L189.5,246.8 L196.0,248.2 L202.5,249.9 L209.0,252.0 L215.5,254.2 L222.0,256.8 L228.5,259.4 L235.0,262.2 L241.5,265.1 L248.0,267.8 L254.5,270.8 L261.0,273.7 L267.5,276.4 L274.0,279.0 L280.5,281.4 L287.0,283.7 L293.5,285.8 L300.0,287.8"/>
<path class="la" d="M40.0,294.2 L46.5,293.8 L53.0,293.0 L59.5,292.0 L66.0,290.6 L72.5,288.6 L79.0,286.0 L85.5,282.6 L92.0,278.5 L98.5,273.5 L105.0,267.8 L111.5,261.4 L118.0,254.7 L124.5,247.8 L131.0,241.2 L137.5,235.2 L144.0,230.4 L150.5,226.9 L157.0,225.2 L163.5,225.3 L170.0,227.2 L176.5,230.7 L183.0,235.7 L189.5,241.7 L196.0,248.3 L202.5,255.2 L209.0,261.9 L215.5,268.3 L222.0,273.9 L228.5,278.8 L235.0,282.9 L241.5,286.2 L248.0,288.8 L254.5,290.7 L261.0,292.1 L267.5,293.1 L274.0,293.8 L280.5,294.3 L287.0,294.5 L293.5,294.7 L300.0,294.8"/>
<path class="ln" d="M40,300 H300"/>
<rect class="fa" x="75" y="278" width="10" height="22"/>
<rect class="fa" x="135" y="222" width="10" height="78"/>
<rect class="fa" x="155" y="220" width="10" height="80"/>
<rect class="fa" x="195" y="242" width="10" height="58"/>
<rect class="fa" x="225" y="275" width="10" height="25"/>
<rect class="fa" x="255" y="293" width="10" height="7"/>
<text class="s m" x="320" y="240">all samples kept</text>
<text class="s mono" x="320" y="262">w = p / q</text>
<text class="s mono ac" x="310" y="284">ESS = (Σw)² / Σw²</text>
</svg>
<figcaption>Rejection throws draws away (1 in M survives); importance keeps them all but a few big weights can carry the estimate, which is what the effective sample size measures.</figcaption>
</figure>

## The Sampling Path: MCMC

Markov chain Monte Carlo builds a Markov chain whose stationary distribution is the posterior. A Markov chain is a sequence where the next state depends only on the current one; its transition kernel `T(x → y)` is a conditional density. A distribution `π` is stationary (invariant) if

`π T = π`, i.e. `∫ π(x) T(x → y) dx = π(y)` for all `y`.

A sufficient condition is **detailed balance** (reversibility):

`π(x) T(x → y) = π(y) T(y → x)` for all `x, y`.

Sum over `x` and you get stationarity immediately. Detailed balance is stronger than needed, but it is easy to check and every sampler in this note is built to satisfy it.

Stationarity alone is not enough: the chain has to actually get there from wherever it starts, and averages have to converge. The standard conditions are irreducibility (can reach any set of positive probability), aperiodicity, and positive recurrence (an invariant probability measure exists). Under them the ergodic theorem gives, for any integrable `f`,

`(1/N) Σ f(X_i) → E_π[f]` almost surely,

which is the MCMC analogue of the law of large numbers. Error bars come from the Markov chain CLT, with asymptotic variance `σ²_f = Var_π(f) · (1 + 2 Σ_{k≥1} ρ_k)` where `ρ_k` is the lag-`k` autocorrelation. (Wikipedia: Markov chain Monte Carlo, "Mathematical setting"; Robert & Casella 2004.)

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Detailed balance between two states x and y. The flow from x to y, pi of x times the transition probability, equals the flow from y to x. Equal flow both ways keeps pi stationary.">
<defs><marker id="p99ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Detailed balance</text>
<rect class="bxa" x="60" y="100" width="130" height="50" rx="6"/>
<text x="125" y="130" text-anchor="middle">state x</text>
<rect class="bxa" x="290" y="100" width="130" height="50" rx="6"/>
<text x="355" y="130" text-anchor="middle">state y</text>
<path class="ln" d="M190,112 C220,58 330,58 360,98" marker-end="url(#p99ba)"/>
<text class="s mono" x="275" y="48" text-anchor="middle">π(x) T(x→y)</text>
<path class="ln" d="M290,138 C260,192 180,192 150,152" marker-end="url(#p99ba)"/>
<text class="s mono" x="225" y="214" text-anchor="middle">π(y) T(y→x)</text>
<text class="s m" x="240" y="130" text-anchor="middle">=</text>
<text class="s m" x="240" y="232" text-anchor="middle">equal flow keeps π in place</text>
</svg>
<figcaption>If the same probability mass crosses each edge in both directions, the chain leaves π unchanged: that is detailed balance, and it is all a sampler needs to prove.</figcaption>
</figure>

## MCMC preview: why a chain can sample a posterior

The mental picture: a walker on the posterior landscape that spends time in each region in proportion to its probability. It never needs to know the normalizing constant, because the accept rule only ever compares `π(x')` to `π(x)`. It never needs a global proposal, because it moves locally and the chain accumulates the right distribution over many steps. The price is that consecutive samples are correlated: the chain is a random walk, not a fresh draw, so `N` samples carry less than `N` samples of information. That loss is measured by autocorrelation and the effective sample size.

Two facts to keep straight:

- **Burn-in / warmup.** The chain starts wherever you initialize it and only approaches `π` after some transient. The early draws are discarded. Modern samplers (Stan, PyMC) also adapt step size and mass matrix during this warmup phase.
- **The Markov property is what makes it tractable.** Each step needs only the current state and the (unnormalized) density there, not the whole history or the evidence.

## MCMC sampling: the loop and its diagnostics

Every MCMC sampler has the same skeleton:

```text
x = init()
for i in range(n):
    y = propose(x)                 # depends on the algorithm
    if accept(x, y): x = y          # accept with some probability
    if i > warmup: keep(x)
```

Only `propose` and `accept` change between algorithms. What changes enormously is how well the chain mixes. Practical rules:

- **Run several chains from different starts.** One chain cannot reveal multimodality; several can. Vehtari et al. recommend at least four.
- **R-hat** (potential scale reduction) compares between-chain variance to within-chain variance: it is about 1 when chains agree, and grows when they are stuck in different regions. The modern rank-normalized, folded, split-R-hat threshold is **1.01**, much tighter than the old 1.1. Vehtari et al. also recommend **ESS > 400** before trusting R-hat or the estimates.
- **ESS and MCSE.** `ESS = N / (1 + 2Σρ_k)`; the Monte Carlo standard error of an average is `MCSE = sd/√ESS`. Report it with every estimate.
- **Trace and rank plots.** Look for drifting, stuck chains, and chains that disagree.
- **Divergences** (HMC only): transitions where the simulated trajectory went off the rails. Every divergence is a warning that the posterior geometry was not explored correctly.
- **Thinning** (keeping every k-th draw) reduces storage and autocorrelation but throws away information; for expectation estimates, using all draws is usually better.

## Metropolis-Hastings: the random walk

Metropolis-Hastings is the foundational MCMC algorithm (Metropolis et al. 1953; the general asymmetric form is Hastings 1970). From the current state `x`, propose `y ~ q(y | x)`, then accept with probability

`α(x, y) = min(1, [π(y) q(x | y)] / [π(x) q(y | x)])`.

For a symmetric proposal `q(y | x) = q(x | y)` this collapses to the familiar `min(1, π(y)/π(x))`: uphill moves are always accepted, downhill moves with probability equal to the height ratio. The ratio cancels the normalizing constant of `π`, which is the whole point: you only need to evaluate the unnormalized posterior.

The rule comes straight from detailed balance. With `T(x → y) = q(y|x) α(x,y)` for `y ≠ x`, both sides of `π(x)T(x→y) = π(y)T(y→x)` are equal to `min(π(x)q(y|x), π(y)q(x|y))`, which is symmetric in `x, y` by construction.

The proposal is the entire design decision. A Gaussian random walk `y = x + σ ξ` is the default: too small a `σ` and the chain accepts almost everything but crawls (diffusive); too large and it rejects almost everything and stands still. The classic scaling theory (Roberts, Gelman & Gilks 1997) says the optimal acceptance rate in high dimensions is about **0.234** for a random walk on a Gaussian target (about 0.5 in one dimension), with the step size shrinking like `d^{-1/2}`. A gradient-informed proposal, MALA, uses `∇ log π` in the proposal and still applies the MH correction; it is exactly HMC with a single leapfrog step.

## Gibbs sampling

Gibbs sampling (Geman & Geman 1984, in the image-processing context; popularized in Bayesian statistics in the 1990s) sidesteps the proposal entirely: update one coordinate at a time from its full conditional,

`x_j ~ π(x_j | x_1, …, x_{j-1}, x_{j+1}, …, x_n)`.

Every step is accepted by construction; Gibbs is Metropolis-Hastings with the full conditional as proposal and acceptance probability 1. It is the right tool when the model is conditionally conjugate (the conditionals are standard distributions, as in LDA, mixture models, and many hierarchical models), and it needs no tuning at all.

Its weakness is correlation. If the posterior is a narrow tilted ridge, axis-aligned conditional moves can only go horizontally or vertically, so the chain zigzags along the ridge instead of sliding along it. Blocked Gibbs (update several correlated coordinates together), collapsed Gibbs (integrate out some variables analytically), and reparameterization all help, but the fundamental problem remains: Gibbs ignores the geometry of the joint.

## Hamiltonian Monte Carlo: physics to the rescue

HMC (Duane, Kennedy, Pendleton & Roweth 1987, invented for lattice quantum chromodynamics; brought to statistics by Neal 1996/2011) fixes the random walk by adding auxiliary momentum and letting physics propose the move.

Write the target as `π(q) ∝ exp(−U(q))`, with `U(q) = −log π(q)` the **potential energy**. Introduce a momentum `p ~ N(0, M)` with mass matrix `M`, and the **kinetic energy** `K(p) = ½ pᵀ M⁻¹ p`. The Hamiltonian is

`H(q, p) = U(q) + K(p)`.

The joint density `exp(−H)` factorizes as `π(q) · N(p | 0, M)`, so if you sample `(q, p)` from the joint and throw `p` away, `q` is exactly from `π`. Hamilton's equations are

`dq/dt = ∂H/∂p = M⁻¹ p`, `dp/dt = −∂H/∂q = −∇U(q) = ∇ log π(q)`.

Starting from the current `q`, draw a fresh `p`, simulate these equations for a while, and use the endpoint as a proposal. Because the equations conserve `H`, the proposal is far away yet has acceptance probability near 1: instead of a diffusive random walk you get a coherent glide along the level set of the posterior. That is the geometric argument in Betancourt's review: in high dimensions the mass concentrates in a thin typical set, and only moves that follow the contours of probability can traverse it efficiently (Betancourt 2017).

In practice the ODE is solved numerically with the **leapfrog** integrator, for `L` steps of size `ε`:

```text
p ← p − (ε/2) ∇U(q)
repeat L times:
    q ← q + ε M⁻¹ p
    p ← p − ε ∇U(q)        # the last one uses ε/2
```

Leapfrog is symplectic (volume-preserving) and time-reversible, so the MH correction has no Jacobian: accept with

`α = min(1, exp(−H(q', p') + H(q, p))) = min(1, e^{−ΔH})`.

The integrator is not exact: per-step error is `O(ε³)` and global energy error `O(ε²)` (Stan Reference Manual, "Hamiltonian Monte Carlo"; Neal 2011). A large `ΔH` means rejection, and a rejection in the wrong place is a symptom, not just a wasted step.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Phase space of a one-dimensional Hamiltonian system drawn as circles of constant energy. The leapfrog path starts on the right and follows the circle to the lower left, staying close to the exact level set but drifting slightly. The energy error decides the Metropolis acceptance, so a big step size gives a big error and a divergent transition.">
<defs><marker id="p99pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Phase space: energy decides</text>
<path class="ln" d="M40,160 H240"/>
<path class="ln" d="M140,60 V260"/>
<text class="s m" x="246" y="164">q</text>
<text class="s m" x="144" y="56">p</text>
<ellipse class="gr" cx="140" cy="160" rx="80" ry="80"/>
<ellipse class="gr" cx="140" cy="160" rx="50" ry="50"/>
<path class="la" d="M220,160 L210.0,197.5 L182.5,225.6 L144.4,237.3 L105.2,229.7 L74.6,204.7" marker-end="url(#p99pa)"/>
<circle class="fa" cx="220" cy="160" r="4"/>
<text class="s m" x="260" y="92">exact: H = const</text>
<text class="s m" x="260" y="114">leapfrog path: same</text>
<text class="s m" x="260" y="136">energy to O(ε²)</text>
<text class="s ac" x="260" y="172">accept min(1, e^−ΔH)</text>
<text class="s wa" x="260" y="204">ε too big → ΔH big</text>
<text class="s wa" x="260" y="226">→ divergence</text>
</svg>
<figcaption>A leapfrog step preserves volume and reversibility but not energy exactly; the energy error ΔH is exactly what the accept step tests.</figcaption>
</figure>

Tuning is the hard part:

- **Step size `ε`**: too big → large energy error, rejections and divergences; too small → many steps needed, slow.
- **Number of steps `L`**: too short → random-walk behavior again; too long → the trajectory loops back and wastes gradients.
- **Mass matrix `M`**: a preconditioner. Ideally the inverse posterior covariance; Stan adapts a diagonal or dense mass matrix during warmup using the covariance of the warmup draws.

Each leapfrog step costs one gradient of the log density, so HMC is only practical when gradients are cheap and exact. That is why probabilistic programming languages are built on automatic differentiation: Stan has its own AD, PyMC uses PyTensor, NumPyro and Pyro use JAX/PyTorch.

## NUTS: HMC without the hand-tuning

The No-U-Turn Sampler (Hoffman & Gelman, arXiv 2011, JMLR 2014) removes the choice of `L`. Starting from the current point, it builds a trajectory by **doubling**: at each iteration it extends the path by `2^j` leapfrog steps, in a random direction (forward or backward), until the path makes a **U-turn**:

`(q⁺ − q⁻) · p⁻ < 0` or `(q⁺ − q⁻) · p⁺ < 0`,

i.e. until the ends stop moving apart and start coming back together. A draw is then selected from the trajectory (slice sampling in the original; the multinomial / biased-progressive scheme of Betancourt 2017 in Stan). The step size is adapted with dual averaging during warmup, and the tree depth is capped (default 10, so at most `2^10 − 1 = 1023` leapfrog steps) as a safety valve.

NUTS is the default in Stan and PyMC. Stan's default is NUTS with a diagonal mass matrix and target acceptance `δ = 0.8`; PyMC's NUTS uses `target_accept = 0.8`, `max_treedepth = 10` (8 during early warmup) and an energy-error cap `Emax = 1000`. These defaults are good on the average model and should be checked, not trusted.

## What can go wrong (and what to do)

- **Multimodality.** A chain can get trapped in one mode and never see the others. R-hat across chains is the alarm; parallel tempering, sequential Monte Carlo, or better initialization is the fix.
- **Bad geometry.** Funnels, strong correlations, and varying curvature cause divergences in HMC (a common example is the neck of a funnel in a centered parameterization). Fix the model's parameterization (non-centered form), increase `target_accept`, or use a better mass matrix; do not just ignore the warnings.
- **Weight degeneracy** in importance sampling: check ESS and the largest normalized weight, and choose a heavier-tailed proposal.
- **Envelope blow-up** in rejection sampling: it is the wrong tool above a few dimensions.
- **Not enough samples.** With `ESS` small, the MCSE is large; a pretty trace plot is not evidence of convergence.
- **Bias from self-normalized importance sampling**: it is `O(1/N)`; use the unnormalized estimator when you know the constant.

## Choosing a method

| Situation | First choice |
|---|---|
| 1-2 dimensions, cheap envelope | rejection sampling |
| Expectation under a known proposal, rare events | importance sampling |
| Tractable full conditionals (conjugate model) | Gibbs |
| Discrete parameters or latent labels | Gibbs / Metropolis-within-Gibbs |
| Smooth, differentiable, moderate to high dimension | HMC / NUTS |
| Multimodal posterior | tempering, SMC, many chains |
| Need an answer in milliseconds | variational inference (topic 100) |

## Code

Metropolis-Hastings in a dozen lines, and the leapfrog core of HMC:

```python
import numpy as np

def metropolis(log_prob, x0, n, step=1.0):
    x, lp, out = x0, log_prob(x0), []
    for _ in range(n):
        y = x + step * np.random.randn()          # symmetric proposal
        ly = log_prob(y)
        if np.log(np.random.rand()) < ly - lp:    # accept min(1, p(y)/p(x))
            x, lp = y, ly
        out.append(x)
    return np.array(out)

def hmc(q0, U, grad_U, eps=0.1, L=10):
    p0 = np.random.randn(*q0.shape)               # momentum ~ N(0, I)
    q, p = q0.copy(), p0.copy()
    p -= eps / 2 * grad_U(q)                      # half kick
    for i in range(L):                           # L leapfrog steps
        q += eps * p                             # drift
        p -= eps * grad_U(q) * (0.5 if i == L - 1 else 1)
    dH = U(q) + 0.5 * p @ p - U(q0) - 0.5 * p0 @ p0
    return q if np.log(np.random.rand()) < -dH else q0   # min(1, e^-dH)
```

## Recall

1. Why does the Monte Carlo error fall as `1/√N` and not `1/N`, and what does that cost?
2. Rejection sampling accepts with probability `1/M`. Why does `M` explode in high dimensions?
3. What does the effective sample size measure, and why is it below `N` for both importance sampling and MCMC?
4. Why does HMC still need a Metropolis accept step if Hamiltonian dynamics conserve energy?
5. What does NUTS decide that plain HMC leaves to the user?

<details><summary>Answers</summary>

1. The estimator is an average of `N` i.i.d. terms, so its variance is `σ²/N` and its standard error is `σ/√N` (CLT). One more decimal digit of accuracy needs 100× the samples.
2. `M = sup f/g` is a worst-case ratio. In high dimensions target and proposal concentrate in thin, barely overlapping shells, so the sup is huge and acceptance `1/M` decays roughly exponentially with dimension.
3. ESS is the number of independent draws with the same estimator variance: `(Σw)²/Σw²` for importance weights, `N/(1+2Σρ_k)` for an autocorrelated chain. Unequal weights or positive autocorrelation each make some draws redundant, so `ESS ≤ N`.
4. Leapfrog integration is only second-order accurate, so `H` is not exactly conserved; `ΔH` can be large where curvature is high. The MH step corrects the discretization bias and keeps the sampler exact.
5. The trajectory length `L` (equivalently the number of leapfrog steps): NUTS doubles the trajectory until it makes a U-turn, then samples from it, adapting `L` per iteration.

</details>

## Key facts

- Monte Carlo error is `σ/√N`, independent of dimension in the rate: 4× samples for half the error, 100× for one more digit.
- Rejection sampling is exact and i.i.d. but needs an envelope `M g ≥ f`; its acceptance `1/M` collapses in high dimensions.
- Importance sampling keeps every draw, weighted by `w = p/q`; `ESS = (Σw)²/Σw²` measures how many draws are really useful, and a light-tailed `q` can give infinite variance.
- MCMC trades independence for tractability: a chain with `π` stationary, analyzed with burn-in, autocorrelation, ESS, R-hat (< 1.01), and MCSE.
- Metropolis-Hastings accepts `min(1, π(y)q(x|y) / π(x)q(y|x))`, needing only the unnormalized target; Gibbs is the special case that always accepts.
- HMC simulates Hamiltonian dynamics with leapfrog (one gradient per step) and corrects with MH; NUTS adapts the trajectory length and is the default in Stan and PyMC.

## Sources

- Metropolis, Rosenbluth, Rosenbluth, Teller & Teller, *Equation of State Calculations by Fast Computing Machines*, J. Chem. Phys. 21, 1087 (1953).
- Hastings, *Monte Carlo sampling methods using Markov chains and their applications*, Biometrika 57, 97 (1970).
- Geman & Geman, *Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images*, IEEE TPAMI (1984).
- Duane, Kennedy, Pendleton & Roweth, *Hybrid Monte Carlo*, Phys. Lett. B 195, 216 (1987).
- Neal, *MCMC using Hamiltonian dynamics*, Handbook of MCMC (2011): https://arxiv.org/abs/1206.1901
- Hoffman & Gelman, *The No-U-Turn Sampler*, JMLR 15 (2014): https://arxiv.org/abs/1111.4246
- Betancourt, *A Conceptual Introduction to Hamiltonian Monte Carlo* (2017): https://arxiv.org/abs/1701.02434
- Vehtari, Gelman, Simpson, Carpenter & Bürkner, *Rank-normalization, folding, and localization: an improved R-hat*, Bayesian Analysis (2021): https://arxiv.org/abs/1903.08008
- Roberts, Gelman & Gilks, *Weak convergence and optimal scaling of random walk Metropolis algorithms*, Ann. Appl. Probab. 7 (1997).
- Kish, *Survey Sampling* (1965) (effective sample size / design effect).
- Robert & Casella, *Monte Carlo Statistical Methods* (2004); Liu, *Monte Carlo Strategies in Scientific Computing* (2008); Owen, *Monte Carlo theory, methods and examples* (2013).
- Stan Reference Manual 2.40, "MCMC Sampling": https://mc-stan.org/docs/reference-manual/mcmc.html
- PyMC NUTS source: https://github.com/pymc-devs/pymc/blob/main/pymc/step_methods/hmc/nuts.py
- Wikipedia: Markov chain Monte Carlo, Metropolis-Hastings algorithm, Gibbs sampling, Hamiltonian Monte Carlo, Rejection sampling, Importance sampling, Effective sample size, Leapfrog integration, Metropolis-adjusted Langevin algorithm.
- Long read in this repo: `content/book/ch13/02-probabilistic-models-inference.md`; syllabus `content/syllabus/03.md`.
