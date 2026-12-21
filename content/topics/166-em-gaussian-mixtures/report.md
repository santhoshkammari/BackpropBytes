# 166 — EM & Gaussian mixtures

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## The Problem That Haunted Me

Two clouds of points, both roughly Gaussian, but one is a fat tilted ellipse and the other is a small round one, and they overlap in the middle. k-means answers with a Voronoi partition: straight borders, every cluster a round ball of the same size. On this data it slices the fat ellipse in half and glues one half to the small blob. The model is wrong, not the optimizer.

The honest model is a mixture: each point is drawn from one of K Gaussians, and you do not see which one. Write the density down and the trouble appears immediately:

```text
p(x | θ) = Σ_k π_k · N(x | μ_k, Σ_k)          θ = (π, μ, Σ)
```

The log of a sum. Maximizing it has no closed form: the derivative of `log Σ_k ...` puts a ratio of densities in front of every term, so the equation for `μ_1` contains `μ_2`, `Σ_2` and `π`. Every parameter's optimum depends on every other parameter. Direct numerical optimization works but wastes the structure: the problem is a sum of simple pieces, and gradient methods do not know that.

The history is long. Pearson (1894) fit a two-component normal mixture by matching moments and had to solve a ninth-degree polynomial for the parameters. For the next eighty years mixture fitting was a collection of clever special cases. Then Dempster, Laird and Rubin (1977) noticed that a pile of unrelated algorithms, mixture fitting among them, were all the same two-line idea, and named it EM. It is still the standard way to fit a GMM, and it is the ancestor of variational inference and the ELBO.

## The Hidden-Variable Problem

Put the missing information in the model as a variable. For each point `x_i`, let `z_i` be a one-hot vector: `z_ik = 1` if component `k` generated it. Then

```text
complete data:   p(x_i, z_i | θ) = Π_k [ π_k · N(x_i | μ_k, Σ_k) ]^{z_ik}
observed data:   p(x_i | θ)      = Σ_k  π_k · N(x_i | μ_k, Σ_k)
```

The complete-data likelihood is a product of simple terms, and its log is a plain sum. The observed likelihood is that same sum *inside* a log, because `z_i` is summed out. That single difference, log of sum versus sum of logs, is the whole difficulty.

The same shape appears everywhere: a missing spreadsheet cell (the value is hidden), a word's topic in LDA (the topic is hidden), the state in an HMM (the state is hidden), a user's persona in the music example. In each case the hidden part would make the problem easy, and it is exactly the part you do not have.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A cycle: parameters theta give soft labels by Bayes rule, and soft labels give parameters by counting and averaging. Neither side is known, so the two updates have to be alternated.">
<defs><marker id="d166a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d166a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="160" height="58" rx="6"/>
<text x="100" y="44" text-anchor="middle">hidden labels Z</text>
<text class="s m" x="100" y="63" text-anchor="middle">who made each point</text>
<rect class="bxo" x="300" y="20" width="160" height="58" rx="6"/>
<text x="380" y="44" text-anchor="middle">parameters θ</text>
<text class="s m" x="380" y="63" text-anchor="middle">π, μ, Σ</text>
<path class="la" d="M180,38 H290" marker-end="url(#d166a1)"/>
<text class="s ac" x="235" y="30" text-anchor="middle">M-step</text>
<text class="s m" x="235" y="54" text-anchor="middle">count &amp; average</text>
<path class="lo" d="M380,78 V110 H100 V82" marker-end="url(#d166a2)"/>
<text class="s ok" x="240" y="128" text-anchor="middle">E-step: Bayes → soft labels</text>
<text class="s mono m" x="240" y="146" text-anchor="middle">r_ik ∝ π_k · N(x_i | μ_k, Σ_k)</text>
<text class="s mono" x="20" y="186">observed ℓ(θ) = log Σ_Z p(X, Z | θ)</text>
<text class="s m" x="20" y="206">the sum sits inside the log → no closed form</text>
<text class="s m" x="20" y="226">complete ℓ_c(θ) is a plain sum → easy to maximize</text>
</svg>
<figcaption>The hidden labels make the parameters easy, the parameters make the labels easy, and neither is known: EM alternates the two.
</figcaption>
</figure>

## Maximum likelihood for incomplete data

Write the observed log-likelihood and differentiate:

```text
ℓ(θ) = Σ_i log Σ_k π_k N(x_i | μ_k, Σ_k)

∂ℓ/∂μ_k = Σ_i  [ π_k N(x_i | μ_k, Σ_k) / p(x_i | θ) ] · Σ_k⁻¹ (x_i − μ_k) = 0
```

The bracket is the posterior of the hidden label, `r_ik = p(z_ik = 1 | x_i, θ)`. So the stationarity condition reads

```text
μ_k = ( Σ_i r_ik x_i ) / ( Σ_i r_ik )        Σ_k = weighted scatter        π_k = N_k / N
```

and it is *circular*: `r_ik` is computed from `μ_k`, `Σ_k`, `π`, and the equation for those parameters is written in terms of `r_ik`. Substituting the definition of `r` turns the derivative into a polynomial in the parameters with no usable root formula.

The general incomplete-data statement is this. We want to maximize `ℓ(θ) = log ∫ p(X, Z | θ) dZ` when the integral over `Z` is hard. But for any fixed guess `q(Z)`, Jensen gives a lower bound:

```text
ℓ(θ) = log ∫ q(Z) · p(X, Z | θ)/q(Z) dZ
     ≥ ∫ q(Z) · log[ p(X, Z | θ)/q(Z) ] dZ  =: ELBO(q, θ)
```

The bound is tight when `q` is the exact posterior `p(Z | X, θ)`. So there are two things to optimize, `q` and `θ`, and optimizing one while holding the other fixed is easy:

```text
E-step:  q ← argmax_q ELBO(q, θ)  =  p(Z | X, θ)        (compute responsibilities)
M-step:  θ ← argmax_θ ELBO(q, θ)  =  argmax_θ Q(θ | θ_old)
```

with `Q(θ | θ_old) = E_{Z | X, θ_old}[ log p(X, Z | θ) ]`. The M-step is a weighted complete-data maximum likelihood, and complete-data MLEs have closed forms.

Two warnings that belong to the mathematics, not to the implementation. First, the mixture likelihood is unbounded: a component can put its mean on one point and let its covariance go to zero, and the density at that point goes to infinity (Kiefer & Wolfowitz 1956; Day 1969). A global maximizer may not exist, and EM can march toward that degenerate solution. Second, the components are only identifiable up to relabeling: permuting `(π_k, μ_k, Σ_k)` leaves the density unchanged, which is why two runs can report "the same" clustering with the columns swapped (Teicher 1963 gives conditions under which mixtures are identifiable at all).

So the honest goal is a stationary point, not the global maximum. EM delivers that: every iterate increases `ℓ`, and under mild conditions the limit points are stationary points (Wu 1983).

## A Detective Story: Our Running Example

Six users, two features: hours of pop and hours of rock per month. Two personas. Nobody labeled the users.

```text
user    pop    rock
 A      8.0     2.0
 B      7.5     3.0
 C      2.0     8.5
 D      3.0     7.0
 E      5.0     5.5
 F      6.0     4.0
```

Start from a guess that is deliberately wrong in an interesting way:

```text
persona 1:  μ₁ = (6, 3),   σ₁² = 2,   π₁ = 0.5
persona 2:  μ₂ = (4, 7),   σ₂² = 2,   π₂ = 0.5
```

Persona 1 is the pop-leaning one, persona 2 the rock-leaning one, both equally common, both round and equally spread. Six points and two components is small enough to check every number by hand, which is the point: the formulas are the algorithm, and this example shows them working with nothing hidden.

Every number in this note is computed from these six points and this start, and is written rounded to six decimals. Nothing is sketched.

## Guess and Refine — The EM Loop

```text
θ ← initial guess
repeat
    r ← E(θ)            # responsibilities: soft labels for every point
    θ ← M(r)            # refit: weighted means, covariances, weights
until ℓ(θ) stops rising
```

Why it never goes down is three lines. For any `q` and any `θ`:

```text
ℓ(θ) = Q(θ | θ_t) + H(q_t) − KL( q_t ‖ p(Z | X, θ) )        H(q) = −Σ_Z q log q
```

where `θ_t` is the current parameter and `q_t = p(Z | X, θ_t)`.

1. With `q_t` the exact posterior, the KL term is zero at `θ_t`: `ℓ(θ_t) = Q(θ_t | θ_t) + H(q_t)`.
2. The M-step picks `θ_{t+1} = argmax_θ Q(θ | θ_t)`, so `Q(θ_{t+1} | θ_t) ≥ Q(θ_t | θ_t)`.
3. A KL divergence is never negative, so `ℓ(θ_{t+1}) ≥ Q(θ_{t+1} | θ_t) + H(q_t)`.

Chain them: `ℓ(θ_{t+1}) ≥ Q(θ_{t+1} | θ_t) + H(q_t) ≥ Q(θ_t | θ_t) + H(q_t) = ℓ(θ_t)`.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="An inequality ladder. The log-likelihood at theta t equals Q at theta t plus the entropy of q t. The M-step only increases Q, giving Q at theta t plus 1. The KL gap is at least zero, so the log-likelihood at theta t plus 1 is at least that. Each rung is at least the one above.">
<text class="h" x="30" y="20">why the likelihood never drops</text>
<rect class="bxa" x="30" y="34" width="300" height="44" rx="5"/>
<text class="s mono" x="180" y="61" text-anchor="middle">ℓ(θ_t) = Q(θ_t | θ_t) + H(q_t)</text>
<text class="l" x="180" y="102" text-anchor="middle">≤</text>
<text class="s m" x="345" y="102">M-step: Q goes up</text>
<rect class="bx" x="30" y="110" width="300" height="44" rx="5"/>
<text class="s mono" x="180" y="137" text-anchor="middle">Q(θ_{t+1} | θ_t) + H(q_t)</text>
<text class="l" x="180" y="178" text-anchor="middle">≤</text>
<text class="s m" x="345" y="178">KL ≥ 0</text>
<rect class="bxo" x="30" y="186" width="300" height="44" rx="5"/>
<text class="s mono" x="180" y="213" text-anchor="middle">ℓ(θ_{t+1})</text>
<text class="s mono" x="30" y="254">ℓ(θ) = Q(θ | θ_t) + H(q_t) − KL(q_t ‖ p(Z | X, θ))</text>
</svg>
<figcaption>Each rung is at least as high as the one above: the M-step maximizes Q, and the KL gap cannot be negative.
</figcaption>
</figure>

How fast? Not fast. Near the optimum the map is smooth, and its Jacobian has eigenvalues in `[0, 1)`; the largest one is the convergence rate, equal to the largest fraction of missing information (Dempster et al. 1977; Wu 1983 proves the local linear convergence and that limit points are stationary). A rate of 0.9 means each round removes only a tenth of the error. If all the data were observed there would be no missing information, the rate would be 0, and one M-step would finish the job; the more the hidden labels matter, the closer the rate is to 1.

On the running example, with the spherical covariance re-estimated, the log-likelihood per round is

```text
round   0        1        2        3        4        5        6
ℓ     −23.666533 −21.602724 −21.434100 −21.354258 −21.346135 −21.345865 −21.345857
```

It settles at `−21.345857`. The gaps to that value are `2.320676, 0.256867, 0.088243, 0.008401, 0.000278, 0.000008`: each round multiplies the gap by a roughly constant factor (the last ratios are about 0.03), which is exactly what "linear convergence" means. On a log axis the gaps fall on a roughly straight line.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Log-scale plot of the gap between the final log-likelihood and the value at each round: 2.32, 0.257, 0.088, 0.0084, 0.00028, 8e-6 at rounds 0 to 5. The points fall on a roughly straight descending line, which is linear convergence.">
<text class="s m" x="56" y="14">gap ℓ∞ − ℓ_t (log scale)</text>
<line class="ln" x1="56" y1="245" x2="420" y2="245"/>
<line class="ln" x1="56" y1="245" x2="56" y2="20"/>
<line class="gr" x1="56" y1="210" x2="420" y2="210"/>
<line class="gr" x1="56" y1="175" x2="420" y2="175"/>
<line class="gr" x1="56" y1="140" x2="420" y2="140"/>
<line class="gr" x1="56" y1="105" x2="420" y2="105"/>
<line class="gr" x1="56" y1="70" x2="420" y2="70"/>
<line class="gr" x1="56" y1="35" x2="420" y2="35"/>
<text class="s m" x="50" y="214" text-anchor="end">1</text>
<text class="s m" x="50" y="179" text-anchor="end">0.1</text>
<text class="s m" x="50" y="144" text-anchor="end">0.01</text>
<text class="s m" x="50" y="109" text-anchor="end">1e−3</text>
<text class="s m" x="50" y="74" text-anchor="end">1e−4</text>
<text class="s m" x="50" y="39" text-anchor="end">1e−5</text>
<text class="s m" x="60" y="262" text-anchor="middle">0</text>
<text class="s m" x="110" y="262" text-anchor="middle">1</text>
<text class="s m" x="160" y="262" text-anchor="middle">2</text>
<text class="s m" x="210" y="262" text-anchor="middle">3</text>
<text class="s m" x="260" y="262" text-anchor="middle">4</text>
<text class="s m" x="310" y="262" text-anchor="middle">5</text>
<text class="s m" x="420" y="262" text-anchor="end">round t</text>
<polyline class="la" points="60,222.8 110,189.3 160,173.1 210,137.4 260,85.5 310,31.6"/>
<circle class="fa" cx="60" cy="222.8" r="3.5"/>
<circle class="fa" cx="110" cy="189.3" r="3.5"/>
<circle class="fa" cx="160" cy="173.1" r="3.5"/>
<circle class="fa" cx="210" cy="137.4" r="3.5"/>
<circle class="fa" cx="260" cy="85.5" r="3.5"/>
<circle class="fa" cx="310" cy="31.6" r="3.5"/>
<text class="s m" x="74" y="232">2.32</text>
<text class="s ok" x="318" y="32">8e−6</text>
<text class="s m" x="330" y="120">a roughly straight</text>
<text class="s m" x="330" y="138">line: the gap is</text>
<text class="s m" x="330" y="156">multiplied by a</text>
<text class="s m" x="330" y="174">constant each round</text>
</svg>
<figcaption>Linear convergence on a log axis: the gap drops from 2.32 to 8e−6 in five rounds, at a roughly constant ratio.
</figcaption>
</figure>

## E-step and responsibilities

Bayes' theorem, twice, and nothing else. The probability that point `i` came from component `k` is the joint over the marginal:

```text
r_ik = p(z_ik = 1 | x_i, θ) = π_k N(x_i | μ_k, Σ_k) / Σ_j π_j N(x_i | μ_j, Σ_j)
```

The `r_ik` are **responsibilities**: non-negative, and `Σ_k r_ik = 1` for every point. `N_k = Σ_i r_ik` is the effective number of points owned by component `k`; it is a real number, not a count. A point on a component's mean gets responsibility near 1, a point between two components splits, and no point is forced into exactly one group.

In log space, which is how it is implemented:

```text
log r_ik = log π_k − ½ log|Σ_k| − ½ (x_i − μ_k)ᵀ Σ_k⁻¹ (x_i − μ_k) − log Σ_j exp( log π_j − ½ log|Σ_j| − ½ d_ij² )
```

Compute the `K` unnormalized scores, subtract their max (or use `logsumexp`), exponentiate, normalize. Never compute a density and divide: with `d = 100` a Gaussian density underflows to 0 long before the ratio is meaningless.

Read the score as a softmax over components: `r_i = softmax_k( log π_k − ½ log|Σ_k| − ½ d_ik² )`. The same softmax shape appears in attention, where the "components" are tokens.

For the running example both components share `σ² = 2` and `π = 0.5`, so the `π` and `|Σ|` terms cancel and the log-odds simplify to a difference of squared distances:

```text
a_i = log(r_i1 / r_i2) = ( d_i2² − d_i1² ) / (2σ²) = ( d_i2² − d_i1² ) / 4
r_i1 = 1 / (1 + e^{−a_i})
```

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Six-row table. For each user the squared distance to mean 1 and to mean 2, the log-odds a, and the responsibility to persona 1: A 5 and 41 gives 9 and 0.999877; B 2.25 and 28.25 gives 6.5 and 0.998499; C 46.25 and 6.25 gives minus 10 and 0.000045; D 25 and 1 gives minus 6 and 0.002473; E 7.25 and 3.25 gives minus 1 and 0.268941; F 1 and 13 gives 3 and 0.952574.">
<text class="s m" x="20" y="36">user</text>
<text class="s m" x="75" y="36">x_i</text>
<text class="s m" x="175" y="36" text-anchor="middle">d_i1²</text>
<text class="s m" x="245" y="36" text-anchor="middle">d_i2²</text>
<text class="s m" x="320" y="36" text-anchor="middle">a_i</text>
<text class="s m" x="410" y="36" text-anchor="middle">r_i1</text>
<line class="gr" x1="20" y1="44" x2="460" y2="44"/>
<text class="s" x="20" y="62">A</text>
<text class="s mono" x="75" y="62">(8, 2)</text>
<text class="s mono" x="175" y="62" text-anchor="middle">5</text>
<text class="s mono" x="245" y="62" text-anchor="middle">41</text>
<text class="s mono" x="320" y="62" text-anchor="middle">9</text>
<text class="s mono ac" x="410" y="62" text-anchor="middle">0.999877</text>
<text class="s" x="20" y="87">B</text>
<text class="s mono" x="75" y="87">(7.5, 3)</text>
<text class="s mono" x="175" y="87" text-anchor="middle">2.25</text>
<text class="s mono" x="245" y="87" text-anchor="middle">28.25</text>
<text class="s mono" x="320" y="87" text-anchor="middle">6.5</text>
<text class="s mono ac" x="410" y="87" text-anchor="middle">0.998499</text>
<text class="s" x="20" y="112">C</text>
<text class="s mono" x="75" y="112">(2, 8.5)</text>
<text class="s mono" x="175" y="112" text-anchor="middle">46.25</text>
<text class="s mono" x="245" y="112" text-anchor="middle">6.25</text>
<text class="s mono" x="320" y="112" text-anchor="middle">−10</text>
<text class="s mono ac" x="410" y="112" text-anchor="middle">0.000045</text>
<text class="s" x="20" y="137">D</text>
<text class="s mono" x="75" y="137">(3, 7)</text>
<text class="s mono" x="175" y="137" text-anchor="middle">25</text>
<text class="s mono" x="245" y="137" text-anchor="middle">1</text>
<text class="s mono" x="320" y="137" text-anchor="middle">−6</text>
<text class="s mono ac" x="410" y="137" text-anchor="middle">0.002473</text>
<text class="s" x="20" y="162">E</text>
<text class="s mono" x="75" y="162">(5, 5.5)</text>
<text class="s mono" x="175" y="162" text-anchor="middle">7.25</text>
<text class="s mono" x="245" y="162" text-anchor="middle">3.25</text>
<text class="s mono" x="320" y="162" text-anchor="middle">−1</text>
<text class="s mono ac" x="410" y="162" text-anchor="middle">0.268941</text>
<text class="s" x="20" y="187">F</text>
<text class="s mono" x="75" y="187">(6, 4)</text>
<text class="s mono" x="175" y="187" text-anchor="middle">1</text>
<text class="s mono" x="245" y="187" text-anchor="middle">13</text>
<text class="s mono" x="320" y="187" text-anchor="middle">3</text>
<text class="s mono ac" x="410" y="187" text-anchor="middle">0.952574</text>
<text class="s mono m" x="20" y="218">σ² = 2, π equal:  a_i = (d_i2² − d_i1²)/4,  r_i1 = 1/(1+e^−a_i)</text>
</svg>
<figcaption>The whole E-step for six points: squared distances in, log-odds, then a sigmoid. E lands on exactly 1/(1+e) and F on 1/(1+e⁻³).
</figcaption>
</figure>

Two of these are worth remembering because they are exact, not rounded: user E sits where the two squared distances differ by exactly 4, so `a = −1` and `r = 1/(1+e) = 0.268941`; user F has `a = 3`, so `r = 1/(1+e^{−3}) = 0.952574`. The responsibilities sum to 1 per row, so `r_i2 = 1 − r_i1`.

## M-step and parameter updates

The M-step maximizes `Q(θ | θ_t) = Σ_i Σ_k r_ik [ log π_k + log N(x_i | μ_k, Σ_k) ]`, with the `r_ik` frozen. The answers are the complete-data formulas with counts replaced by responsibilities:

```text
N_k = Σ_i r_ik                                    effective count
π_k = N_k / N                                     weight
μ_k = (1/N_k) Σ_i r_ik x_i                         weighted mean
Σ_k = (1/N_k) Σ_i r_ik (x_i − μ_k)(x_i − μ_k)ᵀ     weighted scatter
```

This is weighted maximum likelihood, one independent problem per component, which is why the M-step is cheap and closed-form.

On the running example (same start, spherical `σ²` re-estimated per component):

```text
N₁ = 3.222409     π₁ = 0.537068     μ₁ = (6.999551, 3.197117)     σ₁² = 1.065600
N₂ = 2.777591     π₂ = 0.462932     μ₂ = (3.220267, 7.091606)     σ₂² = 1.543631
```

Compare with the start: `μ₁` moved from `(6, 3)` toward the pop points, `μ₂` from `(4, 7)` toward the rock points, and the weights moved slightly off 0.5 because persona 1 owns a few more points. The log-likelihood went from `−23.666533` to `−21.602724`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two panels, one per persona. Each of the six users is a circle whose radius is proportional to that persona's responsibility for it. In panel 1 users A, B and F are large and C and D tiny; in panel 2 it is the reverse. An arrow shows each mean moving from its start to its new value.">
<defs><marker id="d166b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d166b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="20" text-anchor="middle">persona 1 · π₁ = 0.537</text>
<text class="h" x="360" y="20" text-anchor="middle">persona 2 · π₂ = 0.463</text>
<rect class="bx" x="10" y="30" width="220" height="180" rx="6"/>
<rect class="bx" x="250" y="30" width="220" height="180" rx="6"/>
<circle class="fa" cx="174" cy="164" r="9"/>
<text class="s" x="184" y="158">A</text>
<circle class="fa" cx="165" cy="146" r="9"/>
<text class="s" x="175" y="140">B</text>
<circle class="fa" cx="66" cy="47" r="2"/>
<text class="s" x="72" y="42">C</text>
<circle class="fa" cx="84" cy="74" r="2"/>
<text class="s" x="90" y="69">D</text>
<circle class="fa" cx="120" cy="101" r="3.9"/>
<text class="s" x="128" y="96">E</text>
<circle class="fa" cx="138" cy="128" r="8.7"/>
<text class="s" x="148" y="123">F</text>
<path class="la" d="M134,142 L150,138.7" marker-end="url(#d166b1)"/>
<line class="la" x1="133" y1="141" x2="143" y2="151"/>
<line class="la" x1="133" y1="151" x2="143" y2="141"/>
<circle class="fa" cx="156" cy="142.5" r="4"/>
<text class="s ac" x="100" y="196" text-anchor="middle">μ₁ → (6.9996, 3.1971)</text>
<circle class="fo" cx="414" cy="164" r="2"/>
<text class="s" x="420" y="158">A</text>
<circle class="fo" cx="405" cy="146" r="2"/>
<text class="s" x="411" y="140">B</text>
<circle class="fo" cx="306" cy="47" r="9"/>
<text class="s" x="316" y="42">C</text>
<circle class="fo" cx="324" cy="74" r="9"/>
<text class="s" x="334" y="69">D</text>
<circle class="fo" cx="360" cy="101" r="7.1"/>
<text class="s" x="370" y="96">E</text>
<circle class="fo" cx="378" cy="128" r="2.3"/>
<text class="s" x="384" y="123">F</text>
<path class="lo" d="M98,78 L84,76.4" marker-end="url(#d166b2)"/>
<line class="lo" x1="97" y1="69" x2="107" y2="79"/>
<line class="lo" x1="97" y1="79" x2="107" y2="69"/>
<circle class="fo" cx="88" cy="72.4" r="4"/>
<text class="s ok" x="340" y="196" text-anchor="middle">μ₂ → (3.2203, 7.0916)</text>
<text class="s m" x="240" y="232" text-anchor="middle">circle size = responsibility · × start mean · ● new mean</text>
</svg>
<figcaption>Each point pulls on a persona in proportion to its responsibility: the mean lands in the weighted centroid, not the plain centroid (pop hours right, rock hours up).
</figcaption>
</figure>

Two practical notes on the covariance update.

`Σ_k` is a `d × d` matrix built from `N_k` effective points. If `N_k` is small or the points are nearly collinear, `Σ_k` is nearly singular, its inverse explodes, and the density at the points along the line explodes with it. In the running example, if `Σ` is left fully unconstrained, the same M-step gives `Σ₁ = [[0.745727, −0.694782], [−0.694782, 0.699719]]` with determinant `0.039078`, `Σ₂ = [[1.548094, −1.493891], [−1.493891, 1.495410]]` with determinant `0.083325`, and the log-likelihood jumps to `−3.856089`. That is a real gain in likelihood bought by squashing each component into a thin pancake. It is the singularity trap, and it is why every implementation adds a small ridge: `Σ_k ← Σ_k + λI` after each M-step (scikit-learn: `reg_covar`, default `1e-6`).

The second note is the k-means limit. Set `Σ_k = εI` for every component and let `ε → 0`. Then

```text
log r_ik = log π_k − (d/2) log(2πε) − ‖x_i − μ_k‖² / (2ε)
```

and the last term, of order `1/ε`, dominates everything else. The largest responsibility goes to the component with the smallest squared distance, and in the limit `r_ik → 1` for the nearest component and `0` for the rest. The M-step then reduces to `μ_k = mean of the points assigned to k` and `π_k = n_k / N`: Lloyd's algorithm. So k-means is EM with hard responsibilities, equal spherical covariances, and uniform weights, and GMM is what you get when you stop pretending those three things are true.

## Update derivations

### The Q function

```text
Q(θ | θ_t) = Σ_i Σ_k r_ik [ log π_k − ½ log|Σ_k| − ½ (x_i − μ_k)ᵀ Σ_k⁻¹ (x_i − μ_k) ] + const
```

The `r_ik` are constants here; the expectation over `Z` only ever produces `E[z_ik] = r_ik`, because the complete log-likelihood is linear in `z_ik`. That is why EM stays simple: no moments beyond the first are needed.

### Mixing weights: a Lagrange multiplier

Maximize `Σ_k N_k log π_k` subject to `Σ_k π_k = 1`:

```text
∂/∂π_k [ Σ_j N_j log π_j − λ (Σ_j π_j − 1) ] = N_k / π_k − λ = 0
π_k = N_k / λ,   Σ_k π_k = 1 → λ = N
π_k = N_k / N
```

The weight of a component is just its share of the responsibility mass.

### Means: set the gradient to zero

```text
∂Q/∂μ_k = Σ_i r_ik Σ_k⁻¹ (x_i − μ_k) = 0
Σ_k⁻¹ is invertible → Σ_i r_ik x_i = μ_k Σ_i r_ik
μ_k = (1/N_k) Σ_i r_ik x_i
```

Same algebra as the ordinary sample mean; only the weights are new.

### Covariances: differentiate in the precision

It is cleaner to use `Λ_k = Σ_k⁻¹`. With `log|Σ_k| = −log|Λ_k|` and `tr(Λ_k S_k) = Σ_i r_ik (x_i − μ_k)ᵀ Λ_k (x_i − μ_k)`:

```text
Q = Σ_k [ ½ N_k log|Λ_k| − ½ tr(Λ_k S_k) ] + const,    S_k = Σ_i r_ik (x_i − μ_k)(x_i − μ_k)ᵀ

∂Q/∂Λ_k = ½ N_k Σ_k − ½ S_k = 0      (using ∂log|Λ|/∂Λ = Λ⁻¹, ∂tr(ΛS)/∂Λ = Sᵀ)

Σ_k = S_k / N_k
```

which is the weighted scatter matrix. Note it uses the *new* `μ_k`: mean first, then covariance around it.

### What the M-step is really maximizing

Substitute the optimal `Σ_k = S_k/N_k`, `π_k = N_k/N` and `μ_k` back into `Q`:

```text
Q_max = −N [ ½ d (1 + log 2π) + Σ_k π_k log|S_k/N_k| + H(π) ]
```

with `H(π) = −Σ_k π_k log π_k` the entropy of the mixture weights. Read it as a trade-off: small `|S_k|` means tight components (good), but it costs `N_k log N_k` and a lower-entropy weight vector. The likelihood rewards concentration, which is precisely why it will happily concentrate a component onto a single point unless something stops it.

### Why the rate is the missing-information fraction

Near a stationary point `θ*`, linearize the fixed-point map `θ_{t+1} = M(θ_t)`:

```text
θ_{t+1} − θ* ≈ J (θ_t − θ*)
```

Differentiating the M-step's stationarity condition `∂Q/∂θ = 0` gives `J = I_com⁻¹ I_mis` in the standard notation, where `I_com` is the complete-data information and `I_mis` the expected information lost to the hidden labels, with `I_obs = I_com − I_mis` (Louis 1982). The eigenvalues of `J` lie in `[0, 1)`: they are the fractions of missing information. If the labels were known, `I_mis = 0`, `J = 0`, and one step would suffice. With more hidden structure the largest eigenvalue approaches 1 and convergence crawls. This is also why a good initialization (k-means++ instead of random points) matters more than a tighter stopping tolerance.

## Sources

- Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *J. Roy. Statist. Soc. B* 39(1), 1–38. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- Wu, C. F. J. (1983). On the convergence properties of the EM algorithm. *Ann. Statist.* 11(1), 95–103. https://doi.org/10.1214/aos/1176346060
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, chapter 9 (mixture models and EM). https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/
- McLachlan, G. J., Peel, D. (2000). *Finite Mixture Models*. Wiley.
- Pearson, K. (1894). Contributions to the mathematical theory of evolution. *Phil. Trans. R. Soc. A* 185, 71–110.
- Teicher, H. (1963). Identifiability of finite mixtures. *Ann. Math. Statist.* 34(4), 1265–1269.
- Kiefer, J., Wolfowitz, J. (1956). Consistency of the maximum likelihood estimator in the presence of infinitely many incidental parameters. *Ann. Math. Statist.* 27(4), 887–906.
- Day, N. E. (1969). Estimating the components of a mixture of normal distributions. *Biometrika* 56(3), 463–474.
- Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. *J. Roy. Statist. Soc. B* 44(2), 226–233.
- scikit-learn documentation, *Gaussian mixture models*. https://scikit-learn.org/stable/modules/mixture.html
