# 94 — Maximum likelihood

**Part:** 03 Mathematical Foundations
**Section:** Estimation & Bayesian Inference: MLE → MAP → Full Posterior
**Status:** done
**Started:** 2026-12-21
**Method:** one question (which θ explains the data best?) → derive it → read it back as a loss

Long read in this section: *Bayesian Fundamentals* (`content/book/ch13/01-bayesian-fundamentals.md`, built at `notes/bayesian-fundamentals.html`). It builds the prior → posterior machinery; this note only patches likelihood into it.

## What we are looking at

One line:

```text
θ̂ = argmax_θ  p(D | θ)
```

Read it out loud: *pick the parameter value under which the data I actually saw would have been most probable.* That is the whole definition. Everything else in this note is a consequence: why you take the log, what the derivative looks like, what loss it gives for each distribution, what it does as n grows, and where it breaks.

Ronald Fisher built the modern method between 1912 and 1922 ([Fisher 1922](https://doi.org/10.1098/rsta.1922.0009)), but the ingredients are older: Gauss and Laplace were already maximizing likelihood-shaped quantities in the 1800s, and Gauss's least squares is exactly maximum likelihood with Gaussian noise. Fisher's contribution was the general theory: likelihood as the primary object, the score, the information matrix, and the asymptotic efficiency result.

## Likelihood is not probability

The likelihood L(θ) = p(D | θ) is a function of **θ**, with the data held fixed. It is not a probability distribution over θ and it does not integrate to 1 over θ. Wikipedia's definition is careful about this: the likelihood is "any function of θ equal to c·Pr[x | θ] for some positive value c" ([Likelihood function](https://en.wikipedia.org/wiki/Likelihood_function)). Only ratios of likelihoods are meaningful, which is fine, because argmax only cares about ratios.

Two consequences:

- You cannot say "θ = 0.7 has probability 0.8" from a likelihood alone. That is what a posterior does, and it needs a prior.
- Any positive constant factor in front of L is irrelevant. That is why you drop normalization constants all the time: NLL for a Gaussian keeps only (1/2σ²)Σ(x−μ)² + (n/2)log σ² and throws away n/2 log(2π).

## Likelihood scoring

Each candidate θ gets a score: how probable is the observed data under it?

Data: 7 heads in 10 tosses. Compare two candidates:

```text
p = 0.7:  0.7⁷ · 0.3³ = 0.002224
p = 0.3:  0.3⁷ · 0.7³ = 0.000075   (about 30× smaller)
```

0.7 wins. Sweep p over [0, 1] and the score traces the curve below.

<figure class="dg">
<svg viewBox="0 0 460 270" role="img" aria-label="Likelihood curve for seven heads in ten tosses peaks at 0.70. A Beta(2,8) prior peaks near 0.13 with mean 0.2, and the posterior peaks at 0.44 between them.">
<path class="gr" d="M60,210 H440"/>
<path class="gr" d="M60,210 V30"/>
<path class="la" d="M60.0,210.0 L63.5,210.0 L66.9,210.0 L70.4,210.0 L73.8,210.0 L77.3,210.0 L80.7,210.0 L84.2,210.0 L87.6,210.0 L91.1,210.0 L94.5,210.0 L98.0,210.0 L101.5,210.0 L104.9,210.0 L108.4,210.0 L111.8,209.9 L115.3,209.9 L118.7,209.9 L122.2,209.8 L125.6,209.8 L129.1,209.7 L132.5,209.6 L136.0,209.5 L139.5,209.3 L142.9,209.1 L146.4,208.9 L149.8,208.6 L153.3,208.2 L156.7,207.8 L160.2,207.4 L163.6,206.8 L167.1,206.1 L170.5,205.4 L174.0,204.5 L177.5,203.6 L180.9,202.5 L184.4,201.2 L187.8,199.9 L191.3,198.3 L194.7,196.7 L198.2,194.8 L201.6,192.8 L205.1,190.5 L208.5,188.1 L212.0,185.5 L215.5,182.7 L218.9,179.7 L222.4,176.5 L225.8,173.1 L229.3,169.5 L232.7,165.7 L236.2,161.7 L239.6,157.6 L243.1,153.2 L246.5,148.7 L250.0,144.1 L253.5,139.3 L256.9,134.5 L260.4,129.5 L263.8,124.5 L267.3,119.5 L270.7,114.4 L274.2,109.4 L277.6,104.4 L281.1,99.5 L284.5,94.7 L288.0,90.1 L291.5,85.7 L294.9,81.5 L298.4,77.5 L301.8,73.9 L305.3,70.6 L308.7,67.7 L312.2,65.2 L315.6,63.2 L319.1,61.6 L322.5,60.5 L326.0,60.0 L329.5,60.0 L332.9,60.6 L336.4,61.8 L339.8,63.6 L343.3,66.0 L346.7,69.0 L350.2,72.6 L353.6,76.8 L357.1,81.6 L360.5,86.9 L364.0,92.6 L367.5,98.9 L370.9,105.5 L374.4,112.5 L377.8,119.7 L381.3,127.2 L384.7,134.8 L388.2,142.5 L391.6,150.1 L395.1,157.6 L398.5,164.8 L402.0,171.8 L405.5,178.4 L408.9,184.5 L412.4,190.0 L415.8,194.9 L419.3,199.1 L422.7,202.6 L426.2,205.4 L429.6,207.4 L433.1,208.8 L436.5,209.6 L440.0,209.9"/>
<path class="lo dash" d="M60.0,199.6 L63.5,191.5 L66.9,184.4 L70.4,178.3 L73.8,173.1 L77.3,168.7 L80.7,165.1 L84.2,162.1 L87.6,159.7 L91.1,157.9 L94.5,156.5 L98.0,155.6 L101.5,155.1 L104.9,155.0 L108.4,155.2 L111.8,155.6 L115.3,156.3 L118.7,157.3 L122.2,158.4 L125.6,159.6 L129.1,161.0 L132.5,162.5 L136.0,164.1 L139.5,165.7 L142.9,167.4 L146.4,169.2 L149.8,170.9 L153.3,172.7 L156.7,174.5 L160.2,176.3 L163.6,178.0 L167.1,179.7 L170.5,181.4 L174.0,183.1 L177.5,184.7 L180.9,186.2 L184.4,187.7 L187.8,189.2 L191.3,190.6 L194.7,191.9 L198.2,193.2 L201.6,194.4 L205.1,195.5 L208.5,196.6 L212.0,197.7 L215.5,198.7 L218.9,199.6 L222.4,200.5 L225.8,201.3 L229.3,202.0 L232.7,202.8 L236.2,203.4 L239.6,204.0 L243.1,204.6 L246.5,205.1 L250.0,205.6 L253.5,206.1 L256.9,206.5 L260.4,206.9 L263.8,207.2 L267.3,207.5 L270.7,207.8 L274.2,208.1 L277.6,208.3 L281.1,208.5 L284.5,208.7 L288.0,208.9 L291.5,209.0 L294.9,209.1 L298.4,209.3 L301.8,209.4 L305.3,209.5 L308.7,209.5 L312.2,209.6 L315.6,209.7 L319.1,209.7 L322.5,209.8 L326.0,209.8 L329.5,209.8 L332.9,209.9 L336.4,209.9 L339.8,209.9 L343.3,209.9 L346.7,209.9 L350.2,210.0 L353.6,210.0 L357.1,210.0 L360.5,210.0 L364.0,210.0 L367.5,210.0 L370.9,210.0 L374.4,210.0 L377.8,210.0 L381.3,210.0 L384.7,210.0 L388.2,210.0 L391.6,210.0 L395.1,210.0 L398.5,210.0 L402.0,210.0 L405.5,210.0 L408.9,210.0 L412.4,210.0 L415.8,210.0 L419.3,210.0 L422.7,210.0 L426.2,210.0 L429.6,210.0 L433.1,210.0 L436.5,210.0 L440.0,210.0"/>
<path class="lw" d="M60.0,210.0 L63.5,210.0 L66.9,210.0 L70.4,210.0 L73.8,210.0 L77.3,210.0 L80.7,210.0 L84.2,210.0 L87.6,210.0 L91.1,210.0 L94.5,209.9 L98.0,209.9 L101.5,209.8 L104.9,209.6 L108.4,209.4 L111.8,209.1 L115.3,208.7 L118.7,208.1 L122.2,207.4 L125.6,206.5 L129.1,205.4 L132.5,204.1 L136.0,202.4 L139.5,200.5 L142.9,198.3 L146.4,195.7 L149.8,192.8 L153.3,189.6 L156.7,186.1 L160.2,182.3 L163.6,178.1 L167.1,173.8 L170.5,169.1 L174.0,164.4 L177.5,159.4 L180.9,154.5 L184.4,149.5 L187.8,144.5 L191.3,139.7 L194.7,135.0 L198.2,130.6 L201.6,126.5 L205.1,122.7 L208.5,119.3 L212.0,116.4 L215.5,114.1 L218.9,112.2 L222.4,110.9 L225.8,110.2 L229.3,110.0 L232.7,110.4 L236.2,111.4 L239.6,112.9 L243.1,115.0 L246.5,117.5 L250.0,120.5 L253.5,123.9 L256.9,127.6 L260.4,131.6 L263.8,135.9 L267.3,140.3 L270.7,144.9 L274.2,149.5 L277.6,154.2 L281.1,158.8 L284.5,163.3 L288.0,167.7 L291.5,172.0 L294.9,176.0 L298.4,179.9 L301.8,183.4 L305.3,186.8 L308.7,189.9 L312.2,192.7 L315.6,195.2 L319.1,197.5 L322.5,199.5 L326.0,201.3 L329.5,202.8 L332.9,204.2 L336.4,205.3 L339.8,206.3 L343.3,207.1 L346.7,207.7 L350.2,208.3 L353.6,208.7 L357.1,209.0 L360.5,209.3 L364.0,209.5 L367.5,209.6 L370.9,209.8 L374.4,209.8 L377.8,209.9 L381.3,209.9 L384.7,210.0 L388.2,210.0 L391.6,210.0 L395.1,210.0 L398.5,210.0 L402.0,210.0 L405.5,210.0 L408.9,210.0 L412.4,210.0 L415.8,210.0 L419.3,210.0 L422.7,210.0 L426.2,210.0 L429.6,210.0 L433.1,210.0 L436.5,210.0 L440.0,210.0"/>
<path class="ln dash" d="M326,210 V60"/>
<path class="ln dash" d="M229,210 V110"/>
<text class="s m" x="60" y="228" text-anchor="middle">0</text>
<text class="s m" x="136" y="228" text-anchor="middle">0.2</text>
<text class="s m" x="212" y="228" text-anchor="middle">0.4</text>
<text class="s m" x="288" y="228" text-anchor="middle">0.6</text>
<text class="s m" x="364" y="228" text-anchor="middle">0.8</text>
<text class="s m" x="440" y="228" text-anchor="middle">1</text>
<text class="s ac" x="326" y="50" text-anchor="middle">likelihood</text>
<text class="s ok" x="107" y="145" text-anchor="middle">prior</text>
<text class="s wa" x="229" y="100" text-anchor="middle">posterior</text>
<text class="s" x="332" y="200">MLE 0.700</text>
<text class="s" x="223" y="200" text-anchor="end">MAP 0.444</text>
<text class="s m" x="250" y="252" text-anchor="middle">θ = chance of heads</text>
</svg>
<figcaption>The likelihood (7 heads in 10) peaks at 0.70. A Beta(2,8) prior, mean 0.2, pulls the posterior mode down to 0.44. Same data, two answers, one prior apart.</figcaption>
</figure>

## Log-likelihood

The product is a numerical trap. Ten terms are fine; a million tokens are not: 0.5¹⁰⁰⁰ ≈ 10⁻³⁰¹ and doubles die around 10⁻³⁰⁸. Logs fix it, because log is strictly increasing:

```text
ℓ(θ) = log L(θ) = Σᵢ log p(yᵢ | θ)
argmax ℓ = argmax L
```

A product of n numbers becomes a sum of n numbers: no underflow, stable gradients, and the derivative splits term by term. This is why every training loop computes a mean negative log-likelihood, never a product.

The derivative has a name. The **score** is s(θ) = ℓ′(θ) = ∂/∂θ log p(D | θ), and at the MLE the score is zero:

```text
ℓ′(θ̂) = 0     (the likelihood equation)
```

<figure class="dg">
<svg viewBox="0 0 460 240" role="img" aria-label="A concave log-likelihood curve with three tangents: slope positive on the left, zero at the peak, negative on the right. The score is the slope.">
<path class="gr" d="M40,180 H440"/>
<path class="la" d="M60.0,170.5 L63.0,169.6 L66.0,168.7 L69.0,167.8 L72.0,166.8 L75.0,165.7 L78.0,164.6 L81.0,163.3 L84.0,162.1 L87.0,160.7 L90.0,159.3 L93.0,157.8 L96.0,156.3 L99.0,154.6 L102.0,152.9 L105.0,151.1 L108.0,149.2 L111.0,147.3 L114.0,145.3 L117.0,143.2 L120.0,141.0 L123.0,138.8 L126.0,136.5 L129.0,134.2 L132.0,131.8 L135.0,129.3 L138.0,126.8 L141.0,124.2 L144.0,121.6 L147.0,118.9 L150.0,116.3 L153.0,113.6 L156.0,110.9 L159.0,108.1 L162.0,105.4 L165.0,102.7 L168.0,100.0 L171.0,97.3 L174.0,94.6 L177.0,92.0 L180.0,89.4 L183.0,86.9 L186.0,84.4 L189.0,82.1 L192.0,79.8 L195.0,77.6 L198.0,75.4 L201.0,73.4 L204.0,71.6 L207.0,69.8 L210.0,68.1 L213.0,66.6 L216.0,65.3 L219.0,64.1 L222.0,63.0 L225.0,62.1 L228.0,61.3 L231.0,60.8 L234.0,60.3 L237.0,60.1 L240.0,60.0 L243.0,60.1 L246.0,60.3 L249.0,60.8 L252.0,61.3 L255.0,62.1 L258.0,63.0 L261.0,64.1 L264.0,65.3 L267.0,66.6 L270.0,68.1 L273.0,69.8 L276.0,71.6 L279.0,73.4 L282.0,75.4 L285.0,77.6 L288.0,79.8 L291.0,82.1 L294.0,84.4 L297.0,86.9 L300.0,89.4 L303.0,92.0 L306.0,94.6 L309.0,97.3 L312.0,100.0 L315.0,102.7 L318.0,105.4 L321.0,108.1 L324.0,110.9 L327.0,113.6 L330.0,116.3 L333.0,118.9 L336.0,121.6 L339.0,124.2 L342.0,126.8 L345.0,129.3 L348.0,131.8 L351.0,134.2 L354.0,136.5 L357.0,138.8 L360.0,141.0 L363.0,143.2 L366.0,145.3 L369.0,147.3 L372.0,149.2 L375.0,151.1 L378.0,152.9 L381.0,154.6 L384.0,156.3 L387.0,157.8 L390.0,159.3 L393.0,160.7 L396.0,162.1 L399.0,163.3 L402.0,164.6 L405.0,165.7 L408.0,166.8 L411.0,167.8 L414.0,168.7 L417.0,169.6 L420.0,170.5"/>
<path class="la" d="M90,163 L150,119.1"/>
<path class="lo" d="M210,60 L270,60"/>
<path class="lw" d="M310,99.3 L370,150.8"/>
<text class="s ac" x="110" y="205" text-anchor="middle">score &gt; 0</text>
<text class="s ok" x="240" y="205" text-anchor="middle">score = 0</text>
<text class="s wa" x="355" y="205" text-anchor="middle">score &lt; 0</text>
<text class="s m" x="18" y="24">log-likelihood ℓ(θ)</text>
<text class="s m" x="440" y="205" text-anchor="end">θ</text>
</svg>
<figcaption>Climbing the log-likelihood: the score is its slope, positive on the left of the peak, zero at the MLE, negative on the right.</figcaption>
</figure>

The score has mean zero at the true parameter, E_θ[s(θ)] = 0 (differentiate ∫p = 1), and its variance is the Fisher information I(θ) = E[s²] = −E[ℓ″]. The MLE is where the total score of the sample is zero; the curvature there is how confident you are allowed to be. That curvature is the whole next topic (Fisher information), so here it is only a picture.

## Bernoulli MLE

Ten tosses, 7 heads. Likelihood p⁷(1−p)³. Take the log:

```text
ℓ(p) = 7 log p + 3 log(1 − p)
ℓ′(p) = 7/p − 3/(1 − p) = 0
7(1 − p) = 3p   →   7 = 10p   →   p̂ = 0.7
```

The second derivative −7/p² − 3/(1−p)² is negative everywhere, so this stationary point is the maximum. General form: k successes in n trials gives

```text
p̂ = k / n
```

which is just the sample mean of the 0/1 outcomes. Edge cases are where it gets interesting: k = 0 gives p̂ = 0, k = n gives p̂ = 1. Both are perfectly "correct" as MLEs and both are terrible if you then compute a log-loss on the opposite outcome, which becomes infinite. A prior fixes this (see MAP below).

## From likelihood to loss: cross-entropy

Negative log-likelihood is a loss. For a classifier with predicted probability q_θ(y) and a one-hot label y:

```text
NLL(θ) = −Σᵢ log q_θ(yᵢ)
```

If you divide by n and write the empirical distribution of the labels as p̂_data, the same object appears:

```text
−1/n Σᵢ log q_θ(yᵢ) = −Σ_x p̂_data(x) log q_θ(x) = H(p̂_data, q_θ)
```

The right side is **cross-entropy** between the data's distribution and the model's. So minimizing cross-entropy *is* maximizing likelihood. The site's information-theory section already derived the entropy side; here is the bridge:

```text
H(p, q) = H(p) + KL(p ‖ q)
```

H(p) does not depend on θ, so minimizing cross-entropy is minimizing KL divergence to the empirical distribution. That is the cleanest statement of what MLE does: it finds the model distribution closest (in KL) to the data's. With softmax outputs and one-hot targets, the gradient of this loss is famously q − y: the predicted probability minus the label.

<figure class="dg">
<svg viewBox="0 0 440 350" role="img" aria-label="Chain for seven heads in ten tosses: likelihood 0.00222, log-likelihood minus 6.109, negative 6.109, loss per trial 0.611 nats. Each arrow is one operation.">
<defs><marker id="r94ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="20" width="320" height="34" rx="5"/>
<text x="220" y="42" text-anchor="middle">data: 7 heads, 3 tails</text>
<path class="ln" d="M220,54 V74" marker-end="url(#r94ba)"/>
<text class="s m" x="232" y="68">assume Bernoulli</text>
<rect class="bxa" x="60" y="76" width="320" height="34" rx="5"/>
<text class="mono" x="220" y="98" text-anchor="middle">L(p) = p⁷ (1−p)³ = 0.00222</text>
<path class="ln" d="M220,110 V130" marker-end="url(#r94ba)"/>
<text class="s m" x="232" y="124">log</text>
<rect class="bxa" x="60" y="132" width="320" height="34" rx="5"/>
<text class="mono" x="220" y="154" text-anchor="middle">ℓ = log L = −6.109</text>
<path class="ln" d="M220,166 V186" marker-end="url(#r94ba)"/>
<text class="s m" x="232" y="180">negate</text>
<rect class="bxw" x="60" y="188" width="320" height="34" rx="5"/>
<text class="mono" x="220" y="210" text-anchor="middle">−ℓ = 6.109</text>
<path class="ln" d="M220,222 V242" marker-end="url(#r94ba)"/>
<text class="s m" x="232" y="236">divide by n = 10</text>
<rect class="bxw" x="60" y="244" width="320" height="34" rx="5"/>
<text class="mono" x="220" y="266" text-anchor="middle">loss per trial = 0.611 nats</text>
<path class="ln" d="M220,278 V298" marker-end="url(#r94ba)"/>
<text class="s m" x="232" y="292">autograd</text>
<rect class="bxo" x="60" y="300" width="320" height="34" rx="5"/>
<text x="220" y="322" text-anchor="middle">p ← p − η · d(−ℓ)/dp</text>
</svg>
<figcaption>Four names for one number: likelihood 0.00222, log-likelihood −6.109, NLL 6.109, cross-entropy 0.611 per trial.</figcaption>
</figure>

## Gaussian MLE ⭐

The result you will use every day. Data x₁…xₙ from N(μ, σ²). The log-likelihood:

```text
ℓ(μ, σ²) = −n/2 log(2πσ²) − (1/2σ²) Σᵢ (xᵢ − μ)²
```

Differentiate with respect to μ: the first term vanishes and

```text
∂ℓ/∂μ = (1/σ²) Σ (xᵢ − μ) = 0   →   μ̂ = x̄ = (1/n) Σ xᵢ
```

Differentiate with respect to σ² (or σ), plug in μ̂:

```text
σ̂² = (1/n) Σ (xᵢ − x̄)²
```

Two things to notice.

**The mean MLE is unbiased; the variance MLE is not.** With δᵢ = xᵢ − μ and E[δᵢ²] = σ²:

```text
E[σ̂²] = (n − 1)/n · σ²
```

so it is short by a factor of (n−1)/n. For n = 5 that is 20% short. The fix is the familiar divide-by-(n−1) sample variance. But "fix" is a choice: if what you want is the most likely σ², MLE is the answer; if you want an unbiased estimate, you use n−1. For a Gaussian the MLE is biased but consistent, and its MSE can be smaller than the unbiased estimator's.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Five points 1.2, 2.4, 2.9, 3.1 and 4.6 on a number line, with a fitted Gaussian of mean 2.84 and standard deviation 1.10. The sum of squared deviations is 6.052, so the MLE variance is 1.210 with division by 5 but 1.513 with division by 4.">
<defs><marker id="r94ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="gr" d="M60,150 H440"/>
<path class="la" d="M60.0,146.8 L63.5,146.4 L66.9,146.0 L70.4,145.5 L73.8,144.9 L77.3,144.4 L80.7,143.7 L84.2,143.1 L87.6,142.3 L91.1,141.5 L94.5,140.6 L98.0,139.7 L101.5,138.7 L104.9,137.6 L108.4,136.4 L111.8,135.2 L115.3,133.9 L118.7,132.5 L122.2,131.0 L125.6,129.4 L129.1,127.8 L132.5,126.1 L136.0,124.2 L139.5,122.3 L142.9,120.4 L146.4,118.3 L149.8,116.2 L153.3,114.0 L156.7,111.8 L160.2,109.5 L163.6,107.1 L167.1,104.7 L170.5,102.3 L174.0,99.9 L177.5,97.4 L180.9,94.9 L184.4,92.4 L187.8,90.0 L191.3,87.5 L194.7,85.1 L198.2,82.8 L201.6,80.5 L205.1,78.2 L208.5,76.1 L212.0,74.0 L215.5,72.1 L218.9,70.2 L222.4,68.5 L225.8,66.9 L229.3,65.5 L232.7,64.2 L236.2,63.1 L239.6,62.1 L243.1,61.3 L246.5,60.7 L250.0,60.3 L253.5,60.1 L256.9,60.0 L260.4,60.1 L263.8,60.4 L267.3,60.9 L270.7,61.6 L274.2,62.5 L277.6,63.5 L281.1,64.7 L284.5,66.0 L288.0,67.5 L291.5,69.2 L294.9,70.9 L298.4,72.8 L301.8,74.8 L305.3,76.9 L308.7,79.1 L312.2,81.4 L315.6,83.7 L319.1,86.1 L322.5,88.5 L326.0,91.0 L329.5,93.4 L332.9,95.9 L336.4,98.4 L339.8,100.9 L343.3,103.3 L346.7,105.7 L350.2,108.1 L353.6,110.4 L357.1,112.7 L360.5,114.9 L364.0,117.1 L367.5,119.2 L370.9,121.2 L374.4,123.1 L377.8,125.0 L381.3,126.8 L384.7,128.5 L388.2,130.1 L391.6,131.6 L395.1,133.0 L398.5,134.4 L402.0,135.7 L405.5,136.9 L408.9,138.0 L412.4,139.1 L415.8,140.1 L419.3,141.0 L422.7,141.8 L426.2,142.6 L429.6,143.3 L433.1,144.0 L436.5,144.6 L440.0,145.2"/>
<circle class="fa" cx="143" cy="150" r="4"/>
<circle class="fa" cx="226" cy="150" r="4"/>
<circle class="fa" cx="260" cy="150" r="4"/>
<circle class="fa" cx="274" cy="150" r="4"/>
<circle class="fa" cx="378" cy="150" r="4"/>
<path class="ln dash" d="M256,150 V198"/>
<path class="ln" d="M256,186 H332"/>
<path class="ln" d="M256,181 V191"/>
<path class="ln" d="M332,181 V191"/>
<text class="s ac" x="294" y="178" text-anchor="middle">σ̂ = 1.10</text>
<text class="s m" x="60" y="170" text-anchor="middle">0</text>
<text class="s m" x="129" y="170" text-anchor="middle">1</text>
<text class="s m" x="198" y="170" text-anchor="middle">2</text>
<text class="s m" x="267" y="170" text-anchor="middle">3</text>
<text class="s m" x="336" y="170" text-anchor="middle">4</text>
<text class="s m" x="405" y="170" text-anchor="middle">5</text>
<text class="s" x="256" y="222" text-anchor="middle">μ̂ = x̄ = 2.84</text>
<text class="mono s" x="20" y="252">Σ (xᵢ − x̄)² = 6.052</text>
<text class="mono s wa" x="20" y="276">σ̂² = 6.052 / 5 = 1.210   (÷ n, biased)</text>
<text class="mono s ok" x="20" y="300">s²  = 6.052 / 4 = 1.513   (÷ n − 1)</text>
</svg>
<figcaption>Five points, the Gaussian they imply: mean 2.84, spread 1.10. The MLE variance divides by n = 5; the unbiased one divides by 4.</figcaption>
</figure>

**With σ fixed, Gaussian MLE is least squares.** Drop constants:

```text
NLL(μ) = (1/2σ²) Σ (xᵢ − μ)² + const
```

Minimizing over μ is exactly minimizing squared error. This is the origin story of MSE: it is not an arbitrary choice of loss, it is the negative log-likelihood of Gaussian noise. Same story in regression: y = wᵀx + ε with ε ~ N(0, σ²) gives NLL = (1/2σ²)||y − Xw||² + const, so the MLE w is the OLS solution (Bishop, PRML §3.1.1).

## Where loss functions come from

General rule: **the loss is the negative log-density of the noise you assume.**

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Four rows mapping assumed noise to loss: Gaussian to squared error, Bernoulli to binary cross-entropy, Categorical to cross-entropy with softmax, Laplace to absolute error.">
<defs><marker id="r94da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="115" y="22" text-anchor="middle">noise you assume</text>
<text class="h" x="345" y="22" text-anchor="middle">loss you train with</text>
<rect class="bx" x="20" y="40" width="190" height="40" rx="5"/>
<text x="115" y="65" text-anchor="middle">Gaussian</text>
<path class="ln" d="M210,60 H250" marker-end="url(#r94da)"/>
<rect class="bxo" x="250" y="40" width="190" height="40" rx="5"/>
<text x="345" y="65" text-anchor="middle">squared error</text>
<rect class="bx" x="20" y="100" width="190" height="40" rx="5"/>
<text x="115" y="125" text-anchor="middle">Bernoulli</text>
<path class="ln" d="M210,120 H250" marker-end="url(#r94da)"/>
<rect class="bxo" x="250" y="100" width="190" height="40" rx="5"/>
<text x="345" y="125" text-anchor="middle">binary cross-entropy</text>
<rect class="bx" x="20" y="160" width="190" height="40" rx="5"/>
<text x="115" y="185" text-anchor="middle">Categorical</text>
<path class="ln" d="M210,180 H250" marker-end="url(#r94da)"/>
<rect class="bxo" x="250" y="160" width="190" height="40" rx="5"/>
<text x="345" y="185" text-anchor="middle">softmax + cross-entropy</text>
<rect class="bx" x="20" y="220" width="190" height="40" rx="5"/>
<text x="115" y="245" text-anchor="middle">Laplace</text>
<path class="ln" d="M210,240 H250" marker-end="url(#r94da)"/>
<rect class="bxo" x="250" y="220" width="190" height="40" rx="5"/>
<text x="345" y="245" text-anchor="middle">absolute error</text>
<text class="s m" x="230" y="288" text-anchor="middle">loss = −log p(y | θ) for the assumed p</text>
</svg>
<figcaption>Pick the noise, get the loss for free: Gaussian gives MSE, Bernoulli gives BCE, Categorical gives cross-entropy, Laplace gives MAE.</figcaption>
</figure>

This explains a pile of folklore:

- MSE is sensitive to outliers because Gaussian tails are thin; Laplace noise gives MAE, which is robust because the absolute value grows linearly.
- Huber loss is the NLL of a density that is Gaussian in the middle and Laplace in the tails.
- Quantile regression (pinball loss) is the NLL of an asymmetric Laplace.
- Classification with softmax and cross-entropy is the MLE of a categorical model, no more and no less.

## MAP: the prior turns MLE into regularization

MAP maximizes the posterior instead of the likelihood:

```text
θ̂_MAP = argmax p(θ | D) = argmax [ ℓ(θ) + log p(θ) ]
```

The extra term is a penalty. Choose the prior and you get the penalty:

| prior p(θ) | penalty −log p(θ) | familiar name |
| --- | --- | --- |
| Gaussian N(0, σₚ²) | θ²/(2σₚ²) + const | L2, Ridge (λ = 1/σₚ²) |
| Laplace(0, b) | \|θ\|/b + const | L1, Lasso |
| Beta(α, β) on p | −(α−1)log p − (β−1)log(1−p) | add-α/β smoothing |
| Uniform | constant | plain MLE |

So every L2-regularized model is a MAP estimate under a Gaussian prior, and every L1-regularized one is MAP under a Laplace prior. The book's Bayesian Fundamentals long read derives this same pair from the prior-vs-posterior picture; the point here is that "regularization" and "prior" are two words for one object.

Beta-Bernoulli is the small case worth doing by hand. With k successes in n trials and a Beta(α, β) prior, the posterior is Beta(α+k, β+n−k), and its mode is

```text
p̂_MAP = (α + k − 1) / (α + β + n − 2)
```

With α = β = 1 (flat prior) this is k/n, the same as the MLE. With α = β = 2 it is (k+1)/(n+2), which is exactly add-one smoothing. With the strong Beta(2,8) prior drawn above and 7/10, it is 8/18 = 0.444. The posterior *mean* of Beta(α+k, β+n−k) is (α+k)/(α+β+n), which for α = β = 1 is also (k+1)/(n+2): the smoothing story works for the mode and the mean.

Two warnings about MAP:

- **MAP is not invariant under reparameterization.** The mode of p(θ|D) is not the mode of p(g(θ)|D) after a nonlinear g, because the Jacobian moves mass. MLE *is* invariant: if φ = g(θ) for a bijection g then φ̂ = g(θ̂). This is a real argument for MLE when the parameterization is arbitrary.
- **MAP is a mode, not a summary.** For a skewed or multimodal posterior the mode can sit far from the mean and from most of the mass. The full posterior is the answer; MAP is a cheap point.

## MLE brittleness

MLE has no finite-sample optimality guarantee at all. The asymptotic story is beautiful; the small-sample and edge-case story is not.

1. **Zero counts.** k = 0 or k = n gives p̂ = 0 or 1, and then any log-loss on the other outcome is infinite. Any finite dataset can hit this. A prior (or add-one smoothing) is the standard fix.
2. **Separation in logistic regression.** If a hyperplane perfectly separates the classes, the likelihood keeps increasing as ||w|| → ∞. There is no finite MLE; the weights diverge. L2 regularization, a prior, or early stopping is what makes the problem well-posed in practice.
3. **Outliers.** The Gaussian MLE of the mean is the sample mean, with breakdown point 0: one wild point moves it anywhere. The median (MLE under Laplace noise) has breakdown point 1/2. This is why robust statistics exists (Huber 1964).
4. **Singular covariance.** With p features and n < p samples, Σ̂ = (1/n)Σ(x−x̄)(x−x̄)ᵀ is singular, its determinant is zero, and the Gaussian NLL is infinite. Shrinkage (a prior on Σ) is the usual fix.
5. **Bias.** MLE is biased at order 1/n in general: σ̂² is the canonical example. The bias can be corrected, but the corrected estimator is no longer the MLE.
6. **Non-identifiability.** Mixtures can swap labels; neural nets have permutation symmetries; two parameters can produce the same distribution. The likelihood then has several equal maxima and "the" MLE is not unique.
7. **Misspecification.** If the data was not generated by your model, MLE converges to the closest model in KL divergence, not to the truth (White 1982). That is still the best you can do within the model, but the standard errors from the Fisher information are then wrong; the sandwich estimator is the fix.
8. **Non-regular models.** For X ~ Uniform(0, θ), the MLE is θ̂ = max Xᵢ. It is consistent, but at rate 1/n instead of 1/√n, and its limiting distribution is not normal. Every "asymptotic normality" statement silently assumed the regularity conditions below.

## Consistency

Why does MLE work as n → ∞? The average log-likelihood converges by the law of large numbers:

```text
(1/n) ℓₙ(θ)  →  E_θ₀[ log p(X | θ) ]   (pointwise, for each θ)
```

Write that expectation as E_θ₀[log p(X|θ₀)] − KL(p_θ₀ ‖ p_θ). The first term is constant in θ and the KL is ≥ 0, with equality iff p_θ = p_θ₀. So the limit function is maximized at θ₀ (assuming identifiability: different θ gives different distributions). If the convergence is uniform over a compact parameter space and the log-likelihood is continuous, the argmax of the sample version converges to the argmax of the limit:

```text
θ̂ₙ  →p  θ₀
```

That is Wald's argument (Wald 1949). Note the two ingredients: a pointwise LLN and a uniform-convergence upgrade. Without compactness or a dominance condition the argmax can drift off to infinity (see separation, above).

## Asymptotic normality & efficiency

The reason practitioners trust MLE: it is asymptotically normal with the smallest possible variance. Expand the score around θ₀:

```text
0 = ℓ′(θ̂) ≈ ℓ′(θ₀) + (θ̂ − θ₀) ℓ″(θ₀)
θ̂ − θ₀ ≈ −ℓ′(θ₀) / ℓ″(θ₀)
```

Now look at the pieces. The score at the truth is a sum of n i.i.d. terms with mean 0 and variance nI(θ₀), so by the CLT ℓ′(θ₀) ≈ N(0, nI). And −ℓ″(θ₀)/n → I(θ₀) by the LLN (the average observed information converges to the Fisher information). Divide by √n:

```text
√n (θ̂ − θ₀)  →d  N(0, I(θ₀)⁻¹)
θ̂ ≈ N(θ₀, 1 / I(θ₀))
```

where I(θ₀) here is the **total** information of the sample (n times the per-observation information). Equivalently, sd(θ̂) ≈ 1/√(nI₁).

That variance is the Cramér–Rao lower bound: any unbiased estimator has Var ≥ 1/I. MLE attains it in the limit, which is what "efficient" means. Concretely:

```text
Bernoulli:  I₁ = 1/(p(1−p))   →   sd(p̂) = √(p(1−p)/n)
            n = 10, p = 0.7 → sd = 0.145
Gaussian μ: I₁ = 1/σ²         →   sd(μ̂) = σ/√n
            5 points, σ = 1.10 → sd = 0.49
```

<figure class="dg">
<svg viewBox="0 0 460 265" role="img" aria-label="Three sampling distributions of the estimate for n = 10, 100 and 1000, centred at 0.7. They have the same peak height but widths 0.145, 0.046 and 0.014: the estimate concentrates at rate root n.">
<path class="gr" d="M60,170 H440"/>
<path class="la" d="M60.0,163.0 L61.9,162.7 L63.8,162.3 L65.7,162.0 L67.6,161.7 L69.5,161.3 L71.4,161.0 L73.3,160.6 L75.2,160.2 L77.1,159.8 L79.0,159.4 L80.9,159.0 L82.8,158.6 L84.7,158.1 L86.6,157.7 L88.5,157.2 L90.4,156.8 L92.3,156.3 L94.2,155.8 L96.1,155.3 L98.0,154.8 L99.9,154.2 L101.8,153.7 L103.7,153.2 L105.6,152.6 L107.5,152.0 L109.4,151.4 L111.3,150.8 L113.2,150.2 L115.1,149.6 L117.0,149.0 L118.9,148.4 L120.8,147.7 L122.7,147.1 L124.6,146.4 L126.5,145.7 L128.4,145.1 L130.3,144.4 L132.2,143.7 L134.1,143.0 L136.0,142.3 L137.9,141.5 L139.8,140.8 L141.7,140.1 L143.6,139.4 L145.5,138.6 L147.4,137.9 L149.3,137.1 L151.2,136.4 L153.1,135.6 L155.0,134.9 L156.9,134.1 L158.8,133.4 L160.7,132.6 L162.6,131.9 L164.5,131.1 L166.4,130.4 L168.3,129.6 L170.2,128.9 L172.1,128.1 L174.0,127.4 L175.9,126.7 L177.8,126.0 L179.7,125.3 L181.6,124.5 L183.5,123.9 L185.4,123.2 L187.3,122.5 L189.2,121.8 L191.1,121.2 L193.0,120.5 L194.9,119.9 L196.8,119.3 L198.7,118.7 L200.6,118.1 L202.5,117.5 L204.4,117.0 L206.3,116.4 L208.2,115.9 L210.1,115.4 L212.0,114.9 L213.9,114.5 L215.8,114.0 L217.7,113.6 L219.6,113.2 L221.5,112.8 L223.4,112.5 L225.3,112.1 L227.2,111.8 L229.1,111.5 L231.0,111.3 L232.9,111.0 L234.8,110.8 L236.7,110.6 L238.6,110.5 L240.5,110.3 L242.4,110.2 L244.3,110.1 L246.2,110.1 L248.1,110.0 L250.0,110.0 L251.9,110.0 L253.8,110.1 L255.7,110.1 L257.6,110.2 L259.5,110.3 L261.4,110.5 L263.3,110.6 L265.2,110.8 L267.1,111.0 L269.0,111.3 L270.9,111.5 L272.8,111.8 L274.7,112.1 L276.6,112.5 L278.5,112.8 L280.4,113.2 L282.3,113.6 L284.2,114.0 L286.1,114.5 L288.0,114.9 L289.9,115.4 L291.8,115.9 L293.7,116.4 L295.6,117.0 L297.5,117.5 L299.4,118.1 L301.3,118.7 L303.2,119.3 L305.1,119.9 L307.0,120.5 L308.9,121.2 L310.8,121.8 L312.7,122.5 L314.6,123.2 L316.5,123.9 L318.4,124.5 L320.3,125.3 L322.2,126.0 L324.1,126.7 L326.0,127.4 L327.9,128.1 L329.8,128.9 L331.7,129.6 L333.6,130.4 L335.5,131.1 L337.4,131.9 L339.3,132.6 L341.2,133.4 L343.1,134.1 L345.0,134.9 L346.9,135.6 L348.8,136.4 L350.7,137.1 L352.6,137.9 L354.5,138.6 L356.4,139.4 L358.3,140.1 L360.2,140.8 L362.1,141.5 L364.0,142.3 L365.9,143.0 L367.8,143.7 L369.7,144.4 L371.6,145.1 L373.5,145.7 L375.4,146.4 L377.3,147.1 L379.2,147.7 L381.1,148.4 L383.0,149.0 L384.9,149.6 L386.8,150.2 L388.7,150.8 L390.6,151.4 L392.5,152.0 L394.4,152.6 L396.3,153.2 L398.2,153.7 L400.1,154.2 L402.0,154.8 L403.9,155.3 L405.8,155.8 L407.7,156.3 L409.6,156.8 L411.5,157.2 L413.4,157.7 L415.3,158.1 L417.2,158.6 L419.1,159.0 L421.0,159.4 L422.9,159.8 L424.8,160.2 L426.7,160.6 L428.6,161.0 L430.5,161.3 L432.4,161.7 L434.3,162.0 L436.2,162.3 L438.1,162.7 L440.0,163.0"/>
<path class="lo dash" d="M60.0,170.0 L61.9,170.0 L63.8,170.0 L65.7,170.0 L67.6,170.0 L69.5,170.0 L71.4,170.0 L73.3,170.0 L75.2,170.0 L77.1,170.0 L79.0,170.0 L80.9,170.0 L82.8,170.0 L84.7,170.0 L86.6,170.0 L88.5,170.0 L90.4,170.0 L92.3,170.0 L94.2,170.0 L96.1,170.0 L98.0,170.0 L99.9,170.0 L101.8,170.0 L103.7,170.0 L105.6,170.0 L107.5,170.0 L109.4,170.0 L111.3,170.0 L113.2,170.0 L115.1,170.0 L117.0,170.0 L118.9,170.0 L120.8,170.0 L122.7,170.0 L124.6,170.0 L126.5,170.0 L128.4,170.0 L130.3,170.0 L132.2,170.0 L134.1,170.0 L136.0,170.0 L137.9,170.0 L139.8,170.0 L141.7,169.9 L143.6,169.9 L145.5,169.9 L147.4,169.9 L149.3,169.9 L151.2,169.8 L153.1,169.8 L155.0,169.7 L156.9,169.7 L158.8,169.6 L160.7,169.5 L162.6,169.4 L164.5,169.2 L166.4,169.1 L168.3,168.9 L170.2,168.6 L172.1,168.4 L174.0,168.1 L175.9,167.7 L177.8,167.3 L179.7,166.8 L181.6,166.3 L183.5,165.7 L185.4,165.0 L187.3,164.2 L189.2,163.3 L191.1,162.3 L193.0,161.3 L194.9,160.1 L196.8,158.8 L198.7,157.4 L200.6,155.9 L202.5,154.3 L204.4,152.5 L206.3,150.7 L208.2,148.7 L210.1,146.7 L212.0,144.5 L213.9,142.3 L215.8,140.0 L217.7,137.7 L219.6,135.3 L221.5,133.0 L223.4,130.6 L225.3,128.2 L227.2,125.9 L229.1,123.7 L231.0,121.6 L232.9,119.6 L234.8,117.7 L236.7,116.0 L238.6,114.5 L240.5,113.1 L242.4,112.0 L244.3,111.1 L246.2,110.5 L248.1,110.1 L250.0,110.0 L251.9,110.1 L253.8,110.5 L255.7,111.1 L257.6,112.0 L259.5,113.1 L261.4,114.5 L263.3,116.0 L265.2,117.7 L267.1,119.6 L269.0,121.6 L270.9,123.7 L272.8,125.9 L274.7,128.2 L276.6,130.6 L278.5,133.0 L280.4,135.3 L282.3,137.7 L284.2,140.0 L286.1,142.3 L288.0,144.5 L289.9,146.7 L291.8,148.7 L293.7,150.7 L295.6,152.5 L297.5,154.3 L299.4,155.9 L301.3,157.4 L303.2,158.8 L305.1,160.1 L307.0,161.3 L308.9,162.3 L310.8,163.3 L312.7,164.2 L314.6,165.0 L316.5,165.7 L318.4,166.3 L320.3,166.8 L322.2,167.3 L324.1,167.7 L326.0,168.1 L327.9,168.4 L329.8,168.6 L331.7,168.9 L333.6,169.1 L335.5,169.2 L337.4,169.4 L339.3,169.5 L341.2,169.6 L343.1,169.7 L345.0,169.7 L346.9,169.8 L348.8,169.8 L350.7,169.9 L352.6,169.9 L354.5,169.9 L356.4,169.9 L358.3,169.9 L360.2,170.0 L362.1,170.0 L364.0,170.0 L365.9,170.0 L367.8,170.0 L369.7,170.0 L371.6,170.0 L373.5,170.0 L375.4,170.0 L377.3,170.0 L379.2,170.0 L381.1,170.0 L383.0,170.0 L384.9,170.0 L386.8,170.0 L388.7,170.0 L390.6,170.0 L392.5,170.0 L394.4,170.0 L396.3,170.0 L398.2,170.0 L400.1,170.0 L402.0,170.0 L403.9,170.0 L405.8,170.0 L407.7,170.0 L409.6,170.0 L411.5,170.0 L413.4,170.0 L415.3,170.0 L417.2,170.0 L419.1,170.0 L421.0,170.0 L422.9,170.0 L424.8,170.0 L426.7,170.0 L428.6,170.0 L430.5,170.0 L432.4,170.0 L434.3,170.0 L436.2,170.0 L438.1,170.0 L440.0,170.0"/>
<path class="lw" d="M60.0,170.0 L61.9,170.0 L63.8,170.0 L65.7,170.0 L67.6,170.0 L69.5,170.0 L71.4,170.0 L73.3,170.0 L75.2,170.0 L77.1,170.0 L79.0,170.0 L80.9,170.0 L82.8,170.0 L84.7,170.0 L86.6,170.0 L88.5,170.0 L90.4,170.0 L92.3,170.0 L94.2,170.0 L96.1,170.0 L98.0,170.0 L99.9,170.0 L101.8,170.0 L103.7,170.0 L105.6,170.0 L107.5,170.0 L109.4,170.0 L111.3,170.0 L113.2,170.0 L115.1,170.0 L117.0,170.0 L118.9,170.0 L120.8,170.0 L122.7,170.0 L124.6,170.0 L126.5,170.0 L128.4,170.0 L130.3,170.0 L132.2,170.0 L134.1,170.0 L136.0,170.0 L137.9,170.0 L139.8,170.0 L141.7,170.0 L143.6,170.0 L145.5,170.0 L147.4,170.0 L149.3,170.0 L151.2,170.0 L153.1,170.0 L155.0,170.0 L156.9,170.0 L158.8,170.0 L160.7,170.0 L162.6,170.0 L164.5,170.0 L166.4,170.0 L168.3,170.0 L170.2,170.0 L172.1,170.0 L174.0,170.0 L175.9,170.0 L177.8,170.0 L179.7,170.0 L181.6,170.0 L183.5,170.0 L185.4,170.0 L187.3,170.0 L189.2,170.0 L191.1,170.0 L193.0,170.0 L194.9,170.0 L196.8,170.0 L198.7,170.0 L200.6,170.0 L202.5,170.0 L204.4,170.0 L206.3,170.0 L208.2,170.0 L210.1,170.0 L212.0,170.0 L213.9,170.0 L215.8,169.9 L217.7,169.9 L219.6,169.8 L221.5,169.5 L223.4,169.1 L225.3,168.4 L227.2,167.3 L229.1,165.5 L231.0,163.0 L232.9,159.4 L234.8,154.8 L236.7,149.0 L238.6,142.3 L240.5,134.9 L242.4,127.4 L244.3,120.5 L246.2,114.9 L248.1,111.3 L250.0,110.0 L251.9,111.3 L253.8,114.9 L255.7,120.5 L257.6,127.4 L259.5,134.9 L261.4,142.3 L263.3,149.0 L265.2,154.8 L267.1,159.4 L269.0,163.0 L270.9,165.5 L272.8,167.3 L274.7,168.4 L276.6,169.1 L278.5,169.5 L280.4,169.8 L282.3,169.9 L284.2,169.9 L286.1,170.0 L288.0,170.0 L289.9,170.0 L291.8,170.0 L293.7,170.0 L295.6,170.0 L297.5,170.0 L299.4,170.0 L301.3,170.0 L303.2,170.0 L305.1,170.0 L307.0,170.0 L308.9,170.0 L310.8,170.0 L312.7,170.0 L314.6,170.0 L316.5,170.0 L318.4,170.0 L320.3,170.0 L322.2,170.0 L324.1,170.0 L326.0,170.0 L327.9,170.0 L329.8,170.0 L331.7,170.0 L333.6,170.0 L335.5,170.0 L337.4,170.0 L339.3,170.0 L341.2,170.0 L343.1,170.0 L345.0,170.0 L346.9,170.0 L348.8,170.0 L350.7,170.0 L352.6,170.0 L354.5,170.0 L356.4,170.0 L358.3,170.0 L360.2,170.0 L362.1,170.0 L364.0,170.0 L365.9,170.0 L367.8,170.0 L369.7,170.0 L371.6,170.0 L373.5,170.0 L375.4,170.0 L377.3,170.0 L379.2,170.0 L381.1,170.0 L383.0,170.0 L384.9,170.0 L386.8,170.0 L388.7,170.0 L390.6,170.0 L392.5,170.0 L394.4,170.0 L396.3,170.0 L398.2,170.0 L400.1,170.0 L402.0,170.0 L403.9,170.0 L405.8,170.0 L407.7,170.0 L409.6,170.0 L411.5,170.0 L413.4,170.0 L415.3,170.0 L417.2,170.0 L419.1,170.0 L421.0,170.0 L422.9,170.0 L424.8,170.0 L426.7,170.0 L428.6,170.0 L430.5,170.0 L432.4,170.0 L434.3,170.0 L436.2,170.0 L438.1,170.0 L440.0,170.0"/>
<path class="ln dash" d="M250,170 V105"/>
<text class="s m" x="60" y="188" text-anchor="middle">0.4</text>
<text class="s m" x="187" y="188" text-anchor="middle">0.6</text>
<text class="s m" x="313" y="188" text-anchor="middle">0.8</text>
<text class="s m" x="440" y="188" text-anchor="middle">1.0</text>
<path class="la" d="M70,204 H110"/>
<text class="s" x="120" y="208">n = 10      sd = 0.145</text>
<path class="lo dash" d="M70,224 H110"/>
<text class="s" x="120" y="228">n = 100     sd = 0.046</text>
<path class="lw" d="M70,244 H110"/>
<text class="s" x="120" y="248">n = 1000    sd = 0.014</text>
</svg>
<figcaption>Same true p = 0.7, more data: the sampling distribution keeps its centre and shrinks like 1/√n. Width is set by the Fisher information, not by the optimizer.</figcaption>
</figure>

This also gives you error bars for free. A 95% Wald interval is θ̂ ± 1.96/√I(θ̂), and for a function g(θ) the delta method says sd(g(θ̂)) ≈ |g′(θ̂)| sd(θ̂).

Two companion results make the picture complete:

- **Wilks (1938):** 2(ℓ(θ̂) − ℓ(θ₀)) → χ²_k for a k-dimensional null. This is the likelihood-ratio test, and it is why χ² appears everywhere in model comparison.
- **Bernstein–von Mises:** under regularity, the posterior converges to N(θ̂, I⁻¹). So for large n, Bayesians and frequentists land on the same Gaussian, centred at the MLE. With a flat-ish prior, MAP ≈ MLE ≈ posterior mean, all within O(1/√n). Laplace's approximation is the same statement used as a computational tool: fit a Gaussian at the MAP with precision −ℓ″(θ̂).

<figure class="dg">
<svg viewBox="0 0 460 280" role="img" aria-label="A log-likelihood curve near its peak with a dashed parabola that matches it locally. The curvature of the parabola is the Fisher information, so the posterior is approximately Gaussian with width one over root I.">
<path class="gr" d="M40,200 H440"/>
<path class="la" d="M60.0,170.5 L63.0,169.6 L66.0,168.7 L69.0,167.8 L72.0,166.8 L75.0,165.7 L78.0,164.6 L81.0,163.3 L84.0,162.1 L87.0,160.7 L90.0,159.3 L93.0,157.8 L96.0,156.3 L99.0,154.6 L102.0,152.9 L105.0,151.1 L108.0,149.2 L111.0,147.3 L114.0,145.3 L117.0,143.2 L120.0,141.0 L123.0,138.8 L126.0,136.5 L129.0,134.2 L132.0,131.8 L135.0,129.3 L138.0,126.8 L141.0,124.2 L144.0,121.6 L147.0,118.9 L150.0,116.3 L153.0,113.6 L156.0,110.9 L159.0,108.1 L162.0,105.4 L165.0,102.7 L168.0,100.0 L171.0,97.3 L174.0,94.6 L177.0,92.0 L180.0,89.4 L183.0,86.9 L186.0,84.4 L189.0,82.1 L192.0,79.8 L195.0,77.6 L198.0,75.4 L201.0,73.4 L204.0,71.6 L207.0,69.8 L210.0,68.1 L213.0,66.6 L216.0,65.3 L219.0,64.1 L222.0,63.0 L225.0,62.1 L228.0,61.3 L231.0,60.8 L234.0,60.3 L237.0,60.1 L240.0,60.0 L243.0,60.1 L246.0,60.3 L249.0,60.8 L252.0,61.3 L255.0,62.1 L258.0,63.0 L261.0,64.1 L264.0,65.3 L267.0,66.6 L270.0,68.1 L273.0,69.8 L276.0,71.6 L279.0,73.4 L282.0,75.4 L285.0,77.6 L288.0,79.8 L291.0,82.1 L294.0,84.4 L297.0,86.9 L300.0,89.4 L303.0,92.0 L306.0,94.6 L309.0,97.3 L312.0,100.0 L315.0,102.7 L318.0,105.4 L321.0,108.1 L324.0,110.9 L327.0,113.6 L330.0,116.3 L333.0,118.9 L336.0,121.6 L339.0,124.2 L342.0,126.8 L345.0,129.3 L348.0,131.8 L351.0,134.2 L354.0,136.5 L357.0,138.8 L360.0,141.0 L363.0,143.2 L366.0,145.3 L369.0,147.3 L372.0,149.2 L375.0,151.1 L378.0,152.9 L381.0,154.6 L384.0,156.3 L387.0,157.8 L390.0,159.3 L393.0,160.7 L396.0,162.1 L399.0,163.3 L402.0,164.6 L405.0,165.7 L408.0,166.8 L411.0,167.8 L414.0,168.7 L417.0,169.6 L420.0,170.5"/>
<path class="lw dash" d="M120.0,160.0 L123.0,155.1 L126.0,150.3 L129.0,145.6 L132.0,141.0 L135.0,136.6 L138.0,132.3 L141.0,128.1 L144.0,124.0 L147.0,120.1 L150.0,116.3 L153.0,112.6 L156.0,109.0 L159.0,105.6 L162.0,102.3 L165.0,99.1 L168.0,96.0 L171.0,93.1 L174.0,90.3 L177.0,87.6 L180.0,85.0 L183.0,82.6 L186.0,80.3 L189.0,78.1 L192.0,76.0 L195.0,74.1 L198.0,72.3 L201.0,70.6 L204.0,69.0 L207.0,67.6 L210.0,66.3 L213.0,65.1 L216.0,64.0 L219.0,63.1 L222.0,62.3 L225.0,61.6 L228.0,61.0 L231.0,60.6 L234.0,60.3 L237.0,60.1 L240.0,60.0 L243.0,60.1 L246.0,60.3 L249.0,60.6 L252.0,61.0 L255.0,61.6 L258.0,62.3 L261.0,63.1 L264.0,64.0 L267.0,65.1 L270.0,66.3 L273.0,67.6 L276.0,69.0 L279.0,70.6 L282.0,72.3 L285.0,74.1 L288.0,76.0 L291.0,78.1 L294.0,80.3 L297.0,82.6 L300.0,85.0 L303.0,87.6 L306.0,90.3 L309.0,93.1 L312.0,96.0 L315.0,99.1 L318.0,102.3 L321.0,105.6 L324.0,109.0 L327.0,112.6 L330.0,116.3 L333.0,120.1 L336.0,124.0 L339.0,128.1 L342.0,132.3 L345.0,136.6 L348.0,141.0 L351.0,145.6 L354.0,150.3 L357.0,155.1 L360.0,160.0"/>
<path class="ln dash" d="M240,60 V200"/>
<text class="s ac" x="240" y="50" text-anchor="middle">θ̂</text>
<text class="s m" x="70" y="150">ℓ(θ)</text>
<text class="s wa" x="370" y="185" text-anchor="end">quadratic fit</text>
<text class="s" x="24" y="232">near the peak:</text>
<text class="s mono" x="24" y="252">ℓ(θ) ≈ ℓ(θ̂) − ½ I (θ − θ̂)²</text>
<text class="s ok" x="24" y="274">posterior ≈ N(θ̂, 1/I), width 1/√I</text>
</svg>
<figcaption>Zoom in on the peak and the log-likelihood is a downward parabola. Its curvature is the Fisher information, and it is also the precision of the posterior.</figcaption>
</figure>

## Regularity conditions, and what breaks without them

The asymptotic results need, roughly (Lehmann & Casella; Wasserman ch. 9):

1. **Identifiability** - θ ≠ θ′ implies p(·|θ) ≠ p(·|θ′).
2. **Common support** - the set {x : p(x|θ) > 0} does not depend on θ. Uniform(0, θ) fails this.
3. **Differentiability** - p is smooth in θ, and you can differentiate under the integral.
4. **Interior parameter** - θ₀ is not on the boundary (p = 0 or 1 for a Bernoulli).
5. **Finite, positive Fisher information** - I(θ₀) exists and is invertible.
6. **Compactness / dominance** for consistency.

When they hold, you get the √n-normal-efficient trio. When they fail:

- Uniform(0, θ): θ̂ = max Xᵢ, n(θ − θ̂) converges to an exponential-type law, not a normal. The MLE is still consistent, and super-efficient in rate (1/n vs 1/√n).
- Bernoulli at p = 0 or 1: I is infinite, the normal limit is degenerate.
- Mixtures / neural nets: non-identifiable and singular; the Fisher information matrix is not invertible and the classic asymptotics can fail (Watanabe's singular learning theory is the deep dive).

## Computing it

Closed forms exist only in friendly cases. In general you solve ℓ′(θ) = 0 numerically:

- **Newton–Raphson:** θ ← θ + ℓ′(θ)/(−ℓ″(θ)). Quadratic convergence near the peak.
- **Fisher scoring:** replace −ℓ″ with its expectation I(θ). Same fix point, often more stable.
- **Gradient descent:** θ ← θ − η ∇(−ℓ), what a neural net training loop does when θ is millions of parameters and I is impossible to form.
- **EM:** for latent variables, alternate a lower bound (E step) with its maximization (M step). Each M step is an MLE of a complete-data-ish objective, and the log-likelihood never decreases.

Two numerical habits: work in logs and use log-sum-exp for any softmax, because exp overflows long before the sum does.

## Primary sources & deep reads

- R. A. Fisher (1922), *On the mathematical foundations of theoretical statistics*, Phil. Trans. R. Soc. A 222:309–368. [doi](https://doi.org/10.1098/rsta.1922.0009). The paper that defined likelihood, the score, information and efficiency.
- S. S. Wilks (1938), *The large-sample distribution of the likelihood ratio for testing composite hypotheses*, Ann. Math. Statist. 9(1):60–62. The χ² theorem.
- A. Wald (1949), *Note on the consistency of the maximum likelihood estimate*, Ann. Math. Statist. 20(4):595–601. Why MLE converges.
- H. Cramér (1946), *Mathematical Methods of Statistics*, Princeton. The Cramér–Rao bound.
- C. R. Rao (1945), *Information and accuracy attainable in the estimation of statistical parameters*, Bull. Calcutta Math. Soc. 37:81–91.
- D. R. Cox & D. V. Hinkley (1974), *Theoretical Statistics*, Chapman & Hall. Chapter 9 is the classical treatment.
- Y. Pawitan (2001), *In All Likelihood*, Oxford. Likelihood-first, readable, full of examples.
- A. W. F. Edwards (1992), *Likelihood*, Johns Hopkins. The likelihood-principle view.
- C. M. Bishop (2006), *PRML* §2.2–2.3 (Bernoulli, Gaussian MLE) and §3.1.1 (least squares = Gaussian MLE).
- K. P. Murphy (2022), *Probabilistic Machine Learning: An Introduction*, ch. 4 ([free online](https://probml.github.io/pml-book/book1.html)).
- L. Wasserman (2004), *All of Statistics*, ch. 9 ([author's copy](https://www.stat.cmu.edu/~larry/all-of-statistics/)).
- I. Goodfellow, Y. Bengio, A. Courville (2016), *Deep Learning* §5.5 ([online](https://www.deeplearningbook.org/)). MLE and the equivalences to MSE and cross-entropy.
- H. White (1982), *Maximum likelihood estimation of misspecified models*, Econometrica 50(1):1–25. Quasi-MLE and the sandwich.
- P. J. Huber (1964), *Robust estimation of a location parameter*, Ann. Math. Statist. 35(1):73–101. Where robust losses come from.

## Recall

1. Why does maximizing the likelihood give the same answer as maximizing the log-likelihood?
2. Derive the Bernoulli MLE from ℓ(p) = k log p + (n − k) log(1 − p).
3. What loss does a Gaussian likelihood give, and why does that explain why MSE is the default regression loss?
4. What is the difference between the MLE and the MAP estimate, and what does a Gaussian prior add to the objective?
5. Why is σ̂² = (1/n)Σ(xᵢ − x̄)² biased, and what is E[σ̂²]?
6. State the asymptotic distribution of the MLE and say where the Fisher information enters.
7. Give one example where the MLE has no finite value.

<details><summary>Answers</summary>

1. log is strictly increasing, so it preserves the argmax; it turns the product into a sum, which avoids underflow and differentiates term by term.
2. ℓ′(p) = k/p − (n−k)/(1−p) = 0 gives k(1−p) = (n−k)p, so k = np and p̂ = k/n. ℓ″ < 0, so it is a maximum.
3. Gaussian NLL is (1/2σ²)Σ(x−μ)² plus constants, so maximizing it over μ is minimizing squared error. MSE is not arbitrary: it is the negative log-density of Gaussian noise.
4. MLE maximizes p(D|θ); MAP maximizes p(θ|D) ∝ p(D|θ)p(θ), i.e. adds log p(θ) as a penalty. A Gaussian prior adds an L2 penalty, a Laplace prior adds L1.
5. Because you evaluate the deviations around x̄, not μ, which costs one degree of freedom: E[σ̂²] = (n−1)/n σ². Dividing by n−1 makes it unbiased.
6. √n(θ̂ − θ₀) → N(0, I(θ₀)⁻¹), where I is the Fisher information; equivalently θ̂ ≈ N(θ₀, 1/I) and sd(θ̂) ≈ 1/√I, the Cramér–Rao bound.
7. Logistic regression with perfectly separable classes: the likelihood increases as the weights grow, so the MLE is at infinity. Also 3 heads in 3 tosses gives p̂ = 1 (finite but on the boundary), and any model with a zero-count category has an infinite NLL for the unseen category.

</details>
