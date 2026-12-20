# 423 — Diffusion mechanics

**Part:** 11 Retrieval, Search & Generative Models > Diffusion → Flow Matching & Generative Applications > Diffusion mechanics
**Status:** done
**Started:** 2026-12-20
**Method:** Read primary papers (DDPM, NCSN, DDIM, Score SDE, VDM, iDDPM, EDM) plus tutorials → notes → report

## What this page covers

The seven ideas in the syllabus, in order: why destruction is easy and reconstruction is hard; the model; the forward process; the closed-form shortcut; the reverse process; noise versus score; the training loop. Formulas are the ones in the DDPM paper unless another source is named.

## Kicking Over the Sand Castle

A child builds a sand castle with turrets, a moat and a drawbridge. Another child kicks it. The castle is rubble in two seconds: no skill, no understanding of castles, no cost. Rebuilding is different. Many castles fit the same pile of sand, so you cannot invert the kick; the best you can do is draw a plausible castle from the pile, and that needs to know what castles look like.

Diffusion models are built on exactly this asymmetry. The destruction step is a fixed, mindless map: any image becomes noise. The reconstruction step is not a map at all, it is a sampler from `p(x₀ | x_T)`, and to sample well you must know the data distribution. That knowledge is what the network learns.

Make it numeric with the section's toy image: a 2×2 grayscale patch `x₀ = [0.8, 0.3, 0.5, 0.9]`. Add a little Gaussian noise and the patch is still recognizable; add more and it is foggy; after a thousand rounds the values are random draws such as `[−0.42, 1.13, 0.07, −0.88]` with no trace of the original. Every forward step is cheap and needs no learning.

Sohl-Dickstein, Weiss, Maheswaranathan and Ganguli framed this in 2015 as a problem in non-equilibrium thermodynamics: slowly destroy structure in a data distribution with an iterative forward diffusion, then learn a reverse diffusion that restores it (https://arxiv.org/abs/1503.03585). The reverse process is a generative model because it turns a simple noise distribution into a complicated data one.

## Diffusion Models

A diffusion model is a latent-variable model with `T` latents `x₁ … x_T`, all the same shape as the data `x₀` (no bottleneck):

- **forward process** `q(x_{1:T} | x₀) = ∏ₜ q(xₜ | xₜ₋₁)`: fixed, no parameters, gradually adds noise.
- **reverse process** `p_θ(x_{0:T}) = p(x_T) ∏ₜ p_θ(x_{t−1} | xₜ)`: learned, starts from `p(x_T) = 𝒩(0, I)` and denoises.

Training maximizes the usual variational bound on `log p_θ(x₀)`:

`L = E_q[ −log p_θ(x₀:T) + log q(x₁:T | x₀) ]`

Rewriting it as a sum of KL terms (DDPM Eq. 5, https://arxiv.org/abs/2006.11239):

`L = L_T + Σ_{t>1} L_{t−1} + L₀`, where

- `L_T = D_KL(q(x_T | x₀) ‖ p(x_T))` matches the final noise to the prior. It has no parameters, so it is dropped in training.
- `L_{t−1} = D_KL(q(x_{t−1} | xₜ, x₀) ‖ p_θ(x_{t−1} | xₜ))` is the per-step denoising loss.
- `L₀ = −log p_θ(x₀ | x₁)` is the final decoder.

Structurally this is a VAE whose encoder is a fixed chain of noise additions and whose latents are as large as the data. That is why training is stable: there is no adversarial game and no ELBO estimate over an unknown posterior. Every term except `L₀` compares two Gaussians, so it has a closed form.

The 2020 DDPM paper made this practical and reached FID 3.17 and Inception score 9.46 on unconditional CIFAR-10 (https://arxiv.org/abs/2006.11239). Song & Ermon's 2019 NCSN arrived at a closely related model from score matching and Langevin dynamics (https://arxiv.org/abs/1907.05600). Song et al. 2021 later showed both are discretizations of one stochastic differential equation (https://arxiv.org/abs/2011.13456).

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="A chain of variables from x0 to xT. The forward process drawn above adds noise with fixed rules. The reverse process drawn below removes noise and is the part a network learns. Every variable has the same shape as the data.">
<defs><marker id="r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="r1o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="24" y="28">q: add noise (fixed, no parameters)</text>
<rect class="bx" x="24" y="64" width="72" height="32" rx="5"/>
<text class="mono" x="60" y="85" text-anchor="middle">x₀</text>
<rect class="bx" x="136" y="64" width="72" height="32" rx="5"/>
<text class="mono" x="172" y="85" text-anchor="middle">x₁</text>
<rect class="bx" x="248" y="64" width="72" height="32" rx="5"/>
<text class="mono" x="284" y="85" text-anchor="middle">xₜ</text>
<rect class="bx" x="360" y="64" width="72" height="32" rx="5"/>
<text class="mono" x="396" y="85" text-anchor="middle">x_T</text>
<path class="la" d="M96,54 H136" marker-end="url(#r1a)"/>
<path class="la" d="M208,54 H248" marker-end="url(#r1a)"/>
<path class="la" d="M320,54 H360" marker-end="url(#r1a)"/>
<text class="s ok" x="24" y="140">p_θ: remove noise (learned)</text>
<path class="lo" d="M136,106 H96" marker-end="url(#r1o)"/>
<path class="lo" d="M248,106 H208" marker-end="url(#r1o)"/>
<path class="lo" d="M360,106 H320" marker-end="url(#r1o)"/>
<text class="s m" x="24" y="172">every xₜ has the data's shape: no bottleneck</text>
</svg>
<figcaption>The two chains share their variables: the forward one is fixed arithmetic, the reverse one is a learned denoiser. There is no separate encoder or decoder.</figcaption>
</figure>

## The Forward Process — Noise by Numbers

One step:

`q(xₜ | xₜ₋₁) = 𝒩(xₜ; √(1 − βₜ) xₜ₋₁, βₜ I)`

which in code is `xₜ = √αₜ · xₜ₋₁ + √βₜ · z`, with `αₜ = 1 − βₜ` and `z ~ 𝒩(0, I)`.

Read it as: keep `√αₜ` of the signal, add `√βₜ` of fresh noise. `βₜ ∈ (0, 1)` is the **noise schedule**, a fixed increasing sequence.

Why the shrink factor and not just noise? Without it the variance would grow at every step without bound. With it, `Var(xₜ) = αₜ Var(xₜ₋₁) + βₜ`, which equals 1 whenever `Var(xₜ₋₁) = 1` because `αₜ + βₜ = 1`. This is **variance preservation**: the numbers stay well scaled from `t = 0` to `t = T`.

DDPM used `T = 1000` and a linear schedule from `β₁ = 10⁻⁴` to `β_T = 0.02` (paper §4). Nichol & Dhariwal later used a cosine schedule with offset `s = 0.008`, which changes ᾱ slowly at both ends and roughly linearly in the middle, so less time is spent at almost-zero noise (https://arxiv.org/abs/2102.09672).

The process is **Markov**: each step depends only on the previous state, never on the history. The whole chain is therefore a product of Gaussians, and any earlier state given the current one and `x₀` is again Gaussian.

By `t = T` the chain has forgotten `x₀`: `q(x_T | x₀) ≈ 𝒩(0, I)`. With the linear schedule `ᾱ_T ≈ 4 × 10⁻⁵`, and DDPM measured the KL to the prior at about `10⁻⁵` bits per dimension.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two curves of the signal share alpha-bar over time. The linear schedule falls fast and crosses one half at about t equals 260. The cosine schedule stays high longer and crosses at about t equals 497. Both reach zero by t equals 1000.">
<text class="h" x="20" y="20">Signal kept, ᾱₜ</text>
<path class="gr" d="M60,40 H440 M60,80 H440 M60,120 H440 M60,160 H440"/>
<path class="ln" d="M60,200 H440 M60,40 V200"/>
<text class="s m" x="52" y="44" text-anchor="end">1</text>
<text class="s m" x="52" y="124" text-anchor="end">0.5</text>
<text class="s m" x="52" y="204" text-anchor="end">0</text>
<text class="s m" x="446" y="218">t</text>
<text class="s m" x="60" y="218" text-anchor="middle">0</text>
<text class="s m" x="155" y="218" text-anchor="middle">250</text>
<text class="s m" x="250" y="218" text-anchor="middle">500</text>
<text class="s m" x="345" y="218" text-anchor="middle">750</text>
<text class="s m" x="440" y="218" text-anchor="middle">1000</text>
<path class="la" d="M60.0,40.0 L69.5,41.4 L79.0,44.8 L88.5,50.0 L98.0,56.8 L107.5,65.0 L117.0,74.3 L126.5,84.4 L136.0,95.0 L145.5,105.8 L155.0,116.6 L164.5,127.0 L174.0,137.0 L183.5,146.2 L193.0,154.7 L202.5,162.3 L212.0,169.0 L221.5,174.9 L231.0,179.9 L240.5,184.1 L250.0,187.6 L259.5,190.4 L269.0,192.7 L278.5,194.5 L288.0,195.9 L297.5,197.0 L307.0,197.8 L316.5,198.4 L326.0,198.9 L335.5,199.2 L345.0,199.5 L354.5,199.6 L364.0,199.8 L373.5,199.8 L383.0,199.9 L392.5,199.9 L402.0,200.0 L411.5,200.0 L421.0,200.0 L430.5,200.0 L440.0,200.0"/>
<path class="lo" d="M60.0,40.0 L69.5,40.4 L79.0,41.3 L88.5,42.6 L98.0,44.5 L107.5,46.8 L117.0,49.5 L126.5,52.6 L136.0,56.2 L145.5,60.2 L155.0,64.5 L164.5,69.1 L174.0,74.1 L183.5,79.3 L193.0,84.8 L202.5,90.5 L212.0,96.4 L221.5,102.4 L231.0,108.6 L240.5,114.8 L250.0,121.0 L259.5,127.2 L269.0,133.4 L278.5,139.5 L288.0,145.5 L297.5,151.3 L307.0,156.9 L316.5,162.3 L326.0,167.5 L335.5,172.4 L345.0,176.9 L354.5,181.1 L364.0,185.0 L373.5,188.4 L383.0,191.4 L392.5,194.0 L402.0,196.1 L411.5,197.8 L421.0,199.0 L430.5,199.8 L440.0,200.0"/>
<path class="ln dash" d="M158,200 V120 M249,200 V120"/>
<circle class="fa" cx="158" cy="120" r="3.5"/>
<circle class="fo" cx="249" cy="120" r="3.5"/>
<text class="s ac" x="158" y="110" text-anchor="middle">260</text>
<text class="s ok" x="249" y="110" text-anchor="middle">497</text>
<path class="la" d="M330,64 H358"/>
<text class="s" x="366" y="68">linear</text>
<path class="lo" d="M330,84 H358"/>
<text class="s" x="366" y="88">cosine</text>
</svg>
<figcaption>The linear schedule (β from 10⁻⁴ to 0.02) burns the signal early; the cosine schedule keeps it longer and crosses one half near the middle. Both are fully noisy at t = 1000.</figcaption>
</figure>

## The Closed-Form Shortcut

Running `t` steps to get `xₜ` would make training cost `O(T)` per example. There is a one-line shortcut. Define:

`αₜ = 1 − βₜ` and `ᾱₜ = ∏_{s=1..t} α_s`.

Then merge the Gaussians, two steps at a time:

`xₜ = √αₜ xₜ₋₁ + √(1 − αₜ) zₜ₋₁`
`   = √(αₜ αₜ₋₁) xₜ₋₂ + √(1 − αₜ αₜ₋₁) z̄`
`   = …`
`   = √ᾱₜ x₀ + √(1 − ᾱₜ) ε`,  `ε ~ 𝒩(0, I)`

so `q(xₜ | x₀) = 𝒩(√ᾱₜ x₀, (1 − ᾱₜ) I)`. One line, any `t`, no chain: the **reparameterization trick** again, a sample written as a deterministic function of `x₀` plus independent noise.

This is the single most important engineering fact in the topic. A training step needs one random `t` per example; without the shortcut that costs `t` sequential forward applications, with it `O(1)`. Training at scale would not exist otherwise.

It also makes the "mix" visible. `ᾱₜ` is the share of variance from the signal and `1 − ᾱₜ` the share from the noise, and they sum to 1.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Stacked bars of variance share at five times. At t equals 0 all variance is signal. At t equals 250 it is about half and half. At t equals 500 only 8 percent is signal. By t equals 1000 it is all noise.">
<text class="h" x="16" y="20">Variance shares over time</text>
<rect class="bxa" x="16" y="30" width="14" height="12"/>
<text class="s" x="36" y="41">signal ᾱₜ</text>
<rect class="bx" x="120" y="30" width="14" height="12"/>
<text class="s" x="140" y="41">noise 1 − ᾱₜ</text>
<text class="s mono m" x="62" y="74" text-anchor="end">t = 0</text>
<rect class="bxa" x="70" y="60" width="330" height="20"/>
<text class="s" x="90" y="74">all signal</text>
<text class="s mono" x="408" y="74">1.00</text>
<text class="s mono m" x="62" y="104" text-anchor="end">t = 250</text>
<rect class="bxa" x="70" y="90" width="172" height="20"/>
<rect class="bx" x="242" y="90" width="158" height="20"/>
<text class="s" x="156" y="104" text-anchor="middle">52%</text>
<text class="s" x="321" y="104" text-anchor="middle">48%</text>
<text class="s mono" x="408" y="104">0.52</text>
<text class="s mono m" x="62" y="134" text-anchor="end">t = 500</text>
<rect class="bxa" x="70" y="120" width="26" height="20"/>
<rect class="bx" x="96" y="120" width="304" height="20"/>
<text class="s" x="300" y="134" text-anchor="middle">92% noise</text>
<text class="s mono wa" x="408" y="134">0.08</text>
<text class="s mono m" x="62" y="164" text-anchor="end">t = 750</text>
<rect class="bxa" x="70" y="150" width="2" height="20"/>
<rect class="bx" x="72" y="150" width="328" height="20"/>
<text class="s mono" x="408" y="164">0.003</text>
<text class="s mono m" x="62" y="194" text-anchor="end">t = 1000</text>
<rect class="bx" x="70" y="180" width="330" height="20"/>
<text class="s" x="90" y="194">all noise</text>
<text class="s mono" x="408" y="194">≈ 0</text>
<path class="ln" d="M70,210 H400"/>
<text class="s m" x="70" y="226" text-anchor="middle">0</text>
<text class="s m" x="400" y="226" text-anchor="middle">1</text>
<text class="s m" x="235" y="226" text-anchor="middle">share of variance</text>
</svg>
<figcaption>ᾱₜ is the share of variance carried by the signal. The linear schedule gives the two shares equal weight near t = 260, and by t = 500 the noise owns almost everything.</figcaption>
</figure>

The same algebra gives the posterior the reverse process is trained against:

`q(xₜ₋₁ | xₜ, x₀) = 𝒩(μ̃ₜ(xₜ, x₀), β̃ₜ I)`

`μ̃ₜ = (√ᾱₜ₋₁ βₜ / (1 − ᾱₜ)) x₀ + (√αₜ (1 − ᾱₜ₋₁) / (1 − ᾱₜ)) xₜ`

`β̃ₜ = ((1 − ᾱₜ₋₁) / (1 − ᾱₜ)) βₜ`

These three lines are the whole target of the reverse process.

## The Reverse Process — Learning to Denoise

If each forward step is small, the reverse of the chain is also approximately Gaussian (Anderson 1982, "Reverse-time diffusion equation models"; also Sohl-Dickstein et al. 2015; DDPM §2). So model each reverse step as Gaussian:

`p_θ(xₜ₋₁ | xₜ) = 𝒩(xₜ₋₁; μ_θ(xₜ, t), Σ_θ(xₜ, t))`

DDPM fixed `Σ_θ = σₜ² I`, with `σₜ² = βₜ` or `β̃ₜ` giving similar results, and learned only the mean. Improved DDPM learned the variance as well with a hybrid objective (https://arxiv.org/abs/2102.09672).

The KL term `L_{t−1}` compares two Gaussians, so it is an MSE between their means plus a constant. Many parameterizations give the same mean, and they carry the same information:

1. **Predict x₀**: the network outputs a clean image estimate `x̂₀`.
2. **Predict μ**: the network outputs the posterior mean directly.
3. **Predict ε**: the network outputs the noise `ε̂`, and the mean is
   `μ_θ = (1/√αₜ)(xₜ − (βₜ/√(1 − ᾱₜ)) ε̂)`.

DDPM chose `ε` prediction. The reason is scale: the noise target always has zero mean and unit variance, whatever `t` or image content, so the loss behaves the same at every noise level. Predicting `x₀` gave worse sample quality early in their experiments (DDPM §3.2). Luo's tutorial derives all three and shows they are algebraically the same objective (https://arxiv.org/abs/2208.11970).

Given `ε̂`, one sampling step is:

`xₜ₋₁ = (1/√αₜ)(xₜ − ((1 − αₜ)/√(1 − ᾱₜ)) ε̂) + σₜ z`

The first term is the mean: subtract the predicted noise, rescaled. `σₜ z` is fresh randomness, added only when `t > 1`. That noise is what makes DDPM sampling stochastic and gives different images from different seeds.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Data flow of one reverse step. The noisy input xt goes through the trained network epsilon-theta, which outputs an estimate of the noise. A formula combines xt, the estimate and fresh noise z into the less noisy x t minus 1.">
<defs><marker id="r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="14" width="140" height="30" rx="5"/>
<text class="mono" x="240" y="34" text-anchor="middle">xₜ</text>
<path class="ln" d="M240,44 V64" marker-end="url(#r4a)"/>
<rect class="bxa" x="140" y="64" width="200" height="38" rx="5"/>
<text class="mono" x="240" y="88" text-anchor="middle">ε_θ(xₜ, t)</text>
<path class="ln" d="M240,102 V122" marker-end="url(#r4a)"/>
<rect class="bx" x="200" y="122" width="80" height="28" rx="5"/>
<text class="mono" x="240" y="141" text-anchor="middle">ε̂</text>
<path class="ln" d="M240,150 V170" marker-end="url(#r4a)"/>
<circle class="bx" cx="420" cy="136" r="16"/>
<text class="mono" x="420" y="141" text-anchor="middle">z</text>
<path class="ln" d="M420,152 V170" marker-end="url(#r4a)"/>
<rect class="bxo" x="20" y="170" width="440" height="32" rx="5"/>
<text class="s mono" x="240" y="191" text-anchor="middle">xₜ₋₁ = (1/√αₜ)(xₜ − (βₜ/√(1 − ᾱₜ)) ε̂) + σₜ z</text>
<path class="ln" d="M240,202 V222" marker-end="url(#r4a)"/>
<rect class="bx" x="170" y="222" width="140" height="30" rx="5"/>
<text class="mono" x="240" y="242" text-anchor="middle">xₜ₋₁</text>
<text class="s m" x="20" y="282">σₜ z is added only when t &gt; 1</text>
</svg>
<figcaption>One reverse step: the network predicts the noise, the formula turns that prediction into the mean of the previous state, and z puts the randomness back.</figcaption>
</figure>

## Noise Prediction vs. Score Prediction

The **score** is the gradient of the log density, `s(x) = ∇_x log p(x)`. It points toward higher probability. NCSN trained a network to approximate it at several noise levels and sampled with annealed Langevin dynamics (https://arxiv.org/abs/1907.05600).

For Gaussian diffusion the score and the noise are the same vector up to a scalar:

`s(xₜ) = ∇ log p(xₜ) = −ε / √(1 − ᾱₜ)`.

So `ε`-prediction and score-prediction are two names for one output: flip the sign and divide by `σₜ = √(1 − ᾱₜ)`. A network trained for one can produce the other with one rescaling (Lilian Weng, https://lilianweng.github.io/posts/2021-07-11-diffusion-models/).

Tweedie's formula makes the relation exact and gives a denoiser. For `xₜ = μ + σ ε`, the best estimate of the mean is `μ + σ² ∇ log p`, so

`E[x₀ | xₜ] = (xₜ + (1 − ᾱₜ) s(xₜ)) / √ᾱₜ = (xₜ − √(1 − ᾱₜ) ε) / √ᾱₜ`.

EDM writes the same statement at a general noise level: `∇ log p(x; σ) = (D(x; σ) − x) / σ²`, where `D` is the L2-optimal denoiser (Karras et al. 2022, https://arxiv.org/abs/2206.00364, Eq. 2). It is a 1950s statistics result (Tweedie; see Efron 2011, "Tweedie's formula and selection bias") that the diffusion field rediscovered.

Why keep both views:

- **Noise view**: simplest loss, unit-variance target, what implementations actually do.
- **Score view**: connects diffusion to SDEs and ODEs. Song et al. 2021 derive the reverse-time SDE
  `dx = [f(x,t) − g(t)² ∇ log pₜ(x)] dt + g(t) dw̄`
  and the **probability flow ODE**
  `dx = [f(x,t) − ½ g(t)² ∇ log pₜ(x)] dt`,
  which share the same marginals. The ODE gives exact likelihoods and deterministic sampling. DDIM's deterministic sampler is the `η = 0` case of a family that includes DDPM at `η = 1` (https://arxiv.org/abs/2010.02502).

The objective underneath both is **denoising score matching** (Vincent 2011, "A Connection Between Score Matching and Denoising Autoencoders"): regress `s_θ(xₜ)` on `∇ log q(xₜ | x₀) = −ε/√(1 − ᾱₜ)`. DDPM's `L_simple` is this loss with a particular weighting dropped.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two bell curves. On the left, at t equals 100, the curve is narrow and the score arrow on its slope is long and steep. On the right, at t equals 500, the curve is wide and the score arrow is short and shallow. A formula below gives the score and the denoised estimate.">
<defs><marker id="r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="r5o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">t = 100: little noise</text>
<path class="ln" d="M20,160 H220"/>
<path class="la" d="M30,160 C 70,160 75,60 120,60 C 165,60 170,160 210,160"/>
<circle class="fa" cx="152" cy="115" r="3.5"/>
<path class="la" d="M152,115 L132,85" marker-end="url(#r5a)"/>
<text class="s ac" x="160" y="98">s: steep</text>
<text class="h" x="250" y="22">t = 500: lots of noise</text>
<path class="ln" d="M250,160 H450"/>
<path class="lo" d="M260,160 C 300,160 305,110 350,110 C 395,110 400,160 440,160"/>
<circle class="fo" cx="385" cy="135" r="3.5"/>
<path class="lo" d="M385,135 L369,122" marker-end="url(#r5o)"/>
<text class="s ok" x="392" y="128">s: shallow</text>
<rect class="bx" x="20" y="185" width="440" height="30" rx="5"/>
<text class="s mono" x="240" y="204" text-anchor="middle">s = −ε/√(1−ᾱₜ)   ·   x̂₀ = (xₜ − √(1−ᾱₜ) ε)/√ᾱₜ</text>
<text class="s m" x="20" y="240">sharp peak → large score · flat peak → small score</text>
</svg>
<figcaption>The score is the slope of the log density: steep near the data, shallow far from it. A network that predicts ε gives both ε and s by rescaling.</figcaption>
</figure>

## The Training Loop

DDPM Algorithm 1:

```text
repeat
  x₀ ~ q(x₀)
  t ~ Uniform({1, …, T})
  ε ~ 𝒩(0, I)
  take a gradient step on ‖ε − ε_θ(√ᾱₜ x₀ + √(1 − ᾱₜ) ε, t)‖²
until converged
```

In PyTorch:

```python
import torch, torch.nn.functional as F

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
abar = torch.cumprod(alphas, dim=0)

def train_step(model, x0, opt):
    t = torch.randint(0, T, (x0.shape[0],), device=x0.device)
    eps = torch.randn_like(x0)
    ab = abar[t].view(-1, *([1] * (x0.ndim - 1)))
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    loss = F.mse_loss(model(xt, t), eps)
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()
```

Things worth knowing:

- The network takes `xₜ` and `t`. The timestep goes through a sinusoidal embedding, so shared weights can act differently at heavy noise and at fine detail.
- `t` is drawn uniformly per example, so every batch sees many noise levels.
- The target is the noise we drew ourselves, so this is supervised regression, not a bound estimate.
- DDPM's hyperparameters: Adam, learning rate `2 × 10⁻⁴` (`2 × 10⁻⁵` for 256×256), batch 128 on CIFAR-10, EMA decay 0.9999.
- `L_simple` drops the bound's weight `βₜ² / (2 σₜ² αₜ (1 − ᾱₜ))`. That weight is largest when `1 − ᾱₜ` is small, so the bound cares most about barely-noisy steps. Spreading the weight evenly improved FID and worsened likelihood, which is why later work (VDM, iDDPM) went back to weighted objectives for density modeling (https://arxiv.org/abs/2107.00630).

Sampling is Algorithm 2:

```text
x_T ~ 𝒩(0, I)
for t = T, …, 1:
  z ~ 𝒩(0, I) if t > 1 else z = 0
  xₜ₋₁ = (1/√αₜ)(xₜ − ((1 − αₜ)/√(1 − ᾱₜ)) ε_θ(xₜ, t)) + σₜ z
return x₀
```

That is `T` sequential network passes per image: slow, but each one is cheap. DDIM reuses the same trained network with a deterministic, non-Markovian sampler and gets comparable quality in 50–100 steps, 10× to 50× faster in wall-clock time (https://arxiv.org/abs/2010.02502).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two loops. The training loop draws an image, a time and noise, builds xt in one line, runs the network, and takes a gradient step on the difference between the predicted and true noise. The sampling loop starts from pure noise and repeats the network step a thousand times to reach an image.">
<defs><marker id="r6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="24">Train: one step</text>
<rect class="bx" x="10" y="40" width="76" height="44" rx="5"/>
<text class="s mono" x="48" y="67" text-anchor="middle">x₀, t, ε</text>
<rect class="bxa" x="106" y="40" width="140" height="44" rx="5"/>
<text class="s mono" x="176" y="57" text-anchor="middle">xₜ = √ᾱₜ x₀</text>
<text class="s mono" x="176" y="73" text-anchor="middle">+ √(1−ᾱₜ) ε</text>
<rect class="bxa" x="266" y="40" width="90" height="44" rx="5"/>
<text class="s mono" x="311" y="67" text-anchor="middle">ε_θ(xₜ, t)</text>
<rect class="bx" x="376" y="40" width="94" height="44" rx="5"/>
<text class="s mono" x="423" y="67" text-anchor="middle">MSE → step</text>
<path class="ln" d="M86,62 H106" marker-end="url(#r6a)"/>
<path class="ln" d="M246,62 H266" marker-end="url(#r6a)"/>
<path class="ln" d="M356,62 H376" marker-end="url(#r6a)"/>
<path class="ln dash" d="M423,84 V110 H48 V84" marker-end="url(#r6a)"/>
<text class="s m" x="235" y="104" text-anchor="middle">repeat</text>
<text class="h" x="10" y="150">Sample: T passes</text>
<rect class="bx" x="10" y="170" width="100" height="44" rx="5"/>
<text class="s mono" x="60" y="197" text-anchor="middle">x_T ~ N(0,I)</text>
<rect class="bxa" x="130" y="170" width="110" height="44" rx="5"/>
<text class="s mono" x="185" y="197" text-anchor="middle">ε_θ(xₜ, t)</text>
<rect class="bxa" x="260" y="170" width="150" height="44" rx="5"/>
<text class="s mono" x="335" y="187" text-anchor="middle">xₜ₋₁ = mean</text>
<text class="s mono" x="335" y="203" text-anchor="middle">+ σₜ z</text>
<rect class="bx" x="430" y="170" width="40" height="44" rx="5"/>
<text class="s mono" x="450" y="197" text-anchor="middle">x₀</text>
<path class="ln" d="M110,192 H130" marker-end="url(#r6a)"/>
<path class="ln" d="M240,192 H260" marker-end="url(#r6a)"/>
<path class="ln" d="M410,192 H430" marker-end="url(#r6a)"/>
<path class="ln dash" d="M335,214 V240 H185 V214" marker-end="url(#r6a)"/>
<text class="s m" x="260" y="258" text-anchor="middle">t ← t − 1, repeat T times</text>
<text class="s m" x="10" y="286">DDIM reuses the same network in 50–100 steps.</text>
</svg>
<figcaption>Training is one supervised regression step; sampling is the same network applied a thousand times in sequence. The shortcut xₜ = √ᾱₜ x₀ + √(1−ᾱₜ) ε is what makes the training step O(1) in t.</figcaption>
</figure>

## Where the numbers land

- `T = 1000`, `β` from `10⁻⁴` to `0.02` (linear) gives `ᾱ_T ≈ 4 × 10⁻⁵`: about 0.6% of the signal's standard deviation survives.
- `ᾱ = 0.5` (half the variance from signal) happens at `t ≈ 260` for the linear schedule and `t ≈ 497` for the cosine schedule.
- At `t = 500` on the linear schedule, `ᾱ ≈ 0.078`, so `√ᾱ ≈ 0.28` and `√(1 − ᾱ) ≈ 0.96`: almost all of the visible variation is noise.
- Score and noise differ by `1/√(1 − ᾱₜ)`: 1.4 at `t = 260`, 1.04 at `t = 500`. The noise-to-signal ratio `√(1 − ᾱ)/√ᾱ` is what grows: 1.0 at `t = 260`, 3.4 at `t = 500`.

## Sources

- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. https://arxiv.org/abs/2006.11239
- Sohl-Dickstein, Weiss, Maheswaranathan, Ganguli. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics.* ICML 2015. https://arxiv.org/abs/1503.03585
- Song, Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS 2019. https://arxiv.org/abs/1907.05600
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. https://arxiv.org/abs/2010.02502
- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021. https://arxiv.org/abs/2011.13456
- Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* 2021. https://arxiv.org/abs/2102.09672
- Kingma, Salimans, Poole, Ho. *Variational Diffusion Models.* NeurIPS 2021. https://arxiv.org/abs/2107.00630
- Karras, Aittala, Aila, Laine. *Elucidating the Design Space of Diffusion-Based Generative Models.* NeurIPS 2022. https://arxiv.org/abs/2206.00364
- Luo. *Understanding Diffusion Models: A Unified Perspective.* 2022. https://arxiv.org/abs/2208.11970
- Vincent. *A Connection Between Score Matching and Denoising Autoencoders.* Neural Computation, 2011.
- Efron. *Tweedie's Formula and Selection Bias.* JASA, 2011.
- Weng. *What are Diffusion Models?* 2021. https://lilianweng.github.io/posts/2021-07-11-diffusion-models/
- Rogge, Rasul. *The Annotated Diffusion Model.* Hugging Face, 2022. https://huggingface.co/blog/annotated-diffusion
- Song. *Generative Modeling by Estimating Gradients of the Data Distribution* (blog). https://yang-song.net/blog/2021/score/
- Croitoru, Hondru, Ionescu, Shah. *Diffusion Models in Vision: A Survey.* TPAMI 2023. https://arxiv.org/abs/2209.04747
- BackpropBytes long reads: `content/book/ch14/02-diffusion-models.md`, `content/book/ch14/03-modern-breakthroughs-in-generative-ai.md`
