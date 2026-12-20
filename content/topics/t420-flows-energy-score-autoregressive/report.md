# 420 — Flows, Energy & Score Models, Autoregressive

**Part:** 11 Retrieval, Search & Generative Models > Generative Model Families & Their Evaluation

**Status:** research notes, primary sources cited at the end

## Idea

Four families sit between VAEs/GANs and modern diffusion: normalizing flows, energy-based and score models, Poisson flows, and autoregressive models. Each one buys a different property with a different currency.

- Flows: an invertible map. You get **exact likelihood** and one-pass sampling, but the architecture must stay bijective and same-dimensional.
- Energy/score models: an unnormalized density. You get the most flexible model class, but sampling is iterative MCMC and the partition function never goes away.
- Poisson flows: a physics-inspired continuous flow. You get a direct transport path from noise to data, at the cost of an extra dimension and a field-estimation problem.
- Autoregressive models: the chain rule. You get **exact likelihood** for free and can train in parallel, but sampling is serial and slow.

The through-line is the score, ∇ₓ log p(x). It is the gradient of an energy, the quantity that lets a model dodge Z, the drift that Langevin dynamics follows, and the field that a diffusion SDE integrates. Flows and autoregressive models are the two ways to get an exact likelihood without ever needing a score; score matching is the bridge from unnormalized density to usable samples.

## The four bargains at a glance

| Family | Density it gives you | How it samples | Exact likelihood? | Main bill |
|---|---|---|---|---|
| Normalizing flow | exact, change of variables | one forward/inverse pass | yes | invertible, same dim |
| Energy-based / score | unnormalized `exp(-E(x))` | iterative Langevin / MCMC | no (Z intractable) | slow, unstable |
| Poisson flow | continuous ODE transport | ODE from a hemisphere | via trace | extra dim, solver steps |
| Autoregressive | exact, chain rule | one element at a time | yes | serial sampling |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A map of generative families. Explicit densities split into autoregressive models, which factor p(x) by the chain rule, and flows, which map noise through invertible f. Score and energy models are unnormalized; their score is the gradient of log p and leads to Langevin and diffusion. Implicit models such as GANs give samples only.">
<defs><marker id="r420f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">How each family represents p(x)</text>
<rect class="bxa" x="20" y="40" width="140" height="44" rx="6"/><text x="90" y="67" text-anchor="middle">explicit density</text>
<rect class="bxa" x="170" y="40" width="140" height="44" rx="6"/><text x="240" y="67" text-anchor="middle">score / energy</text>
<rect class="bx" x="320" y="40" width="140" height="44" rx="6"/><text x="390" y="67" text-anchor="middle">implicit</text>
<rect class="bx" x="20" y="110" width="140" height="36" rx="5"/><text class="s mono" x="90" y="133" text-anchor="middle">AR: Π p(x_i|x_&lt;i)</text>
<rect class="bx" x="20" y="156" width="140" height="36" rx="5"/><text class="s mono" x="90" y="179" text-anchor="middle">flow: x = f(z)</text>
<rect class="bx" x="170" y="110" width="140" height="36" rx="5"/><text class="s mono" x="240" y="133" text-anchor="middle">EBM: exp(−E)/Z</text>
<rect class="bx" x="170" y="156" width="140" height="36" rx="5"/><text class="s mono" x="240" y="179" text-anchor="middle">score: ∇ log p</text>
<rect class="bx" x="320" y="110" width="140" height="36" rx="5"/><text class="s mono" x="390" y="133" text-anchor="middle">GAN: x = G(z)</text>
<path class="ln" d="M90,84 V108" marker-end="url(#r420f1)"/>
<path class="ln" d="M90,192 V218" marker-end="url(#r420f1)"/>
<path class="ln" d="M240,192 V218" marker-end="url(#r420f1)"/>
<path class="ln dash" d="M390,146 V216" marker-end="url(#r420f1)"/>
<rect class="bxo" x="20" y="220" width="140" height="40" rx="5"/><text class="s" x="90" y="245" text-anchor="middle">Neural ODE → CNF</text>
<rect class="bxo" x="170" y="220" width="140" height="40" rx="5"/><text class="s" x="240" y="245" text-anchor="middle">Langevin → SDE</text>
<rect class="bx" x="320" y="220" width="140" height="40" rx="5"/><text class="s m" x="390" y="245" text-anchor="middle">samples only</text>
<text class="s ok" x="20" y="284">exact: AR, flows</text>
<text class="s ac" x="170" y="284">Z-free: score</text>
<text class="s m" x="320" y="284">no density</text>
</svg>
<figcaption>Every family is a different answer to "how do I represent p(x)?"; the arrows are the bridges that later became diffusion and flow matching.</figcaption>
</figure>

## 1. Normalizing flows: invertible transformations

### Change of variables is the whole model

A flow starts from a simple base distribution, usually `z ~ N(0, I)`, and applies an invertible, differentiable map `x = f(z)`. Because the map is bijective, you can compute both directions: noise to data for generation, data to noise for density evaluation. The density follows from the change-of-variables formula:

```text
p_x(x) = p_z(f⁻¹(x)) · |det ∂f⁻¹/∂x|
log p_x(x) = log p_z(z) − log |det ∂f/∂z|
```

Training is plain maximum likelihood: minimize `−log p_x(x)`. There is no adversary, no ELBO, no partition function. Every number the model reports is an exact log-likelihood up to floating point.

The obstacle is the Jacobian determinant. For a `d`-dimensional map the Jacobian is `d × d`, and a naive determinant is `O(d³)` per layer. At `d = 784` (MNIST) or `d = 196,608` (256×256 RGB) that is hopeless. Flows exist because people found layer designs whose Jacobian determinant is cheap.

### Coupling layers make the Jacobian triangular

NICE (Dinh et al., 2014) introduced additive coupling. Split the input into `x_a` and `x_b`, copy `x_a`, and shift `x_b` by a function of `x_a`:

```text
y_a = x_a
y_b = x_b + m(x_a)
```

RealNVP (Dinh et al., 2016) made it affine, adding a scale:

```text
y_a = x_a
y_b = x_b ⊙ exp(s(x_a)) + t(x_a)
```

The inverse is as cheap as the forward pass: `x_a = y_a`, `x_b = (y_b − t(y_a)) ⊙ exp(−s(y_a))`. The `s` and `t` networks can be arbitrary, because they only ever see the untouched half.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A coupling layer: x_a passes through unchanged to y_a and also drives two networks s and t; x_b is scaled by exp(s) and shifted by t to make y_b. The Jacobian is block triangular with an identity block and a diagonal exp(s) block, so its log-determinant is just the sum of s(x_a).">
<defs><marker id="r420a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r420a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Coupling layer: invertible by construction</text>
<rect class="bxa" x="20" y="40" width="90" height="32" rx="5"/><text class="mono" x="65" y="61" text-anchor="middle">x_a</text>
<rect class="bx" x="20" y="140" width="90" height="32" rx="5"/><text class="mono" x="65" y="161" text-anchor="middle">x_b</text>
<rect class="bxo" x="370" y="40" width="90" height="32" rx="5"/><text class="mono" x="415" y="61" text-anchor="middle">y_a</text>
<rect class="bxo" x="370" y="140" width="90" height="32" rx="5"/><text class="mono" x="415" y="161" text-anchor="middle">y_b</text>
<path class="ln" d="M110,56 H368" marker-end="url(#r420a1)"/>
<text class="s m" x="240" y="48" text-anchor="middle">copied unchanged</text>
<path class="la" d="M110,56 H130 V98 H158" marker-end="url(#r420a2)"/>
<rect class="bxa" x="160" y="84" width="150" height="30" rx="5"/><text class="s mono" x="235" y="104" text-anchor="middle">s(x_a), t(x_a)</text>
<path class="la" d="M235,114 V138" marker-end="url(#r420a2)"/>
<path class="ln" d="M110,156 H188" marker-end="url(#r420a1)"/>
<rect class="bxa" x="190" y="140" width="150" height="32" rx="5"/><text class="mono" x="265" y="161" text-anchor="middle">x_b ⊙ exp(s) + t</text>
<path class="ln" d="M340,156 H368" marker-end="url(#r420a1)"/>
<text class="h" x="20" y="216">Jacobian ∂y/∂x</text>
<rect class="bx" x="40" y="228" width="90" height="36"/><text x="85" y="251" text-anchor="middle">I</text>
<rect class="bx" x="130" y="228" width="90" height="36"/><text x="175" y="251" text-anchor="middle">0</text>
<rect class="bx" x="40" y="264" width="90" height="36"/><text class="s" x="85" y="287" text-anchor="middle">∂y_b/∂x_a</text>
<rect class="bxa" x="130" y="264" width="90" height="36"/><text class="s" x="175" y="287" text-anchor="middle">diag(exp s)</text>
<text class="s" x="240" y="248">det = product of diagonal</text>
<text class="s ac" x="240" y="270">log |det J| = Σ s(x_a)</text>
<text class="s m" x="240" y="292">inverse: swap, negate s</text>
</svg>
<figcaption>Half the input is copied, so the Jacobian has a zero block and its log-determinant is just the sum of the scale outputs.</figcaption>
</figure>

The Jacobian of a coupling layer is block triangular:

```text
J = [ I        0      ]
    [ ∂y_b/∂x_a  diag(exp s) ]
det J = exp(Σ s)   →   log |det J| = Σ s
```

No `O(d³)` work, no matrix factorization. Stack many coupling layers, alternate which half is transformed, and the total log-determinant is the sum of per-layer sums.

### Glow and the engineering of invertibility

Glow (Kingma and Dhariwal, 2018) added two pieces that made flows competitive on images. **ActNorm** is a per-channel scale and bias initialized so the first batch has zero mean and unit variance; it plays the role of batch normalization but is invertible and batch-independent. The **invertible 1×1 convolution** generalizes a channel permutation to a learned linear mixing: for a `h × w × c` tensor, the log-determinant is `h · w · log |det W|`. A permutation is the special case where `W` is a permutation matrix.

The result was a flow that could synthesize and manipulate large images while still being trained by exact likelihood. That is the point of flows: the same objective that gives you samples also gives you a calibrated density and exact latent inference.

### Autoregressive flows: MAF and IAF

There is a second way to get a triangular Jacobian: make each output depend only on earlier inputs. This is the autoregressive flow. For `x_i = f(x_<i)`, the Jacobian is lower triangular, so

```text
log |det J| = Σ_i log f'(x_i)
```

Masked autoregressive flow (MAF) uses this for density estimation: one forward pass evaluates `p(x)` exactly, but sampling requires inverting the autoregressive map, which is sequential. Inverse autoregressive flow (IAF) runs the map in the other direction: sampling is fast and parallel, while density evaluation needs the inverse. It is exactly the same tradeoff as autoregressive models versus VAEs, which is why MAF/IAF show up in variational inference as a flexible posterior.

### What flows cost

- **Same dimension.** Invertibility forbids a bottleneck, so a flow cannot compress like a VAE. Every layer is `d → d`.
- **Architecture constraints.** Each layer must be bijective and have a cheap determinant; coupling, 1×1 convolutions and autoregressive transforms are the main options.
- **Likelihood in pixel space is not sample quality.** A flow can assign high likelihood to imperceptible high-frequency noise and mediocre likelihood to a good-looking image. This is the likelihood trap, covered in topic 421.
- **Where flows still win.** Exact density estimation, anomaly detection, lossless compression, exact latent inference, tabular data, and as the mathematical skeleton of continuous normalizing flows and diffusion's probability-flow ODE.

## 2. Neural ODEs for generation

### Depth as time

A residual network computes `h_{l+1} = h_l + f(h_l)`. Shrink the step and the layer index becomes a continuous time variable:

```text
dh/dt = f(h(t), t, θ)
h(T) = h(0) + ∫₀ᵀ f(h(t), t, θ) dt
```

Chen et al. (2018) call this a neural ODE. The forward pass is an ODE solve, typically with an adaptive Runge–Kutta solver such as `dopri5`. Depth is no longer a fixed integer: the solver chooses how many function evaluations to spend based on the error tolerance you set. You can trade accuracy for speed at inference time.

The map is invertible by integrating backward from `T` to `0`, provided `f` is well-behaved (Lipschitz) so trajectories do not cross. That makes a neural ODE a natural continuous normalizing flow (CNF).

### The instantaneous change of variables

The density along a trajectory changes continuously. For a small step `ε`:

```text
h(t + ε) = h(t) + ε f(h(t), t)
log p(h(t+ε)) = log p(h(t)) − log |det(I + ε ∂f/∂h)|
```

Using `log det(I + ε J) = ε tr(J) + O(ε²)` and taking `ε → 0`:

```text
d log p(h(t))/dt = − tr(∂f/∂h(t))
log p(h(T)) = log p(h(0)) − ∫₀ᵀ tr(∂f/∂h(t)) dt
```

The cost is now a **trace**, not a determinant. A trace costs `d` vector–Jacobian products, or one matrix-free estimate, instead of an `O(d³)` factorization. It also means `f` need not have any special structure: the Jacobian can be dense and free-form.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: a stack of layers moves the hidden state in discrete jumps. Right: a neural ODE moves it along one smooth path from t=0 to t=T. The log-density changes along the path by minus the integral of the Jacobian trace, which a Hutchinson estimator computes without forming the Jacobian.">
<defs><marker id="r420b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r420b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Layers: discrete jumps</text>
<path class="ln" d="M30,200 H210 M30,200 V40"/>
<path class="la" d="M50,186 L95,150 L140,132 L185,78"/>
<circle class="fa" cx="50" cy="186" r="4"/><circle class="fa" cx="95" cy="150" r="4"/><circle class="fa" cx="140" cy="132" r="4"/><circle class="fa" cx="185" cy="78" r="4"/>
<text class="s" x="58" y="182">h₀</text><text class="s" x="100" y="168">h₁</text><text class="s" x="146" y="150">h₂</text><text class="s" x="194" y="74">h₃</text>
<text class="s m" x="120" y="218" text-anchor="middle">layer index</text>
<line class="gr" x1="240" y1="10" x2="240" y2="220"/>
<text class="h" x="260" y="22">Neural ODE: one smooth path</text>
<path class="ln" d="M270,200 H450 M270,200 V40"/>
<path class="lo" d="M290,186 C340,160 390,110 430,56"/>
<circle class="fo" cx="290" cy="186" r="4"/><circle class="fo" cx="330" cy="166" r="3"/><circle class="fo" cx="366" cy="142" r="3"/><circle class="fo" cx="398" cy="108" r="3"/><circle class="fo" cx="430" cy="56" r="4"/>
<text class="s m" x="290" y="218" text-anchor="middle">t = 0</text>
<text class="s m" x="430" y="218" text-anchor="middle">t = T</text>
<text class="s mono" x="20" y="246">h₁ = f(h₀), h₂ = f(h₁), …</text>
<text class="s mono" x="260" y="246">dh/dt = f(h(t), t, θ)</text>
<text class="s ac" x="20" y="268">log p(h(T)) = log p(h(0)) − ∫ tr(∂f/∂h) dt</text>
</svg>
<figcaption>A neural ODE replaces a stack of jumps with one smooth trajectory; dots mark where the solver evaluates f.</figcaption>
</figure>

### FFJORD: Hutchinson makes it scalable

Computing the trace exactly needs `d` backprops. FFJORD (Grathwohl et al., 2018) uses Hutchinson's estimator:

```text
tr(J) = E_ε[ εᵀ J ε ],  ε ~ N(0, I) or Rademacher
```

`εᵀ J ε` is a vector–Jacobian product, available in one backward pass without ever materializing `J`. The estimate is unbiased, so the log-likelihood is unbiased too, and the variance is small enough in practice. FFJORD reported state-of-the-art results among exact-likelihood models with efficient sampling, while allowing unrestricted network architectures. That is the CNF payoff: no coupling masks, no invertible convolutions, just any smooth `f`.

### The costs and the bridge to diffusion

- **Solver cost.** Samples and likelihoods require many function evaluations; stiff dynamics need small steps. The number of evaluations is data- and tolerance-dependent.
- **Memory.** The adjoint method backpropagates through the ODE by solving an augmented ODE backward, so memory stays constant in the number of solver steps instead of storing every intermediate state.
- **Numerical invertibility.** The flow is invertible in exact arithmetic; a finite-tolerance solver introduces error. Reconstruction is approximate.
- **The bridge.** Song et al. (2021) derived the probability-flow ODE of a diffusion process: a deterministic ODE that samples from the same distribution as the reverse-time SDE and enables exact likelihood computation. That ODE is a continuous normalizing flow. So the neural-ODE line and the score/diffusion line meet: a diffusion model is a CNF whose vector field is built from the score. Flow matching later made training such ODEs simulation-free, which is the next section of the curriculum (topic 424).

## 3. Energy-based models: the landscape view

### Energy, partition function, landscape

An energy-based model (EBM) assigns a scalar energy `E_θ(x)` to every input and defines

```text
p_θ(x) = exp(−E_θ(x)) / Z(θ),   Z(θ) = ∫ exp(−E_θ(x)) dx
```

This is the Boltzmann–Gibbs form at temperature 1. Low energy means likely, high energy means unlikely. The partition function `Z` is the normalizer, and for images it is an integral over `ℝ^784` or `ℝ^196608`: impossible to compute exactly and hard to approximate.

The landscape picture is the useful mental model. Data lie in deep valleys. Unlikely inputs sit on peaks. A multimodal dataset is a landscape with several valleys. Training lowers the energy under data and raises it elsewhere. Sampling means finding the valleys.

Unlike a flow or an autoregressive model, an EBM puts no constraint on `E_θ`: it can be any neural network, with no invertibility, no triangular structure, no latent variable, no generator. That flexibility is the reason the family keeps returning.

### How an EBM learns

Maximum likelihood gives

```text
∇_θ log p_θ(x) = −∇_θ E_θ(x) + E_{p_θ(x')}[∇_θ E_θ(x')]
```

The first term pushes energy down on real data (the positive phase). The second pushes energy up on samples from the model (the negative phase). The second term is the problem: it needs samples from `p_θ`, which needs `Z`.

Practical answers:

- **MCMC sampling**: run Langevin or Hamiltonian dynamics on `−E` to produce approximate negatives.
- **Contrastive divergence** (Hinton, 2002): start chains at data and run only a few steps; cheap but biased.
- **Persistent chains** (Tieleman, 2008): keep chains alive across parameter updates so they stay near the model distribution.
- **Replay buffers** (Du and Mordatch, 2019): store past samples, initialize half the batch from the buffer, add entropy regularization to avoid mode collapse.
- **Score matching**: learn `−∇E` directly, sidestepping `Z` entirely (next section).

### Sampling is the hard part

Langevin dynamics turns the energy gradient into a sampler:

```text
x_{k+1} = x_k − (ε/2) ∇E(x_k) + √ε · η_k,   η_k ~ N(0, I)
```

In the limit `ε → 0` and with enough steps, the chain converges to `exp(−E)`. In practice you get a biased sample: step size too large overshoots, too small mixes slowly, and multimodal landscapes trap the chain in one valley. Training with short chains teaches the model to match the short-chain distribution rather than the true one, which is the classic EBM pathology.

The landscape view also connects EBMs to older and newer ideas: Hopfield networks store memories as energy minima, Boltzmann machines are EBMs with latent units trained by contrastive divergence, reward models in RLHF are scalar energy functions, and diffusion models are trained by denoising score matching, which learns the energy gradient at many noise levels.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A one-dimensional energy landscape with two valleys where data lives and a peak between them. A sample starts high on the left as noise and takes noisy Langevin steps down into the first valley.">
<defs><marker id="r420c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Energy landscape E(x): low = likely</text>
<path class="ln" d="M30,90 C70,90 80,200 120,200 C160,200 180,90 220,90 C260,90 290,210 330,210 C370,210 390,80 450,80"/>
<text class="s ok" x="120" y="224" text-anchor="middle">data valley</text>
<text class="s ok" x="330" y="234" text-anchor="middle">data valley</text>
<text class="s wa" x="220" y="78" text-anchor="middle">peak: unlikely</text>
<path class="la dash" d="M35,94 L50,106 L65,136 L80,166 L95,186 L112,198" marker-end="url(#r420c1)"/>
<circle class="fa" cx="35" cy="94" r="5"/><circle class="fa" cx="50" cy="106" r="3"/><circle class="fa" cx="65" cy="136" r="3"/><circle class="fa" cx="80" cy="166" r="3"/><circle class="fa" cx="95" cy="186" r="3"/>
<text class="s mono ac" x="20" y="258">x ← x − (ε/2)·∇E(x) + √ε·η</text>
<text class="s m" x="20" y="278">∇E is the slope; η is fresh noise each step</text>
</svg>
<figcaption>Langevin steps roll downhill on the energy surface, and the noise lets the sample escape shallow dips.</figcaption>
</figure>

## 4. Score matching and Langevin dynamics

### Score matching removes Z

The score is the gradient of the log-density with respect to the input:

```text
s(x) = ∇ₓ log p(x) = −∇ₓ E(x)
```

The partition function is constant in `x`, so `∇ₓ log Z = 0`: the score does not depend on `Z` at all. Matching the model's score to the data's score therefore avoids the normalizer entirely. Hyvärinen (2005) made this practical. The naive objective

```text
J(θ) = ½ E_{p_data}[ ||s_θ(x) − ∇ log p_data(x)||² ]
```

still contains the unknown data score. Integration by parts removes it:

```text
J(θ) = E_{p_data}[ ½ ||s_θ(x)||² + tr(∂s_θ/∂x) ] + const
```

Now only the model appears: its output and the trace of its Jacobian. The data enters as a sample average. The price is a Hessian trace, which is why later work introduced sliced score matching (random projections) and denoising score matching.

### Denoising score matching

Vincent (2011) showed you can avoid the trace by adding noise. Corrupt `x` with Gaussian noise, `x̃ = x + σ ε`, and regress the model's score on the score of the corruption kernel:

```text
∇_{x̃} log q_σ(x̃ | x) = (x − x̃)/σ² = −ε/σ
```

The denoising objective `E[ ½ ||s_θ(x̃) − ∇ log q_σ(x̃|x)||² ]` has the same minimizer as explicit score matching on the noise-smoothed distribution `q_σ`, up to a constant. In words: predict the noise, scaled by `1/σ`. This is exactly the noise-prediction target of diffusion models, where `ε_θ(x_t, t) ≈ −σ_t s(x_t)`. Denoising score matching is the mathematical identity that makes DDPM training work.

### Langevin dynamics

Given the score, generate by following it with noise:

```text
x_{k+1} = x_k + (ε/2) s(x_k) + √ε · η_k
```

This is the Euler–Maruyama discretization of the Langevin SDE `dx = ½ s(x) dt + dw`, whose stationary distribution is `p(x)`. Welling and Teh (2011) brought the same update into Bayesian learning as stochastic gradient Langevin dynamics (SGLD), where the score is the gradient of the log-posterior.

### The manifold problem and annealed Langevin

Two failures show up in high dimensions:

1. **The data lies on a low-dimensional manifold.** Off the manifold `p(x) = 0`, the score is undefined or explosive, and Langevin has no gradient to follow.
2. **Low-density regions dominate the volume.** Starting from noise, the chain spends most of its time in regions with almost no data, so the score is poorly estimated exactly where it matters.

Song and Ermon (2019) fixed both by using a ladder of noise levels `σ₁ > σ₂ > … > σ_L`. A noise-conditioned score network is trained with denoising score matching at every level. Sampling runs annealed Langevin: start at the largest noise (which fills the manifold and gives a smooth score), then decrease the noise and the step size, using each level's score as the initialization for the next. Their NCSN produced samples comparable to GANs on MNIST, CelebA and CIFAR-10, with a CIFAR-10 inception score of 8.87, and required no adversarial training and no sampling during training.

### From score to SDE

Song et al. (2021) generalized the noise ladder to a continuous time variable. A forward SDE

```text
dx = f(x, t) dt + g(t) dw
```

turns data into noise. The reverse-time SDE

```text
dx = [ f(x, t) − g(t)² ∇ₓ log p_t(x) ] dt + g(t) dw̄
```

turns noise back into data, and it depends only on the time-dependent score. Every diffusion variant (DDPM, NCSN, VP/VE) is a choice of `f` and `g`. The same paper derived the probability-flow ODE

```text
dx = [ f(x, t) − ½ g(t)² ∇ₓ log p_t(x) ] dt
```

which has the same marginals as the SDE but is deterministic and gives exact likelihoods. With a predictor–corrector sampler they reached CIFAR-10 inception score 9.89, FID 2.20 and 2.99 bits/dim, and generated 1024×1024 images.

The conceptual chain is now complete: energy defines a landscape, score is its slope, score matching learns the slope without `Z`, Langevin follows the slope, multiple noise levels make it work in high dimensions, and the SDE limit is diffusion.

## 5. Poisson flow generative models

PFGM (Xu et al., 2022) takes the same score/field idea but replaces thermodynamic noise with electrostatics.

The construction:

- Embed the data in `d+1` dimensions, with the data on the hyperplane `z = 0`.
- Treat each training point as an electric charge on that plane.
- The potential `φ` solves the Poisson equation `∇²φ = −ρ`, and the field is `E = −∇φ`.
- Charges flow upward along field lines. The paper proves that as the radius `r → ∞`, their distribution on the hemisphere becomes uniform.
- Therefore the reverse map is: start uniform on a large hemisphere, integrate the ODE backward along `−E`, and land on the data plane at `z = 0`.

The `z` coordinate provides a natural "time" for the ODE and a stopping criterion: when `z` reaches zero, the sample is on the data manifold. A neural network learns the normalized field in the augmented space, which is a score-like quantity and is trained with a score-matching-style objective.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Poisson flow: training points are charges on the flat data plane z=0. Starting points are uniform on a big hemisphere above it. Electric field lines run from the hemisphere down toward where the charges are dense, and generation follows the backward ODE until z reaches zero.">
<defs><marker id="r420d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Poisson flow: charges in d+1 dimensions</text>
<path class="ln dash" d="M40,220 A200,200 0 0 1 440,220"/>
<path class="ln" d="M30,220 H450"/>
<text class="s ac" x="20" y="44">start: hemisphere</text>
<circle class="fa" cx="100" cy="77" r="4"/><circle class="fa" cx="160" cy="37" r="4"/><circle class="fa" cx="240" cy="20" r="4"/><circle class="fa" cx="320" cy="37" r="4"/><circle class="fa" cx="380" cy="77" r="4"/>
<path class="la" d="M100,77 Q90,160 124,214" marker-end="url(#r420d1)"/>
<path class="la" d="M160,37 Q150,150 132,214" marker-end="url(#r420d1)"/>
<path class="la" d="M240,20 Q200,150 136,214" marker-end="url(#r420d1)"/>
<path class="la" d="M320,37 Q330,150 334,214" marker-end="url(#r420d1)"/>
<path class="la" d="M380,77 Q390,160 342,214" marker-end="url(#r420d1)"/>
<circle class="fo" cx="120" cy="220" r="4"/><circle class="fo" cx="128" cy="220" r="4"/><circle class="fo" cx="136" cy="220" r="4"/>
<circle class="fo" cx="330" cy="220" r="4"/><circle class="fo" cx="338" cy="220" r="4"/><circle class="fo" cx="346" cy="220" r="4"/>
<text class="s m" x="240" y="240" text-anchor="middle">data plane z = 0</text>
<text class="s ok" x="20" y="262">charges = training points</text>
<text class="s mono" x="20" y="282">E = −∇φ,  ∇²φ = −ρ</text>
<text class="s m" x="300" y="282">sample when z → 0</text>
</svg>
<figcaption>Generation starts on a far hemisphere and rides the field lines down to where training points are dense; the extra z dimension tells the ODE when to stop.</figcaption>
</figure>

Reported results (from the paper's abstract): CIFAR-10 inception score 9.68 and FID 2.35, state of the art among normalizing flows at the time, on par with SDE approaches while being 10× to 20× faster at image generation. It was also more tolerant of step size in Euler integration.

The lesson is not "electrostatics beats diffusion" but "the path from noise to data is a design choice". Diffusion picks a stochastic path; PFGM picks a field-line path; flow matching (topic 424) later made path choice a first-class training objective. PFGM is a continuous normalizing flow whose vector field happens to be a Poisson field.

## 6. Autoregressive image models: PixelCNN to VQGAN

### Exact likelihood by the chain rule

Factor the joint distribution:

```text
p(x) = Π_i p(x_i | x_<i)
```

Each conditional is a classifier over the next value, trained with cross-entropy. There is no normalizer, no latent variable, no adversary, and no bound: the likelihood is exact. Training is fully parallel across positions because the targets are all known (teacher forcing). Sampling is sequential because each draw becomes part of the next input.

For a 256×256 RGB image the sequence is 196,608 subpixel values (256 × 256 × 3), each conditioned on all previous ones. That is the central cost.

### PixelRNN and PixelCNN

van den Oord et al. (2016) introduced two ways to keep the conditioning causal:

- **PixelRNN**: row LSTM and diagonal BiLSTM, recurrent over the raster order.
- **PixelCNN**: masked convolutions. Mask type A excludes the current pixel, mask type B includes it for later layers, so information flows only from the past. A stack of masked convolutions predicts a 256-way softmax per channel.

The naive masked-convolution stack has a blind spot (some pixels never reach later layers), and the receptive field is limited. Gated PixelCNN and then PixelCNN++ fixed these.

### PixelCNN++

Salimans et al. (2017) made four changes that became standard:

- A **discretized logistic mixture** likelihood instead of a 256-way softmax: a mixture of `K` logistic components, each with a mean, scale and mixture weight, discretized into 0..255 bins.
- Conditioning on whole pixels instead of separate R/G/B sub-pixels.
- Downsampling to capture multi-resolution structure.
- Shortcut connections and dropout.

They reported state-of-the-art log-likelihood on CIFAR-10 at the time.

### VQ-VAE: predict codes, not pixels

VQ-VAE (van den Oord et al., 2017) inserts a discrete bottleneck:

```text
z_e(x) = encoder(x)
z_q(x) = e_k,  k = argmin_j || z_e(x) − e_j ||
x̂ = decoder(z_q(x))
```

The codebook `{e_j}` is learned. The loss has three parts: reconstruction, a codebook term `||sg[z_e] − e_k||²`, and a commitment term `β ||z_e − sg[e_k]||²`, where `sg` is stop-gradient. The decoder gradient is passed straight through to the encoder as if `z_q = z_e` (straight-through estimator).

Two things follow. First, **posterior collapse disappears**: the encoder cannot ignore the codebook because the latent is a hard discrete index, and the prior is learned separately rather than being a fixed Gaussian. Second, **the autoregressive problem shrinks**: instead of 196,608 subpixels you model a 32×32 grid of code ids (1,024 tokens). The prior over codes is a second-stage autoregressive model (PixelCNN in the original paper).

For a codebook of 512 entries each code carries 9 bits, so the latent is at most 1,024 × 9 = 9,216 bits rather than 196,608 × 8 = 1,572,864 bits of raw pixels. That compression is why the token model is tractable.

### VQ-VAE-2 and VQGAN

- **VQ-VAE-2** (Razavi et al., 2019): hierarchical multi-scale codebooks and stronger autoregressive priors. It produced diverse high-fidelity samples that rivaled GANs on ImageNet without mode collapse.
- **VQGAN** (Esser et al., 2021): the decoder is trained with an adversarial loss plus a perceptual loss, so the codebook captures texture and the reconstructions are sharp rather than blurry. A transformer models the composition of codes, which handles long-range structure better than a PixelCNN. The paper demonstrated semantically guided megapixel synthesis and state-of-the-art results among autoregressive models on class-conditional ImageNet.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: PixelCNN predicts pixels in raster order; the current pixel sees only pixels above and to the left; a 256 by 256 RGB image needs 196,608 subpixel predictions. Right: a VQ-VAE encoder maps the image to nearest codebook entries, giving a 32 by 32 grid of 1,024 ids, 192 times fewer predictions, which a transformer prior can model.">
<defs><marker id="r420e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">PixelCNN: pixel by pixel</text>
<rect class="bxo" x="20" y="44" width="132" height="66"/>
<rect class="bxo" x="20" y="110" width="66" height="22"/>
<rect class="bxa" x="86" y="110" width="22" height="22"/>
<path class="gr" d="M42,44 V176 M64,44 V176 M86,44 V176 M108,44 V176 M130,44 V176 M20,66 H152 M20,88 H152 M20,110 H152 M20,132 H152 M20,154 H152"/>
<text class="s ac" x="160" y="126">now</text>
<text class="s m" x="20" y="196">seen: above + left</text>
<text class="s wa" x="20" y="216">196,608 subpixel predictions</text>
<text class="s m" x="20" y="234">for 256×256×3</text>
<text class="s m" x="20" y="252">serial sampling</text>
<line class="gr" x1="236" y1="10" x2="236" y2="270"/>
<text class="h" x="250" y="22">VQ-VAE / VQGAN</text>
<rect class="bx" x="250" y="40" width="54" height="34" rx="5"/><text class="s" x="277" y="61" text-anchor="middle">image</text>
<path class="ln" d="M304,57 H328" marker-end="url(#r420e1)"/>
<rect class="bxa" x="330" y="40" width="80" height="34" rx="5"/><text class="s" x="370" y="61" text-anchor="middle">encoder</text>
<path class="ln" d="M370,74 V94" marker-end="url(#r420e1)"/>
<rect class="bxa" x="290" y="96" width="150" height="26" rx="5"/><text class="s mono" x="365" y="113" text-anchor="middle">nearest code e_k</text>
<path class="ln" d="M365,122 V138" marker-end="url(#r420e1)"/>
<text class="s m" x="284" y="134">codebook</text>
<rect class="bx" x="250" y="140" width="22" height="22"/><text class="s mono" x="261" y="155" text-anchor="middle">12</text>
<rect class="bx" x="250" y="172" width="22" height="22"/><text class="s mono" x="261" y="187" text-anchor="middle">7</text>
<rect class="bx" x="250" y="204" width="22" height="22"/><text class="s mono" x="261" y="219" text-anchor="middle">33</text>
<rect class="bx" x="250" y="236" width="22" height="22"/><text class="s mono" x="261" y="251" text-anchor="middle">5</text>
<rect class="bxo" x="320" y="140" width="80" height="80"/>
<path class="gr" d="M340,140 V220 M360,140 V220 M380,140 V220 M320,160 H400 M320,180 H400 M320,200 H400"/>
<text class="s mono" x="330" y="155" text-anchor="middle">12</text><text class="s mono" x="350" y="155" text-anchor="middle">7</text><text class="s mono" x="370" y="155" text-anchor="middle">33</text><text class="s mono" x="390" y="155" text-anchor="middle">7</text>
<text class="s mono" x="330" y="175" text-anchor="middle">5</text><text class="s mono" x="350" y="175" text-anchor="middle">12</text><text class="s mono" x="370" y="175" text-anchor="middle">40</text><text class="s mono" x="390" y="175" text-anchor="middle">2</text>
<text class="s mono" x="330" y="195" text-anchor="middle">9</text><text class="s mono" x="350" y="195" text-anchor="middle">9</text><text class="s mono" x="370" y="195" text-anchor="middle">18</text><text class="s mono" x="390" y="195" text-anchor="middle">33</text>
<text class="s mono" x="330" y="215" text-anchor="middle">1</text><text class="s mono" x="350" y="215" text-anchor="middle">5</text><text class="s mono" x="370" y="215" text-anchor="middle">5</text><text class="s mono" x="390" y="215" text-anchor="middle">21</text>
<text class="s m" x="320" y="240">32×32 = 1,024 ids</text>
<text class="s ok" x="320" y="258">192× fewer predictions</text>
<text class="s ac" x="320" y="276">transformer prior</text>
</svg>
<figcaption>PixelCNN spends one prediction per subpixel; VQ-VAE first compresses the image to a small grid of code ids and models those instead.</figcaption>
</figure>

### DALL-E and iGPT: images as tokens

Once an image is a sequence of discrete codes, it can share a transformer with text. DALL-E 1 (Ramesh et al., 2021) autoregressively models text tokens and image tokens as one stream; with enough data and scale it matched domain-specific models zero-shot. iGPT (Chen et al., 2020) went the other way and modeled raw pixels with a transformer, which worked but made the sequence enormous. The tokenizer-plus-transformer recipe is now the standard bridge between vision and language models.

### The cost ladder

| Representation | Sequence length for 256×256 RGB | What one step predicts |
|---|---|---|
| Raw subpixels | 196,608 | one of 256 values per channel |
| 32×32 code grid | 1,024 | one of K codebook entries |

That is 192× fewer sequential steps at the token level (64× fewer spatial positions). The trade is that each step is a harder classification and the decoder must reconstruct detail from the codes. Diffusion later beat autoregressive pixel models on sample quality, but VQ tokenization survived: it is how images enter multimodal transformers.

## 7. The generative model landscape

A useful taxonomy has four boxes:

1. **Explicit density, tractable**: autoregressive models and normalizing flows. Exact `p(x)`, no approximation, but structural constraints (causal order or invertibility).
2. **Explicit density, approximate**: VAEs (ELBO) and diffusion/score models (variational bound or probability-flow likelihood). Flexible, but training or sampling is indirect.
3. **Implicit density**: GANs. Only a sampler `G(z)`, no `p(x)`, no likelihood, sharp samples, unstable training.
4. **Unnormalized density**: EBMs and score models. `p(x) ∝ exp(−E(x))`, the most flexible, and the hardest to sample and train.

The tradeoff triangle:

- **Likelihood vs sample quality**: AR models and flows can have excellent likelihood and mediocre perceptual samples; GANs have terrible likelihood and excellent samples.
- **Sampling speed vs sample quality**: one-pass models (GAN, VAE, flow) are fast; iterative models (diffusion, EBM) spend compute at sampling time and often get better quality per unit of training.
- **Flexibility vs tractability**: EBMs put no constraints on the network but pay with `Z`; flows constrain the network but get exact numbers.

Where the field landed:

- **Images**: diffusion and flow matching won on quality and controllability; VQ tokenizers remain important for multimodal models; flows remain the tool for exact density.
- **Text**: autoregressive transformers won, because discrete tokens, causal attention and exact likelihood scale.
- **Exact density, anomaly detection, compression**: flows and CNFs.
- **Flexible scoring and unnormalized models**: EBMs/score matching, now mostly expressed through diffusion.

The deepest point is that these are not rival species so much as different parameterizations of the same object. A flow is a transport map with a tractable Jacobian; an EBM is a density with an intractable normalizer; a score model is the gradient of either; autoregressive is the chain rule applied to any of them; diffusion is score matching at many noise levels, and its probability-flow ODE is a CNF.

## 8. Learning image distributions

### The object

An image model is a distribution over `{0, …, 255}^{H×W×C}` (or over dequantized `[0,1]^D`), where `D = 196,608` for 256×256 RGB. That is a 196,608-dimensional space with a few billion possible values per dimension. Nothing can be tabulated. Images also concentrate near a much lower-dimensional manifold: natural images are highly correlated, and most of the cube has probability near zero. Every family is a different bet about how to exploit that structure.

### Bits per dimension

Negative log-likelihood in bits per dimension is the universal yardstick:

```text
bits/dim = −log₂ p(x) / D
```

A uniform model over 256 values scores exactly 8 bits/dim. Lower is better. Bits/dim lets you compare a flow, an autoregressive model and a diffusion model on the same scale even though their training objectives differ. Song et al. (2021) report 2.99 bits/dim on CIFAR-10 for their score-based model, alongside FID 2.20 and inception score 9.89. The gap between 8 and 3 is the amount of structure the model captured.

### The manifold problem

If the data lies exactly on a lower-dimensional manifold, then `p(x)` is zero off it and the score `∇ log p` is undefined there. Different families respond differently:

- **Flows** sidestep it: an invertible map between the data and a Gaussian assigns density everywhere, and the manifold is represented as a (very) stretched region.
- **Autoregressive models** sidestep it by modeling discrete conditionals: every pixel value gets a probability, so there is no continuous manifold to worry about.
- **Score models** add Gaussian noise at several levels to fill the space, then anneal back to the manifold.
- **EBMs** suffer most: Langevin on an unperturbed energy gets stuck where the gradient is uninformative.

### Likelihood is not sample quality

This is the most important practical lesson of the family. A model can achieve high likelihood by memorizing imperceptible high-frequency details, while its samples look poor; a GAN can produce beautiful samples while assigning essentially no likelihood. Bits/dim, FID and human judgment measure different things. Topic 421 covers the metrics and their failure modes in detail.

### What actually won where

- **Pixels**: diffusion / flow matching. Iterative denoising gives high quality, controllable generation, and a stable regression objective; the cost is many sampling steps.
- **Text**: autoregressive transformers. Discrete tokens, causal factorization, exact likelihood, and massive scale.
- **Multimodal**: tokenize everything (VQ for images, BPE for text, codecs for audio) and run one autoregressive transformer; or diffuse in a shared latent space.
- **Exact density**: flows and CNFs, because they are the only families with both a normalized density and an exact, computable likelihood.
- **Unnormalized flexibility**: EBMs and score models, which is why the score formulation became the training language of diffusion.

The family tree is not a museum. The score idea from EBMs became diffusion; the invertible ODE from flows became the probability-flow ODE; the discrete tokenizer from VQ-VAE became the image front end of multimodal transformers; the chain rule from PixelCNN became the language-model recipe. The old models are the vocabulary of the new ones.

## Recall

1. Why is the Jacobian of a coupling layer triangular, and what does that save?
2. How does score matching avoid the partition function `Z`?
3. What problem does the noise ladder solve for Langevin dynamics?
4. What did VQ-VAE change about the autoregressive modeling problem?
5. In a neural ODE, why is the trace of the Jacobian enough to track the density?

<details><summary>Answers</summary>

1. The split leaves `x_a` untouched, so the Jacobian has an identity block and a zero block; the remaining block is diagonal in the transformed half. The determinant is the product of `exp(s)`, so `log|det J| = Σ s` with no `O(d³)` work.
2. `Z` is constant with respect to `x`, so `∇ₓ log p(x) = −∇ₓ E(x)` and the gradient of `log Z` is zero. Matching the score never evaluates `Z`.
3. On a low-dimensional manifold the score is undefined, and in low-density regions it is poorly estimated. Training scores at several noise levels and annealing Langevin from high to low noise smooths the distribution enough to move, then sharpens back onto the data.
4. It replaces 196,608 subpixel predictions with a 32×32 grid of 1,024 discrete code ids (192× fewer steps) by learning a discrete codebook bottleneck first, then modeling the codes with a prior.
5. Because `log det(I + εJ) = ε tr(J) + O(ε²)`: the determinant's first-order change along a trajectory depends only on the trace, so `d log p/dt = −tr(∂f/∂h)`.

</details>

## Sources

Primary sources read for this note (arXiv IDs verified against arxiv.org):

- Dinh, Krueger, Bengio. *NICE: Non-linear Independent Components Estimation* (2014). https://arxiv.org/abs/1410.8516
- Dinh, Sohl-Dickstein, Bengio. *Density estimation using Real NVP* (2016, ICLR 2017). https://arxiv.org/abs/1605.08803
- Kingma, Dhariwal. *Glow: Generative Flow with Invertible 1×1 Convolutions* (2018). https://arxiv.org/abs/1807.03039
- Chen, Rubanova, Bettencourt, Duvenaud. *Neural Ordinary Differential Equations* (2018). https://arxiv.org/abs/1806.07366
- Grathwohl, Chen, Bettencourt, Sutskever, Duvenaud. *FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models* (2018). https://arxiv.org/abs/1810.01367
- Hyvärinen. *Estimation of Non-Normalized Statistical Models by Score Matching*. JMLR 6:695–709 (2005). https://jmlr.org/papers/v6/hyvarinen05a.html
- Song, Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution* (NeurIPS 2019). https://arxiv.org/abs/1907.05600
- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole. *Score-Based Generative Modeling through Stochastic Differential Equations* (ICLR 2021). https://arxiv.org/abs/2011.13456
- Xu, Liu, Tegmark, Jaakkola. *Poisson Flow Generative Models* (NeurIPS 2022). https://arxiv.org/abs/2209.11178
- van den Oord, Kalchbrenner, Kavukcuoglu. *Pixel Recurrent Neural Networks* (2016). https://arxiv.org/abs/1601.06759
- Salimans, Karpathy, Chen, Kingma. *PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications* (2017). https://arxiv.org/abs/1701.05517
- van den Oord, Vinyals, Kavukcuoglu. *Neural Discrete Representation Learning* (VQ-VAE, 2017). https://arxiv.org/abs/1711.00937
- Razavi, van den Oord, Vinyals. *Generating Diverse High-Fidelity Images with VQ-VAE-2* (2019). https://arxiv.org/abs/1906.00446
- Esser, Rombach, Ommer. *Taming Transformers for High-Resolution Image Synthesis* (VQGAN, 2021). https://arxiv.org/abs/2012.09841
- Ramesh, Pavlov, Goh, Gray, Voss, Radford, Chen, Sutskever. *Zero-Shot Text-to-Image Generation* (DALL·E, 2021). https://arxiv.org/abs/2102.12092

Also cited by name, not fetched: Vincent (2011) denoising score matching; Welling and Teh (2011) stochastic gradient Langevin dynamics; Hinton (2002) contrastive divergence; Tieleman (2008) persistent chains; Du and Mordatch (2019) implicit generation with EBMs; LeCun et al. (2006) energy-based learning tutorial; Papamakarios et al. (2017) MAF and Kingma et al. (2016) IAF; Sohl-Dickstein et al. (2015) and Ho et al. (2020) diffusion; Chen et al. (2020) iGPT.
