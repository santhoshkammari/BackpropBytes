# 424 — Lineage: DDPM → DDIM → latent → DiT → consistency / flow matching

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Diffusion → Flow Matching & Generative Applications
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every model in this lineage does one thing: a network sees a noisy sample, a time step and a condition, and returns a field that points from noise back toward data. DDPM (2020) made that trainable with a plain MSE on noise. Everything after it keeps that contract and attacks one of four costs around it:

- **how many steps** you spend following the field: DDPM 1000 → DDIM 20–50 → DPM-Solver 10–20 → consistency 1–4,
- **where** you run it: pixels → a VAE latent (LDM, 2022),
- **what** computes the field: U-Net → transformer (DiT, 2023) → two-stream transformer (MMDiT, 2024),
- **which path** the field describes: a curved diffusion path → a straight flow-matching path (2022–24).

Same loss family the whole way. That is why a sampler from 2022 runs on a network trained in 2020, and why a consistency model can be distilled out of a model trained with plain DDPM.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Timeline from 2020 to 2024: DDPM, DDIM, ADM classifier guidance, classifier-free guidance, latent diffusion, DPM-Solver, flow matching, DiT, consistency models, MMDiT and FLUX.">
<path class="gr" d="M72,44 V276"/>
<circle class="fa" cx="72" cy="54" r="4"/>
<text class="s m" x="62" y="58" text-anchor="end">2020</text>
<text x="88" y="58">DDPM</text>
<text class="s m" x="248" y="58">1000-step reverse chain</text>
<circle class="fa" cx="72" cy="78" r="4"/>
<text class="s m" x="62" y="82" text-anchor="end">2020</text>
<text x="88" y="82">DDIM</text>
<text class="s m" x="248" y="82">same net, 10–50× fewer steps</text>
<circle class="fa" cx="72" cy="102" r="4"/>
<text class="s m" x="62" y="106" text-anchor="end">2021</text>
<text x="88" y="106">ADM</text>
<text class="s m" x="248" y="106">classifier guidance</text>
<circle class="fa" cx="72" cy="126" r="4"/>
<text class="s m" x="62" y="130" text-anchor="end">2022</text>
<text x="88" y="130">CFG</text>
<text class="s m" x="248" y="130">the classifier is dropped</text>
<circle class="fa" cx="72" cy="150" r="4"/>
<text class="s m" x="62" y="154" text-anchor="end">2022</text>
<text x="88" y="154">LDM</text>
<text class="s m" x="248" y="154">denoise in a latent space</text>
<circle class="fa" cx="72" cy="174" r="4"/>
<text class="s m" x="62" y="178" text-anchor="end">2022</text>
<text x="88" y="178">DPM-Solver</text>
<text class="s m" x="248" y="178">10–20 step ODE solver</text>
<circle class="fa" cx="72" cy="198" r="4"/>
<text class="s m" x="62" y="202" text-anchor="end">2022</text>
<text x="88" y="202">Flow matching</text>
<text class="s m" x="248" y="202">straight-path ODE</text>
<circle class="fa" cx="72" cy="222" r="4"/>
<text class="s m" x="62" y="226" text-anchor="end">2023</text>
<text x="88" y="226">DiT</text>
<text class="s m" x="248" y="226">U-Net becomes a transformer</text>
<circle class="fa" cx="72" cy="246" r="4"/>
<text class="s m" x="62" y="250" text-anchor="end">2023</text>
<text x="88" y="250">Consistency</text>
<text class="s m" x="248" y="250">jump to x₀ in one step</text>
<circle class="fa" cx="72" cy="270" r="4"/>
<text class="s m" x="62" y="274" text-anchor="end">2024</text>
<text x="88" y="274">MMDiT</text>
<text class="s m" x="248" y="274">two streams, rectified flow</text>
</svg>
<figcaption>Ten stops. Each one changes exactly one cost: steps, space, backbone or path.</figcaption>
</figure>

## 1. DDPM (2020): learn to undo one noise step

The forward process is fixed, not learned: add Gaussian noise in T small steps,

`q(x_t | x_0) = N(√ᾱ_t · x_0, (1 − ᾱ_t) · I)`, with `ᾱ_t = Π α_s`, `α_s = 1 − β_s`.

A network `ε_θ(x_t, t)` is trained to predict the noise that was added, with the "simple" objective

`L = E || ε − ε_θ(√ᾱ_t x_0 + √(1−ᾱ_t) ε, t) ||²`.

Generation replays the chain backwards, 1000 times: predict ε, subtract most of it, add back a small `σ_t z`. Each step is cheap but there are a thousand of them, and they cannot be parallelized because step t needs step t+1.

The paper's settings are the ones everyone inherited: T = 1000, a linear schedule β from 1e-4 to 0.02, ε-prediction, and a U-Net. CIFAR-10: FID 3.17, IS 9.46. That was already better than most GANs of the time without adversarial training.

## 2. DDIM (2020): the same network, a better walk

DDIM keeps the trained `ε_θ` and changes only the sampler. It defines a family of non-Markovian forward processes that all share the same marginals `q(x_t|x_0)`, so the training objective is unchanged, and it parameterizes the reverse step's variance with a knob η:

`σ_τ(η) = η · √((1−ᾱ_{t−1})/(1−ᾱ_t)) · √(1 − ᾱ_t/ᾱ_{t−1})`.

- η = 1 recovers DDPM's ancestral sampling.
- η = 0 makes the step **deterministic**: given `x_T`, there is exactly one `x_0`.

With η = 0 the update is just an Euler step on an ODE:

`x_{t−1} = √ᾱ_{t−1} · x̂_0 + √(1−ᾱ_{t−1}) · ε_θ(x_t, t)`, where `x̂_0 = (x_t − √(1−ᾱ_t) ε_θ) / √ᾱ_t`.

Because the error does not compound the way it does in a random walk, you can skip steps: sample a subsequence τ of 10–50 indices instead of all 1000. The paper reports 10× to 50× faster wall-clock for the same quality. Two bonuses fall out for free: you can interpolate between samples from the same `x_T` by varying η, and you can run the ODE backwards to encode a real image into its latent.

This is the first big lesson of the lineage: **the model and the sampler are separate objects.**

<figure class="dg">
<svg viewBox="0 0 540 250" role="img" aria-label="Three panels comparing samplers: DDPM takes 1000 random zigzag steps, DDIM with eta zero takes about 20 to 50 smooth deterministic steps, flow matching follows a nearly straight path.">
<defs><marker id="t424f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="14">DDPM</text>
<text class="h" x="190" y="14">DDIM (η = 0)</text>
<text class="h" x="370" y="14">Flow matching</text>
<rect class="bx" x="10" y="22" width="160" height="170" rx="6"/>
<rect class="bx" x="190" y="22" width="160" height="170" rx="6"/>
<rect class="bx" x="370" y="22" width="160" height="170" rx="6"/>
<circle class="fa" cx="150" cy="50" r="5"/>
<circle class="fa" cx="330" cy="50" r="5"/>
<circle class="fa" cx="510" cy="50" r="5"/>
<circle class="fo" cx="45" cy="155" r="14"/>
<circle class="fo" cx="225" cy="155" r="14"/>
<circle class="fo" cx="405" cy="155" r="14"/>
<path class="ln" d="M150,50 L118,78 L132,88 L98,108 L110,118 L78,136 L86,146 L58,158 L45,155"/>
<path class="la" d="M330,50 C305,82 300,104 278,120 S245,140 225,155" marker-end="url(#t424f2a)"/>
<path class="lo" d="M510,50 L405,155" marker-end="url(#t424f2a)"/>
<text class="s m" x="85" y="212" text-anchor="middle">1000 steps, random</text>
<text class="s m" x="85" y="226" text-anchor="middle">zigzag walk</text>
<text class="s m" x="265" y="212" text-anchor="middle">20–50 steps,</text>
<text class="s m" x="265" y="226" text-anchor="middle">deterministic curve</text>
<text class="s m" x="445" y="212" text-anchor="middle">few steps on a</text>
<text class="s m" x="445" y="226" text-anchor="middle">straight path</text>
<text class="s m" x="10" y="246">dot = pure noise x_T · blob = data x₀</text>
</svg>
<figcaption>All three go from noise (dot) to data (blob). The difference is how much of the path they waste.</figcaption>
</figure>

## 3. Guidance: ADM (2021), then CFG (2022)

A conditional model `p(x|c)` often samples pictures that are plausible but ignore half the prompt. Guidance sharpens the trade between fidelity and diversity.

**Classifier guidance** (Dhariwal & Nichol, ADM): train a classifier `p(c|x_t)` on noisy images, then add its gradient to the score:

`∇ log p(x|c) = ∇ log p(x) + ∇ log p(c|x)`.

That works, and ADM's FID numbers (2.97 at 128², 4.59 at 256², 7.72 at 512² on ImageNet) beat GANs at the time. But it needs a second model, and that classifier must itself be robust to every noise level.

**Classifier-free guidance** (Ho & Salimans): train one model that can do both jobs by randomly dropping the condition during training (the paper uses 10–20% of examples), then combine its two predictions at sampling time:

`ε_g = ε_u + s · (ε_c − ε_u)`,

where `ε_u` is the prediction with an empty condition and `ε_c` the conditional one. `s = 0` ignores the prompt, `s = 1` is the plain conditional model, and `s > 1` extrapolates past it: sharper, more prompt-faithful, less diverse. The CFG paper writes the weight as `w` with `s = 1 + w`; it finds the best FID at small `w` (0.1–0.3) and the best Inception Score at large `w` (≥ 4). Stable Diffusion ships with `guidance_scale = 7.5`.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="Number line showing classifier-free guidance: the guided prediction starts at the unconditional one and is extrapolated past the conditional one, twice as far when the scale is 2.">
<defs><marker id="t424f3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="40" y="52">ε_g = ε_u + s (ε_c − ε_u)</text>
<text class="s m" x="40" y="74">s = 0: ignore the prompt</text>
<text class="s m" x="40" y="92">s = 1: plain conditional</text>
<text class="s m" x="40" y="110">s &gt; 1: sharper, less diverse</text>
<path class="gr" d="M40,140 H430"/>
<path class="la" d="M150,140 H338" marker-end="url(#t424f3a)"/>
<path class="ln" d="M150,140 V150"/>
<path class="ln" d="M250,140 V150"/>
<path class="ln" d="M350,140 V150"/>
<circle class="fa" cx="150" cy="140" r="5"/>
<circle class="fa" cx="250" cy="140" r="5"/>
<circle class="fa" cx="350" cy="140" r="5"/>
<text x="150" y="122" text-anchor="middle">ε_u</text>
<text x="250" y="122" text-anchor="middle">ε_c</text>
<text class="ac" x="350" y="122" text-anchor="middle">ε_g</text>
<text class="s m" x="150" y="170" text-anchor="middle">s = 0</text>
<text class="s m" x="250" y="170" text-anchor="middle">s = 1</text>
<text class="s m" x="350" y="170" text-anchor="middle">s = 2</text>
<path class="gr dash" d="M250,188 H350"/>
<text class="s m" x="300" y="204" text-anchor="middle">one more gap</text>
<text class="s m" x="40" y="232">Stable Diffusion default guidance_scale = 7.5</text>
</svg>
<figcaption>Guidance is extrapolation: walk from the unconditional prediction through the conditional one, and keep going.</figcaption>
</figure>

The step count becomes the bottleneck once `s` is large, which is why the next sampler papers matter. **DPM-Solver** (2022) treats the reverse process as a semi-linear ODE whose linear part has an exact solution, and applies an exponential integrator plus a high-order multistep update: 10–20 network calls instead of 1000, CIFAR-10 FID 4.70 at 10 steps and 2.87 at 20. **DPM-Solver++** (2022) re-derives it in the data-prediction form because the noise-prediction form becomes unstable when guidance is strong; under guidance DDIM needs 100–250 steps, and the solvers do not.

## 4. Latent diffusion (2022): denoise where it is cheap

A 512×512 RGB image is 786,432 numbers. Almost all of that is fine detail that a diffusion model spends equal compute on at every step, even though most of the step is about semantics.

LDM splits the job: train a VAE once, then run the diffusion in its latent space.

- The encoder downsamples by `f = 8` and maps 3 channels to 4: `512×512×3 → 64×64×4`.
- That is 786,432 → 16,384 values, **48× fewer** per denoising step.
- The U-Net gets text conditioning through cross-attention to a frozen CLIP text encoder.
- The VAE is trained first and then frozen; only the U-Net learns the distribution.

This is "perceptual compression" by the autoencoder (edges, texture) and "semantic compression" by the diffusion model (what the image is). Stable Diffusion 1.5's U-Net is about 860M parameters, and this is the design that put image generation on a single consumer GPU.

<figure class="dg">
<svg viewBox="0 0 500 195" role="img" aria-label="Latent diffusion pipeline: a 512 by 512 image with 3 channels is compressed by a VAE encoder into a 64 by 64 latent with 4 channels, denoised by a U-Net that also attends to a CLIP text encoding, then decoded back to pixels.">
<defs><marker id="t424f4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="6" width="120" height="28" rx="5"/>
<text x="250" y="25" text-anchor="middle">text prompt</text>
<path class="ln" d="M250,34 V60" marker-end="url(#t424f4a)"/>
<text class="s m" x="262" y="52">CLIP text encoder</text>
<rect class="bx" x="11" y="60" width="58" height="40" rx="4"/>
<rect class="bx" x="81" y="60" width="58" height="40" rx="4"/>
<rect class="bxa" x="151" y="60" width="58" height="40" rx="4"/>
<rect class="bxo" x="221" y="60" width="58" height="40" rx="4"/>
<rect class="bxa" x="291" y="60" width="58" height="40" rx="4"/>
<rect class="bx" x="361" y="60" width="58" height="40" rx="4"/>
<rect class="bx" x="431" y="60" width="58" height="40" rx="4"/>
<text class="s" x="40" y="78" text-anchor="middle">image</text>
<text class="s m" x="40" y="92" text-anchor="middle">512²×3</text>
<text class="s" x="110" y="78" text-anchor="middle">VAE enc</text>
<text class="s m" x="110" y="92" text-anchor="middle">8× down</text>
<text class="s" x="180" y="78" text-anchor="middle">latent</text>
<text class="s m" x="180" y="92" text-anchor="middle">64²×4</text>
<text class="s" x="250" y="78" text-anchor="middle">U-Net</text>
<text class="s m" x="250" y="92" text-anchor="middle">ε_θ</text>
<text class="s" x="320" y="78" text-anchor="middle">latent</text>
<text class="s m" x="320" y="92" text-anchor="middle">64²×4</text>
<text class="s" x="390" y="78" text-anchor="middle">VAE dec</text>
<text class="s m" x="390" y="92" text-anchor="middle">8× up</text>
<text class="s" x="460" y="78" text-anchor="middle">image</text>
<text class="s m" x="460" y="92" text-anchor="middle">512²×3</text>
<path class="ln" d="M69,80 H81" marker-end="url(#t424f4a)"/>
<path class="ln" d="M139,80 H151" marker-end="url(#t424f4a)"/>
<path class="ln" d="M209,80 H221" marker-end="url(#t424f4a)"/>
<path class="ln" d="M279,80 H291" marker-end="url(#t424f4a)"/>
<path class="ln" d="M349,80 H361" marker-end="url(#t424f4a)"/>
<path class="ln" d="M419,80 H431" marker-end="url(#t424f4a)"/>
<text class="s m" x="11" y="128">512×512×3 = 786,432 values</text>
<text class="s m" x="11" y="148">64×64×4 = 16,384 values → 48× fewer</text>
<text class="s m" x="11" y="174">Only the U-Net is trained; the VAE stays frozen.</text>
</svg>
<figcaption>The same denoiser, on a 48× smaller input. The VAE pays for detail once; the U-Net never sees pixels.</figcaption>
</figure>

## 5. DiT (2023) → MMDiT (2024): change the backbone

The U-Net was inherited from segmentation, not chosen for diffusion. DiT (Peebles & Xie) replaces it with a plain transformer over latent patches:

- patchify the `64×64×4` latent with patch size 2/4/8 → a sequence of tokens,
- N transformer blocks, conditioned by **adaLN-Zero**: time and class embeddings predict a scale and shift for each block's LayerNorm, with the last layer's weights initialized to zero,
- unpatchify back to a latent.

The paper's point is scaling: FID falls almost linearly with model Gflops, so you can predict quality from compute. DiT-XL/2 reaches **FID 2.27** on ImageNet 256², and the ablation shows cross-attention conditioning costs about 15% extra Gflops for worse results than adaLN.

MMDiT (Stable Diffusion 3, 2024) keeps the transformer but fixes a weakness: in DiT, text is compressed into a modulation vector. MMDiT instead concatenates text tokens and image tokens into one sequence and lets them attend to each other (**joint attention**), while keeping **separate weights** for each modality's projections (two sets of QKV, MLP). It also adds RMSNorm, QK normalization, and switches training to rectified flow (section 7). SD3 spans 800M to 8B parameters (Medium is 2B). FLUX.1 [dev] is a 12B rectified-flow transformer of the same family.

<figure class="dg">
<svg viewBox="0 0 460 410" role="img" aria-label="Three backbones stacked: a U-Net with a conv encoder and decoder and text cross-attention; a DiT that turns latent patches into tokens for transformer blocks with adaptive layer norm; an MMDiT with text and image streams joined in one attention.">
<defs><marker id="t424f5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="16">U-Net (2020–2022): conv encoder–decoder</text>
<rect class="bx" x="60" y="26" width="70" height="18" rx="3"/>
<rect class="bx" x="60" y="52" width="70" height="18" rx="3"/>
<rect class="bx" x="60" y="78" width="70" height="18" rx="3"/>
<rect class="bx" x="250" y="26" width="70" height="18" rx="3"/>
<rect class="bx" x="250" y="52" width="70" height="18" rx="3"/>
<rect class="bx" x="250" y="78" width="70" height="18" rx="3"/>
<path class="ln" d="M95,44 V52" marker-end="url(#t424f5a)"/>
<path class="ln" d="M95,70 V78" marker-end="url(#t424f5a)"/>
<path class="ln" d="M95,96 V108 H285 V96" marker-end="url(#t424f5a)"/>
<path class="gr dash" d="M130,35 H250"/>
<path class="gr dash" d="M130,61 H250"/>
<path class="gr dash" d="M130,87 H250"/>
<rect class="bxa" x="360" y="52" width="80" height="18" rx="3"/>
<text class="s" x="400" y="65" text-anchor="middle">text</text>
<path class="ln" d="M360,61 H320" marker-end="url(#t424f5a)"/>
<text class="s m" x="12" y="124">skips carry detail across; text enters by cross-attention</text>
<text class="h" x="12" y="152">DiT (2023): patches → transformer</text>
<rect class="bxa" x="60" y="168" width="8" height="8"/>
<rect class="bxa" x="72" y="168" width="8" height="8"/>
<rect class="bxa" x="84" y="168" width="8" height="8"/>
<rect class="bxa" x="60" y="180" width="8" height="8"/>
<rect class="bxa" x="72" y="180" width="8" height="8"/>
<rect class="bxa" x="84" y="180" width="8" height="8"/>
<rect class="bxa" x="60" y="192" width="8" height="8"/>
<rect class="bxa" x="72" y="192" width="8" height="8"/>
<rect class="bxa" x="84" y="192" width="8" height="8"/>
<path class="ln" d="M96,186 H126" marker-end="url(#t424f5a)"/>
<rect class="bx" x="126" y="166" width="110" height="40" rx="4"/>
<text class="s" x="181" y="190" text-anchor="middle">N × DiT block</text>
<path class="ln" d="M236,186 H266" marker-end="url(#t424f5a)"/>
<rect class="bx" x="266" y="166" width="80" height="40" rx="4"/>
<text class="s" x="306" y="190" text-anchor="middle">unpatch</text>
<rect class="bxa" x="126" y="232" width="110" height="20" rx="3"/>
<text class="s" x="181" y="246" text-anchor="middle">t, c → adaLN</text>
<path class="ln" d="M181,232 V206" marker-end="url(#t424f5a)"/>
<text class="s m" x="12" y="266">global attention; time and class enter as scale/shift</text>
<text class="h" x="12" y="294">MMDiT (2024): two streams, joint attention</text>
<rect class="bxa" x="60" y="306" width="10" height="10"/>
<rect class="bxa" x="78" y="306" width="10" height="10"/>
<rect class="bxa" x="96" y="306" width="10" height="10"/>
<text class="s" x="110" y="315">text</text>
<rect class="bxa" x="60" y="336" width="10" height="10"/>
<rect class="bxa" x="78" y="336" width="10" height="10"/>
<rect class="bxa" x="96" y="336" width="10" height="10"/>
<text class="s" x="110" y="345">image</text>
<rect class="bxo" x="200" y="304" width="130" height="48" rx="4"/>
<text class="s" x="265" y="324" text-anchor="middle">joint attention</text>
<text class="s m" x="265" y="340" text-anchor="middle">one sequence</text>
<path class="ln" d="M146,311 H196" marker-end="url(#t424f5a)"/>
<path class="ln" d="M146,341 H196" marker-end="url(#t424f5a)"/>
<text class="s m" x="12" y="400">separate weights per stream; one attention over both</text>
</svg>
<figcaption>The backbone changes from convolutions with cross-attention, to a single transformer stream, to two transformer streams that share one attention.</figcaption>
</figure>

## 6. Consistency models (2023): stop walking, jump

If a DDIM trajectory is a curve from noise to data, a consistency model learns a function `f(x_t, t)` that is constant along it:

`f(x_t, t) = f(x_{t'}, t')` for any `t, t'` on the same trajectory, and `f(x_ε, ε) = x_ε`.

Once trained, `f(x_T, T)` is a sample in **one** network call, and `f` can also be applied repeatedly for 2–4 step refinement. Training is either distillation from a diffusion model (consistency distillation, using the ODE solver to produce the pairs) or standalone, using the same denoising loss plus the consistency term. Reported: one-step CIFAR-10 FID 3.55 and ImageNet 64 FID 6.20, two-step 2.93 and 4.70.

The practical version is **LCM** (latent consistency models, 2023): distill in the Stable Diffusion latent space with a conditional (CFG-augmented) teacher, and generate 768×768 images in 2–4 steps, trained in about 32 A100-hours. The 2024 **sCM** (continuous-time consistency) removes the discrete time grid and scales the recipe to 1.5B parameters at 512×512.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two panels: a consistency model sends every point of a trajectory straight to the data point; rectified flow straightens the learned path so a few steps suffice.">
<defs><marker id="t424f6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="20" width="220" height="200" rx="6"/>
<rect class="bx" x="250" y="20" width="220" height="200" rx="6"/>
<text class="h" x="20" y="40">Consistency</text>
<text class="h" x="260" y="40">Rectified flow</text>
<path class="ln" d="M210,60 C180,100 150,110 120,140 S70,170 45,180"/>
<circle class="fa" cx="210" cy="60" r="4"/>
<circle class="fa" cx="160" cy="110" r="4"/>
<circle class="fa" cx="120" cy="140" r="4"/>
<circle class="fa" cx="80" cy="165" r="4"/>
<circle class="fo" cx="45" cy="180" r="8"/>
<path class="gr dash" d="M160,110 L48,176" marker-end="url(#t424f6a)"/>
<path class="gr dash" d="M120,140 L48,176" marker-end="url(#t424f6a)"/>
<path class="gr dash" d="M80,165 L48,176" marker-end="url(#t424f6a)"/>
<text class="s m" x="20" y="198">every point maps to x₀</text>
<text class="s m" x="20" y="212">in one network call</text>
<circle class="fa" cx="430" cy="60" r="5"/>
<circle class="fo" cx="290" cy="180" r="10"/>
<path class="ln dash" d="M430,60 C370,80 330,130 290,180"/>
<path class="lo" d="M430,60 L290,180" marker-end="url(#t424f6a)"/>
<text class="s m" x="260" y="198">before: curved path</text>
<text class="s m" x="260" y="212">after reflow: straight</text>
</svg>
<figcaption>Left: one call from any point to the data. Right: make the path straight, and a few Euler steps are enough.</figcaption>
</figure>

## 7. Flow matching (2022–23): choose a straighter path

Diffusion learns a field by splicing together many small Gaussian transitions. Flow matching asks the question directly: pick a probability path `p_t` from noise `p_0` to data `p_1`, and regress a vector field on it.

The intractable objective `E || v_θ(x,t) − u_t(x) ||²` (matching the true marginal field) has the same gradient as the conditional flow-matching loss `E || v_θ(x_t,t) − u_t(x | x_1) ||²`, where `x_t` is sampled from a path conditioned on a data point. So you never need the marginal field: just sample a data point, sample a time, and regress.

The simplest choice is the optimal-transport path: `x_t = (1−t) x_0 + t x_1`, whose field is `u = x_1 − x_0` (a constant along each line). Straight paths mean few integration steps.

**Rectified flow** (Liu et al., 2022) is the same idea plus a trick: after training, generate samples, pair each with the noise it came from, and retrain on that pairing ("reflow"). The new coupling has less crossing, so the learned path is straighter: the paper shows 2-rectified flow is nearly straight and works with one discretization step.

DDIM is already an ODE. Flow matching's contribution is choosing the path and parameterizing the field directly (`v = ε − x_0` style), which makes the straight-line case exact rather than emergent. SD3 uses rectified flow, samples timesteps from a logit-normal distribution (the middle of the path carries most of the change), and shifts the timestep distribution with resolution.

## 8. Discrete diffusion (2021–25): the same idea on tokens

Text is discrete, so "add Gaussian noise" becomes "corrupt with a transition matrix". D3PM (2021) defines a categorical forward process `q(x_t | x_{t−1}) = x_{t−1} Q_t` and trains a network to predict `x_0` or the reverse step. The choice of `Q_t` is the design: uniform (replace with a random token), absorbing (replace with a mask), or discrete Gaussian (move to nearby tokens). Absorbing/mask noise worked best for text.

That mask state is the whole idea behind the modern wave:

- **MDLM** (2024): masked discrete diffusion with a loss reparameterization (SUBS) that makes the objective a clean weighted cross-entropy; on LM1B its perplexity is within roughly 15–25% of a comparable autoregressive model.
- **SEDD** (2024): score entropy, the discrete analogue of score matching; its small model beats GPT-2 on LM1B perplexity.
- **LLaDA** (2025): an 8B masked-diffusion LLM trained from scratch, comparable to an autoregressive baseline on many benchmarks.
- **In production**: Google's Gemini Diffusion reports 1,479 tokens/sec sampling speed (0.84 s overhead), and Inception's Mercury claims sub-300 ms time to first token and 5–7× higher throughput than speed-optimized autoregressive models.

The catch is that parallel decoding must decide which tokens are "final", which is why these models are good at speed and fine-grained control (fill in the middle, edit, structured output) and still behind AR models on some reasoning.

## The single fact

Every model here trains a network to answer the same question: *given this noisy sample, this time and this condition, in which direction is the data?* The lineage is four independent optimizations of the cost of acting on that answer: fewer steps (DDIM, DPM-Solver, consistency), cheaper space (latent), better backbone (DiT, MMDiT), straighter path (flow matching, rectified flow). Pick one axis at a time and the history reads in order.

## Deep reads

- `content/book/ch14/02-diffusion-models.md` — Diffusion Models: the mechanics from noise to sampler.
- `content/book/ch14/03-modern-breakthroughs-in-generative-ai.md` — Modern Breakthroughs: where these models are used.
- Yang Song's score-based blog and Lilian Weng's "What are Diffusion Models?" for the math done slowly.

## Source list

- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* arXiv:2006.11239.
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* arXiv:2010.02502.
- Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations.* arXiv:2011.13456.
- Dhariwal, Nichol. *Diffusion Models Beat GANs on Image Synthesis.* arXiv:2105.05233.
- Ho, Salimans. *Classifier-Free Diffusion Guidance.* arXiv:2207.12598.
- Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* arXiv:2112.10752.
- Lu et al. *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling.* arXiv:2206.00927.
- Lu et al. *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models.* arXiv:2211.01095.
- Peebles, Xie. *Scalable Diffusion Models with Transformers.* arXiv:2212.09748.
- Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* arXiv:2403.03206.
- Song, Dhariwal, Chen, Sutskever. *Consistency Models.* arXiv:2303.01469.
- Luo et al. *Latent Consistency Models.* arXiv:2310.04378.
- Lu, Song. *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models.* arXiv:2410.11081.
- Lipman et al. *Flow Matching for Generative Modeling.* arXiv:2210.02747.
- Liu, Gong, Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* arXiv:2209.03003.
- Austin et al. *Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM).* arXiv:2107.00630.
- Sahoo et al. *Simple and Effective Masked Diffusion Language Models (MDLM).* arXiv:2406.07524.
- Lou, Meng, Ermon. *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD).* arXiv:2310.16834.
- Nie et al. *Large Language Diffusion Models (LLaDA).* arXiv:2502.09992.
- Google DeepMind. *Gemini Diffusion.* https://deepmind.google/models/gemini-diffusion/
- Inception Labs. *Mercury.* https://www.inceptionlabs.ai/
