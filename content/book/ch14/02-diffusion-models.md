# Diffusion Models

## Idea
Diffusion models destroy data with small noise steps, then train a network to undo each step. The training loss is plain MSE on noise, so training is stable, and smart samplers make generation fast.

## Picture
```mermaid
flowchart LR
    accTitle: Diffusion Models
    accDescr: Flowchart: Clean image x₀; Pure noise x_T; Generated image; Training: MSE between real and predicted noise; Denoiser U-Net or DiT; DDIM and DPM-Solver++: fewer steps; ...
  A["Clean image x₀"] -->|"forward: add noise, T steps"| B["Pure noise x_T"]
  B -->|"reverse: predict noise, denoise"| C["Generated image"]
  D["Training: MSE between real and predicted noise"] --> E["Denoiser U-Net or DiT"]
  E --> C
  F["DDIM and DPM-Solver++: fewer steps"] --> C
  G["Classifier-free guidance: text prompt"] --> E
  H["Latent diffusion: work in VAE latent space"] --> E
  I["ControlNet: pose, edges, depth"] --> E
  J["Consistency models and flow matching: 1 to 4 steps"] --> C
```

GANs felt intuitive: two networks fighting. Diffusion models looked bizarre: add noise thousand times, then learn reverse. That weird loop works. Core idea: destroy data with noise, train neural network to undo damage. This powers Stable Diffusion, DALL·E, Midjourney, Imagen, and most state-of-the-art image generators as of 2024.

## Kicking Over the Sand Castle

Child builds elaborate sand castle — turrets, moat, drawbridge from popsicle stick. Second child kicks it. Castle becomes rubble in two seconds. Destruction took no skill, no architectural understanding, no creativity. Free.

Rebuild castle from rubble? Need to know what castles look like. Need to know where turrets go. Need to know right sand moisture. Reconstruction needs understanding. Destruction does not.

This asymmetry — destruction trivial, reconstruction needs knowledge — is diffusion foundation. We turn idea into math. Gaussian noise does destruction. Neural network learns image structure by undoing tiny damage steps.

Concrete toy example. Take tiny 2×2 grayscale image: four pixels. Maybe values [0.8, 0.3, 0.5, 0.9]. Sand castle. Add small random noise to every pixel: [0.82, 0.27, 0.53, 0.86]. Still recognizable. Add more: [0.91, 0.14, 0.68, 0.72]. Rougher. After thousand noise steps: [−0.42, 1.13, 0.07, −0.88] — random bell-curve draws, no trace of original image. Pure static. Rubble.

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="The toy 2 by 2 image [0.8, 0.3, 0.5, 0.9] gets a little noise, then more noise, and after 1000 steps becomes random values [−0.42, 1.13, 0.07, −0.88]. The forward direction is free; the reverse direction must be learned."><title>The toy 2 by 2 image [0.8, 0.3, 0.5, 0.9] gets a little noise, then more noise, and after 1000 steps becomes random values [−0.42, 1.13, 0.07, −0.88]. The forward direction is free; the reverse direction must be learned.</title><desc>Noise turns the toy image into static step by step; going back needs a trained network.</desc>
<defs><marker id="b1402a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1402a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1402a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ok" x="64" y="40" text-anchor="middle">x₀ clean</text>
<text class="s" x="180" y="40" text-anchor="middle">a little noise</text>
<text class="s" x="296" y="40" text-anchor="middle">more noise</text>
<text class="s wa" x="412" y="40" text-anchor="middle">x₁₀₀₀ static</text>
<rect class="bxo" x="20" y="50" width="44" height="44"/><rect class="bxo" x="64" y="50" width="44" height="44"/><rect class="bxo" x="20" y="94" width="44" height="44"/><rect class="bxo" x="64" y="94" width="44" height="44"/>
<text class="s mono" x="42" y="76" text-anchor="middle">0.8</text><text class="s mono" x="86" y="76" text-anchor="middle">0.3</text><text class="s mono" x="42" y="120" text-anchor="middle">0.5</text><text class="s mono" x="86" y="120" text-anchor="middle">0.9</text>
<rect class="bx" x="136" y="50" width="44" height="44"/><rect class="bx" x="180" y="50" width="44" height="44"/><rect class="bx" x="136" y="94" width="44" height="44"/><rect class="bx" x="180" y="94" width="44" height="44"/>
<text class="s mono" x="158" y="76" text-anchor="middle">0.82</text><text class="s mono" x="202" y="76" text-anchor="middle">0.27</text><text class="s mono" x="158" y="120" text-anchor="middle">0.53</text><text class="s mono" x="202" y="120" text-anchor="middle">0.86</text>
<rect class="bx" x="252" y="50" width="44" height="44"/><rect class="bx" x="296" y="50" width="44" height="44"/><rect class="bx" x="252" y="94" width="44" height="44"/><rect class="bx" x="296" y="94" width="44" height="44"/>
<text class="s mono" x="274" y="76" text-anchor="middle">0.91</text><text class="s mono" x="318" y="76" text-anchor="middle">0.14</text><text class="s mono" x="274" y="120" text-anchor="middle">0.68</text><text class="s mono" x="318" y="120" text-anchor="middle">0.72</text>
<rect class="bxw" x="368" y="50" width="44" height="44"/><rect class="bxw" x="412" y="50" width="44" height="44"/><rect class="bxw" x="368" y="94" width="44" height="44"/><rect class="bxw" x="412" y="94" width="44" height="44"/>
<text class="s mono" x="390" y="76" text-anchor="middle">−0.42</text><text class="s mono" x="434" y="76" text-anchor="middle">1.13</text><text class="s mono" x="390" y="120" text-anchor="middle">0.07</text><text class="s mono" x="434" y="120" text-anchor="middle">−0.88</text>
<path class="ln" d="M110,94 H132" marker-end="url(#b1402a)"/><path class="ln" d="M226,94 H248" marker-end="url(#b1402a)"/><path class="ln dash" d="M342,94 H364" marker-end="url(#b1402a)"/>
<text class="s wa" x="20" y="164">forward: add noise (free, no learning)</text>
<path class="lw" d="M20,174 H454" marker-end="url(#b1402a2)"/>
<text class="s ac" x="20" y="198">reverse: a network must learn it</text>
<path class="la" d="M456,208 H22" marker-end="url(#b1402a3)"/>
</svg>
<figcaption>Noise turns the toy image into static step by step; going back needs a trained network.</figcaption>
</figure>

That progressive corruption is **forward process**. No learning needed. Pure math. Key question: can neural network look at rubble, reverse each tiny noise step, and walk back to clean image?

Yes. Result beats GANs on image quality, trains with supervised-learning stability, and needs nothing fancier than mean squared error loss. More on that next.

## The Forward Process — Noise by Numbers

Now formalize sand-kicking. Start with clean sample x₀. Could be photograph, audio clip, anything with numerical values. Corrupt it over T timesteps, usually T = 1000.

At each step t, take current state xₜ₋₁ and produce xₜ by shrinking signal slightly and adding small Gaussian noise dose:

`q(xₜ | xₜ₋₁) = 𝒩(xₜ; √(1 − βₜ) · xₜ₋₁, βₜ · I)`

Meaning: xₜ comes from Gaussian distribution with mean √(1 − βₜ) · xₜ₋₁ and variance βₜ. Plain language: shrink signal a bit, add noise scaled by βₜ.

Parameter βₜ is **noise schedule**. Predefined, monotonically increasing sequence. In original DDPM, β₁ starts at 0.0001 and β_T ends at 0.02. One step barely changes image. Thousand steps erase it.

Sand castle analogy again. Each step moves one grain of sand. Hard to notice. Thousand rounds later: flat beach. Key property: this is **Markov chain**. Each step depends only on previous state, not full history. Chain has no memory.

Subtle point: scaling factor √(1 − βₜ). Why not only add noise? Because total variance would grow without bound. Numbers would explode. Scaling keeps distribution well-behaved: total variance stays at 1 each step. This is **variance preservation**. Math stays clean.

## The Closed-Form Shortcut

Now math gets elegant. Training also gets practical.

If we needed noisy image at timestep 500, naive approach runs forward chain 500 times: x₀ to x₁ to x₂ ... to x₅₀₀. For training with millions of random timesteps, that is far too slow.

Shortcut exists. Define two quantities:

```text
αₜ  =  1 − βₜ

ᾱₜ  =  α₁ · α₂ · … · αₜ  =  ∏ (1 − βₛ)  for s = 1 to t
```

αₜ tells how much signal survives one step. ᾱₜ is cumulative product: how much original signal survives after t steps. Small t: ᾱₜ near 1. Large t: ᾱₜ near 0.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="For the linear schedule with T = 1000, the signal weight square root of alpha-bar falls from 1 to near 0, and the noise weight square root of one minus alpha-bar rises from 0 to 1. They cross near t = 250 where alpha-bar is about 0.5."><title>For the linear schedule with T = 1000, the signal weight square root of alpha-bar falls from 1 to near 0, and the noise weight square root of one minus alpha-bar rises from 0 to 1. They cross near t = 250 where alpha-bar is about 0.5.</title><desc>As t grows, the weight on the clean image shrinks and the weight on noise grows; by t = 1000 almost no signal is left.</desc>
<text class="h" x="20" y="20">Noise schedule, T = 1000</text>
<text class="s m" x="20" y="38">β: 0.0001 → 0.02, linear</text>
<path class="ln" d="M60,210 H440"/><path class="ln" d="M60,210 V50"/>
<text class="s m" x="52" y="54" text-anchor="end">1</text>
<text class="s m" x="52" y="214" text-anchor="end">0</text>
<path class="la" d="M60,50 L79,52.4 L98,58.6 L117,68.1 L136,80.4 L155,94.5 L174,109.5 L193,124.9 L212,139.6 L250,165.4 L288,184.4 L326,196.7 L364,203.8 L402,207.4 L440,209"/>
<path class="lw" d="M60,208.4 L79,182.3 L98,158.2 L117,135.9 L136,116.2 L155,99.3 L174,85.5 L193,74.5 L212,66.3 L250,56.4 L288,52.1 L326,50.5 L364,50.2 L440,50"/>
<circle class="fo" cx="158" cy="97" r="4"/>
<text class="s ac" x="260" y="150">√ᾱₜ: signal kept</text>
<text class="s wa" x="260" y="78">√(1−ᾱₜ): noise</text>
<text class="s m" x="60" y="226" text-anchor="middle">0</text>
<text class="s m" x="155" y="226" text-anchor="middle">250</text>
<text class="s m" x="250" y="226" text-anchor="middle">500</text>
<text class="s m" x="440" y="226" text-anchor="middle">1000</text>
<text class="s m" x="250" y="244" text-anchor="middle">timestep t</text>
<text class="s ok" x="20" y="264">They cross near t = 250: ᾱ ≈ 0.5, both ≈ 0.707</text>
</svg>
<figcaption>As t grows, the weight on the clean image shrinks and the weight on noise grows; by t = 1000 almost no signal is left.</figcaption>
</figure>

With these definitions, we jump from clean image x₀ to any timestep t in one operation:

`q(xₜ | x₀) = 𝒩(xₜ; √ᾱₜ · x₀, (1 − ᾱₜ) · I)`

Which means: `xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε` where `ε ~ 𝒩(0, I)`

Read formula aloud. Noisy image at step t = clean image scaled by √ᾱₜ + random noise scaled by √(1 − ᾱₜ). Factors complement each other in variance-preserving way. At t = 0: mostly signal. At t = T: mostly noise.

This is **reparameterization trick**: write sample from distribution as deterministic function of parameters plus independent noise. Same trick as VAEs. Benefit here too: gradients flow through sampling during training.

Payoff huge. Instead of chaining 500 noise steps to make x₅₀₀, compute it in one line: scale original image, add scaled noise, done. Training drops from O(T) per sample to O(1). Difference between finishing in days and never finishing.

Toy 2×2 image again. Let x₀ = [0.8, 0.3, 0.5, 0.9]. At t = 250, suppose ᾱ₂₅₀ = 0.5. Then √ᾱ₂₅₀ ≈ 0.707 and √(1 − ᾱ₂₅₀) ≈ 0.707. Draw ε = [0.1, −0.6, 0.3, −0.2]. Compute x₂₅₀ = 0.707 · [0.8, 0.3, 0.5, 0.9] + 0.707 · [0.1, −0.6, 0.3, −0.2] = [0.64, −0.21, 0.57, 0.49]. Half signal, half noise. Foggy image. At t = 999, ᾱ is near 0 and x₉₉₉ looks like Gaussian noise. Flat beach.

<figure class="dg">
<svg viewBox="0 0 480 224" role="img" aria-label="Worked example: 0.707 times x0 [0.8, 0.3, 0.5, 0.9] plus 0.707 times epsilon [0.1, −0.6, 0.3, −0.2] equals x250 [0.64, −0.21, 0.57, 0.49]. One step replaces 250 chained noise steps."><title>Worked example: 0.707 times x0 [0.8, 0.3, 0.5, 0.9] plus 0.707 times epsilon [0.1, −0.6, 0.3, −0.2] equals x250 [0.64, −0.21, 0.57, 0.49]. One step replaces 250 chained noise steps.</title><desc>The closed form builds x₂₅₀ in one line from x₀ and one noise draw, instead of chaining 250 noise steps.</desc>
<defs><marker id="b1402b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="64" y="40" text-anchor="middle">0.707 · x₀</text>
<text class="s ac" x="200" y="40" text-anchor="middle">0.707 · ε</text>
<text class="s" x="336" y="40" text-anchor="middle">x₂₅₀</text>
<rect class="bxo" x="20" y="50" width="44" height="44"/><rect class="bxo" x="64" y="50" width="44" height="44"/><rect class="bxo" x="20" y="94" width="44" height="44"/><rect class="bxo" x="64" y="94" width="44" height="44"/>
<text class="s mono" x="42" y="76" text-anchor="middle">0.8</text><text class="s mono" x="86" y="76" text-anchor="middle">0.3</text><text class="s mono" x="42" y="120" text-anchor="middle">0.5</text><text class="s mono" x="86" y="120" text-anchor="middle">0.9</text>
<text class="l" x="132" y="100" text-anchor="middle">+</text>
<rect class="bxw" x="156" y="50" width="44" height="44"/><rect class="bxw" x="200" y="50" width="44" height="44"/><rect class="bxw" x="156" y="94" width="44" height="44"/><rect class="bxw" x="200" y="94" width="44" height="44"/>
<text class="s mono" x="178" y="76" text-anchor="middle">0.1</text><text class="s mono" x="222" y="76" text-anchor="middle">−0.6</text><text class="s mono" x="178" y="120" text-anchor="middle">0.3</text><text class="s mono" x="222" y="120" text-anchor="middle">−0.2</text>
<text class="l" x="268" y="100" text-anchor="middle">=</text>
<rect class="bxa" x="292" y="50" width="44" height="44"/><rect class="bxa" x="336" y="50" width="44" height="44"/><rect class="bxa" x="292" y="94" width="44" height="44"/><rect class="bxa" x="336" y="94" width="44" height="44"/>
<text class="s mono" x="314" y="76" text-anchor="middle">0.64</text><text class="s mono" x="358" y="76" text-anchor="middle">−0.21</text><text class="s mono" x="314" y="120" text-anchor="middle">0.57</text><text class="s mono" x="358" y="120" text-anchor="middle">0.49</text>
<text class="s m" x="390" y="86">half signal,</text>
<text class="s m" x="390" y="104">half noise</text>
<text class="s" x="20" y="184">x₀</text>
<circle class="fm" cx="56" cy="180" r="3"/><circle class="fm" cx="70" cy="180" r="3"/><circle class="fm" cx="84" cy="180" r="3"/><circle class="fm" cx="98" cy="180" r="3"/><circle class="fm" cx="112" cy="180" r="3"/><circle class="fm" cx="126" cy="180" r="3"/><circle class="fm" cx="140" cy="180" r="3"/><circle class="fm" cx="154" cy="180" r="3"/><circle class="fm" cx="168" cy="180" r="3"/><circle class="fm" cx="182" cy="180" r="3"/><circle class="fm" cx="196" cy="180" r="3"/><circle class="fm" cx="210" cy="180" r="3"/><circle class="fm" cx="224" cy="180" r="3"/><circle class="fm" cx="238" cy="180" r="3"/><circle class="fm" cx="252" cy="180" r="3"/><circle class="fm" cx="266" cy="180" r="3"/><circle class="fm" cx="280" cy="180" r="3"/><circle class="fm" cx="294" cy="180" r="3"/><circle class="fm" cx="308" cy="180" r="3"/><circle class="fm" cx="322" cy="180" r="3"/>
<text class="s" x="336" y="184">x₂₅₀</text>
<text class="s wa" x="384" y="184">250 steps</text>
<text class="s" x="20" y="212">x₀</text>
<path class="lo" d="M46,208 H330" marker-end="url(#b1402b)"/>
<text class="s" x="336" y="212">x₂₅₀</text>
<text class="s ok" x="384" y="212">1 step</text>
</svg>
<figcaption>The closed form builds x₂₅₀ in one line from x₀ and one noise draw, instead of chaining 250 noise steps.</figcaption>
</figure>

## The Reverse Process — Learning to Denoise

Destruction formalized. Now reconstruction.

Key math insight: if each noise step is small enough, reverse of Gaussian corruption step is also Gaussian. Learn parameters of that reverse Gaussian — mainly mean — and undo noise one step at time.

We parameterize reverse process as:

`p_θ(xₜ₋₁ | xₜ) = 𝒩(xₜ₋₁; μ_θ(xₜ, t), σₜ² · I)`

Variance σₜ² is usually set to βₜ from noise schedule. Mean μ_θ is learned part. Subscript θ means learnable weights parameterize it.

Network can predict three different things. Each gives mean μ_θ through different formula. Math says they are equivalent: same information, different packaging.

**Option 1: Predict x₀.** Network sees noisy image xₜ and guesses clean image directly. Intuitive. Problem: difficulty changes wildly with t. At t = 5 input is almost clean. At t = 999 input is pure noise. Loss scale jumps all over place.

**Option 2: Predict the mean μ.** Output reverse-step mean directly. Math suggests this. Practice rarely uses it.

**Option 3: Predict the noise ε.** Network ε_θ(xₜ, t) takes noisy image and timestep, then guesses exact noise pattern that was added. DDPM chose this, and it won. Reason: noise ε always has zero mean and unit variance, no matter timestep or image content. Target stays well-behaved across all t. Loss stays stable.

From noise prediction, recover reverse-step mean:

```text
μ_θ(xₜ, t)  =  (1 / √αₜ) · (xₜ − (βₜ / √(1 − ᾱₜ)) · ε_θ(xₜ, t))
```

Punchline: loss that trains whole system.

```text
L  =  𝔼[ ‖ε − ε_θ(xₜ, t)‖² ]
```

Mean squared error between actual added noise and predicted noise. That is all. No adversarial objective. No KL balancing act. No mode collapse. No training instability. Simple regression problem. Training is about as reliable as predicting house prices from square footage.

First time I saw this, I did not believe it. MSE loss producing photorealistic images? After GAN pain — mode collapse, discriminator oscillation, hyperparameter sensitivity — this looked too easy. Simplicity is real. That is big reason diffusion models won.

## Noise Prediction vs. Score Prediction

Another diffusion research line reached almost same algorithm from very different starting point. Know both frames. Paper terminology mixes them constantly.

In **noise prediction** frame (DDPM), network predicts ε — noise added to turn xₜ from x₀. Covered above.

In **score prediction** frame (Song & Ermon, 2019), network predicts **score function**: gradient of log probability, ∇x log p(x). Plain meaning: score points toward more probable data. For noisy image, it tells which direction makes image look more real.

Key connection: for Gaussian noise, these two objects are same up to scaling factor. Score at timestep t relates to noise by:

```text
∇_{xₜ} log p(xₜ)  =  −ε / √(1 − ᾱₜ)
```

So noise prediction and score prediction are equivalent. Same information, different packaging. Score equals noise divided by noise standard deviation and flipped in sign. Network trained for one can do other with one rescaling.

This comes from **Tweedie's formula**, 1950s result for best estimate of original signal from noisy observations. Tweedie says best guess of x₀ given xₜ is xₜ plus noise variance times score. Diffusion community rediscovered old statistics result and built modern generative models on top.

In practice, most production systems use noise prediction because implementation is simpler. Score view gives deeper theory. It connects diffusion to stochastic differential equations (SDEs), which leads to ODE-based samplers next.

## The Training Loop

All this collapses into training loop that fits on one screen:

```python
import torch
import torch.nn.functional as F

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)

def train_step(model, x0, optimizer):
    batch_size = x0.shape[0]

    # Pick a random timestep for each image in the batch
    t = torch.randint(0, T, (batch_size,), device=x0.device)

    # Draw fresh noise
    epsilon = torch.randn_like(x0)

    # Jump to timestep t in one shot (the closed-form shortcut)
    ab_t = alpha_bar[t].view(-1, 1, 1, 1).to(x0.device)
    x_t = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * epsilon

    # Ask the network: what noise was added?
    epsilon_pred = model(x_t, t)

    # MSE between real noise and predicted noise
    loss = F.mse_loss(epsilon_pred, epsilon)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

Five real logic lines. Sample random timestep. Draw noise. Build noisy image in one shot with closed-form formula. Feed network. Penalize gap between real noise and predicted noise.

Network itself — usually U-Net, covered later — takes two inputs: noisy image xₜ and timestep t, so it knows noise level. It outputs tensor with same shape as xₜ, its best guess of ε. Architecture matters. Training objective is heart of diffusion, and objective is this five-line loop.

Compare with GAN loop: two networks, two losses, minimax game, careful generator/discriminator balancing, mode-collapse diagnostics, gradient penalties. Diffusion loop needs no second network. One-player solitaire.

## DDPM Sampling — The Slow Walk Back

Training teaches denoising. Sampling uses that skill to create images from scratch. Start from pure noise — flat beach — and apply learned reverse process step by step until sand castle appears.

```python
@torch.no_grad()
def ddpm_sample(model, shape, device):
    x = torch.randn(shape, device=device)   # start from pure noise

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch)

        alpha_t = alphas[t]
        ab_t = alpha_bar[t]

        # Remove predicted noise, scaled by the schedule
        x = (1.0 / torch.sqrt(alpha_t)) * (
            x - (betas[t] / torch.sqrt(1.0 - ab_t)) * eps_pred
        )

        # Inject fresh randomness (except at the final step)
        if t > 0:
            x = x + torch.sqrt(betas[t]) * torch.randn_like(x)

    return x
```

Each iteration asks network: given this noisy image at timestep t, what noise was added? Code subtracts scaled predicted noise, nudging xₜ toward xₜ₋₁. At each step except last, add small fresh randomness. That stochasticity gives DDPM diversity across random seeds.

Problem: speed. T = 1000 means thousand sequential neural-network forward passes. On A100 GPU, that is 10–30 seconds for one 512×512 image. Product serving millions of requests cannot use that. Fast sampling became huge research race.

Sand castle analogy again. Forward process kicks castle over instantly. DDPM rebuilds grain by grain. We need handfuls, not grains.

## DDIM — Taking the Highway

**DDIM** — Denoising Diffusion Implicit Models (Song, Meng, & Ermon, 2020) — gives different view of same problem. Insight: reverse process need not be stochastic. Rewrite it as deterministic **ordinary differential equation (ODE)**.

Intuition: DDPM reverse path is hiker on winding mountain trail. DDIM uses straight road. Same start. Same destination. No randomness on route. Same starting noise always gives same output image.

Math trick: DDIM defines family of reverse processes parameterized by η (eta). η = 1 gives DDPM, fully stochastic. η = 0 gives fully deterministic mapping. All produce samples from same distribution. Same village, different roads.

Deterministic, smooth path lets you take bigger steps. Instead of all 1000 timesteps, pick subsequence like [1000, 950, 900, …, 50, 0] and jump between them. In practice, 50–100 DDIM steps get quality close to 1000 DDPM steps. Roughly 10–20× faster.

Bonus: deterministic sampling makes noise-to-image map invertible. Given image, run DDIM forward to find noise code, edit noise, then run DDIM backward to get modified image. Many image-editing tools — inpainting, style transfer — work this way under hood.

Higher-order ODE solvers push farther. **DPM-Solver++** (Lu et al. 2022) uses second- and third-order numerical methods — same family as Runge-Kutta — on diffusion ODE. Result: 10–20 steps with quality near 1000-step DDPM. Real-time diffusion becomes feasible.

## Classifier-Free Guidance — The Magic Dial

So far, system generates random images. Valid samples, but no control over *what* appears. "Cat astronaut on moon" needs conditioning — extra information about desired output. Making conditioning work well triggered text-to-image revolution.

First try was **classifier guidance** (Dhariwal & Nichol, 2021). Train separate image classifier on noisy images. During sampling, use classifier gradient to push diffusion toward target class. It worked. Cost: separate classifier, only class labels instead of free-form text, and classifier must stay robust at every noise level. Awkward engineering.

**Classifier-free guidance** (Ho & Salimans, 2022) replaced that with elegant trick. During training, drop conditioning 10–20% of time and replace text prompt with empty placeholder. Single model learns both conditional generation ("an astronaut cat") and unconditional generation ("any image at all") in same weights.

At inference, run model twice per denoising step:

```text
ε_uncond = model(x_t, t, cond=∅)          # "what would any random image look like?"
ε_cond   = model(x_t, t, cond=prompt)     # "what would THIS image look like?"

ε_guided = ε_uncond + w · (ε_cond − ε_uncond)
```

Term (ε_cond − ε_uncond) isolates signal coming only from text conditioning — features separating "cat astronaut" from "generic image." Guidance scale **w** amplifies that signal. Think of w as volume dial. At w = 1, prompt influence is standard. At w = 7.5, Stable Diffusion default, prompt features get boosted. Past w = 20, distortion shows up: oversaturation, artifacts, model trying too hard.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Classifier-free guidance as vectors: start at the unconditional noise prediction, the conditional prediction is one unit along the prompt direction, the guided prediction at w = 7.5 goes 7.5 times as far along that line, and going past w = 20 gives artifacts."><title>Classifier-free guidance as vectors: start at the unconditional noise prediction, the conditional prediction is one unit along the prompt direction, the guided prediction at w = 7.5 goes 7.5 times as far along that line, and going past w = 20 gives artifacts.</title><desc>Guidance takes the step from unconditional to conditional and repeats it w times along the same line.</desc>
<defs><marker id="b1402c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Guidance: extrapolate</text>
<path class="la" d="M40,190 L368,71" marker-end="url(#b1402c)"/>
<path class="lw dash" d="M372,70 L460,37"/>
<circle class="fm" cx="40" cy="190" r="5"/>
<circle class="fa" cx="84" cy="174" r="5"/>
<circle class="fo" cx="370" cy="70" r="5"/>
<text class="s" x="40" y="212">ε_uncond</text>
<text class="s m" x="40" y="228">any image</text>
<text class="s ac" x="20" y="150">ε_cond (w = 1)</text>
<text class="s ok" x="240" y="52">ε_guided (w = 7.5)</text>
<text class="s wa" x="300" y="22">past w = 20: artifacts</text>
<text class="s m" x="200" y="200">difference = prompt signal</text>
<text class="s mono" x="200" y="220">ε_g = ε_u + w·(ε_c − ε_u)</text>
</svg>
<figcaption>Guidance takes the step from unconditional to conditional and repeats it w times along the same line.</figcaption>
</figure>

Tradeoff matches language models. High guidance scale is like low temperature: sharper, more prompt-faithful, less diverse. Low guidance scale is like high temperature: more creative, more varied, sometimes off-prompt. Production systems usually use w between 5 and 12.

Math also gives **negative prompts**. Instead of null embedding, use embedding for things you want to avoid — "blurry, low quality, deformed hands." Guidance formula then pushes output *away* from negative prompt and toward positive prompt. Not hack. Direct result of linear extrapolation. Stable Diffusion users doing negative prompts are doing arithmetic in noise-prediction space.

## Latent Diffusion — Stable Diffusion from the Inside

512×512 RGB image has 786,432 dimensions. Running U-Net thousand times — or even fifty times — on tensors that large needs huge compute and memory. Research labs could afford it. Most others could not. That blocked move from impressive paper to laptop product.

**Latent Diffusion Models** (Rombach et al. 2022) closed that gap with clean two-stage design. Earlier people had related ideas. Rombach team made it work reliably.

**Stage 1: Compress.** Train autoencoder — specifically KL-regularized VAE — to compress 512×512×3 images into 64×64×4 latent tensors. That is 48× dimensionality reduction. Encoder packs image into compact code. Decoder reconstructs it. Train once with pixel loss, perceptual loss using VGG features, and KL penalty keeping latent distribution near standard normal. Then freeze it.

**Stage 2: Diffuse in latent space.** Run full noise-and-denoise pipeline on 64×64×4 latents instead of 512×512×3 pixels. Same math. Same training loop. Same MSE loss. Everything is 48× smaller.

```text
Stable Diffusion pipeline (end to end):

  "A cat astronaut on the moon, oil painting"
       │
       ▼
  ┌──────────────────────┐
  │ CLIP Text Encoder     │   (frozen, 77 × 768 token embeddings)
  └──────────┬───────────┘
             │ cross-attention at every U-Net layer
             ▼
  z_T ──→  U-Net Denoiser  ──→ z₀
  noise     (self-attention      clean latent
  64×64×4    + cross-attention   64×64×4
             + timestep embed)
                                  │
                                  ▼
                          ┌──────────────┐
                          │  VAE Decoder  │  (frozen)
                          │  64×64×4 →    │
                          │  512×512×3    │
                          └──────┬───────┘
                                 │
                                 ▼
                         512×512 RGB image
```

Three components. Each does one job well. **CLIP text encoder** turns text into embedding sequence — 77 tokens, each 768-dimensional. OpenAI trained it on 400 million image-text pairs so matching images and text land near each other in shared embedding space. In Stable Diffusion, it is frozen. Weights do not change during diffusion training.

**U-Net denoiser** is only trained component. It is classic encoder-decoder with skip connections from image segmentation, plus three diffusion ingredients. **Timestep embeddings**: integer t goes through sinusoidal encoding and MLP, then enters every residual block through adaptive group normalization, so network knows whether it is removing heavy static or polishing fine detail. **Self-attention layers**: distant spatial locations attend to each other for global coherence. **Cross-attention layers**: image features provide queries, text embeddings provide keys and values. This is how "cat" tells one region to make fur and "moon" tells background to be grey and cratered.

**VAE decoder** upsamples clean 64×64×4 latent back to 512×512×3 image. It is also frozen after Stage 1 training.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Stable Diffusion: the prompt goes through the frozen CLIP text encoder to 77 by 768 embeddings, which feed cross-attention in the trained U-Net. The U-Net turns noise z_T of shape 64 by 64 by 4 into a clean latent z0 over many steps, and the frozen VAE decoder makes a 512 by 512 by 3 image. The latent has 16,384 values, 48 times fewer than the 786,432 pixel values."><title>Stable Diffusion: the prompt goes through the frozen CLIP text encoder to 77 by 768 embeddings, which feed cross-attention in the trained U-Net. The U-Net turns noise z_T of shape 64 by 64 by 4 into a clean latent z0 over many steps, and the frozen VAE decoder makes a 512 by 512 by 3 image. The latent has 16,384 values, 48 times fewer than the 786,432 pixel values.</title><desc>Only the U-Net is trained; it works on a 64×64×4 latent, so every step touches 48× fewer numbers than pixel space.</desc>
<defs><marker id="b1402d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1402d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="200" height="32" rx="5"/><text class="s" x="120" y="41" text-anchor="middle">"cat astronaut on moon"</text>
<path class="ln" d="M120,52 V70" marker-end="url(#b1402d)"/>
<rect class="bx" x="20" y="72" width="200" height="44" rx="5"/><text x="120" y="91" text-anchor="middle">CLIP text encoder</text><text class="s m" x="120" y="108" text-anchor="middle">frozen</text>
<text class="s mono ac" x="20" y="134">77 × 768</text>
<path class="la" d="M220,100 H258" marker-end="url(#b1402d2)"/>
<text class="s m" x="239" y="92" text-anchor="middle">K,V</text>
<rect class="bx" x="260" y="20" width="200" height="32" rx="5"/><text class="s mono" x="360" y="41" text-anchor="middle">z_T noise 64×64×4</text>
<path class="la" d="M360,52 V88" marker-end="url(#b1402d2)"/>
<rect class="bxa" x="260" y="90" width="200" height="90" rx="5"/>
<text x="360" y="112" text-anchor="middle">U-Net denoiser</text>
<text class="s ac" x="360" y="130" text-anchor="middle">trained</text>
<text class="s" x="360" y="150" text-anchor="middle">self-attn + cross-attn</text>
<text class="s" x="360" y="168" text-anchor="middle">+ timestep embed</text>
<path class="ln dash" d="M460,160 H472 V110 H464" marker-end="url(#b1402d)"/>
<path class="la" d="M360,180 V212" marker-end="url(#b1402d2)"/>
<rect class="bxa" x="260" y="214" width="200" height="32" rx="5"/><text class="s mono" x="360" y="235" text-anchor="middle">z₀ clean 64×64×4</text>
<path class="la" d="M360,246 V264" marker-end="url(#b1402d2)"/>
<rect class="bx" x="260" y="266" width="200" height="32" rx="5"/><text x="360" y="287" text-anchor="middle">VAE decoder</text>
<path class="la" d="M260,282 H224" marker-end="url(#b1402d2)"/>
<rect class="bxo" x="20" y="266" width="202" height="32" rx="5"/><text class="s mono" x="121" y="287" text-anchor="middle">512×512×3 image</text>
<rect class="bxw" x="20" y="158" width="72" height="72"/>
<rect class="bxo" x="100" y="219" width="11" height="11"/>
<text class="s wa" x="118" y="172">786,432 values</text>
<text class="s mono m" x="118" y="190">512×512×3</text>
<text class="s ok" x="118" y="228">16,384 values</text>
<text class="s ok" x="20" y="252">48× fewer numbers</text>
</svg>
<figcaption>Only the U-Net is trained; it works on a 64×64×4 latent, so every step touches 48× fewer numbers than pixel space.</figcaption>
</figure>

Compute savings are transformational, not incremental. Stable Diffusion v1.5, with 860M U-Net parameters, runs on consumer GPU with 8GB VRAM. SDXL (2023) scales to dual text encoders, 2.6B U-Net, and 1024×1024 outputs. Stable Diffusion 3 (2024) goes further: it replaces U-Net with **Diffusion Transformer (DiT)** — plain Vision Transformer on patchified latent tokens — and uses flow matching instead of traditional diffusion. More on that at end.

## ControlNet — Giving the Model a Skeleton

Text is imprecise for image layout. "A person standing with arms raised" does not specify exact arm positions, person height, or camera angle. Applications needing spatial precision — fashion, architecture, animation — need more than text prompts.

**ControlNet** (Zhang & Agrawala, 2023) solved this with structural conditioning: pose skeletons, depth maps, edge maps, segmentation masks. Architecture is clever. It clones frozen Stable Diffusion U-Net encoder, makes trainable copy, then connects copy back to frozen original through **zero convolutions** — convolutional layers initialized to all zeros.

Why zero initialization? Start of training, ControlNet contributes nothing. Frozen base model behaves exactly as before. During training, zero-initialized connections gradually learn to inject spatial signal — edges, poses, depth — into generation. Base model keeps its generative knowledge. ControlNet learns only steering.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="ControlNet: the frozen U-Net encoder and decoder stay as they are. A trainable copy of the encoder takes the same input plus a pose, edge or depth map, and its output passes through zero convolutions that are added into the frozen decoder. At step 0 the zero convolutions add nothing."><title>ControlNet: the frozen U-Net encoder and decoder stay as they are. A trainable copy of the encoder takes the same input plus a pose, edge or depth map, and its output passes through zero convolutions that are added into the frozen decoder. At step 0 the zero convolutions add nothing.</title><desc>The control signal enters through a trainable copy whose zero-initialised outputs start silent, so the frozen model is untouched at first.</desc>
<defs><marker id="b1402e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1402e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="140" height="30" rx="5"/><text class="s" x="90" y="40" text-anchor="middle">x_t, prompt</text>
<path class="ln" d="M90,50 V78" marker-end="url(#b1402e)"/>
<rect class="bx" x="20" y="80" width="140" height="44" rx="5"/><text x="90" y="99" text-anchor="middle">U-Net encoder</text><text class="s m" x="90" y="116" text-anchor="middle">frozen</text>
<path class="ln" d="M90,124 V188" marker-end="url(#b1402e)"/>
<rect class="bx" x="20" y="190" width="140" height="44" rx="5"/><text x="90" y="209" text-anchor="middle">U-Net decoder</text><text class="s m" x="90" y="226" text-anchor="middle">frozen</text>
<path class="ln" d="M90,234 V252" marker-end="url(#b1402e)"/>
<text class="s" x="90" y="270" text-anchor="middle">predicted noise</text>
<rect class="bxw" x="300" y="20" width="160" height="30" rx="5"/><text class="s" x="380" y="40" text-anchor="middle">pose / edges / depth</text>
<path class="ln" d="M160,35 H230 V102 H298" marker-end="url(#b1402e)"/>
<path class="la" d="M380,50 V78" marker-end="url(#b1402e2)"/>
<rect class="bxa" x="300" y="80" width="160" height="44" rx="5"/><text x="380" y="99" text-anchor="middle">trainable copy</text><text class="s ac" x="380" y="116" text-anchor="middle">of the encoder</text>
<path class="la" d="M380,124 V188" marker-end="url(#b1402e2)"/>
<rect class="bxo" x="300" y="190" width="160" height="44" rx="5"/><text x="380" y="209" text-anchor="middle">zero conv</text><text class="s ok" x="380" y="226" text-anchor="middle">weights start at 0</text>
<path class="la" d="M300,212 H162" marker-end="url(#b1402e2)"/>
<text class="s ac" x="231" y="204" text-anchor="middle">+ added</text>
<text class="s m" x="240" y="262">step 0: adds 0,</text>
<text class="s m" x="240" y="278">base model unchanged</text>
</svg>
<figcaption>The control signal enters through a trainable copy whose zero-initialised outputs start silent, so the frozen model is untouched at first.</figcaption>
</figure>

Sand castle analogy again. If text conditioning says "build castle," ControlNet provides blueprint. Child still uses knowledge of sand and architecture — frozen base model — but now knows where each turret goes. Spatial conditioning supplies layout.

In practice, training data comes as pairs: (conditioning signal, target image). For edge ControlNet, run Canny edge detector on real images, then train ControlNet copy to reconstruct image from edges plus original text prompt. For pose, use off-the-shelf pose estimator to extract skeletons, then train on (skeleton, image) pairs. Approach is modular. You can train ControlNets for many spatial signals and swap them at inference.

## Consistency Models — One Giant Step

Even with DDIM and DPM-Solver++, diffusion still needs at least 10–20 neural-network forward passes per image. For interactive work — real-time editing, video generation, game textures — that is still too many. Goal: quality image in one forward pass like GAN, without training instability.

**Consistency Models** (Song et al. 2023) take different approach. Instead of learning one reverse noise step, they learn map from any point on whole diffusion trajectory directly to x₀, clean image. Defining property is **self-consistency**: output should match whether model starts from heavy noise or light noise, as long as both points lie on same trajectory.

Formally, if f_θ(xₜ, t) is consistency model output at timestep t, then for any two timesteps t and t' on same trajectory: f_θ(xₜ, t) = f_θ(xₜ', t'). Every point on path maps to same destination. So you can start from pure noise and reach clean image in one step, or use 2–4 steps for higher quality by applying model repeatedly at lower noise levels.

Two training routes exist. **Consistency distillation** starts from pre-trained diffusion model and distills trajectory-to-x₀ mapping. **Consistency training** learns self-consistency directly from data, no teacher model needed. Distillation usually works better because teacher is strong. **Latent Consistency Models (LCM)** bring this into latent diffusion and get strong quality in 2–4 steps.

Intuition still feels surprising. One forward pass seems to replace 1000 sequential passes — huge compression of computation. Yet quality stays close, especially with 4 steps. Best explanation: network exploits trajectory structure. Nearby points on same trajectory carry almost same information about x₀, so consistency constraint is less brutal than it first looks.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Bar chart on a log scale of network passes per image: DDPM 1000, DDIM 50 to 100, DPM-Solver++ 10 to 20, consistency models 1 to 4."><title>Bar chart on a log scale of network passes per image: DDPM 1000, DDIM 50 to 100, DPM-Solver++ 10 to 20, consistency models 1 to 4.</title><desc>Each new sampler cuts the number of sequential network passes by roughly ten times.</desc>
<text class="h" x="20" y="22">Network passes per image (log scale)</text>
<rect class="bxw" x="120" y="44" width="320" height="26"/><text class="s" x="432" y="62" text-anchor="end">1000</text>
<text x="112" y="62" text-anchor="end">DDPM</text>
<rect class="bx" x="120" y="86" width="213" height="26"/><text class="s" x="341" y="104">50–100</text>
<text x="112" y="104" text-anchor="end">DDIM</text>
<rect class="bxa" x="120" y="128" width="139" height="26"/><text class="s" x="267" y="146">10–20</text>
<text x="112" y="146" text-anchor="end">DPM-Solver++</text>
<rect class="bxo" x="120" y="170" width="64" height="26"/><text class="s" x="192" y="188">1–4</text>
<text x="112" y="188" text-anchor="end">Consistency</text>
<path class="ln" d="M120,210 H440"/>
<path class="ln" d="M120,206 V214 M227,206 V214 M333,206 V214 M440,206 V214"/>
<text class="s m" x="120" y="228" text-anchor="middle">1</text>
<text class="s m" x="227" y="228" text-anchor="middle">10</text>
<text class="s m" x="333" y="228" text-anchor="middle">100</text>
<text class="s m" x="440" y="228" text-anchor="middle">1000</text>
<text class="s wa" x="20" y="252">DDPM on an A100: 10–30 s per 512×512 image</text>
</svg>
<figcaption>Each new sampler cuts the number of sequential network passes by roughly ten times.</figcaption>
</figure>

## Flow Matching and Rectified Flows — The Next Chapter

So far, generation meant reversing noise process: add noise step by step, then learn to undo it. **Flow matching** (Lipman et al. 2023, Albergo & Vanden-Eijnden, 2023) asks different question: skip noise-then-reverse setup and train model to transport noise to data along straight lines.

Idea is direct. Define path from noise sample z to target data sample x by linear interpolation: xₜ = (1 − t) · z + t · x. At t = 0, you are at noise. At t = 1, you are at data. Path is straight line through image space.

Neural network learns **velocity field** — direction and speed at each point on path. Training objective: given xₜ at time t, predict velocity v = x − z. That is all. No noise schedules. No βₜ. No ᾱₜ. No reparameterization trick. Loss is MSE between predicted velocity and true velocity.

Mountain analogy again. Diffusion follows winding downhill trail shaped by noise schedule and stochastic reverse process. Flow matching says: ignore trail. Draw straight line from summit to village and learn to walk that line.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="From noise z at t = 0 to data x at t = 1: diffusion follows a winding noisy path, while flow matching follows the straight line x_t = (1 − t) z + t x, with the same velocity v = x − z at every point."><title>From noise z at t = 0 to data x at t = 1: diffusion follows a winding noisy path, while flow matching follows the straight line x_t = (1 − t) z + t x, with the same velocity v = x − z at every point.</title><desc>Flow matching learns one constant velocity along a straight noise-to-data line; a straighter path needs fewer solver steps.</desc>
<defs><marker id="b1402f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="lw dash" d="M60,200 L90,215 L120,198 L150,224 L185,205 L215,214 L250,186 L280,190 L310,150 L340,140 L365,100 L395,85 L420,50"/>
<path class="la" d="M60,200 L420,50"/>
<path class="lo" d="M145,151 L181,136" marker-end="url(#b1402f)"/>
<path class="lo" d="M235,114 L271,99" marker-end="url(#b1402f)"/>
<path class="lo" d="M325,76 L361,61" marker-end="url(#b1402f)"/>
<circle class="fa" cx="150" cy="162.5" r="3"/><circle class="fa" cx="240" cy="125" r="3"/><circle class="fa" cx="330" cy="87.5" r="3"/>
<circle class="fw" cx="60" cy="200" r="6"/>
<circle class="fo" cx="420" cy="50" r="6"/>
<text class="s" x="20" y="232">z: noise, t = 0</text>
<text class="s" x="320" y="30">x: data, t = 1</text>
<text class="s ac" x="40" y="92">flow matching: straight line</text>
<text class="s ac" x="40" y="110">rectified: 1–4 steps</text>
<text class="s ok" x="186" y="132">v</text>
<text class="s wa" x="230" y="240">diffusion: winding path</text>
<text class="s mono" x="20" y="268">xₜ = (1−t)·z + t·x</text>
<text class="s mono ok" x="260" y="268">target v = x − z</text>
</svg>
<figcaption>Flow matching learns one constant velocity along a straight noise-to-data line; a straighter path needs fewer solver steps.</figcaption>
</figure>

**Rectified flows** (Liu et al. 2023) push this further. After training flow-matching model, they "straighten" learned trajectories through distillation: sample pairs (noise, generated image) from trained model, then retrain on those pairs to make paths straighter. Straighter paths need fewer ODE steps, because numerical solver covers straight line in fewer steps than curved one. After one or two rectification rounds, 1–4 step generation becomes possible.

Stable Diffusion 3 uses this under hood. Instead of classic DDPM forward-reverse setup, SD3 uses flow-matching objective. Result: simpler training, faster sampling, and, by Stability AI benchmarks, better image quality. Field is moving this way. "Diffusion model" may become historical label, replaced by "flow model," though predictions like this can miss.

## Recall
1. Why is the forward process scaled by √(1 − βₜ) and not only noise added?
2. What does the closed-form shortcut q(xₜ | x₀) give us during training?
3. Why did DDPM choose to predict the noise ε instead of x₀?
4. How does classifier-free guidance combine two model outputs, and what does the scale w do?
5. What are the three parts of Stable Diffusion, and which one is trained?
6. Why does ControlNet use zero convolutions?
7. What does flow matching learn instead of a noise-reversal step?

<details><summary>Answers</summary>

1. Only adding noise would make total variance grow without bound. The scaling keeps total variance at 1 each step (variance preservation).
2. We jump from x₀ to any timestep t in one operation: xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε. Training cost per sample drops from O(T) to O(1).
3. Noise ε always has zero mean and unit variance, no matter the timestep or image content, so the target stays well-behaved and the loss stays stable.
4. It runs the model with and without the condition: ε_guided = ε_uncond + w · (ε_cond − ε_uncond). Larger w makes output sharper and more prompt-faithful but less diverse; past about w = 20 it distorts.
5. CLIP text encoder (frozen), U-Net denoiser (the only trained part), VAE decoder (frozen after Stage 1).
6. At the start they output zero, so the frozen base model behaves exactly as before. During training they slowly learn to inject the spatial signal, and the base model keeps its generative knowledge.
7. A velocity field along a straight line from noise z to data x: given xₜ = (1 − t) · z + t · x, predict v = x − z with MSE loss.

</details>

## Related on BackpropBytes
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
- [07 Computer Vision](../parts/07-computer-vision.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
