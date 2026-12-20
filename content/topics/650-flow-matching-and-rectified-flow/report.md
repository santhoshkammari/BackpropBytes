# 650 — Flow matching and rectified flow

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Diffusion → Flow Matching & Generative Applications
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Diffusion models learn to undo noise one small Gaussian step at a time. Flow matching asks the more direct question: can we learn one ODE that carries noise to data, and train it with a plain regression?

Three ideas carry the whole report:

- **Flow matching** (Lipman et al., 2022): pick a probability path from noise to data and regress a network on the velocity of that path. The marginal velocity is intractable, but the per-sample conditional velocity is not, and the two losses have identical gradients.
- **Rectified flow** (Liu, Gong, Liu, 2022): use the simplest path, a straight line between a noise sample and a data sample, then repeatedly re-pair samples with the model's own outputs and retrain. Each round lowers the transport cost and straightens the path.
- **Why it won**: the loss is a plain MSE on a velocity, the path is a design knob, and at small step budgets it degrades more gracefully than ε-prediction. SD3, FLUX, Wan, HunyuanVideo, π0 and many others train this way now.

The rest of the report: the transport view (§1), the flow-matching trick (§2), diffusion as a special case (§3), rectified flow and reflow (§4), why modern models use it (§5), the recipe people actually run (§6), few-step sampling (§7), and the applications outside images (§8).

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A noise cloud on the left and a data cloud on the right, joined by a velocity field. A small box below states that the density obeys the continuity equation, so mass leaving one place arrives somewhere else.">
<defs><marker id="f650r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="18" y="18" width="444" height="112" rx="8"/>
<circle class="fa" cx="72" cy="74" r="26"/>
<circle class="fo" cx="408" cy="74" r="26"/>
<text class="h" x="72" y="40" text-anchor="middle">π₀: noise</text>
<text class="h" x="408" y="40" text-anchor="middle">π₁: data</text>
<path class="ln" d="M108,74 H362" marker-end="url(#f650r1a)"/>
<path class="ln" d="M108,92 H362" marker-end="url(#f650r1a)"/>
<path class="ln" d="M108,56 H362" marker-end="url(#f650r1a)"/>
<text class="s m" x="235" y="118" text-anchor="middle">velocity field vₜ(x)</text>
<text class="s" x="235" y="152" text-anchor="middle">∂ₜ pₜ + ∇·(pₜ vₜ) = 0</text>
<text class="s m" x="235" y="176" text-anchor="middle">mass is conserved: what leaves one place arrives somewhere else</text>
<text class="s m" x="235" y="196" text-anchor="middle">sampling = integrating the ODE from t = 0 to t = 1</text>
</svg>
<figcaption>One ODE moves the noise density to the data density. Any velocity that satisfies the continuity equation is a valid generator; the loss picks which one you get.</figcaption>
</figure>

## 1. The transport view: a generative model is an ODE

A **flow** is an ODE on R^d,

`dz/dt = v_t(z)`, started from `z_0 ~ p_0`.

Write `φ_t` for the solution map (where a particle that starts at z is at time t). The density at time t is the push-forward

`p_t = (φ_t)_* p_0`,

and it evolves by the **continuity equation**:

`∂_t p_t(x) + ∇·(p_t(x) v_t(x)) = 0`.

That equation is the only hard constraint. To get a generative model we want `p_0 = π_0` (a simple noise distribution) and `p_1 = π_1` (the data). Then sampling is: draw `z_0 ~ π_0`, integrate the ODE from 0 to 1, return `z_1`.

Two costs fall out of this view:

- **NFE** (number of function evaluations): how many times the network is called to integrate. This is the sampling cost, and it is what "few-step" methods attack.
- **How hard v is to learn**: the field has to be accurate along the whole path, not just at the ends.

There are two classical ways to get `v`:

1. **Diffusion**: learn the score `∇ log p_t` from denoising, then use the reverse SDE or the probability-flow ODE.
2. **Flow matching**: learn `v_t` directly by regression on a chosen path.

Flow matching is the more general statement. Diffusion turns out to be the case where the path is a Gaussian noising process.

## 2. Flow matching: regress the field you cannot compute

The natural objective is

`L_FM(θ) = E_{t, x~p_t} || v_θ(x, t) − u_t(x) ||²`,

where `u_t` is the true marginal velocity that generates `p_t`. We cannot compute `u_t`: it is an average over all the data that could have produced x.

The fix is to condition on a single data point. Pick, for every `x_1`, a conditional path `p_t(x | x_1)` that starts at a simple base distribution (at t = 0) and ends at a point mass at `x_1` (at t = 1), with a known conditional velocity `u_t(x | x_1)`. Then train on

`L_CFM(θ) = E_{t, x_1~q, x~p_t(·|x_1)} || v_θ(x, t) − u_t(x | x_1) ||²`.

This looks like a different objective, but it is not:

**Claim.** `∇_θ L_FM = ∇_θ L_CFM` (Lipman et al., Theorem 2).

**Proof sketch.** Both losses are quadratic in `v_θ` with the same leading term `E ||v_θ||²`, because in both cases x is distributed as `p_t`. The linear terms are

- FM: `−2 E_{x~p_t} ⟨v_θ(x), u_t(x)⟩`,
- CFM: `−2 E_{x_1, x} ⟨v_θ(x), u_t(x | x_1)⟩ = −2 E_x ⟨v_θ(x), E[u_t(x | x_1) | x]⟩`.

And the marginal field *is* that conditional mean: `u_t(x) = E_{x_1|x}[u_t(x | x_1)]`, because `p_t(x) = ∫ p_t(x | x_1) q(x_1) dx_1`. The linear terms agree, the constants differ, and constants do not move the gradient. ∎

So training never needs the marginal field. Sample a data point, sample a time, sample a point on that point's path, regress its velocity. The network learns the average of all the conditional velocities passing through each x, and that average is exactly the marginal field that transports `π_0` to `π_1`.

### Gaussian paths

Almost every path in use is Gaussian conditioned on `x_1`:

`x_t = μ_t(x_1) + σ_t(x_1) · ε`, `ε ~ N(0, I)`,

with `μ_0 = 0`, `σ_0 = 1` (noise) and `μ_1 = x_1`, `σ_1 = σ_min` (data). Differentiate:

`u_t(x | x_1) = μ̇_t + (σ̇_t / σ_t) · (x − μ_t)`.

That one formula contains all the named methods:

| path | `μ_t` | `σ_t` | `u_t(x; x_1)` |
|---|---|---|---|
| VP diffusion | `α_t x_1` | `√(1 − α_t²)` | `α̇_t x_1 + (σ̇_t/σ_t)(x − α_t x_1)` |
| VE diffusion | `x_1` | `σ_t` | `(σ̇_t/σ_t)(x − x_1)` |
| OT / rectified flow | `t x_1` | `1 − t` | `x_1 − ε` |

The last row is the one people mean by "flow matching": the conditional path is a straight line from a noise sample to a data sample, and the target velocity is constant along it, `x_1 − x_0` with `x_0 = ε`.

### The key picture: straight conditionals, curved marginals

Conditional paths being straight does *not* make the marginal paths straight. The network regresses an **average** over `x_1`, and averages of straight lines are not straight when the lines cross.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: five straight conditional paths from different noise points all end at one data point. Right: the marginal field is their average, so the trajectory a sampler follows bends instead of going straight.">
<defs><marker id="f650r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="14" y="16" width="212" height="196" rx="6"/>
<rect class="bx" x="254" y="16" width="212" height="196" rx="6"/>
<text class="h" x="120" y="38" text-anchor="middle">conditional paths</text>
<text class="h" x="360" y="38" text-anchor="middle">what the network learns</text>
<circle class="fa" cx="52" cy="70" r="4"/>
<circle class="fa" cx="52" cy="100" r="4"/>
<circle class="fa" cx="52" cy="130" r="4"/>
<circle class="fa" cx="52" cy="160" r="4"/>
<circle class="fa" cx="52" cy="190" r="4"/>
<path class="ln" d="M52,70 L192,130"/>
<path class="ln" d="M52,100 L192,130"/>
<path class="ln" d="M52,130 L192,130"/>
<path class="ln" d="M52,160 L192,130"/>
<path class="ln" d="M52,190 L192,130"/>
<circle class="fo" cx="192" cy="130" r="9"/>
<text class="s m" x="192" y="84" text-anchor="middle">x₁</text>
<circle class="fa" cx="292" cy="190" r="4"/>
<circle class="fo" cx="432" cy="70" r="9"/>
<path class="la" d="M292,190 C300,140 330,96 432,70" marker-end="url(#f650r2a)"/>
<path class="gr dash" d="M292,190 L432,70"/>
<text class="s m" x="360" y="188" text-anchor="middle">average field: curved</text>
<text class="s m" x="360" y="204" text-anchor="middle">(dashed: the straight chord)</text>
</svg>
<figcaption>Left: every conditional path is a straight line. Right: the marginal field averages them, so the trajectory a sampler follows bends wherever paths overlap.</figcaption>
</figure>

A concrete 1D case: noise `N(0, 1)` and data at two points `{−1, +1}`. At x = 0 the conditional velocities `+1 − ε` and `−1 − ε` cancel by symmetry, so `u_t(0) = 0`. The average trajectory cannot pass through the middle at constant speed; it slows, bends toward one mode, and speeds up. That bend is the gap between "straight conditional paths" and "straight marginal flow".

### Minibatch OT

The usual pairing is independent: each `x_1` is matched with a fresh `ε`. Since the marginals are what they are, you are free to choose *which* noise goes with which data point. Solving a small optimal-transport problem inside each minibatch to pair them lowers the crossings, and crossings are what bend the marginal. That is **OT-CFM** (Lipman et al., 2023, arXiv:2302.00482); **Multisample Flow Matching** (Pooladian et al., 2023, arXiv:2304.14772) generalizes the same idea. It is a drop-in change to the data loader, and it improves both training speed and sample quality.

## 3. Diffusion is a special case

The DDPM/score-SDE forward process is a Gaussian conditional path:

- **VP**: `x_t = α_t x_1 + β_t ε`, with `α_t² + β_t² = 1`.
- **VE**: `x_t = x_1 + σ_t ε`.

So the flow-matching table above already contains diffusion. The probability-flow ODE

`dx/dt = f(x, t) − ½ g(t)² ∇ log p_t(x)`

is a flow whose velocity is exactly the marginal velocity of that path. DDIM with η = 0 is Euler on this ODE. That is why a diffusion sampler and a flow-matching sampler are the same algorithm once the path is fixed.

The two families differ in *what the network predicts*, and that is only a reparameterization. For a Gaussian path,

`||v − v_θ||² = ||σ̇_t (ε − ε_θ)||² = σ̇_t² ||ε − ε_θ||²`,

so the velocity loss is the ε-loss with a time-dependent weight `σ̇_t²`. Score, ε, x_0 and velocity are all affine functions of each other at each t. For the VP path with `α_t² + β_t² = 1` (and α increasing from 0 to 1),

`u_t(x) = (α̇_t / α_t) · (x + ∇ log p_t(x))`,

so velocity and score carry the same information. A diffusion model and a flow-matching model trained on the same path learn the same object with different parameterizations and different loss weights.

What flow matching adds is not a new model class. It is (a) the freedom to choose any path, (b) the direct velocity parameterization, and (c) the clean regression objective that makes the choice of path and weighting an empirical question instead of an inherited one.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two panels. Left: the amount of noise left along the path, a straight line for rectified flow versus a convex curve for VP diffusion. Right: a straight-line path in space-time for rectified flow versus a curved VP path.">
<defs><marker id="f650r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="14" y="18" width="212" height="210" rx="6"/>
<rect class="bx" x="254" y="18" width="212" height="210" rx="6"/>
<text class="h" x="120" y="40" text-anchor="middle">noise left: σₜ</text>
<text class="h" x="360" y="40" text-anchor="middle">one sample's path</text>
<path class="gr" d="M50,70 V200 H200"/>
<text class="s m" x="44" y="74" text-anchor="end">1</text>
<text class="s m" x="44" y="204" text-anchor="end">0</text>
<text class="s m" x="200" y="220" text-anchor="middle">t</text>
<path class="lo" d="M50,70 L200,200"/>
<path class="la" d="M50,70 C100,72 140,90 200,200"/>
<text class="s m" x="150" y="130">VP</text>
<text class="s m" x="96" y="150">flow matching</text>
<path class="gr" d="M300,60 V200 H440"/>
<text class="s m" x="294" y="64" text-anchor="end">x₁</text>
<text class="s m" x="294" y="204" text-anchor="end">x₀</text>
<text class="s m" x="440" y="220" text-anchor="middle">t</text>
<path class="lo" d="M300,200 L440,60" marker-end="url(#f650r3a)"/>
<path class="la" d="M300,200 C320,140 350,90 440,60" marker-end="url(#f650r3a)"/>
</svg>
<figcaption>VP diffusion keeps more noise for longer and its per-sample path curves; the rectified-flow path is the straight chord. Both are Gaussian paths, so both are flow matching.</figcaption>
</figure>

## 4. Rectified flow: the simplest path, then straighten it

Rectified flow (Liu, Gong, Liu, 2022) picks the simplest interpolant:

`x_t = (1 − t) x_0 + t x_1`, `x_0 ~ π_0`, `x_1 ~ π_1`,

and trains

`min_v E_{t, x_0, x_1} || (x_1 − x_0) − v(x_t, t) ||²`.

That is flow matching with `μ_t = t x_1`, `σ_t = 1 − t`. The population minimizer is the conditional mean

`v^X(z, t) = E[x_1 − x_0 | x_t = z]`.

Two properties matter:

- **Marginal preserving** (Theorem 3.3): integrating the learned ODE maps `Z_0 ~ π_0` to `Z_1 ~ π_1`. The ODE returns a valid coupling of the two distributions.
- **It is not the optimal coupling.** The ODE's coupling is some coupling, not necessarily the OT one. Straightness and optimality are different properties in more than one dimension (the paper's §3.4 makes this point in 1D and then shows it fails in higher dimensions).

### Reflow

The trick that makes rectified flow more than "flow matching with a linear path":

1. Train the flow.
2. Generate a batch of pairs `(z_0, z_1)` with `z_0 ~ π_0` and `z_1 = ODE(z_0)`.
3. Retrain on those pairs, treating them as if they were data.

The new pairs are coupled by the model itself, so each `z_0` has exactly one `z_1`, and the new conditional paths are the chords of the old trajectories. The paper proves that this cannot increase the transport cost:

**Theorem 3.5.** For any convex `c`, `E[c(Z_1 − Z_0)] ≤ E[c(X_1 − X_0)]`.

The short proof for the squared cost shows why. The reflow loss is

`E ||(x_1 − x_0) − v(x_t, t)||² = E ||x_1 − x_0||² − E ||v(x_t, t)||²`,

because `E[v(x_t, t) | x_t] = E[x_1 − x_0 | x_t]` makes the cross term equal to `E||v||²`. Then

`E||z_1 − z_0||² = E ||∫_0^1 v(z_t, t) dt||² ≤ E ∫_0^1 ||v(z_t, t)||² dt = E||x_1 − x_0||² − loss ≤ E||x_1 − x_0||²`.

The first inequality is Jensen, the equality is the loss identity, the last step uses `loss ≥ 0`. The same Jensen argument with a general convex `c` gives Theorem 3.5. The gap that closes is exactly the straightness gap: it is zero iff the paths do not cross.

**Theorem 3.6** makes that exact: a coupling is straight (a fixed point of reflow) iff its linear interpolation paths do not intersect, i.e.

`V = ∫_0^1 E || (x_1 − x_0) − E[x_1 − x_0 | x_t] ||² dt = 0`.

**Theorem 3.7** gives the rate: after K reflows, the best straightness-plus-crossing gap among them is `O(1/K)`, by a telescoping sum of the per-round decreases.

So reflow is a data-free straightening procedure. You do not need new data; you need the model you already trained.

### Distillation

Once the flow is nearly straight, one Euler step is almost exact. To make it exact, distill the multi-step teacher into a one-step (or few-step) student that maps `z_0` straight to `z_1`. This is why rectified flow papers always come in pairs: reflow first, distill second.

### The CIFAR-10 numbers

Same DDPM++ U-Net for every row (Liu et al., Table 1a), FID lower is better:

| model | full RK45 FID (NFE) | 1-step Euler | 1-step distilled |
|---|---|---|---|
| 1-RF | 2.58 (127) | 378 | 6.18 |
| 2-RF | 3.36 (110) | 12.21 | 4.85 |
| 3-RF | 3.96 (104) | 8.15 | 5.21 |
| VP ODE | 3.93 (140) | 451 | 16.23 |
| sub-VP ODE | 3.16 (146) | 451 | 14.32 |

Read it honestly: reflow slightly *hurts* the full-solver number (2.58 → 3.36 → 3.96, because estimation error accumulates) but improves the one-step number by orders of magnitude (378 → 12.21 → 8.15, and distilled 4.85). At N ≤ 80 steps reflow wins; at large N the original flow wins. The practical use is the small-step regime.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three panels of trajectories from noise at the bottom to data at the top: after one rectification they curve and cross, after two they are mostly straight, after three they are nearly straight. One-step Euler FID goes 378, 12.21, 8.15.">
<defs><marker id="f650r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="26" width="148" height="160" rx="6"/>
<rect class="bx" x="166" y="26" width="148" height="160" rx="6"/>
<rect class="bx" x="322" y="26" width="148" height="160" rx="6"/>
<text class="h" x="84" y="46" text-anchor="middle">1-RF</text>
<text class="h" x="240" y="46" text-anchor="middle">2-RF</text>
<text class="h" x="396" y="46" text-anchor="middle">3-RF</text>
<path class="la" d="M36,170 C60,140 48,110 90,84 S120,70 126,54"/>
<path class="la" d="M66,170 C50,130 96,120 82,84 S110,66 118,54"/>
<path class="la" d="M96,170 C120,140 80,120 110,90 S100,66 110,54"/>
<path class="lo" d="M192,170 C206,130 220,110 222,54"/>
<path class="lo" d="M222,170 C230,130 214,110 228,54"/>
<path class="lo" d="M252,170 C246,130 252,110 240,54"/>
<path class="lo" d="M348,170 L356,54"/>
<path class="lo" d="M378,170 L382,54"/>
<path class="lo" d="M408,170 L404,54"/>
<circle class="fa" cx="84" cy="176" r="3"/>
<circle class="fa" cx="240" cy="176" r="3"/>
<circle class="fa" cx="396" cy="176" r="3"/>
<text class="s m" x="84" y="210" text-anchor="middle">378</text>
<text class="s m" x="240" y="210" text-anchor="middle">12.21</text>
<text class="s m" x="396" y="210" text-anchor="middle">8.15</text>
<text class="s m" x="84" y="226" text-anchor="middle">one-step FID</text>
<text class="s m" x="240" y="226" text-anchor="middle">one-step FID</text>
<text class="s m" x="396" y="226" text-anchor="middle">one-step FID</text>
</svg>
<figcaption>Each reflow re-pairs noise with the model's own output, so trajectories stop crossing. One Euler step then becomes usable: FID 378 → 12.21 → 8.15.</figcaption>
</figure>

## 5. Why modern models use it

The honest answer is not "because it is mathematically better". In the Gaussian case it *is* diffusion, reparameterized. The reasons are engineering and empirical:

**1. One simple target.** The network predicts a velocity. There is no β schedule to tune, no choice between ε, score and x₀ parameterizations, no noise-level preconditioning to get right. The target `x_1 − x_0` is bounded and well-scaled if the data is.

**2. Any two distributions.** The interpolant only needs samples from `π_0` and `π_1`. Noise → data is the common case, but data → data works unchanged: image-to-image, style transfer, protein ensembles, speech infilling. Diffusion is tied to a Gaussian prior; flow matching is not.

**3. The diffusion toolbox still applies.** CFG (drop the condition and extrapolate), latent spaces, ODE solvers, guidance schedules: all of it carries over, because the path is still a Gaussian path.

**4. Better behavior at low step counts.** This is the strongest empirical claim. SD3 (Esser et al., 2024) compared **61 formulations** at the same compute: ε- and v-prediction with linear and cosine schedules, EDM with 15 parameter settings, RF with 7 mode-sampling and 30 logit-normal settings, and CosMap. Findings:

- Rectified-flow formulations "generally perform well and, compared to other formulations, their performance degrades less when reducing the number of sampling steps."
- `rf/lognorm(0.00, 1.00)` beats the uniform-time RF and stays competitive with the classic `eps/linear` at 25+ steps; below that, the RF family is the one that holds up best.
- Timestep sampling matters as much as the path: `π_ln(t; m, s) = 1/(s√(2π)) · 1/(t(1−t)) · exp(−(logit(t) − m)²/(2s²))` with `m = 0, s = 1` puts most training mass in the middle of the path, where the target is hardest.
- Sampling t from π instead of uniform is equivalent to weighting the loss by `w_t^π = t/(1−t) · π(t)` (their Eq. 18, in their convention where t = 0 is data and t = 1 is noise).
- Resolution shift: at higher resolution the same image has more pixels but the same signal-to-noise structure per *patch*, so the timestep is remapped as `t_m = √(m/n) · t_n / (1 + (√(m/n) − 1) · t_n)`. For 1024 vs 256 (√(m/n) = 2), `t_n = 0.5` becomes `t_m = 0.667`.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Two curves over the timestep axis: a flat uniform density and a bell-shaped logit-normal density concentrated in the middle of the path.">
<path class="gr" d="M56,40 V170 H440"/>
<text class="s m" x="50" y="174" text-anchor="end">t = 0</text>
<text class="s m" x="440" y="190" text-anchor="middle">t = 1</text>
<text class="s m" x="30" y="44" text-anchor="middle">density</text>
<path class="ln dash" d="M56,90 H440"/>
<path class="la" d="M56,168 C120,166 160,150 200,110 C230,80 250,70 248,70 C246,70 266,80 296,110 C336,150 376,166 440,168"/>
<text class="s m" x="404" y="82" text-anchor="end">uniform</text>
<text class="s ac" x="248" y="56" text-anchor="middle">logit-normal</text>
<text class="s m" x="248" y="202" text-anchor="middle">the middle of the path is where the velocity target is hardest</text>
</svg>
<figcaption>Uniform time spends as much training as possible at the ends, where the target is nearly the mean of the data. Logit-normal spends it in the middle, and that is worth several FID points.</figcaption>
</figure>

**5. It scales.** SD3's MMDiT (8B) uses rectified flow; FLUX.1 (12B) is trained with flow matching; Wan 2.1 (1.3B and 14B) and HunyuanVideo (13B) use flow matching for video. The loss does not get in the way at scale, and the few-step advantage matters more the bigger the model is.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A central box labelled flow matching velocity field, with six boxes around it: image models SD3 8B and FLUX 12B, video Wan 14B and HunyuanVideo 13B, audio Matcha-TTS and Voicebox, robot pi0, protein FoldFlow-2 and FrameFlow, and 3D TRELLIS 2B.">
<defs><marker id="f650r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="112" width="140" height="46" rx="7"/>
<text class="h" x="240" y="132" text-anchor="middle">flow matching</text>
<text class="s m" x="240" y="148" text-anchor="middle">v_θ(x, t)</text>
<rect class="bx" x="12" y="20" width="140" height="48" rx="5"/>
<text x="82" y="40" text-anchor="middle">Image</text>
<text class="s m" x="82" y="58" text-anchor="middle">SD3 8B · FLUX 12B</text>
<rect class="bx" x="12" y="111" width="140" height="48" rx="5"/>
<text x="82" y="127" text-anchor="middle">Video</text>
<text class="s m" x="82" y="143" text-anchor="middle">Wan 14B</text>
<text class="s m" x="82" y="158" text-anchor="middle">HunyuanVideo 13B</text>
<rect class="bx" x="12" y="202" width="140" height="48" rx="5"/>
<text x="82" y="222" text-anchor="middle">Audio</text>
<text class="s m" x="82" y="240" text-anchor="middle">Matcha-TTS · Voicebox</text>
<rect class="bx" x="328" y="20" width="140" height="48" rx="5"/>
<text x="398" y="40" text-anchor="middle">Robot</text>
<text class="s m" x="398" y="58" text-anchor="middle">π0</text>
<rect class="bx" x="328" y="111" width="140" height="48" rx="5"/>
<text x="398" y="131" text-anchor="middle">Protein</text>
<text class="s m" x="398" y="149" text-anchor="middle">FoldFlow-2 · SE(3) FM</text>
<rect class="bx" x="328" y="202" width="140" height="48" rx="5"/>
<text x="398" y="222" text-anchor="middle">3D</text>
<text class="s m" x="398" y="240" text-anchor="middle">TRELLIS 2B</text>
<path class="ln" d="M152,44 L170,116" marker-end="url(#f650r5a)"/>
<path class="ln" d="M152,135 H170" marker-end="url(#f650r5a)"/>
<path class="ln" d="M152,226 L170,154" marker-end="url(#f650r5a)"/>
<path class="ln" d="M310,116 L328,44" marker-end="url(#f650r5a)"/>
<path class="ln" d="M310,135 H328" marker-end="url(#f650r5a)"/>
<path class="ln" d="M310,154 L328,226" marker-end="url(#f650r5a)"/>
</svg>
<figcaption>One objective, many modalities. The same velocity regression trains image and video generators, speech and audio models, robot policies and protein or 3D structure models.</figcaption>
</figure>

## 6. The recipe people actually run

- **Space**: pixels for small images, a VAE latent for large ones. Rectified flow does not change the latent-space argument: 512×512×3 becomes 64×64×4, 48× fewer values per step.
- **Path**: linear interpolation, `x_t = (1−t)x_0 + t x_1`. For images, `x_1` is the (scaled) latent and `x_0` is Gaussian.
- **Target**: velocity `x_1 − x_0`. Some codebases keep ε-prediction and convert; the loss is the same up to a weight.
- **Timestep**: logit-normal (m = 0, s = 1) is the common default; shift it with resolution.
- **Conditioning**: cross-attention for a text encoder, or joint attention in one transformer stream (MMDiT). Drop the condition 10% of the time for CFG.
- **Sampler**: Euler with 20–50 steps is the baseline; midpoint or a higher-order solver helps at low NFE. CFG still applies.
- **Few-step**: reflow (data-free), then distill. Or train a consistency/shortcut/MeanFlow objective directly.

## 7. Few-step sampling: reflow, distill, jump

Four families, in increasing order of how much they change training:

- **Reflow + distillation** (Liu et al., 2022; InstaFlow, 2023): straighten with reflow, then train a one-step student on teacher pairs. InstaFlow turned Stable Diffusion into a one-step text-to-image model: FID 23.3 on MS COCO 5k (vs 37.2 for progressive distillation), 22.4 with a 1.7B network, and 13.1 on COCO 30k in 0.09 s, for 199 A100 GPU days.
- **Consistency models** (Song et al., 2023): train `f(x_t, t)` to be constant along a trajectory, so `f(x_T, T)` is a sample in one call. LCM applied the same idea in a latent space and made it a practical Stable Diffusion speed-up.
- **Shortcut models** (Frans et al., 2024): condition the network on the step size as well as the time, so one network can take a big step or a small one.
- **MeanFlow** (Geng et al., 2025): predict the *average* velocity over an interval instead of the instantaneous one, with an identity relating the two. It trains from scratch with no distillation and reaches FID 3.43 with 1 NFE on ImageNet 256.

The pattern: distillation methods need a teacher, reflow only needs the model itself, and the from-scratch methods fold the average into the loss.

## 8. Beyond images

The same interpolant works wherever you can define a continuous state and a velocity:

- **Speech and audio**: Matcha-TTS trains an ODE decoder with optimal-transport CFM, and gets better quality in fewer synthesis steps than score-matching baselines. Voicebox is a non-autoregressive flow-matching model trained to infill speech, and it does TTS, editing and style transfer with one network.
- **Robotics**: π0 puts a flow-matching action expert on top of a pre-trained VLM and controls robots at up to 50 Hz, including laundry folding. Its predecessor, Diffusion Policy, is the diffusion version of the same idea.
- **Proteins and molecules**: FoldFlow-2 is an SE(3)-equivariant flow matching model for protein backbones. Equivariance is the extra ingredient, not a different loss.
- **3D**: TRELLIS generates structured 3D latents with rectified-flow transformers at up to 2B parameters.
- **Video**: Wan and HunyuanVideo are flow-matching DiTs, as above.

The reason it spreads is structural: any domain with a continuous representation and a way to sample its data gets a generative model from the same ten lines of loss.

## The single fact

Flow matching is a regression on a velocity field, and the only thing that makes it trainable is that the gradient of the intractable marginal loss equals the gradient of the per-sample conditional loss. Everything else is a design choice on top of that identity: the path (VP, VE, linear), the coupling (independent or minibatch OT), the weighting (uniform, logit-normal, shifted), and the number of steps you are willing to spend at inference. Rectified flow is the version that takes the straight line and then keeps straightening it with the model's own outputs.

## Source list

- Lipman, Chen, Ben-Hamu, Nickel, Le. *Flow Matching for Generative Modeling.* arXiv:2210.02747.
- Liu, Gong, Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* arXiv:2209.03003.
- Albergo, Vanden-Eijnden. *Building Normalizing Flows with Stochastic Interpolants.* arXiv:2209.15571 (long version: *Stochastic Interpolants: A Unifying Framework for Flows and Diffusions*, arXiv:2303.08797).
- Lipman, Chen, Ben-Hamu, Le, Matta. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* arXiv:2302.00482.
- Pooladian, Ben-Hamu, Domingo-Enrich, Amos, Lipman, Chen. *Multisample Flow Matching: Straightening Flows with Minibatch Couplings.* arXiv:2304.14772.
- Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3).* arXiv:2403.03206.
- Liu, Zhang, Liu. *InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image Generation.* arXiv:2309.06380.
- Song, Dhariwal, Chen, Sutskever. *Consistency Models.* arXiv:2303.01469.
- Frans, Hafner, Levine, Abbeel. *One Step Diffusion via Shortcut Models.* arXiv:2410.12557.
- Geng, Deng, Bai, Kolter, He. *Mean Flows for One-step Generative Modeling.* arXiv:2505.13447.
- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* arXiv:2006.11239.
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* arXiv:2010.02502.
- Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations.* arXiv:2011.13456.
- Ho, Salimans. *Classifier-Free Diffusion Guidance.* arXiv:2207.12598.
- Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* arXiv:2112.10752.
- Karras et al. *Elucidating the Design Space of Diffusion-Based Generative Models.* arXiv:2206.00364.
- Lu et al. *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling.* arXiv:2206.00927.
- Mehta et al. *Matcha-TTS: A fast TTS architecture with conditional flow matching.* arXiv:2309.03199.
- Le et al. *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale.* arXiv:2306.15687.
- Black et al. *π0: A Vision-Language-Action Flow Model for General Robot Control.* arXiv:2410.24164.
- Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* arXiv:2303.04137.
- Bose et al. *SE(3)-Stochastic Flow Matching for Protein Backbone Generation (FoldFlow).* arXiv:2310.02391.
- Xiang et al. *Structured 3D Latents for Scalable and Versatile 3D Generation (TRELLIS).* arXiv:2412.01506.
- Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models.* arXiv:2503.20314.
- HunyuanVideo Team. *HunyuanVideo: A Systematic Framework For Large Video Generative Models.* arXiv:2412.03603.
- Black Forest Labs. *FLUX.1* model family. https://bfl.ai
- Gao et al. *Diffusion Meets Flow Matching: Two Sides of the Same Coin.* https://diffusionflow.github.io/
