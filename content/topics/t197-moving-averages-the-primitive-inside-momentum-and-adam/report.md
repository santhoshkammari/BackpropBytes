# 197 — Moving averages, the primitive inside momentum and Adam

**Part:** 05 Deep Learning > Optimization — Optimizers & Learning-Rate Schedules > Moving averages — the primitive inside momentum and Adam
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A moving average is the simplest memory in numerical computing: keep a summary of the past and update it with each new value. The **simple moving average (SMA)** keeps the last N values and averages them. The **exponential moving average (EMA)** keeps exactly one number and folds each new value into it:

`v_t = β·v_{t-1} + (1-β)·x_t`, with `0 ≤ β < 1`.

That one line is the primitive under most of deep learning's optimizers: **momentum** is an EMA of gradients, **RMSProp** is an EMA of squared gradients, **Adam** is both plus a bias correction, and an **EMA of weights** is a standard evaluation trick. The same recurrence shows up in signal processing (a one-pole low-pass filter) and in forecasting, where it is called exponential smoothing (Holt 1957; Brown 1959).

## The single core idea

Expand the recursion:

`v_t = (1-β) Σ_{k=0}^{t-1} β^k x_{t-k} + β^t v_0`.

An EMA is a weighted average of **all** past values with geometrically decaying weights: the newest value gets weight `(1-β)`, the one before `(1-β)β`, then `(1-β)β²`, and so on. The weights sum to `1-β^t`, which is why the initial value `v_0` matters early and stops mattering later.

The update is one multiply-add on one stored number: **O(1) time and O(1) memory per step**, no matter how long the stream is. That is the "memory-efficient" in the syllabus line.

The SMA is the finite-window cousin: equal weights on the last N values. It needs the N raw values (a ring buffer), because the value that leaves must be subtracted exactly. The EMA never has to "un-add" anything: old values fade smoothly instead of dropping off a cliff.

| | SMA of the last N | EMA with β |
|---|---|---|
| weights | `1/N` on the last N | `(1-β)β^k` on all past |
| memory | O(N) raw values | O(1) state |
| update | add new, subtract oldest | one multiply-add |
| lag | `(N-1)/2` | `β/(1-β) ≈ 1/(1-β)` |
| matching N | N | `(1+β)/(1-β)` |

The last row is the "equivalent window" convention: `β = (N-1)/(N+1)` gives an EMA with the same centre of mass as an N-point SMA. That is exactly pandas' `ewm(span=N)` (`α = 2/(N+1)`).

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="The EMA update as a loop. The new input x_t is scaled by 1 minus beta and added to a plus. The previous output is delayed one step, scaled by beta, and fed back into the plus, so the whole history lives in one stored number.">
<defs><marker id="p197a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="18" y="53">x_t</text>
<path class="ln" d="M44,48 H70" marker-end="url(#p197a)"/>
<rect class="bxa" x="70" y="28" width="110" height="40" rx="6"/>
<text class="mono" x="125" y="53" text-anchor="middle">× (1−β)</text>
<path class="ln" d="M180,48 H232" marker-end="url(#p197a)"/>
<circle class="bxa" cx="250" cy="48" r="16"/>
<text class="l" x="250" y="54" text-anchor="middle">+</text>
<path class="ln" d="M266,48 H390" marker-end="url(#p197a)"/>
<text class="mono" x="402" y="53">v_t</text>
<path class="ln" d="M380,48 V150 H370" marker-end="url(#p197a)"/>
<rect class="bx" x="290" y="130" width="80" height="40" rx="6"/>
<text class="mono" x="330" y="155" text-anchor="middle">z⁻¹</text>
<path class="ln" d="M290,150 H250" marker-end="url(#p197a)"/>
<rect class="bx" x="170" y="130" width="80" height="40" rx="6"/>
<text class="mono" x="210" y="155" text-anchor="middle">× β</text>
<path class="ln" d="M170,150 V100 H250 V64" marker-end="url(#p197a)"/>
<text class="s m" x="330" y="192" text-anchor="middle">one stored number</text>
<text class="s m" x="210" y="192" text-anchor="middle">fade by β</text>
<text class="mono" x="240" y="214" text-anchor="middle">v_t = β·v_{t−1} + (1−β)·x_t</text>
</svg>
<figcaption>The whole EMA is one add and one multiply per step: keep v, fade it by β, mix in the new value.</figcaption>
</figure>

## Reading β: half-life, age, effective sample size

A β is easier to interpret through derived numbers (for β close to 1):

- **Half-life**: steps until a weight halves, `k½ = ln(½)/ln β`. β=0.9 → 6.6 steps; 0.95 → 13.5; 0.99 → 69; 0.999 → 693.
- **Mean age**: the weighted average of k under `(1-β)β^k` is `β/(1-β)`, about `1/(1-β)`: 9 steps at β=0.9, 99 at 0.99.
- **Effective sample size**: for iid data, `N_eff = (1+β)/(1-β)`: 19 at β=0.9, 199 at 0.99.
- **Noise**: for iid noise of variance σ², `Var(v) = σ²(1-β)/(1+β)`, so the standard deviation shrinks by `√((1-β)/(1+β))`: 0.229 at β=0.9, a 4.4× reduction.

| β | half-life | mean age | N_eff | noise std |
|---|---|---|---|---|
| 0.9 | 6.6 | 9 | 19 | 0.23 σ |
| 0.95 | 13.5 | 19 | 39 | 0.16 σ |
| 0.99 | 69 | 99 | 199 | 0.071 σ |
| 0.999 | 693 | 999 | 1999 | 0.022 σ |

The noise row is the "why it stabilizes training" answer in one formula: the EMA is a low-pass filter, and it attenuates high frequencies. In filter terms `H(z) = (1-β)/(1-βz⁻¹)`: DC gain 1, cutoff at `cos ω_c = 1 - (1-β)²/(2β)`, group delay `β/(1-β)` at DC. The SMA has linear phase (constant delay `(N-1)/2`); the EMA does not, which is why offline signal processing prefers the SMA and streaming systems prefer the EMA.

<figure class="dg">
<svg viewBox="0 0 480 315" role="img" aria-label="Weights on past values for two betas, each row scaled to its first bar. With beta 0.9 the bars fall fast, halving after about 6.6 steps. With beta 0.99 the bars stay almost flat, halving only after about 69 steps.">
<text class="h" x="20" y="22">weight on x_t−k = (1−β)·β^k</text>
<text class="s m" x="20" y="46">β = 0.9: halves every 6.6 steps</text>
<path class="gr" d="M40,140 H400"/>
<rect class="bxa" x="50" y="50" width="28" height="90"/>
<rect class="bxa" x="84" y="59" width="28" height="81"/>
<rect class="bxa" x="118" y="67.1" width="28" height="72.9"/>
<rect class="bxa" x="152" y="74.4" width="28" height="65.6"/>
<rect class="bxa" x="186" y="81" width="28" height="59"/>
<rect class="bxa" x="220" y="86.9" width="28" height="53.1"/>
<rect class="bxa" x="254" y="92.2" width="28" height="47.8"/>
<rect class="bxa" x="288" y="97" width="28" height="43"/>
<rect class="bxa" x="322" y="101.3" width="28" height="38.7"/>
<rect class="bxa" x="356" y="105.1" width="28" height="34.9"/>
<text class="s m" x="20" y="184">β = 0.99: halves every 69 steps</text>
<path class="gr" d="M40,278 H400"/>
<rect class="bx" x="50" y="188" width="28" height="90"/>
<rect class="bx" x="84" y="188.9" width="28" height="89.1"/>
<rect class="bx" x="118" y="189.8" width="28" height="88.2"/>
<rect class="bx" x="152" y="190.7" width="28" height="87.3"/>
<rect class="bx" x="186" y="191.5" width="28" height="86.5"/>
<rect class="bx" x="220" y="192.4" width="28" height="85.6"/>
<rect class="bx" x="254" y="193.3" width="28" height="84.7"/>
<rect class="bx" x="288" y="194.1" width="28" height="83.9"/>
<rect class="bx" x="322" y="195" width="28" height="83"/>
<rect class="bx" x="356" y="195.8" width="28" height="82.2"/>
<text class="s m" x="64" y="296" text-anchor="middle">0</text>
<text class="s m" x="98" y="296" text-anchor="middle">1</text>
<text class="s m" x="132" y="296" text-anchor="middle">2</text>
<text class="s m" x="166" y="296" text-anchor="middle">3</text>
<text class="s m" x="200" y="296" text-anchor="middle">4</text>
<text class="s m" x="234" y="296" text-anchor="middle">5</text>
<text class="s m" x="268" y="296" text-anchor="middle">6</text>
<text class="s m" x="302" y="296" text-anchor="middle">7</text>
<text class="s m" x="336" y="296" text-anchor="middle">8</text>
<text class="s m" x="370" y="296" text-anchor="middle">9</text>
<text class="s m" x="404" y="296">k</text>
</svg>
<figcaption>Each past value is weighted (1−β)β^k: recent values matter most and nothing is dropped abruptly. The two rows have the same weight mass, spread very differently.</figcaption>
</figure>

## Why EMA stabilizes training

Three separate mechanisms, often conflated:

1. **Noise averaging.** SGD gradients are noisy estimates of the true gradient. An EMA over about `N_eff` steps cuts the variance by `(1-β)/(1+β)`, so the update direction is closer to the mean direction. This is the same reason a moving average of a noisy measurement beats the last measurement.
2. **Consistent-direction acceleration.** Momentum accumulates the component of the gradient that keeps pointing the same way and cancels the part that flips. Along a steady direction the step grows by `1/(1-β)`; along an alternating one it shrinks by `1/(1+β)`. In a ravine (one steep, one flat direction) the steep direction oscillates and is damped while the flat direction is accelerated (Goh 2017, Distill, "Why Momentum Really Works").
3. **Adaptive scaling.** Dividing by an EMA of the squared gradient normalizes each parameter by its recent magnitude. A parameter with consistently huge gradients gets a smaller step; one with tiny gradients gets a larger step.

## Momentum is an EMA of gradients

Polyak's heavy ball (1964): `v_t = βv_{t-1} + g_t`, `θ_t = θ_{t-1} - ηv_t`. Define `ṽ = (1-β)v`. Then `ṽ_t = βṽ_{t-1} + (1-β)g_t`, an EMA, and `θ_t = θ_{t-1} - η/(1-β)·ṽ_t`. It is the same trajectory with the learning rate rescaled by `1/(1-β)`. That is why PyTorch's SGD momentum uses `v = βv + g` while Adam uses the `(1-β)` form: two bookkeeping conventions for one object.

For a quadratic with curvature λ, the heavy-ball iteration is stable while `ηλ < 2+2β`: momentum almost doubles the maximum stable learning rate for β near 1. The price is a longer memory, a horizon of about `1/(1-β)` steps. Nesterov's accelerated gradient (1983) uses a look-ahead gradient and gets `O(1/k²)` on smooth convex objectives, versus `O(1/k)` for plain gradient descent.

## RMSProp is an EMA of squared gradients

AdaGrad (Duchi et al. 2011) divides by `√(Σ g²)`, a sum that only grows, so the learning rate decays to zero and progress stops. RMSProp (Hinton's Coursera lecture 6e, 2012, usually cited as Tieleman & Hinton 2012) replaces the sum with an EMA:

`MS_t = β·MS_{t-1} + (1-β)·g_t²`, `θ_t = θ_{t-1} - η·g_t/√MS_t`.

Now the denominator tracks the recent scale instead of the whole history, so the step size can recover after a quiet period. Hinton's slides use β=0.9 ("MeanSquare = 0.9 MeanSquare + 0.1 g²"). RMSProp has **no bias correction**: `MS` starts at 0, so early steps divide by too small a number, and with β=0.999 the warm-up lasts hundreds of steps.

## Adam = momentum + RMSProp + bias correction

Adam (Kingma & Ba 2015) keeps both EMAs:

`m_t = β1·m_{t-1} + (1-β1)·g_t`

`v_t = β2·v_{t-1} + (1-β2)·g_t²`

`m̂_t = m_t/(1-β1^t)`, `v̂_t = v_t/(1-β2^t)`

`θ_t = θ_{t-1} - α·m̂_t/(√v̂_t + ε)`

Why the correction: with `m_0 = v_0 = 0`, for stationary gradients `E[m_t] = (1-β1^t)E[g]` and `E[v_t] = (1-β2^t)E[g²]`, so dividing by `1-β^t` removes the warm-up bias. Without it the ratio is distorted, not just small: at t=1, `m/√v = (1-β1)/√(1-β2)·sign(g) ≈ 3.16·sign(g)` with the defaults, because the second moment (β2=0.999) is much more underestimated than the first (β1=0.9). The correction matters most when β2 is close to 1, which is exactly the Adam paper's point.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The expected second moment is biased low at the start. The curve 1 minus 0.999 to the t rises slowly: 9.5 percent at step 100, 39 percent at step 500, 63 percent at step 1000.">
<text class="h" x="20" y="22">E[v_t] = (1 − β2^t)·E[g²]</text>
<path class="ln" d="M60,210 H430"/>
<path class="ln" d="M60,210 V40"/>
<path class="ln dash" d="M60,50 H430"/>
<text class="s m" x="426" y="44" text-anchor="end">true scale</text>
<text class="s m" x="60" y="232" text-anchor="middle">0</text>
<text class="s m" x="230" y="232" text-anchor="middle">500</text>
<text class="s m" x="400" y="232" text-anchor="middle">1000 steps</text>
<text class="s m" x="52" y="214" text-anchor="end">0</text>
<text class="s m" x="52" y="134" text-anchor="end">0.5</text>
<text class="s m" x="52" y="54" text-anchor="end">1</text>
<polyline class="la" points="60,210 94,194.8 128,181 162,168.5 196,157.2 230,147 264,137.8 298,129.4 332,121.9 366,115 400,108.8"/>
<circle class="fa" cx="94" cy="194.8" r="3"/>
<text class="s ac" x="104" y="190">t=100: 9.5%</text>
<circle class="fa" cx="230" cy="147" r="3"/>
<text class="s ac" x="240" y="142">t=500: 39%</text>
<text class="s m" x="60" y="258">dividing by 1 − β2^t removes the warm-up bias</text>
</svg>
<figcaption>v starts at zero, so early on it is a fraction of the true second moment; the correction rescales it back.</figcaption>
</figure>

Defaults: `α=1e-3`, `β1=0.9`, `β2=0.999`, `ε=1e-8`. The effective step is `Δ = α·m̂/√v̂`:

- With a steady gradient, `|Δ| ≈ α`.
- With a single sparse gradient, `|Δ| → α(1-β1)/√(1-β2) ≈ 3.16α`.
- Rescaling all gradients by c leaves Δ unchanged (for ε→0).

So α is roughly "the step size in parameter units", which is why 1e-3 travels well across models, and why the ratio matters more than the gradient scale.

GPT-3 used `β1=0.9`, `β2=0.95`, `ε=1e-8` and gradient clipping 1.0 (Brown et al. 2020, App. B). β2=0.95 has a half-life of 13.5 steps instead of 693: the second moment forgets a loss spike quickly. AdamW (Loshchilov & Hutter 2019) decouples weight decay from the adaptive moments, `θ ← θ - α·m̂/(√v̂+ε) - α·λ·θ`, instead of adding `λθ` to the gradient where the adaptive denominator would rescale it.

## Weight averaging and EMA

The same EMA applied to the **weights** instead of gradients is a standard evaluation trick. Polyak & Juditsky (1992) showed that averaging iterates accelerates stochastic approximation; SWA (Izmailov et al. 2018) takes an equal average of weights sampled at the end of epochs with a cyclical or constant learning rate, then recalibrates BatchNorm statistics with a forward pass. Mean Teacher (Tarvainen & Valpola 2017) uses an EMA of weights, the "teacher", as a stable target for the student. In PyTorch both are `torch.optim.swa_utils.AveragedModel`, with `get_ema_multi_avg_fn(decay)` (default 0.999) for the EMA form:

`W_t^EMA = decay·W_{t-1}^EMA + (1-decay)·W_t`.

Why it helps: the EMA sits at a local average of the trajectory, which is flatter than the final iterate and averages out SGD noise. A 2024 study (Morales-Brotons et al., arXiv:2411.18704) finds EMA weights often generalize better, are more robust to label noise and better calibrated, and need less learning-rate decay.

Two naming traps:
- **PyTorch BatchNorm** `momentum=0.1` means `x_new = 0.9·x_old + 0.1·x_batch`, i.e. β=0.9 in EMA terms; `momentum=None` gives a cumulative average.
- **Momentum in SGD** (`v = βv + g`) versus **momentum in Adam** (`m = βm + (1-β)g`): same β, different scale, absorbed into the learning rate.

## The single fact

**A moving average is memory in one number: the EMA `v_t = βv_{t-1} + (1-β)x_t` is a geometric weighted average of all past values (weight `(1-β)β^k` on `x_{t-k}`), updated in O(1) time and space, with half-life `ln ½/ln β` and effective sample size `(1+β)/(1-β)`, low-passing noise by `(1-β)/(1+β)` in variance. Momentum is this EMA on gradients (rescaled by `1/(1-β)`), RMSProp is this EMA on squared gradients, Adam is both with bias correction `m̂ = m/(1-β1^t)`, `v̂ = v/(1-β2^t)` and defaults 0.9/0.999/1e-3/1e-8, and the same recurrence averages weights for evaluation (SWA is the equal-weight variant).**

## What is still missing

- A worked numerical trace of Adam on a 2D quadratic (the step-size statements are derived, not plotted).
- The full convergence analysis of Adam and its known failure cases (Reddi et al. 2018, AMSGrad) — the optimizer-lineage topic covers these.
- How β schedules (β2 warm-up, cosine learning-rate decay) interact with the EMA horizon in large training runs.

## Next targets

- The optimizer lineage: SGD → Momentum/Nesterov → AdaGrad/RMSprop → Adam → AdamW → Muon.
- Learning-rate schedules, and where EMA horizons show up in them.
