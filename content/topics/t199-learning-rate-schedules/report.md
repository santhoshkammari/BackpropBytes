# 199 — Learning-rate schedules

**Part:** 05 Deep Learning · Optimization — Optimizers & Learning-Rate Schedules
**Status:** done
**Started:** 2026-12-21
**Method:** Section long read first (`content/book/ch08/01-optimization-algorithms-schedules.md`) → primary papers and framework docs → notes → report

## What we are looking at

An optimizer decides the *direction* of each update. The learning-rate (LR) schedule decides the *length* of that update at every step. Same optimizer, same data, different schedule can mean the difference between "converges" and "converges to something that generalizes".

The whole field is one question asked at three time scales:

- at the start: how do we get moving without blowing up? (warmup)
- in the middle: how long do we keep taking big steps? (constant, step, polynomial, cosine)
- at the end: how do we settle? (decay, cooldown, averaging)

## Why schedules matter

Three independent reasons, each with its own source.

**1. Noise never disappears with a constant step.** SGD sees a noisy gradient `g = ∇L + ε`. In the stochastic-approximation view, the step sequence must satisfy the Robbins–Monro conditions

```
Σ η_t = ∞        and        Σ η_t² < ∞
```

for the iterate to converge to the solution instead of a noise ball around it ([Robbins & Monro 1951](https://doi.org/10.1214/aoms/1177729586); conditions restated in [Convergence of Stochastic Approximation, §2](https://arxiv.org/abs/2205.01303)). A constant LR satisfies the first but not the second. `η_t ∝ 1/t` or `1/√t` satisfies both. That is the mathematical reason every serious recipe ends with a decay, not a flat line.

**2. The schedule has to match the budget.** Cosine decay is only optimal when its cycle length equals the number of steps you actually run; a cosine cut short or stretched long is a different, worse schedule ([Hoffmann et al. 2022](https://arxiv.org/abs/2203.15556), argued in [Hägele et al. 2024, §2](https://arxiv.org/abs/2405.18392)). This is why "when do I stop?" and "what schedule?" cannot be answered separately.

**3. The end of training is where the model settles.** During a cooldown the loss drops sharply, and Hägele et al. show the same drop appears when linearly interpolating weights between the checkpoint before and after the cooldown. Their reading: the decay walks the model into a connected minimum basin, not around it. Big steps explore; small steps finish.

A fourth, more speculative reason is regularization. Smith argues a large LR in the middle of training keeps the model out of sharp minima, acting like a regularizer ([Smith & Topin, Super-Convergence](https://arxiv.org/abs/1708.07120)). The flat-vs-sharp evidence is suggestive, not settled; treat it as a hypothesis, not a law.

## Constant learning rates

The baseline: `η_t = η` for every step.

It is not useless.

- **Prototyping.** Adam at `1e-3` with no schedule gets a pipeline running and reveals data bugs. Optimize the recipe later.
- **Short fine-tuning.** On a pretrained model, a small constant LR for a few hundred steps is often enough, and the pretrained weights are already near a good basin.
- **The first phase of modern schedules.** Every cosine, every WSD, every warmup+decay is constant somewhere in its middle.

Where it fails: run long enough and the loss stops improving and starts bouncing. The bounce amplitude scales with the LR; the final model is a noisy sample near the optimum rather than a settled one. The Robbins–Monro argument above says why this is expected, not bad luck.

The modern compromise is **constant LR plus a cooldown** (also called WSD, see below): keep the constant phase for as long as you like, then anneal at the end. You get most of the constant-LR convenience (no need to fix the total budget up front) and the settling benefit of decay.

## Step decay

The classic. Multiply the LR by `γ` every `s` steps:

```
η_t = η_0 · γ^⌊t / s⌋              e.g. γ = 0.1 every 30 epochs
```

PyTorch's `StepLR(optimizer, step_size, gamma)` is exactly this, and `MultiStepLR` lets you list arbitrary milestones instead of a fixed period ([PyTorch StepLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.StepLR.html)).

The recipe that made it famous is the ResNet recipe: SGD, LR 0.1, "divided by 10 when the error plateaus" ([He et al. 2016, §3.4](https://arxiv.org/abs/1512.03385)). For CIFAR the same paper divides by 10 at 32k and 48k iterations and stops at 64k. AlexNet-era and many vision papers used a similar 10× drop at fixed milestones.

What it gets right: simple, interpretable, and it works well with SGD+momentum on convolutional nets. What it gets wrong:

- the drops are discontinuities: the model cruises at one LR, then the rug is pulled and a few epochs are spent re-adjusting;
- milestones are extra hyperparameters tuned against the validation set;
- it ignores the remaining budget, so the tail may be far too long or too short.

Step decay survives in vision training recipes and in `ReduceLROnPlateau`-style metric-driven variants. For transformers it has been replaced by smooth schedules.

## Polynomial decay

A smooth family that contains linear decay as a special case:

```
η_t = (η_0 − η_end) · (1 − t/T)^p + η_end
```

- `p = 1`: linear decay (BERT's schedule after warmup).
- `p = 2`: quadratic, drops fast early and lingers near the floor.
- `p = 0.5`: square root, stays high longer then falls steeply at the end.

Both major frameworks ship it: Keras `PolynomialDecay(initial_learning_rate, decay_steps, end_learning_rate, power=1.0)` ([TF docs](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/schedules/PolynomialDecay)) and `torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters, power)`, whose LR is `base_lr · (1 − last_epoch/total_iters)^power` ([PyTorch docs](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.PolynomialLR.html)).

BERT is the canonical user: Adam at `1e-4`, warmup over 10,000 steps, then linear decay, 1M steps total ([Devlin et al. 2019, App. A.2 / §3](https://arxiv.org/abs/1810.04805)). Hugging Face exposes the same shape as `get_polynomial_decay_schedule_with_warmup`, which is why the family is everywhere in fine-tuning code.

The `p` knob is the whole point: it controls how much of the budget is spent at high LR versus near the floor. Cosine is a different curve with a similar goal; polynomial is simpler to compute and easier to extend past `T` (the LR just stays at `η_end`).

## Warmup: surviving the first few steps

Warmup means starting below the target LR and ramping up:

```
η_t = η_peak · t / T_warmup        for t < T_warmup
```

Why bother, when the theory says big steps early is exactly what you want on a high plateau? Because the first gradients are not trustworthy.

- **Weights are random, so gradients are mostly noise in arbitrary directions.**
- **Adam's moments start at zero.** Bias correction rescales them, but `v` is estimated from a handful of squared gradients, so the effective step size is wild. Liu et al. (2020) trace early instability to the variance of Adam's adaptive denominator.
- **BatchNorm running statistics are not stable yet.**
- **For large batches, the linear scaling rule breaks down early.** Goyal et al. found that when the network changes quickly, the rule's assumption (gradients roughly constant along the path) fails, and a large LR causes an error spike ([Goyal et al. 2017, §2.2](https://arxiv.org/abs/1706.02677)).

Goyal et al.'s ImageNet numbers make the case: 8k batch with no warmup 24.84 ± 0.37 top-1 error, constant warmup 25.88 ± 0.56, gradual warmup 23.74 ± 0.09, against a 256-batch baseline of 23.60 ± 0.12. Constant warmup was *worse* than none, because the jump out of it caused a spike that never recovered.

Transformers made warmup standard. The original Transformer uses a linear ramp of 4,000 steps followed by inverse-square-root decay ([Vaswani et al. 2017, §5.3](https://arxiv.org/abs/1706.03762)):

```
η_t = d_model^(−1/2) · min(t^(−1/2), t · T_w^(−3/2))
```

The two terms cross exactly at `t = T_w`, so the ramp and the decay join at the peak without a kink. BERT warmed up for 10k steps; GPT-3 for 375M tokens out of 300B ([Brown et al. 2020, App. B](https://arxiv.org/abs/2005.14165)); LLaMA for 2,000 steps ([Touvron et al. 2023, §2.3](https://arxiv.org/abs/2302.13971)).

Why transformers in particular? Xiong et al. prove that at initialization, a Post-LN transformer has large expected gradients near the output layer, so a large LR there is unstable; warmup avoids it. For Pre-LN transformers the gradients are well behaved, and they show warmup can be removed ([Xiong et al. 2020](https://arxiv.org/abs/2002.04745)). So warmup is not a law of nature: it is insurance against a badly scaled start.

How long? There is no universal percentage. In long pretraining runs warmup is a small fixed prefix (0.1%–1% of steps); for short fine-tuning runs 5–10% is common, and the long read's 5–10% rule of thumb fits that case. Goyal et al. report results are robust to the exact warmup length as long as the ramp is gradual.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Gradient magnitude by layer at initialization. Post-LN: bars grow toward the output layer, so the last layers get huge gradients. Pre-LN: bars stay flat across depth.">
<text class="h" x="20" y="22">Gradient scale at init</text>
<text class="h" x="20" y="46">Post-LN</text>
<text class="h" x="260" y="46">Pre-LN</text>
<path class="ln" d="M30,200 H220 M260,200 H450"/>
<rect class="bxw" x="40" y="180" width="22" height="20"/>
<rect class="bxw" x="70" y="170" width="22" height="30"/>
<rect class="bxw" x="100" y="155" width="22" height="45"/>
<rect class="bxw" x="130" y="135" width="22" height="65"/>
<rect class="bxw" x="160" y="110" width="22" height="90"/>
<rect class="bxw" x="190" y="80" width="22" height="120"/>
<rect class="bxo" x="270" y="110" width="22" height="90"/>
<rect class="bxo" x="300" y="115" width="22" height="85"/>
<rect class="bxo" x="330" y="120" width="22" height="80"/>
<rect class="bxo" x="360" y="122" width="22" height="78"/>
<rect class="bxo" x="390" y="125" width="22" height="75"/>
<rect class="bxo" x="420" y="128" width="22" height="72"/>
<text class="s m" x="30" y="218">layer 1</text>
<text class="s m" x="220" y="218" text-anchor="end">output</text>
<text class="s m" x="260" y="218">layer 1</text>
<text class="s m" x="450" y="218" text-anchor="end">output</text>
<text class="s wa" x="125" y="238" text-anchor="middle">grows with depth: warmup needed</text>
<text class="s ok" x="355" y="238" text-anchor="middle">flat: warmup optional</text>
</svg>
<figcaption>At initialization Post-LN gradients swell toward the output, so the first steps need a small LR; Pre-LN keeps them flat (Xiong et al. 2020).</figcaption>
</figure>

## Cosine annealing: the modern default

Cosine annealing drives the LR along half a cosine wave from peak to floor:

```
η_t = η_min + ½ (η_max − η_min) · (1 + cos(π · t / T))
```

At `t = 0` the cosine is 1 and `η = η_max`; at `t = T` it is −1 and `η = η_min`. The curve is flat at both ends, steep in the middle, so it spends more time near the peak early and more time near the floor late than a linear decay of the same area.

It comes from **SGDR** (Loshchilov & Hutter, ICLR 2017), which introduced cosine annealing together with *warm restarts*: every `T_i` epochs the LR snaps back to `η_max` and the cycle repeats, with `T_mult` often doubling the next period. Their CIFAR results were state of the art at the time (3.14% CIFAR-10, 16.21% CIFAR-100) ([SGDR, arXiv:1608.03983](https://arxiv.org/abs/1608.03983)).

The version that took over transformers is the half without restarts. PyTorch's `CosineAnnealingLR` says so explicitly: "Although SGDR includes periodic restarts, this implementation performs cosine annealing without restarts" ([PyTorch docs](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)). One cycle, length equal to the run.

Why it became the default:

- **Smooth.** No discontinuity to recover from, unlike step decay.
- **Self-adjusting shape.** Slow at the start, slow at the end, fast in the middle, which matches "explore, then settle".
- **Well tested at scale.** GPT-3 used cosine decay to 10% of peak over 260B tokens, then held 10% for the rest ([Brown et al. 2020](https://arxiv.org/abs/2005.14165)). LLaMA used cosine to 10% with 2,000 warmup steps ([Touvron et al. 2023](https://arxiv.org/abs/2302.13971)). The Chinchilla scaling laws were fit with a cosine matched to each run's token budget.

Two knobs matter in practice:

- **The floor.** GPT-3 and LLaMA stop at 10% of peak. Hägele et al. find decaying closer to zero improves the final loss, but can hurt downstream metrics, which they attribute to early saturation; they recommend sweeping peak and floor independently.
- **The length.** `T` must equal the number of steps you will really run. If you extend training, you are now on a schedule you did not plan, which is exactly the problem WSD solves.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Learning rate over time for four families, all at the same peak. Constant stays flat. Step decay holds flat and drops in sudden steps. Polynomial with power two falls fast early and flattens. Cosine falls slowly at first, fast in the middle, slowly at the end.">
<text class="s m" x="60" y="34">learning rate</text>
<path class="ln" d="M60,44 V220 H460"/>
<text class="s m" x="460" y="238" text-anchor="end">step</text>
<path class="lw dash" d="M60,64 H460"/>
<path class="lw" d="M60,64 H200 V112 H330 V160 H460"/>
<path class="la" d="M60,64 Q240,190 460,210"/>
<path class="lo" d="M60,64 L100,67.6 L140,77.9 L180,94.1 L220,114.4 L260,137 L300,159.6 L340,179.9 L380,196.1 L420,206.4 L460,210"/>
<path class="lw dash" x1="60" y1="246" x2="90" y2="246"/>
<text class="s" x="98" y="250">constant</text>
<path class="lw" d="M190,246 H220"/>
<text class="s" x="228" y="250">step decay</text>
<path class="la" d="M60,268 H90"/>
<text class="s" x="98" y="272">polynomial p=2</text>
<path class="lo" d="M240,268 H270"/>
<text class="s" x="278" y="272">cosine</text>
</svg>
<figcaption>Same peak, four shapes: the schedule is the choice of how quickly to spend the LR budget, and cosine is the smooth middle ground.</figcaption>
</figure>

### Cosine with warm restarts (SGDR)

Restarts are still useful in vision and in ensembles. Each cycle ends at a low LR (a good checkpoint for free) and then jumps back up, which can kick the model out of a local minimum; doubling `T_mult` gives later cycles more time.

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=10, T_mult=2)   # 10 epochs, then 20, then 40 ...
```

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Cosine warm restarts: three cosine cycles, each about twice as long as the previous one. The learning rate returns to its peak at every restart.">
<text class="s m" x="50" y="34">learning rate</text>
<path class="ln" d="M50,40 V190 H460"/>
<path class="la" d="M60,50 L75,69 L90,115 L105,161 L120,180"/>
<path class="la" d="M120,50 L150,69 L180,115 L210,161 L240,180"/>
<path class="la" d="M240,50 L295,69 L350,115 L405,161 L460,180"/>
<line class="gr dash" x1="120" y1="46" x2="120" y2="190"/>
<line class="gr dash" x1="240" y1="46" x2="240" y2="190"/>
<text class="s ac" x="126" y="206">restart</text>
<text class="s ac" x="246" y="206">restart</text>
<text class="s m" x="460" y="206" text-anchor="end">step</text>
<text class="s" x="70" y="170">T₀</text>
<text class="s" x="160" y="170">2T₀</text>
<text class="s" x="330" y="170">4T₀</text>
</svg>
<figcaption>With T_mult = 2 each cycle doubles: short cycles give usable models fast, long cycles polish them.</figcaption>
</figure>

## Warmup-stable-decay (WSD) and one-cycle

**WSD** splits training into three named phases: linear warmup, a long constant "stable" phase, then a short decay. MiniCPM popularized it ([Hu et al. 2024](https://arxiv.org/abs/2404.06395)): the stable phase does not depend on the total budget, so you can stop at any checkpoint (or keep going), and a ~10% cooldown recovers cosine-level loss. MiniCPM used exponential decay with a 5,000-step half-life; 10% cooldown was enough, 2.5% was not.

Hägele et al. formalized the same idea as "constant LR + cooldown" and tested it against cosine at 210M, 1B and 8B scale. With a cooldown of 10–20% the loss matches a cosine run of the same length, and a `1 − √u` cooldown shape beats a linear one. The practical payoff: you do not have to choose the total number of steps before the first update.

```
WSD(T; s) =  (s/W)·η        s < W          warmup
             η             W ≤ s < T      stable
             f(s − T)·η    T ≤ s < S      decay
```

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Cosine versus warmup-stable-decay. Cosine falls from the peak across the whole run. WSD warms up, holds the peak, then decays in the last tenth. From two mid-run checkpoints, short dashed decays branch off, showing that any stable checkpoint can be finished later.">
<text class="s m" x="50" y="34">learning rate</text>
<path class="ln" d="M50,40 V200 H460"/>
<path class="la" d="M60,50 L100,52 L140,60 L180,76 L220,98 L260,122 L300,146 L340,166 L380,182 L420,192 L460,196"/>
<path class="lo" d="M60,50 H380 L460,196"/>
<path class="lo dash" d="M260,50 L330,120 L460,196"/>
<path class="lo dash" d="M180,50 L270,130 L460,196"/>
<text class="s ac" x="110" y="96">cosine</text>
<text class="s ok" x="460" y="36" text-anchor="end">WSD: stable, then cooldown</text>
<text class="s m" x="120" y="160">branch from any</text>
<text class="s m" x="120" y="176">checkpoint</text>
<text class="s m" x="460" y="216" text-anchor="end">step</text>
</svg>
<figcaption>Cosine must know the finish line at step one; WSD holds the peak and decides when to cool down, so one run can be finished at several budgets.</figcaption>
</figure>

**One-cycle** ([Smith, 2018](https://arxiv.org/abs/1708.07120)) goes further: ramp the LR up to a value *above* the usual peak, then anneal far below the start, while momentum moves inversely (high momentum when LR is low, lower momentum at the peak). The high-LR middle is claimed to act as a regularizer, so other regularization should be reduced. Smith calls the resulting speed-up *super-convergence*. PyTorch's `OneCycleLR` implements it with `pct_start` for the ramp fraction and cosine annealing by default.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="One-cycle policy. Top: learning rate ramps from a small value to a peak at 30 percent of steps, then anneals below the start. Bottom: momentum does the opposite, lowest at the peak and highest at the ends.">
<text class="s m" x="56" y="32">learning rate</text>
<path class="ln" d="M50,36 V150 H460"/>
<path class="lw" d="M55,140 L150,58 L250,80 L350,126 L455,144"/>
<line class="gr dash" x1="150" y1="40" x2="150" y2="150"/>
<text class="s ac" x="156" y="50">peak, 30% of steps</text>
<text class="s" x="62" y="116">ramp up</text>
<text class="s" x="330" y="102">anneal below start</text>
<text class="s m" x="56" y="188">momentum</text>
<path class="ln" d="M50,192 V266 H460"/>
<path class="lo" d="M55,202 L150,258 L250,240 L350,212 L455,204"/>
<text class="s ok" x="250" y="282" text-anchor="middle">lowest momentum at the peak learning rate</text>
</svg>
<figcaption>One cycle, two mirrored curves: the LR peak is where momentum is lowest, and both taper at the end.</figcaption>
</figure>

## Practical recipe and gotchas

The default that covers most work: **AdamW + linear warmup + cosine decay to 10%** (or WSD if the run length is uncertain). Task-specific deviations worth knowing:

| Setting | Schedule |
|---|---|
| Vision from scratch (ResNet/ConvNet) | SGD+momentum, LR 0.1, cosine or step decay |
| Vision fine-tune | AdamW, 1e-4 to 5e-5, short cosine or linear |
| NLP / Transformer | AdamW, 1e-4 to 5e-4, 5–10% warmup, cosine |
| LLM pretraining | AdamW, ~3e-4, warmup 0.1–1%, cosine to 10% or WSD |
| Quick prototype | Adam, 1e-3, no schedule |

Gotchas that cost real runs:

- **Order matters.** Call `optimizer.step()` then `scheduler.step()`. PyTorch skips the first scheduler step (`step()` on epoch 0 is the initial LR), which surprises people counting epochs.
- **Per-batch schedulers must step per batch.** `OneCycleLR` is the classic trap: stepping it per epoch stretches the cycle and quietly lowers accuracy. It does not crash. It just gives a mediocre model.
- **Save the scheduler.** Checkpoint `model.state_dict()`, `optimizer.state_dict()` *and* `scheduler.state_dict()`. Without the scheduler state, a resumed run restarts warmup from step 0.
- **`T_max` is not the number of epochs in your loop.** It is the total number of scheduler steps; with per-batch stepping that is `epochs × steps_per_epoch`.
- **`ReduceLROnPlateau` is not a schedule.** It is a feedback controller: it drops LR when a metric stalls. It is the right tool when you cannot predict the budget, and the wrong tool when you can.
- **Warmup does not fix a bad peak.** If the model diverges after warmup, lower the peak; a longer ramp only delays the spike.

The LR range test is the cheap way to pick the peak: increase LR exponentially for a few hundred batches and plot loss against LR (log scale). Pick the steepest descending region, not the minimum ([Smith 2018](https://arxiv.org/abs/1803.09820)).

```python
# warmup + cosine in one lambda, per batch
warm, total = int(0.01 * total_steps), total_steps
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warm,
                       0.5 * (1 + math.cos(math.pi * min(1, (s - warm) / (total - warm))))))
for batch in loader:
    ...; opt.step(); sched.step()    # scheduler after optimizer, every batch
```

## Recall

1. Why does a constant learning rate fail to converge in the noisy setting, and what condition does decay fix?
2. What is the difference between the warmup problem for Post-LN and Pre-LN transformers?
3. Why is cosine decay usually preferred over step decay, and what is its main practical limitation?
4. How does WSD remove that limitation?
5. What is the `OneCycleLR` stepping gotcha?

<details><summary>Answers</summary>

1. With noise the iterate only converges if the step sizes satisfy Ση = ∞ and Ση² < ∞ (Robbins–Monro). A constant step keeps injecting noise of size η², so the model ends in a noise ball instead of at the optimum.
2. Post-LN has large expected gradients near the output at initialization, so early big steps are unstable and warmup matters; Pre-LN has well-behaved gradients and warmup can be dropped (Xiong et al. 2020).
3. Cosine is smooth (no shock at a drop), keeps the LR moderate for a long stretch, and has a gentle tail to settle. Its limitation is that it must be matched to the total number of steps, which you often do not know in advance.
4. WSD keeps the LR constant for most of training and spends a short decay only at the end. The stable phase does not depend on the budget, so you can branch a cooldown from any checkpoint and still match cosine.
5. `OneCycleLR` is stepped per batch, not per epoch. Stepping per epoch stretches the schedule and silently lowers final accuracy.

</details>

## Sources

- Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* — https://arxiv.org/abs/1608.03983
- PyTorch `CosineAnnealingLR`, `StepLR`, `PolynomialLR` docs — https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html
- Keras `PolynomialDecay` docs — https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/schedules/PolynomialDecay
- Goyal et al., *Accurate, Large Minibatch SGD* — https://arxiv.org/abs/1706.02677
- Vaswani et al., *Attention Is All You Need* — https://arxiv.org/abs/1706.03762
- Xiong et al., *On Layer Normalization in the Transformer Architecture* — https://arxiv.org/abs/2002.04745
- Devlin et al., *BERT* — https://arxiv.org/abs/1810.04805
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3) — https://arxiv.org/abs/2005.14165
- Touvron et al., *LLaMA* — https://arxiv.org/abs/2302.13971
- He et al., *Deep Residual Learning for Image Recognition* — https://arxiv.org/abs/1512.03385
- Smith & Topin, *Super-Convergence* — https://arxiv.org/abs/1708.07120
- Smith, *A disciplined approach to neural network hyper-parameters* — https://arxiv.org/abs/1803.09820
- Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* — https://arxiv.org/abs/2405.18392
- Hu et al., *MiniCPM* (WSD) — https://arxiv.org/abs/2404.06395
- *How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining* — https://arxiv.org/abs/2511.18903
- *Power Scheduler* — https://arxiv.org/abs/2408.13359
- Robbins & Monro, *A Stochastic Approximation Method* (1951) — https://doi.org/10.1214/aoms/1177729586
- *Convergence of Stochastic Approximation via Martingale and Converse Lyapunov Methods* (restates the step-size conditions) — https://arxiv.org/abs/2205.01303
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla) — https://arxiv.org/abs/2203.15556

## Related on BackpropBytes

- [198 — Optimizer lineage](../topics/198-optimizer-lineage.html) *(sibling topic in the same section)*
- [ch08/01 Optimization Algorithms & Schedules](../notes/optimization-algorithms-schedules.html) *(section long read)*
- [05 Deep Learning](../parts/05-deep-learning.html)
