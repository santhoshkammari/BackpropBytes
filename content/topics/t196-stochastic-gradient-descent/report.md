# 196 — Stochastic gradient descent

**Part:** 05 Deep Learning
**Section:** Optimization — Optimizers & Learning-Rate Schedules
**Status:** done
**Started:** 2026-12-21
**Method:** Search → read primary sources → cross-check every number → notes with diagrams

## What it is

Training a model means minimizing an average loss over `n` examples:

```
F(θ) = (1/n) Σ_i ℓ_i(θ)          ∇F(θ) = (1/n) Σ_i ∇ℓ_i(θ)
```

`θ` is the parameter vector (`d` numbers), `ℓ_i` is the loss on example `i`. Batch gradient descent computes that average exactly before every step. Stochastic gradient descent (SGD) replaces the average with the gradient of one example (or a small batch) and steps immediately.

The name is historical: "stochastic" because the step direction is a random variable, "gradient descent" because the expected direction is the gradient. It is the workhorse of deep learning and predates backpropagation: Robbins & Monro (1951) and Kiefer & Wolfowitz (1952) introduced the stochastic approximation scheme, and LeCun's LeNet used it on MNIST in 1998.

## Vanilla SGD: the simplest step

```
sample i_t uniformly from {1, …, n}
g_t = ∇ℓ_{i_t}(θ_t)
θ_{t+1} = θ_t − η_t g_t
```

That is the whole algorithm: no momentum, no adaptive per-parameter rates, no weight decay. Those are add-ons (topics 197–199); "vanilla" means the bare update.

- `η_t` is the learning rate (step size).
- `g_t` is one example's gradient: `d` numbers, cost `O(d)` to compute (one forward and one backward pass).
- The index `i_t` is uniform in theory. In practice it comes from a shuffled epoch (see below).

Robbins & Monro proved convergence for step sizes that satisfy

```
Σ_t η_t = ∞        Σ_t η_t² < ∞
```

The first condition gives an infinite travel budget (so you can reach the optimum from anywhere); the second makes the accumulated noise variance finite (so you eventually stop wandering). `η_t = c/t` works; a constant `η` does not converge exactly, it converges to a neighborhood (the noise ball).

## Batch gradient descent

Also called full-batch gradient descent, or just gradient descent. With `b = n`:

```
θ_{t+1} = θ_t − η ∇F(θ_t)
```

Properties:

- **Exact direction.** Every step uses all the data. No sampling noise.
- **Cost `O(n d)` per step.** One step is one full pass over the dataset.
- **One step per epoch.** An epoch of work buys exactly one update.
- **Linear convergence on nice problems.** If `F` is `μ`-strongly convex and `L`-smooth, with `η = 1/L`:

  ```
  F(θ_k) − F* ≤ (1 − 1/κ)^k (F(θ_0) − F*),   κ = L/μ
  ```

  so `O(κ log(1/ε))` steps, each costing `n` example-gradients: `O(n κ log(1/ε))` gradient evaluations in total.
- **Deterministic.** It follows the gradient exactly; at a saddle point the gradient is zero and it stops, even if that point is not a minimum.

## The full-gradient bottleneck

The exact gradient is a luxury the problem cannot afford when `n` is large:

1. **Cost scales with the dataset.** Doubling the data doubles the price of one step. With `n = 10^9` examples, a single step is a billion forward/backward passes.
2. **Latency.** You cannot update until the whole pass is done. In an online or streaming setting the data never ends, so a full pass may never finish.
3. **Redundancy.** Many examples carry nearly the same gradient. Averaging a million near-identical directions buys little over averaging a thousand.
4. **Memory and I/O.** A full gradient wants all examples (or a full sweep) available; SGD only needs one batch at a time.
5. **Diminishing returns per unit of work.** What matters is loss decrease per gradient evaluation, not per step. A full step is `n` evaluations; `n` SGD steps are also `n` evaluations but change the parameters `n` times.

Bottou's point is sharpest in this form: SGD is *not* a gradient descent method in the classical sense, because it does not minimize the same function at every iteration. It minimizes `F` only on average. What it does have is the right expected direction at a fraction of the price.

## Single-example sampling

Take `b = 1`: at each step draw one index uniformly and use its gradient.

- **Unbiased.** `E[g_t | θ_t] = ∇F(θ_t)`. On average the step points along the true gradient.
- **Noisy.** The noise covariance is the spread of the per-example gradients:

  ```
  Σ(θ) = (1/n) Σ_i (∇ℓ_i − ∇F)(∇ℓ_i − ∇F)ᵀ
  E[||g − ∇F||²] = tr Σ(θ)
  ```

- **The noise does not vanish at the optimum.** At a minimizer `∇F = 0`, but each example still has its own non-zero gradient; they cancel only in the average. This is the defining difficulty of SGD and the reason a constant step size cannot converge exactly.
- **Cost `O(d)` per step**, independent of `n`.
- **Extreme variance.** In the worst case a single example points almost anywhere. In practice the variance is tamed by the batch size, the step size, and averaging over steps.

In practice `b = 1` is rarely used on hardware, but it is the conceptual limit and is still common in online learning and some RL settings.

## The stochastic gradient direction

A common misconception: "SGD is gradient descent with a cheap approximate gradient, so it goes downhill." It does not, step by step.

- **It is not a descent direction.** `gᵀ ∇F` can be negative. The smoothness inequality only bounds the *expected* loss:

  ```
  E[F(θ_{t+1})] ≤ F(θ_t) − η ||∇F(θ_t)||² + (η² L / 2) E[||g_t||²]
  ```

  For small enough `η` the right side is below `F(θ_t)`, so the expected loss decreases. Any single step can increase it.
- **It is unbiased, not accurate.** The error `g − ∇F` has mean zero and covariance `Σ`. Over many steps with decaying `η`, the errors average out; that is why the method converges at all.
- **The noise is not isotropic in general.** `Σ(θ)` depends on the current point and on the curvature. Analyses that assume isotropic noise are a simplification, useful for the noise-ball formula but not literally true.
- **Noise is not only a nuisance.** It helps escape strict saddle points (Ge et al., 2015), and it can improve generalization (Smith et al., 2020); SGD's noise has also been argued to favor flatter minima (Jastrzębski et al., 2018). Large-batch training removes some of that noise, which is why it needs other regularization.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Four single-example gradients scatter around the full gradient. Their average is the full gradient, so one sample is an unbiased but noisy estimate.">
<defs>
<marker id="r196b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="r196b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">One example is unbiased, not accurate</text>
<path class="la" d="M60,210 L280,60" marker-end="url(#r196b1)"/>
<path class="la" d="M60,210 L330,100" marker-end="url(#r196b1)"/>
<path class="la" d="M60,210 L285,120" marker-end="url(#r196b1)"/>
<path class="la" d="M60,210 L320,70" marker-end="url(#r196b1)"/>
<ellipse class="gr dash" cx="304" cy="88" rx="42" ry="40"/>
<path class="lo" d="M60,210 L304,88" marker-end="url(#r196b2)"/>
<circle class="fo" cx="60" cy="210" r="3"/>
<text class="s ac" x="250" y="45">g₁</text>
<text class="s ac" x="352" y="112">g₂</text>
<text class="s ac" x="255" y="145">g₃</text>
<text class="s ac" x="348" y="58">g₄</text>
<text class="s m" x="60" y="238">thin g_i = ∇ℓ_i(θ): mean ∇F, covariance Σ</text>
<text class="s ok" x="60" y="256">thick = ∇F(θ): the average direction</text>
</svg>
<figcaption>Single-example gradients scatter around the full gradient (the dashed circle is the noise); their average is the full gradient, so the direction is right on average and wrong on any one step.</figcaption>
</figure>

## The mini-batch compromise

Averaging `b` examples gives the estimator everyone actually uses:

```
g_B = (1/b) Σ_{i∈B} ∇ℓ_i(θ)
E[g_B] = ∇F          Var(g_B) = Σ / b
```

- **Variance falls as `1/b`.** The standard deviation falls as `1/√b`. Going from batch 1 to 16 cuts the gradient noise by 4; to 100 cuts it by 10. This `1/b` law is exact for independent uniform sampling.
- **Finite-population correction.** Sampling a batch *without* replacement from `n` examples multiplies the variance by `(n − b)/(n − 1)`. For `b ≪ n` it is negligible; for `b → n` the variance goes to zero (the full gradient).
- **Cost `O(b d)` per step**, and `n/b` steps per epoch. An epoch always costs `O(n d)`, whatever `b` is.
- **Hardware changes the arithmetic.** On a GPU a batch of 32–256 often costs almost the same wall-clock as a batch of 1, because the matrix operations are parallel and memory-bound rather than FLOP-bound. The *compute* is `b` times larger; the *time* is not. That is why mini-batches dominate: same data, fewer, better-shaped kernel calls.
- **The real trade-off is noise versus number of updates.** Larger `b` means a better direction but fewer parameter updates per epoch. There is an optimum, and it is problem-dependent.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="For n = 8 examples, one epoch always costs n times d. Full batch spends it on one update, plain SGD on 8 updates, and a mini-batch of 2 on 4 updates.">
<text class="h" x="20" y="22">One epoch, n = 8: same work, different updates</text>
<text class="s m" x="20" y="60">full batch</text>
<rect class="bxa" x="140" y="44" width="310" height="24" rx="3"/>
<text class="s" x="295" y="61" text-anchor="middle">1 update · O(n d)</text>
<text class="s m" x="20" y="104">SGD, b = 1</text>
<rect class="bx" x="140" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="179" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="218" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="257" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="296" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="335" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="374" y="88" width="36" height="24" rx="3"/>
<rect class="bx" x="413" y="88" width="36" height="24" rx="3"/>
<text class="s m" x="20" y="148">mini-batch</text>
<rect class="bxo" x="140" y="132" width="75" height="24" rx="3"/>
<rect class="bxo" x="218" y="132" width="75" height="24" rx="3"/>
<rect class="bxo" x="296" y="132" width="75" height="24" rx="3"/>
<rect class="bxo" x="374" y="132" width="75" height="24" rx="3"/>
<text class="s m" x="110" y="192">each bar = one update; its length = its cost</text>
<text class="s m" x="110" y="214">per epoch every row costs n·d; only the</text>
<text class="s m" x="110" y="234">number and quality of the updates differ</text>
</svg>
<figcaption>An epoch costs `n·d` in every row (n = 8, b = 2 for the mini-batch row). Full batch spends it on one exact step, SGD on `n` cheap noisy ones, mini-batches in between.</figcaption>
</figure>

## Batch variants

Terminology is a minefield, because "batch" means two different things in two communities.

| Name | Batch `b` | Steps per epoch | Typical use |
|---|---|---|---|
| On-line / pattern mode / true SGD | 1 | `n` | streaming, RL, old NN literature |
| Mini-batch SGD | 2 … few hundred | `n/b` | deep learning default |
| Full batch / batch mode | `n` | 1 | convex problems, small `n` |
| Large batch | thousands | `n/b` | distributed training, with scaled LR |
| Gradient accumulation | effective `B` from `k` micro-batches | `n/B` | big effective batch on one GPU |
| Distributed data parallel | global `b` = per-GPU `b` × workers | `n/b` | multi-GPU training |

- **Gradient accumulation** runs `k` micro-batches, sums their gradients, and applies one update: the effective batch is `k` times the micro-batch, at the memory cost of one micro-batch. It is mathematically the same as one big batch (up to batch-norm statistics, which are computed per micro-batch).
- **Data parallelism** averages gradients across workers, so the effective batch is the global one. This is why distributed training runs need the learning-rate scaling rules below.
- **"Batch training" in older papers** (e.g. Wilson & Martinez, 2003) means full-batch gradient descent, and "on-line training" means one example at a time. Modern "batch size" in a `DataLoader` means the mini-batch.

PyTorch makes the averaging explicit: the loss is a mean over the batch, so `loss.backward()` gives the average gradient, and `torch.optim.SGD` applies `θ ← θ − η g`. Its defaults are `lr=1e-3`, `momentum=0`, `weight_decay=0`. With `weight_decay`, PyTorch adds `λ θ` to the gradient (`g ← g + λθ`) before the step, which is L2 regularization folded into the gradient; AdamW keeps the decay separate (topic 198).

## Epochs and shuffling

- **Epoch** = one full pass over the training set. **Step / iteration** = one parameter update. **Batch size** `b` links them: `steps per epoch = ⌈n/b⌉` (`floor` if the loader drops the last partial batch).
- **Why shuffle.** Raw data has an order: sorted by class, by time, by difficulty, by source file. Without shuffling, each epoch replays the same sequence: whole runs of one class push the weights one way, a mini-batch is not a random sample of the distribution, and the model can overfit the order. Shuffling every epoch makes each batch approximately uniform and independent, which is the assumption behind all the variance formulas above.
- **Sampling without replacement is not the same as i.i.d. sampling.** Within an epoch, random reshuffling (RR) visits every example exactly once. Each step is *biased*: `E[∇ℓ_{σ(i)}(θ_i) | θ_i] ≠ ∇F(θ_i)`, because the remaining examples are no longer a uniform draw. But over a whole epoch the errors cancel exactly:

  ```
  (1/n) Σ_i ∇ℓ_{σ(i)}(w) = ∇F(w)   for any order σ, at fixed w
  ```

- **Reshuffling wins in the long run.** For smooth strongly convex problems, with-replacement SGD converges as `O(1/k)` in epochs, while random reshuffling converges as `O(1/k²)` (Gürbüzbalaban et al., 2019; Mishchenko et al., 2020; HaoChen & Sra, 2019). With a constant step, RR has a bias of order `η²` instead of `η`. Lower bounds (Safran & Shamir, 2020) show the gap is real, not an artifact of the analysis. The gain comes from the within-epoch cancellation of the sampling noise.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Loss against steps: full-batch gradient descent glides to the minimum, constant-step SGD stalls on a noise floor, and decaying-step SGD keeps shrinking its oscillations toward the minimum.">
<text class="h" x="20" y="22">Constant step stalls; decaying step converges</text>
<text class="s m" x="70" y="42">loss</text>
<path class="ln" d="M70,240 H450"/>
<path class="ln" d="M70,240 V50"/>
<text class="s m" x="450" y="262" text-anchor="end">steps →</text>
<path class="ln dash" d="M70,55 C140,120 220,180 320,205 S420,215 450,216"/>
<path class="la" d="M70,55 L90,90 L110,70 L130,110 L150,92 L170,125 L190,108 L210,138 L230,125 L250,145 L270,138 L290,150 L310,144 L330,152 L350,147 L370,151 L390,148 L410,152 L430,149 L450,151"/>
<path class="gr dash" d="M330,151 H450"/>
<text class="s ac" x="332" y="142">noise floor ∝ η/b</text>
<path class="lo" d="M70,55 L90,95 L110,75 L130,115 L150,100 L170,135 L190,125 L210,155 L230,145 L250,170 L270,160 L290,182 L310,175 L330,190 L350,185 L370,196 L390,192 L410,207 L430,211 L450,214"/>
<path class="ln dash" d="M70,272 h24"/>
<text class="s" x="100" y="276">full batch</text>
<path class="la" d="M200,272 h24"/>
<text class="s" x="230" y="276">constant η</text>
<path class="lo" d="M320,272 h24"/>
<text class="s" x="350" y="276">η_t → 0</text>
</svg>
<figcaption>A constant step size reaches a noise floor of height about `η·trΣ/(4b)`; shrinking `η` (or growing `b`) lowers the floor, and a decaying schedule removes it entirely.</figcaption>
</figure>

## Step size, noise and the limit of SGD

Two regimes, one formula. For a quadratic with curvature `λ` in one coordinate and gradient noise variance `σ²` (so `σ²/b` for a batch):

```
E[x_∞²] = η σ² / (λ (2 − ηλ))  ≈  η σ² / (2 λ)     for ηλ ≪ 1
```

- **Stable only for `η < 2/λ_max`.** At `η → 2/λ` the denominator vanishes and the iterates diverge.
- **The floor is a "noise ball".** Once the deterministic pull `ηλx` is as weak as the random kick `ηξ`, the iterate wanders forever in a ball of radius `√(ησ²/(2λ))`. In many dimensions, the excess loss is about `η trΣ/(4b)`.
- **Flat directions suffer twice.** They converge slowly (`ηλ` small) and fluctuate the most (`∝ 1/λ`).
- **Lowering the step or raising the batch lowers the floor.** `η/b` sets its height: with `b` scaling linearly with `η`, the floor stays fixed.
- **To converge exactly, kill the noise.** Robbins–Monro steps (`η_t = c/t`), or Polyak averaging of the iterates, or variance reduction (SVRG, SAGA), or increase `b` to `n` at the end.
- **Rates.** With decreasing steps: `O(1/t)` for strongly convex, `O(1/√t)` to a stationary point in the non-convex smooth case (Bottou, Curtis & Nocedal, 2018). Batch GD gets a linear rate but pays `n` per step; SGD pays 1.

## Choosing the batch size and learning rate

Learning rate and batch size are one hyperparameter dressed as two, because the noise in the update depends on `η/b`:

- **Linear scaling rule.** Multiply the batch by `k`, multiply the learning rate by `k` (Krizhevsky, 2014; Goyal et al., 2017). Justification: if the gradient is roughly constant over `k` small steps, one big step with `kη` matches `k` small ones.
- **Warmup.** The rule fails early in training when the network changes fast, so ramp `η` linearly from a small value over the first 5 epochs (Goyal et al., 2017). Without warmup a batch-8192 run degrades sharply; with gradual warmup it matches the 256 baseline.
- **The numbers.** Goyal et al. trained ResNet-50 on ImageNet with batch 8192 on 256 GPUs in one hour: 23.74% top-1 error vs 23.60% for batch 256. At 16k/32k/64k the error rose to 24.79/27.55/33.96%, which is the critical-batch-size wall showing up.
- **Square-root scaling.** `η ∝ √b` keeps the covariance of the weight update constant instead of its mean; it is another common heuristic (Krizhevsky, 2014; Hoffer et al., 2017; Masters & Luschi, 2018). Which one wins depends on the regime: linear for the mean, sqrt for the noise, and both break past `b_crit`.
- **Critical batch size.** McCandlish et al. (2018) define the gradient noise scale

  ```
  B_noise = tr Σ / ||G||²        (simple form; exact: tr(HΣ) / GᵀHG)
  ```

  and predict an optimal loss decrease `ΔL_opt(B) = ΔL_max / (1 + B_noise/B)`. Consequences:
  - `B ≪ B_noise`: doubling the batch halves the steps at constant examples. Perfect scaling.
  - `B ≫ B_noise`: doubling the batch barely reduces steps and doubles examples. Diminishing returns.
  - `B = B_noise`: both steps and examples are twice their minima.
- **The optimum is workload-dependent.** Shallue et al. (2019) measured steps-to-target across many models and datasets and found a universal three-regime shape, with `b_crit` varying by orders of magnitude. They found no evidence that larger batches hurt out-of-sample error once metaparameters are tuned.
- **Generalization debate.** Keskar et al. (2017) found large batches converge to sharp minima with worse test accuracy; Smith et al. (2020) found small or moderate batches can substantially beat very large ones on test even with rigorous tuning, attributing it to noise; Shallue et al. found no degradation with proper tuning. These are not fully contradictory: batch size interacts with `η`, schedules, epochs and regularization.
- **Small batches are best per epoch.** Masters & Luschi (2018) found the best test performance consistently at `b` between 2 and 32 for a fixed epoch budget; large batches win on wall-clock when you have the hardware.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Schematic of the critical batch size: steps to reach a target fall like 1 over b while b is below b crit, then flatten. Examples needed stay flat below b crit and then grow with b. The two curves meet at b crit.">
<text class="h" x="20" y="22">The critical batch size</text>
<text class="s m" x="60" y="42">relative cost</text>
<text class="s m" x="450" y="42" text-anchor="end">batch size b →</text>
<path class="ln" d="M60,240 H450"/>
<path class="ln" d="M60,240 V50"/>
<text class="s m" x="80" y="262" text-anchor="middle">1</text>
<text class="s m" x="140" y="262" text-anchor="middle">2</text>
<text class="s m" x="200" y="262" text-anchor="middle">4</text>
<text class="s m" x="260" y="262" text-anchor="middle">8</text>
<text class="s m" x="320" y="262" text-anchor="middle">16</text>
<text class="s m" x="380" y="262" text-anchor="middle">32</text>
<path class="gr dash" d="M260,240 V70"/>
<text class="s ac" x="260" y="62" text-anchor="middle">b_crit</text>
<path class="la" d="M80,80 L140,160 L200,200 L260,220 L320,230 L380,235"/>
<path class="lo" d="M80,237 L140,235 L200,230 L260,220 L320,200 L380,160"/>
<circle class="fa" cx="260" cy="220" r="4"/>
<text class="s ok" x="95" y="120">perfect scaling</text>
<text class="s wa" x="315" y="120">diminishing returns</text>
<path class="la" d="M80,284 h24"/>
<text class="s" x="110" y="288">steps S(b)</text>
<path class="lo" d="M210,284 h24"/>
<text class="s" x="240" y="288">examples E(b) = b·S(b)</text>
</svg>
<figcaption>Below `b_crit` doubling the batch halves the steps and costs the same examples; above it, steps barely move and examples grow. At `b_crit` both are 2× their minima.</figcaption>
</figure>

## A worked example: LeNet on MNIST

LeNet-5 (LeCun et al., 1998) trained on 60,000 MNIST digits for 20 passes:

- Online SGD, one example at a time, with a hand-tuned schedule: `η = 5e-4` for 2 passes, `2e-4` for 3, `1e-4` for 3, `5e-5` for 4, `1e-5` after.
- Test error settled at **0.95%** after about 10 passes (0.8% with 540,000 distorted extra examples); training error reached 0.35% after 19 passes.
- One pass = 60,000 updates at `b = 1`. With `b = 64` it would be about 938 updates per pass, each ~64× the compute.

That is the whole pattern: many cheap noisy updates, a step size that shrinks as the noise floor becomes the limiting factor.

## Practical checklist

- Start with the default `b` for your hardware (often 32–256), tune `η`, then scale both together with warmup if you need speed.
- Shuffle every epoch; drop the last partial batch if batch norm or shape assumptions care.
- Watch the noise: a loss curve that flattens above the training loss you expect is a noise floor, not a capacity limit. Lower `η`, raise `b`, or decay `η`.
- Constant `η` plus averaging of the last iterates is often as good as a schedule and easier to reason about.
- `b` and `η` interact with weight decay, batch norm and schedule; change one thing at a time.

## Sources

- Robbins, H. & Monro, S. (1951). A stochastic approximation method. *Ann. Math. Statist.* 22(3):400–407. https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-3/A-Stochastic-Approximation-Method/10.1214/aoms/1177729586.full
- Kiefer, J. & Wolfowitz, J. (1952). Stochastic estimation of the maximum of a regression function. *Ann. Math. Statist.* 23(3):462–466. https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-23/issue-3/Stochastic-Estimation-of-the-Maximum-of-a-Regression-Function/10.1214/aoms/1177729392.full
- Bottou, L. (2012). Stochastic gradient descent tricks. https://leon.bottou.org/publications/pdf/tricks-2012.pdf
- Bottou, L., Curtis, F. & Nocedal, J. (2018). Optimization methods for large-scale machine learning. *SIAM Review* 60(2):223–311. https://epubs.siam.org/doi/10.1137/16M1080173
- Wilson, D. R. & Martinez, T. R. (2003). The general inefficiency of batch training for gradient descent learning. *Neural Networks* 16(10):1429–1451. https://www.sciencedirect.com/science/article/pii/S0893608003001382
- LeCun, Y., Bottou, L., Bengio, Y. & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proc. IEEE* 86(11):2278–2324. https://gwern.net/doc/ai/nn/cnn/1998-lecun.pdf
- Gürbüzbalaban, M., Ozdaglar, A. & Parrilo, P. (2019). Why random reshuffling beats stochastic gradient descent. https://arxiv.org/abs/1510.08560
- Mishchenko, K., Khaled, A. & Richtárik, P. (2020). SGD with shuffling: optimal rates without component convexity and large epoch requirements. *NeurIPS 2020*. https://proceedings.neurips.cc/paper/2020/file/cb8acb1dc9821bf74e6ca9068032d623-Paper.pdf
- Safran, I. & Shamir, O. (2020). How good is SGD with random shuffling? *COLT 2020*. https://proceedings.mlr.press/v125/safran20a/safran20a.pdf
- Keskar, N., Mudigere, D., Nocedal, J., Smelyanskiy, M. & Tang, P. (2017). Large-batch training for deep learning: generalization gap and sharp minima. *ICLR 2017*. https://arxiv.org/abs/1609.04836
- Goyal, P. et al. (2017). Accurate, large minibatch SGD: training ImageNet in 1 hour. https://arxiv.org/abs/1706.02677
- You, Y., Gitman, I. & Ginsburg, B. (2017). Large batch training of convolutional networks (LARS). https://arxiv.org/abs/1708.03888
- Masters, D. & Luschi, C. (2018). Revisiting small batch training for deep neural networks. https://arxiv.org/abs/1804.07612
- Shallue, C., Lee, J., Antognini, J., Sohl-Dickstein, J., Frostig, R. & Dahl, G. (2019). Measuring the effects of data parallelism on neural network training. *JMLR* 20:1–49. https://jmlr.org/papers/volume20/18-789/18-789.pdf
- McCandlish, S., Kaplan, J., Amodei, D. & OpenAI Dota Team (2018). An empirical model of large-batch training. https://arxiv.org/abs/1812.06162
- Jastrzębski, S., Kenton, Z., Arpit, D., Ballas, N., Fischer, A., Bengio, Y. & Storkey, A. (2018). Three factors influencing minima in SGD. *ICLR 2018*. https://openreview.net/forum?id=rJma2bZCW
- Smith, S., Elsen, E. & De, S. (2020). On the generalization benefit of noise in stochastic gradient descent. *ICML 2020*. http://proceedings.mlr.press/v119/smith20a.html
- Shanmugam, D., Shalit, U. & Blalock, D. (2020). The impact of minibatch size on the variance of gradients in SGD. https://arxiv.org/abs/2004.13146
- Ge, R., Huang, F., Jin, C. & Yuan, Y. (2015). Escaping from saddle points: online stochastic gradient for tensor decomposition. *COLT 2015*. https://proceedings.mlr.press/v40/Ge15.pdf
- PyTorch. torch.optim.SGD documentation. https://docs.pytorch.org/docs/main/generated/torch.optim.SGD.html
- Dive into Deep Learning. Stochastic and minibatch gradient descent. http://d2l.ai/chapter_optimization/sgd.html
